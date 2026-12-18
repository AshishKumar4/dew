"""The short conv's kernels (dew.nn.kernels.short_conv) against `causal_conv1d`'s XLA arithmetic, and the
channel walks that take its layout (`templates.recurrence.walks`: the diagonal scan's, RWKV4's).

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
from arm_arithmetic import products_held
from forks_support import LAYOUTS, assert_forks_as_own_rows
from kernel_compile import lowered_for
from reference_error import assert_as_exact, assert_rounds_where_the_reference_does, with_gradients
from test_recurrence_chunk import ROUTES, on_route

from dew.nn.kernels import generation, short_conv
from dew.nn.kernels.short_conv import xla_conv1d

pytestmark = pytest.mark.kernel


DELTA = ((128, 128), (128, 128), (128, None))
"""A delta rule's pieces at a warpgroup's widths (`templates.recurrence.conv.takes`): queries and keys of one
128-wide head each, l2-normalised, and values."""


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
    from generation_support import interprets

    return short_conv.conv(x, weights, shift, None if valid is None else valid.astype(jnp.int8), segments,
                           parts, activation=activation, eps=1e-6, dtype=jnp.dtype(dtype),
                           interpret=interprets())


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
CONV_CELLS = [(*dtypes, *shape, route) for route in ROUTES
              for dtypes in ([(jnp.bfloat16, jnp.bfloat16), (jnp.bfloat16, jnp.float32), (jnp.float32,
                                                                                         jnp.float32)]
                             if route is None else [(jnp.bfloat16, jnp.bfloat16)])
              for shape in (CONV_SHAPES if route is None else (CONV_SHAPES[4], CONV_SHAPES[6]))]
"""Every case and dtype on the interpreter's route; on another (`ROUTES`: its bundle's copies, its facts'
spans) a model's bf16 over packed documents, one piece long and three normalised."""


@pytest.mark.parametrize("dtype, out, shape, parts, taps, bias, valid, packed, route", CONV_CELLS)
def test_the_kernels_compute_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed, route):
    """Each piece and the gradients of the projection, the taps and the bias, as XLA computes them, at
    lengths that leave runs and a tile partly past the end, and over packed documents that start inside a
    window: bf16 pieces and the projection's bf16 gradient rounded where XLA rounds them, and every fp32 leaf
    (a call's of fp32 pieces, and the taps' and bias's gradients, fp32 sums over every token whatever the
    pieces' dtype) on par with XLA's from float64 over seeded draws (check 1), on each route's bundle
    (`on_route`)."""
    with on_route(route):
        computes_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("shape, parts, taps", [((2, 9), ((128, None),), 2), ((1, 700), ((128, None),), 4)])
def test_a_conv_without_an_activation_sums_its_bias_gradient_as_xla_does(dtype, shape, parts, taps):
    """A biased conv without an activation (`GatedShortConv(use_bias=True)`'s), whose bias gradient sums the
    output gradients themselves: check 1's leaves of `test_the_kernels_compute_causal_conv1d` on the
    interpreter's route, over a short row's few tokens and a long one's."""
    computes_causal_conv1d(dtype, dtype, shape, parts, taps, bias=True, valid=False, packed=False,
                           activation=False)


def test_the_accurate_forms_sum_the_taps_gradient_compensated(accurate_forms):
    """`test_the_kernels_compute_causal_conv1d`'s long biased row over packed documents under the run's
    accurate forms, whose backward adds each tap's stage sums compensated into its running sum
    (`conv._summed_into`'s exact sums, two halves a tap): check 1's leaves on the interpreter's route."""
    computes_causal_conv1d(jnp.bfloat16, jnp.float32, (1, 700), ((128, None),), 4, bias=True, valid=False,
                           packed=True)



def test_the_conv_pullback_sums_its_taps_as_its_primals_forms():
    """The conv pulled back wherever a program calls its pullback: its taps' and bias's gradients summed
    compensated where its primal ran under the run's accurate forms, in fp32 where under the fast forms
    (`conv._summed_into`), whichever forms the call stands in (`generation_support.pulled_across_forms`)."""
    from generation_support import assert_pulled_as_formed, pulled_across_forms

    parts = ((128, None),)
    x, weights, shift, _ = operands(1, 700, parts, bias=True)
    segments = documents(1, 700)

    def pieces(x, weights, shift):
        return kernel_conv(x, weights, activation=True, shift=shift, valid=None, segments=segments,
                           parts=parts, dtype=jnp.float32)

    assert_pulled_as_formed(pulled_across_forms(pieces, (x, weights, shift),
                                                cotangents(x, parts, jnp.float32)))


@pytest.mark.parametrize("route", ROUTES)
def test_a_packed_rows_long_documents_walk_their_stages_whole(route):
    """A packed row of three long documents, each past a backward stage and the K-1 tokens either side of it,
    over a normalised piece and a plain one: its stages inside one document walked with no select of a
    token's document (`conv._stage_walk`'s solo walk, its norm's sums alike) beside the stages that cross a
    document's start, check 1's leaves on each route's bundle (`on_route`)."""
    segments = jnp.asarray(np.repeat(np.arange(1, 4), [300, 250, 150])[None], jnp.int32)
    with on_route(route):
        computes_causal_conv1d(jnp.bfloat16, jnp.bfloat16, (1, 700), ((128, 128), (128, None)), 4, bias=True,
                               valid=False, packed=True, segments=segments)

def test_pieces_walking_spans_of_their_own_lengths_hold_one_spans_gradients():
    """The conv backward with each piece's programs walking spans of their own lengths (`conv.backward`'s
    `spanned`, each piece's a block longer than the one before; its programs a piece's after another's, its
    partials joined apart, `conv._joined`) against every piece's one span, normalised and plain pieces over
    packed documents that cross the spans' edges: the input's gradient bit for bit, each token's walked
    alike, and the taps' and bias's gradients, its programs' partials summed in another grouping, on par
    from float64 over seeded draws (check 1)."""
    from generation_support import interprets

    from dew.nn.kernels.templates.recurrence import conv, mainloop

    shape, parts = (1, 700), ((128, 128), (128, 128), (256, None))
    segments = documents(*shape)
    family, _ = mainloop.issued(jnp.float32)

    def gradients(spanned):
        def backward(x, weights, shift, grads):
            return conv.backward(x, weights, shift, None, segments, grads, parts=parts, activation=True,
                                 eps=1e-6, family=family, interpret=interprets(), spanned=spanned)
        return backward

    def drawn(seed):
        x, weights, shift, _ = operands(*shape, parts, bias=True, seed=seed)
        return x, weights, shift, cotangents(x, parts, jnp.bfloat16, seed=seed + 1)

    own = gradients(tuple(conv.TOKENS * (index + 1) for index in range(len(parts))))
    one = gradients((conv.TOKENS,) * len(parts))
    x, weights, shift, grads = drawn(0)
    np.testing.assert_array_equal(np.asarray(own(x, weights, shift, grads)[0]),
                                  np.asarray(one(x, weights, shift, grads)[0]))

    def exact(x, weights, shift, grads):
        _, (_, d_taps, d_bias) = truth(x, weights, shift, None, parts, grads, segments=segments)
        return d_taps.T, d_bias

    assert_as_exact(jax.jit(lambda *given: own(*given)[1:]), jax.jit(lambda *given: one(*given)[1:]), drawn,
                    f"the conv backward's own spans {parts}", seeds=FP32_SEEDS, truth_fn=exact)


def computes_causal_conv1d(dtype, out, shape, parts, taps, bias, valid, packed, *, activation=True,
                           segments=None):
    """`test_the_kernels_compute_causal_conv1d`'s checks on the route in force, under `activation`, a packed
    call's documents `segments` (`documents`' where None)."""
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

    assert_as_exact(jax.jit(conv(kernel_conv)), jax.jit(conv(xla_conv1d)), drawn,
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

    got, got_grads = ran(kernel_conv)(x, weights, shift, grads)
    want, want_grads = ran(xla_conv1d)(x, weights, shift, grads)
    with jax.enable_x64(new_val=True):
        exact_pieces, exact_grads = jax.jit(products_held(lambda *drawn: truth(
            *drawn[:3], kept, parts, drawn[3], activation, segments)))(x, weights, shift, grads)
    for number, (piece, reference, value) in enumerate(zip(got, want, exact_pieces, strict=True)):
        assert piece.dtype == jnp.dtype(out)
        assert_rounds_where_the_reference_does(piece, reference, value, f"piece {number}")
    assert_rounds_where_the_reference_does(got_grads[0], want_grads[0], exact_grads[0], "dx")


QWEN_PIECES = ((2048, 128), (2048, 128), (4096, None))
"""Qwen3.5's normalised conv pieces."""


def _forward_compiled(length: int, target: str, *, packed: bool = False, pieces: tuple = QWEN_PIECES,
                      taps: int = 4, dtype=jnp.bfloat16) -> dict:
    """A conv forward of `pieces` (unbiased, `taps` taps, `dtype`) over a row of `length` tokens, its
    documents packed where `packed`, compiled for `target` (compile-only): its one kernel's record."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    channels = sum(width for width, _ in pieces)

    def forward(x, weights, documents):
        return short_conv.conv(x, weights, None, None, documents, pieces, activation=True, eps=1e-6,
                               dtype=jnp.dtype(dtype), interpret=False)

    operands = (jax.ShapeDtypeStruct((1, length, channels), dtype),
                jax.ShapeDtypeStruct((channels, taps), jnp.float32),
                jax.ShapeDtypeStruct((1, length), jnp.int32) if packed else None)
    (record,) = compile_mosaic_kernels([KernelCase(f"a {length}-token conv", lambda: (forward, operands))],
                                       target)
    assert not mosaic_failures([record]), mosaic_failures([record])
    (kernel,) = [k for k in record["kernels"] if "backward" not in k["kernel"]]
    return kernel


def test_a_one_turn_forward_plans_the_residency_its_walk_holds():
    """A decode step's conv (eight tokens: one turn of its walk, which loads no next turn, `conv.ahead_turns`)
    plans its forward's registers without a turn ahead (row 17297) and walks global memory, its one turn's
    loads in flight together, no stage of shared memory beside them: Qwen3.5's normalised conv pieces, bf16
    and unbiased, compiled for a B200 (compile-only), run unspilled within a cap that holds six programs a
    multiprocessor, where a turn ahead charged to it planned 92 registers and five."""
    from dew.nn.kernels.targets import TARGETS
    from dew.nn.kernels.templates import scan

    kernel = _forward_compiled(8, "sm100")
    held = TARGETS["sm100"].multiprocessor.registers
    assert kernel["spilled"] == 0 and kernel["cap"] * scan.THREADS * 6 <= held, kernel
    # Less than one slot of the narrowest stage (4 tokens and the 3 before them, 512 bf16 channels).
    assert kernel["shared"] < (4 + 3) * 512 * jnp.dtype(jnp.bfloat16).itemsize, kernel


@pytest.mark.parametrize("target, length, stage",
                         [("sm103", 4096, 32), ("sm90", 4096, 32), ("sm103", 49, 24)])
def test_a_training_rows_forward_holds_two_stages_of_its_inputs_in_flight(target, length, stage):
    """A conv forward over packed documents (Qwen3.5's pieces: a training row's 4,096 tokens, 64 a program,
    and a 49-token prefill's) copies its inputs into shared memory a stage ahead of its walk
    (`conv._forward_planned`), its stage the one of its tokens halved that holds the most input bytes in
    flight (`conv._forward_stages`): compiled for a B300 and an H100, its program holds two slots of `stage`
    tokens and the 3 before them (512 channels of bf16) and runs unspilled. A 64-token program's 32-token
    stage holds three programs' 35 KiB slots in flight against five of a 16-token stage's 19 KiB: as compiled,
    the programs a multiprocessor holds by its registers and its shared memory hold more input bytes in
    flight than a 16-token stage's five. Reading global memory a turn ahead, its loads in flight its
    registers' few words, a B300 ran a 32k-token row of it at a third of HBM's bandwidth."""
    from dew.nn.kernels import targets
    from dew.nn.kernels.targets import TARGETS
    from dew.nn.kernels.templates import resources

    kernel = _forward_compiled(length, target, packed=True)
    slot = (stage + 3) * 512 * jnp.dtype(jnp.bfloat16).itemsize
    assert kernel["shared"] >= 2 * slot and kernel["spilled"] == 0, kernel
    device = TARGETS[target]
    with generation.assumed(target):
        budget = targets.shared_budget(device)
        by_shared = max(programs for programs in range(1, device.multiprocessor.resident_blocks + 1)
                        if kernel["shared"] <= resources.program_shared(budget, programs))
    resident = min(by_shared, resources.thread_programs(device, kernel["threads"], kernel["registers"]))
    sixteen = 5 * (16 + 3) * 512 * jnp.dtype(jnp.bfloat16).itemsize
    assert resident * slot > sixteen, (resident, kernel)


def test_a_forward_whose_stages_pass_its_block_walks_at_its_own_registers_share():
    """An fp32 conv of two taps over normalised heads of 256 channels (1,024 channels a program, `conv.lanes`)
    on an RTX PRO 6000 (sm120, a 99 KiB block), whose 16-token stages' two slots (139,264 bytes) pass the
    block: its plan weighs its narrower stages against reading global memory a turn ahead, each at the
    programs its own registers and shared memory hold (`conv._forward_planned`), and the walk it takes
    compiles unspilled within its cap, where the direct walk capped at the staged walk's share spilled."""
    kernel = _forward_compiled(4096, "sm120", packed=True, pieces=((1024, 256),), taps=2, dtype=jnp.float32)
    assert kernel["spilled"] == 0, kernel


def test_the_backward_walks_a_b300_rows_spans_within_a_tenth_of_its_waves_least():
    """The short conv backward's spans (`conv.span`) for a row of Qwen3.5-9B's 12,288 tokens and its 8,192
    bf16 channels on a B300 (sm103: 148 multiprocessors), at two programs a multiprocessor (a 296-program
    wave) and at one: its waves, each walking a span, within a tenth and a twentieth of the least any split
    of the row's walk takes over that wave (its programs' tokens over the wave's). Its spans the fewest
    programs that filled a wave once, rounded up, ten spans of 32 programs took two waves of a span each,
    nearly twice the least; and at one a multiprocessor a two-a-multiprocessor plan's 704-token spans took
    two waves of a span each, six percent past it. Its plan (`conv._planned`) holds on an H100 and a B300 as
    they compile it (compile-only): no spill, its registers within a thread's share of the file at its
    programs a multiprocessor, its shared memory within a program's share; its forward, compiled with it, no
    spill at the programs a multiprocessor its register model plans (`conv.forward_registers`). Its program
    within every GPU's block: lowered for a compile-only sm120 (99 KiB a block, which Mosaic GPU refuses a
    kernel past as it lowers), whose fp32 gradients at its 512 lanes walk unstaged, where their stage ring and
    norm sums took 118 KiB, and whose bf16 ones are staged."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels import targets
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.targets import TARGETS
    from dew.nn.kernels.templates import bundles, resources, scan
    from dew.nn.kernels.templates.recurrence import conv

    target = TARGETS["sm103"]
    programs = 8192 // conv.lanes(((8192, None),), jnp.bfloat16)
    normed = 8192 // conv.lanes(((2048, 128), (2048, 128), (4096, None)), jnp.bfloat16)
    for count, resident, bound in ((programs, 2, 1.1), (normed, 1, 1.05)):
        wave = resident * target.multiprocessors
        tokens = conv.span(12288, 1, count, target, resident)
        walked = -(-(-(-12288 // tokens) * count) // wave) * tokens
        assert walked <= bound * 12288 * count / wave, (resident, tokens, walked)
    pieces = ((2048, 128), (2048, 128), (4096, None))
    x = jax.ShapeDtypeStruct((1, 1536, 8192), jnp.bfloat16)

    def backward(length=1536, dtype=jnp.bfloat16):
        def gradients(x, taps, *dys):
            def pieced(x, taps):
                return short_conv.conv(x, taps, None, None, None, pieces, activation=True, eps=1e-6,
                                       dtype=dtype, interpret=False)

            return jax.vjp(pieced, x, taps)[1](dys)

        return gradients, (jax.ShapeDtypeStruct((1, length, 8192), jnp.bfloat16),
                           jax.ShapeDtypeStruct((8192, 4), jnp.float32),
                           *(jax.ShapeDtypeStruct((1, length, width), dtype) for width, _ in pieces))

    for name in ("sm90", "sm103"):
        facts = TARGETS[name]
        family = bundles.of(name, jnp.bfloat16)
        _, staged, staging, resident = conv._planned(x, jnp.bfloat16, 4, conv.lanes(pieces, jnp.bfloat16),
                                                     family, facts, normed=True, biased=False,
                                                     exact=generation.exact_sums())
        # Both copy asynchronously: the plan stages at its residency.
        assert staging is not None, (name, staged, resident)
        case = KernelCase(f"short conv backward on {name}", backward)
        (record,) = compile_mosaic_kernels([case], name)
        assert not mosaic_failures([record]), mosaic_failures([record])
        (kernel,) = [k for k in record["kernels"] if "short_conv_backward" in k["kernel"]]
        held = facts.multiprocessor
        assert kernel["registers"] * scan.THREADS * resident <= held.registers, (name, kernel, resident)
        with generation.as_target(facts):
            share = resources.program_shared(targets.shared_budget(facts), resident)
        assert kernel["shared"] <= share, (name, kernel, staged, resident)
    for dtype in (jnp.float32, jnp.bfloat16):
        lowered = lowered_for(*backward(64, dtype), "sm120")
        # Its forward's and backward's launches each state their cost to XLA's analysis.
        mosaic = [call for call in kernel_calls(lowered, unrun=True) if call.kind == "mosaic_gpu"]
        assert mosaic and all(call.flops is not None for call in mosaic)


def test_the_kernels_take_every_conv_whose_taps_their_backward_walk_holds():
    """A conv's taps the kernels take as a thread's registers hold its backward walk's turn of a token
    (`short_conv.CONV`'s 'taps'): Qwen4's per-layer embedding's dilated conv, four taps three tokens apart
    (ten wide, 8,192 bf16 channels), which XLA's conv took on a B300 where the kernels unrolled two to eight
    taps, its forward and backward compiled for a B300 (compile-only) without a spill; 20 taps, whose walk a
    thread holds at one channel a thread where two passed its registers; and 64 taps, whose walk no thread
    holds at any layout, refused for its taps alone."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    def case(taps):
        bf16 = jnp.dtype(jnp.bfloat16)
        return short_conv.ConvCase(placed=True, whole=True, shape=(1, 4096, 8192), dtype=bf16, out=bf16,
                                   taps=taps, parts=((8192, None),))

    kernel = short_conv.CONV.kernel("mosaic_gpu")
    with generation.assumed("sm103", interpreted=True):
        assert kernel.refused(case(10)) is None
        assert kernel.refused(case(20)) is None
        refusal = kernel.refused(case(64))
    assert refusal is not None and refusal.code == "taps", refusal

    def call():
        def step(x, taps, dy):
            def conv(x, taps):
                return short_conv.conv(x, taps, None, None, None, ((8192, None),), activation=True, eps=1e-6,
                                       dtype=jnp.bfloat16, interpret=False)

            out, pullback = jax.vjp(conv, x, taps)
            return out, pullback(dy)

        return step, (jax.ShapeDtypeStruct((1, 1536, 8192), jnp.bfloat16),
                      jax.ShapeDtypeStruct((8192, 10), jnp.bfloat16),
                      (jax.ShapeDtypeStruct((1, 1536, 8192), jnp.bfloat16),))

    found = compile_mosaic_kernels([KernelCase("a ten-tap conv on a B300", call)], "sm103")
    assert not mosaic_failures(found), mosaic_failures(found)
    (record,) = found
    launched = [k["kernel"] for k in record["kernels"]]
    backward = [kernel for kernel in launched if "short_conv_backward" in kernel]
    assert backward and any("short_conv" in kernel for kernel in set(launched) - set(backward)), launched


@pytest.mark.parametrize("walk", ["diagonal scan", "rwkv4"])
def test_a_channel_walks_spans_are_as_long_as_their_checkpoints_fit(walk):
    """A channel walk (the diagonal scan's, RWKV4's) over a row of 8,192 tokens and 4,096 channels on an H100
    walks the spans its waves finish soonest at among those whose checkpoints its backward keeps a turn fit
    each resident program's share of a multiprocessor's shared memory (`walks.walk`), past the 256 and 128
    tokens that once capped them; its training step, its template named and compiled for an H100
    (compile-only), holds that memory and spills nothing (`mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.diagonal import diagonal_scan
    from dew.nn.kernels.rwkv4 import wkv4
    from dew.nn.kernels.templates import bundles
    from dew.nn.kernels.templates.recurrence import diagonal, wkv4 as wkv4_walk

    rows, length, channels = 1, 8192, 4096
    bf16, f32, S = jnp.bfloat16, jnp.float32, jax.ShapeDtypeStruct
    family = bundles.of("sm90", f32)
    with generation.assumed("sm90"):
        if walk == "diagonal scan":
            shape = diagonal.walk(rows, length, channels, bf16, family, interpret=False)
        else:
            shape = wkv4_walk.walk(rows, length, channels, family, interpret=False)
    assert shape.span > (256 if walk == "diagonal scan" else 128), shape

    def call():
        tokens = S((rows, length, channels), bf16)
        if walk == "diagonal scan":
            operands, choice = (tokens, S((rows, length, channels), f32)), "diagonal_scan"

            def scanned(x, g):
                return diagonal_scan(x, g)[0]
        else:
            operands, choice = (S((channels,), f32), S((channels,), f32), tokens, tokens), "wkv4"

            def scanned(decay, first, key, value):
                return wkv4(decay, first, key, value)[0]

        def trained(*given):
            with generation.chosen(**{choice: "mosaic_gpu"}):
                out, pull = jax.vjp(scanned, *given)
                return pull(out)

        return trained, operands

    found = compile_mosaic_kernels([KernelCase(f"{walk}'s walk over {length} tokens", call)], "sm90")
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
