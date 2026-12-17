"""Mamba-3's recurrence on the recurrence template's chunked op (`dew.nn.mixers.mamba3`), of one input and
output a token and of `MIMO` (mamba_ssm's SISO and MIMO): the chunked form, its continuation across calls
and decode steps, and their gradients on par with the recurrence a token at a time on the complex state from
float64 (check 1)."""

import functools

import jax
import jax.numpy as jnp
import mamba3_sites
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, lowers
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import hosted, marked, sigmoid, softplus

from dew.nn.mixers.mamba3 import Carried, chunk_mamba3, recurrent_mamba3, step_mamba3
from dew.nn.scatter import gather_positions

ROWS, LENGTH, GROUPS, HEADS, WIDTH, STATE = 2, 70, 1, 2, 8, 16
CHUNK = 16
DOCUMENTS = ((0, 23, 40), (9, 48))
"""Each row's packed documents' first tokens: the first row's state zeroed at token 0, the second's entering
its first document, 48 a chunk's first token."""
SEEDS = {(False, 1): 128, (False, 2): 128, (True, 1): 64, (True, 2): 128}
"""Each chunked-form site's declared seeds by (packed, rank), sized by `seeds_for` on armada."""
PREFILL, STEPPED = 40, 4
"""The continued call's split: a prefill of 40 tokens, 4 decode steps, the rest chunked."""
CONTINUED = ((42,), (58,))
"""The continued call's packed documents' first tokens: the first row's within its decode steps, the second
row's past them."""
PADDED = ((44, 45, 56), (46, 57, 60))
"""The later chunked call's padded slots, as many a row: the first row's leading it (a carried write past
them) and inside it, the second row's inside it."""
CONTINUED_SEEDS = {1: 128, 2: 128}
"""The continuation's declared seeds by rank, sized so."""
MIMO = 2
"""The MIMO cells' ranks: two, so a token's later rank's write is one its earlier rank's output reads."""
RANKS = (1, MIMO)
RESET_TERMS = False
"""Check 1's terms of rows of float64 zero, none traced: a reset token's turn and decay act on no state, so
their gradients are exactly zero in the recurrence and in the chunked form alike (`chunk_mamba3` drops them),
held to the reference's own residue there, zero; tracing the recurrence's float64 terms for them cost a
packed site its task."""


def marks(documents):
    """Each row's `documents` as the `[ROWS, LENGTH]` marks of each document's first token (`marked`)."""
    return marked(documents, LENGTH)


def draw(rank: int, seed: int):
    """Mamba-3's fp32 operands of `rank` inputs and outputs a token from `seed` (`hosted`) and a cotangent of
    its output and final state: a step `dt` through its softplus, a token's negative `A`, `B` and `C` of
    about unit length, `lambda` in (0, 1), angles' rates `theta` in (-pi, pi) on half the state's pairs
    (mamba_ssm's `tanh(angle) pi` at its `rope_fraction` 0.5), and a state entering."""
    normal = np.random.default_rng([seed, 1]).standard_normal
    x = normal((ROWS, LENGTH, rank, HEADS, WIDTH))
    dt = softplus(normal((ROWS, LENGTH, HEADS)) - 1.0)
    A = -np.exp(0.5 * normal((ROWS, LENGTH, HEADS)))
    B, C = (normal((ROWS, LENGTH, rank, GROUPS, STATE)) / np.sqrt(STATE) for _ in range(2))
    lam = sigmoid(normal((ROWS, LENGTH, HEADS)))
    theta = np.pi * np.tanh(normal((ROWS, LENGTH, GROUPS, STATE // 4)))
    state = 0.3 * normal((ROWS, HEADS, WIDTH, STATE))
    cotangent = (normal((ROWS, LENGTH, rank, HEADS, WIDTH)), normal((ROWS, HEADS, WIDTH, STATE)))
    return *(hosted(t) for t in (x, dt, A, B, C, lam, theta, state)), jax.tree.map(hosted, cotangent)


def entering(state, rank: int) -> Carried:
    """`state` `[B, H, P, N]` as a call's carried state, no previous token."""
    batch, heads, width, size = state.shape
    zeros = functools.partial(jnp.zeros, dtype=state.dtype)
    return Carried(state, zeros((batch, heads, rank, size)), zeros((batch, heads, rank, width)))


def chunked(x, dt, A, B, C, lam, theta, state, *, starts):
    """`chunk_mamba3` from `state` (`entering`): its output and final state."""
    out, carried = chunk_mamba3(x, dt, A, B, C, lam, theta, entering(state, x.shape[2]),
                                starts=starts, chunk_size=CHUNK)
    return out, carried.state


def real_tokens():
    """Each row's tokens of the continued call that are not `PADDED`, `[ROWS, LENGTH - 3]`."""
    return np.stack([np.flatnonzero(~row) for row in marks(PADDED)])


def continued(x, dt, A, B, C, lam, theta, state):
    """The sequence as a prefill on `chunk_mamba3`, `STEPPED` decode steps (`step_mamba3`, a document
    beginning at `CONTINUED`'s) and the rest on `chunk_mamba3` again, its slots at `PADDED` padded
    (`valid`), each from the one before's `Carried`, documents at `CONTINUED`: the outputs at the real
    tokens (`real_tokens`), joined, and the final state."""
    operands = (x, dt, A, B, C, lam, theta)
    rest, starts = PREFILL + STEPPED, marks(CONTINUED)
    out, carried = chunk_mamba3(*(t[:, :PREFILL] for t in operands),
                                entering(state, x.shape[2]), chunk_size=CHUNK)
    outs = [out]
    for token in range(PREFILL, rest):
        out, carried = step_mamba3(*(t[:, token] for t in operands), carried, begins=starts[:, token])
        outs.append(out[:, None])
    out, carried = chunk_mamba3(*(t[:, rest:] for t in operands), carried, starts=starts[:, rest:],
                                valid=~marks(PADDED)[:, rest:], chunk_size=CHUNK)
    whole = jnp.concatenate([*outs, out], axis=1)
    return jnp.take_along_axis(whole, real_tokens()[:, :, None, None, None], axis=1), carried.state


def continued_draw(rank: int, seed: int):
    """`draw`'s operands, its output's cotangent at the continued call's real tokens (`real_tokens`)."""
    *operands, (output, state) = draw(rank, seed)
    taken = np.take_along_axis(np.asarray(output), real_tokens()[:, :, None, None, None], axis=1)
    return *operands, (hosted(taken), state)


def compacted(x, dt, A, B, C, lam, theta, state):
    """The recurrence a token at a time over the continued call's real tokens alone (`real_tokens`), its
    documents' starts with them."""
    kept = real_tokens()

    starts = np.take_along_axis(marks(CONTINUED), kept, axis=1)
    return recurrent_mamba3(*(gather_positions(t, kept) for t in (x, dt, A, B, C, lam, theta)), state,
                            starts=starts)


@pytest.mark.parametrize('rank', RANKS)
@pytest.mark.parametrize('packed', (False, True))
def test_the_chunked_form_is_as_exact_as_the_recurrence(packed, rank):
    """The chunked form's output, final state and every operand's gradient on par with the recurrence a token
    at a time's on the complex state from float64, one sequence and packed documents (check 1): the
    trapezoid's previous write folded into each token's write gate and taken back off its own output, the
    state's turns as its keys' and queries' angles restarting at each document; of more ranks than one each
    rank's output reading every rank's write of its token."""
    starts = marks(DOCUMENTS) if packed else None
    dew = jax.jit(with_gradients(functools.partial(chunked, starts=starts)))
    reference = jax.jit(with_gradients(functools.partial(recurrent_mamba3, starts=starts)))
    assert_as_exact(dew, reference, functools.partial(draw, rank), f'mamba3 packed={packed} rank={rank}',
                    seeds=SEEDS[packed, rank], terms=RESET_TERMS)


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize("kernel", [None, "mosaic_gpu"], ids=["selected", "template"])
@pytest.mark.parametrize("site", list(mamba3_sites.sites()))
def test_a_bf16_layers_chunked_form_is_as_exact_as_mamba_ssm(site, kernel):
    """Mamba-3's chunked form on a bf16 layer's operands, as a layer runs it (each product's selected
    kernel) and on the recurrence template (interpreted off a GPU: its forward and its fast backward, which a
    bf16 layer trains on, row 16681), on par from float64 with mamba_ssm's own `mamba3_siso_combined`
    recorded (`mamba3_sites`, tools/mamba3_reference.py): its output and every operand's gradient, its
    parametrization's own (raw angles, trapezoid logits, `ADT` and `DT`), the truth the recurrence a token
    at a time in float64 (check 1, docs/design/testing.md's upstream; row 7923)."""
    mamba3_sites.the_chunked_form_is_as_exact_as_mamba_ssm(kernel, site)


def _layer(tokens: int, heads: int, width: int, groups: int, state: int, chunk: int) -> tuple:
    """A bf16 layer's call (`chunk_mamba3`) of one row of `tokens`, `heads` heads of `width`, `groups` groups
    of `state`: its forward's program, its gradient's, and their operands' shapes."""
    row = (1, tokens)
    headed, keys = (*row, heads), (*row, 1, groups, state)
    operands = (jax.ShapeDtypeStruct((*row, 1, heads, width), jnp.bfloat16),
                *(jax.ShapeDtypeStruct(headed, jnp.float32) for _ in range(2)),
                *(jax.ShapeDtypeStruct(keys, jnp.bfloat16) for _ in range(2)),
                jax.ShapeDtypeStruct(headed, jnp.float32),
                jax.ShapeDtypeStruct((*row, groups, state // 4), jnp.float32))

    def loss(*operands):
        out, carried = chunk_mamba3(*operands, chunk_size=chunk)
        return out.astype(jnp.float32).sum() + carried.state.sum()

    return loss, jax.grad(loss, argnums=tuple(range(len(operands)))), operands


def _launched(target: str, program, operands) -> set[str]:
    """The kernels `program` launches traced for `target` (`programs.NATIVE_KERNELS`), by name, at any depth
    (`programs.equations`)."""
    from dew.nn import programs
    from dew.nn.kernels import generation

    with generation.assumed(target):
        traced = jax.make_jaxpr(program)(*operands)
    return {str(equation.params.get("name_and_src_info", equation.params.get("name")))
            for equation in programs.equations(traced.jaxpr) if equation.primitive in programs.NATIVE_KERNELS}


def test_a_bf16_layer_trains_on_the_template():
    """A bf16 layer's call (`chunk_mamba3`) on an H100: its forward and its gradient each on the recurrence
    template (`generation.routes`), its op's output in bf16 as mamba_ssm's `y`, which the template's fast
    backward takes. Asked in fp32, its gradient fell to the portable math (row 16681)."""
    from dew.nn.kernels import generation

    sites = mamba3_sites
    loss, trained, operands = _layer(256, sites.HEADS, sites.WIDTH, sites.GROUPS, sites.STATE, sites.CHUNK)
    for product in (loss, trained):
        with generation.assumed("sm90"), generation.routes() as found:
            jax.eval_shape(product, *operands)
        kernels = {route.kernel for route in found if route.choice == "gated_delta_rule"}
        assert kernels == {"mosaic_gpu"}, found


BACKWARD_LAUNCHES = ("recurrence_scores_back", "recurrence_reverse", "recurrence_local_back",
                     "recurrence_query_key")
"""The template's fast backward's launches a layer's gradient compiles (`mainloop_backward.gradients`)."""


@COMPILES_ON_CPU
@lowers("sm80")
def test_an_a100s_bf16_layer_trains_on_the_template_spilling_nothing():
    """A bf16 layer's gradient (`chunk_mamba3`) at mamba_ssm's state of 128, compiled for a compile-only A100
    as a start compiles it (`kernel_compile.compile_mosaic_kernels`): it takes the template's fast backward,
    every launch compiled spilling nothing at the tiles its derivation steps to. Its operands in fp32's three
    parts there (`recurrence_chunk.chunk_rounding`), its scores' backward held the scores' accumulator beside
    the compensated value sum's running total, carry and partial, and spilled at every value block, and the
    template refused the training call (row 17164)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels import generation

    sites = mamba3_sites
    _, trained, operands = _layer(256, sites.HEADS, sites.WIDTH, sites.GROUPS, 128, sites.CHUNK)
    case = KernelCase("an A100's bf16 Mamba-3 training", lambda: (trained, operands))
    with generation.chosen(gated_delta_rule="mosaic_gpu"):
        found = compile_mosaic_kernels([case], "sm80")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
    # Its fast backward's launches compiled, not the portable math's gradient beside a Mosaic forward.
    compiled = {kernel["kernel"] for record in found for kernel in record.get("kernels", ())}
    assert all(any(name.startswith(launch) for name in compiled) for launch in BACKWARD_LAUNCHES), compiled


def test_a_tpus_automatic_route_forwards_a_layer_on_its_scan_and_trains_it_on_the_template():
    """A bf16 layer's call at mamba_ssm's Mamba3 defaults (64 heads of 64, state 128, one row of 2048 tokens:
    the scoreboard's `mamba3-siso`) on a v5e: its forward launches the TPU's Pallas scan alone
    (`recurrence_chunk.TPU_PORT`), 6.33 ms against the template's 6.46, and its gradient the recurrence
    template's launches alone, 19.17 ms against the scan's forward and the portable math's gradient, 101.85
    (REC-tputheme-v5e1-081dcb1f, row 17160)."""
    loss, trained, operands = _layer(2048, 64, 64, 1, 128, 64)
    forward, training = (_launched("v5e", program, operands) for program in (loss, trained))
    assert forward and all(name.startswith("ssd") for name in forward), forward
    assert training and all(name.startswith("recurrence") for name in training), training


def _query_key_commits(primal: str, pullback: str) -> int:
    """The warpgroup MMA groups a bf16 layer's gradient (`chunk_mamba3`) on the template commits in its
    query/key launch, lowered for an H100: its forward traced under the run's `primal` forms and its pullback
    under its `pullback` forms."""
    import dataclasses

    import jax.experimental.mosaic.gpu as mgpu
    from jax.extend.mlir import ir
    from kernel_compile import lowered_for

    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls

    sites = mamba3_sites
    loss, _, operands = _layer(256, sites.HEADS, sites.WIDTH, sites.GROUPS, sites.STATE, sites.CHUNK)

    def under(forms: str):
        return generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms))

    def pulled(*operands):
        with under(primal):
            value, pull = jax.vjp(loss, *operands)
        return pull(jnp.ones_like(value))

    with under(pullback), generation.chosen(gated_delta_rule="mosaic_gpu"):
        lowered = lowered_for(pulled, operands, "sm90")
    (kernel,) = [call for call in kernel_calls(lowered)
                 if call.kind == "mosaic_gpu" and call.name.startswith("recurrence_query_key")]
    module, commits = mgpu.deserialized(kernel.ir), []

    def counted(operation):
        if operation.name == "llvm.inline_asm":
            commits.append("wgmma.commit_group" in ir.StringAttr(operation.attributes["asm_string"]).value)
        return ir.WalkResult.ADVANCE

    with module.context:
        module.operation.walk(counted)
    return sum(commits)


def test_a_bf16_layers_keys_gradient_sums_descending_under_the_accurate_forms_alone():
    """A bf16 layer's gradient (`chunk_mamba3`) on the template on an H100: its keys' scores' gradient
    summed from the chunk's last token (`issuer.Issuer.descended`, a warpgroup MMA group a 16-deep step) where
    its forward traced under the run's accurate forms alone, its query/key launch committing more groups than
    one traced under its fast forms, the default, which sum as mamba_ssm does, a group a product, though the
    call keeps fp32's parts there (row 17319: both forms summed descending, alike). Each pullback traced under
    the other forms: the forms its call was routed under decide, not its pullback's (row 17347: a pullback
    outside the primal's scope summed as its own)."""
    assert _query_key_commits("accurate", pullback="fast") > _query_key_commits("fast", pullback="accurate")


def test_an_fp16_calls_reads_past_fp16s_range_stay_finite():
    """An fp16 call whose reads grow past fp16's largest value (a repeated token, values of 8 and unit keys,
    every write weighted one, a decay of exp(-0.001) a token: its last read about 120,000): its output
    finite, the op's output in fp32, which an fp16 call keeps (no template form trains it), its rank terms
    added there."""
    length, ones = 128, functools.partial(jnp.ones, dtype=jnp.float32)
    x = jnp.full((1, length, 1, 1, 64), 8, jnp.float16)
    keys = jnp.ones((1, length, 1, 1, 128), jnp.float16)
    out, _ = chunk_mamba3(x, ones((1, length, 1)), -0.001 * ones((1, length, 1)), keys, keys,
                          0.5 * ones((1, length, 1)), jnp.zeros((1, length, 1, 32), jnp.float32))
    assert bool(jnp.all(jnp.isfinite(out))), float(jnp.max(jnp.abs(out)))


@pytest.mark.parametrize('rank', RANKS)
def test_a_continuation_is_the_whole_call(rank):
    """A prefill, decode steps and a later chunked call with padded slots, each from the carried state,
    angles and previous token of the one before, on par with the recurrence a token at a time over the real
    tokens alone from float64, outputs, final state and every operand's gradient (check 1): the trapezoid's
    previous write and the state's frame cross each call's boundary and each padded slot, a decode step
    begins a document as a chunked call's token does."""
    assert_as_exact(jax.jit(with_gradients(continued)), jax.jit(with_gradients(compacted)),
                    functools.partial(continued_draw, rank), f'mamba3 continued rank={rank}',
                    seeds=CONTINUED_SEEDS[rank], terms=RESET_TERMS)


@pytest.mark.parametrize(("dtype", "edge"), [(jnp.float32, 120), (jnp.float64, 1000)],
                         ids=["fp32", "float64"])
def test_a_tokens_turn_at_a_dtypes_edge_stays_its_exact_product(dtype, edge):
    """One token's turn `dt theta` at its dtype's edge: `dt` 2^edge under `theta` zero turns nothing, and
    the token writes `lambda dt x B = 0.5 [1, 0]` and reads it back, 0.5 (its angle's exact product, a
    Veltkamp split multiplying `dt` by `2^(p/2) + 1` first, was inf there, its residual NaN)."""
    with jax.enable_x64(new_val=dtype == jnp.float64):
        x = jnp.full((1, 1, 1, 1, 1), 2.0 ** -edge, dtype)
        dt = jnp.full((1, 1, 1), 2.0 ** edge, dtype)
        B = C = jnp.asarray([[[[[1.0, 0.0]]]]], dtype)
        lam = jnp.full((1, 1, 1), 0.5, dtype)
        theta = jnp.zeros((1, 1, 1, 1), dtype)
        out, carried = chunk_mamba3(x, dt, jnp.asarray([-1.0], dtype), B, C, lam, theta)
        np.testing.assert_array_equal(np.asarray(out).reshape(-1), [0.5])
        np.testing.assert_array_equal(np.asarray(carried.state).reshape(-1), [0.5, 0.0])


def test_turns_past_a_tokens_reach_sum_to_a_finite_state():
    """Four fp32 tokens each turning by `dt theta = 2^126` (`dt` 2^125, `theta` 2), each writing `lambda dt x
    B = 0.5 [1, 0]` under a decay that keeps nothing (`dt A = -2^125`): every output is 0.5 and the state
    the last token leaves is 0.5 [1, 0], as the recurrence's, each turn taken within pi before the frames
    sum them (the angles summed whole reached 2^128, and the state NaN)."""
    shape = (1, 4, 1, 1)
    x = jnp.full((*shape, 1), 2.0 ** -125, jnp.float32)
    dt = jnp.full(shape[:3], 2.0 ** 125, jnp.float32)
    B = C = jnp.broadcast_to(jnp.asarray([1.0, 0.0], jnp.float32), (*shape, 2))
    lam = jnp.full(shape[:3], 0.5, jnp.float32)
    theta = jnp.full((*shape[:3], 1), 2.0, jnp.float32)
    out, carried = chunk_mamba3(x, dt, jnp.asarray([-1.0], jnp.float32), B, C, lam, theta)
    np.testing.assert_array_equal(np.asarray(out).reshape(-1), [0.5] * 4)
    np.testing.assert_array_equal(np.asarray(carried.state).reshape(-1), [0.5, 0.0])
