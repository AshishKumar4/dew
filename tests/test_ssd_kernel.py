"""The Pallas SSD kernel against the XLA scan in the reference's order.

`dew.nn.kernels.ssd` computes what `xla_chunk_scan`, transformers' `mamba2_chunk_scan` in its order,
computes. The kernel is written for TPU (a GPU runs mamba_ssm's own kernels,
`dew.nn.kernels.mamba_ssd`); a host without one runs it through
`pallas_call(interpret=True)`, which checks shapes, dtypes, resets and state gradients. Check 1 holds
every geometry's numbers on a TPU, compiled, and the host geometries' on the CPU lane too, interpreted.

Interpreted, the kernel and XLA's scan are two Dew paths on the CPU, each compiled without
XLA:CPU's YNNPACK fusions (`without_ynn`), whose microkernels follow the host's instruction set, so
that the host geometries' verdicts do not.

One driver (`assert_kernel_parity`) holds every case to the same rule: the
kernel's forward, final state and all five gradients finite and, by
tests/reference_error.py's pooled gate, on par with XLA's distance from the stepwise recurrence in
float64 (`stepwise_scan`, which shares no line with either chunked path), the XLA path's arithmetic in float64
first held to the recurrence. The cases (`CASES`): the reference fixture's scan
at a chunk of 32 (three chunks, a ragged tail) and of 128 (one chunk, mostly
padding), with and without document resets (`RESET_DECAY` in `A dt`, which the
kernel's segment sums multiply by the 0/1 triangle where a -inf would make
NaN); tails one short of and one over a chunk, whole chunks, ragged ones and
the default chunk at a production width; and, compiled on a TPU, the geometry
`tools/benchmark_ssd.py --parity` times.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import ROUNDED
from contract_support import (
    ADDS,
    FORKED,
    GIVEN,
    HELD,
    REVERSE_ONLY,
    assert_contract,
    cancelling_entries,
    cancelling_orbit,
    normal_float32,
)
from generation_support import COMPILES_FOR_TPU
from map_judge import marked_seeds
from reference_error import (
    as_given,
    assert_as_exact,
    assert_computes_the_oracle,
    widened,
    with_gradients,
    without_ynn,
)
from ssd_support import ssd_orbit, stepwise_scan

from dew.algebra.scan import RESET_DECAY
from dew.nn.kernels import generation, recurrence, recurrence_chunk
from dew.nn.kernels.recurrence_chunk import ssd_operands
from dew.nn.kernels.ssd import _chunk_scan

pytestmark = pytest.mark.kernel

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mamba2"


@pytest.fixture(scope="module")
def reference():
    return dict(np.load(FIXTURES / "ssd.npz"))


def blocks(x, dt, A, B, C, state, chunk_size: int, dtype=jnp.float32):
    """The operands as the layer hands them to the chunk scan (`ssd_operands`), with the state, in
    `dtype`."""
    return tuple(jnp.asarray(t, dtype) for t in (*ssd_operands(x, dt, A, B, C, chunk_size), state))


def cotangents(y, final, seed: int = 0):
    """A loss that reads every output, so no term of the scan drops out of the
    gradients under test."""
    keys = jax.random.split(jax.random.key(seed))
    return (jax.random.normal(keys[0], y.shape, jnp.float32),
            jax.random.normal(keys[1], final.shape, jnp.float32))


def mixer_operands(shape, seed: int = 0):
    """Operands in the layout `chunk_ssd` takes them, at a geometry the kernel
    is selected for: `(batch, steps, heads, head width, state, groups)`."""
    batch, steps, heads, head_dim, state_size, groups = shape
    keys = jax.random.split(jax.random.key(seed), 7)
    step = jax.nn.softplus(jax.random.normal(keys[1], (batch, steps, heads), jnp.float32))
    return (jax.random.normal(keys[0], (batch, steps, heads, head_dim), jnp.float32), step,
            -jnp.exp(jax.random.normal(keys[2], (heads,), jnp.float32)),
            jax.random.normal(keys[3], (batch, steps, groups, state_size), jnp.float32),
            jax.random.normal(keys[4], (batch, steps, groups, state_size), jnp.float32),
            jax.random.normal(keys[5], (heads,), jnp.float32),
            jax.random.normal(keys[6], (batch, heads, head_dim, state_size), jnp.float32))


def segment_sum(x):
    """`segment_sum` (modeling_mamba2.py:73-90): over the last axis of `x`,
    `out[..., i, j] = sum_{j < k <= i} x[..., k]` on and below the diagonal,
    `-inf` above, as the reference's masked cumulative sum rather than a
    difference of cumulative sums, so exp of it is the same numbers."""
    size = x.shape[-1]
    strict = jnp.tril(jnp.ones((size, size), jnp.bool_), -1)
    expanded = jnp.where(strict, jnp.broadcast_to(x[..., :, None], (*x.shape, size)), 0.0)
    summed = jnp.cumsum(expanded, axis=-2)
    inclusive = jnp.tril(jnp.ones((size, size), jnp.bool_))
    return jnp.where(inclusive, summed, -jnp.inf)


def _chunk_writes(x_c, B_c, a_c):
    """Each chunk's own write into the state, decayed to the chunk's end:
    `sum_j exp(sum_{j<k<C} a_k) x_j B_j^T`, `[NC, B, H, P, N]`.

    The decay from step j to the chunk's end is the suffix sum after j, a
    reverse cumulative sum shifted by one, where the reference takes the
    difference `acs_C-1 - acs_j` of two prefix sums. The two are the same
    number in exact arithmetic; the suffix sum never subtracts, which is
    what keeps a document reset exact (`RESET_DECAY`): a reset before j sits
    in both prefix sums, and their difference would lose every digit below
    its magnitude."""
    suffix = jax.lax.cumsum(a_c, axis=a_c.ndim - 1, reverse=True)
    to_end = jnp.exp(jnp.pad(suffix[..., 1:], [(0, 0)] * (a_c.ndim - 1) + [(0, 1)]))
    return exact_einsum('nbjhs,nbhj,nbjhp->nbhps', B_c, to_end, x_c)


def _carry(previous, step):
    """One chunk (or one shard) across the state: decay what entered by the
    span's total log decay and add the span's own write."""
    writes, log_decay = step
    return jnp.exp(log_decay)[..., None, None] * previous + writes, previous


def exact_einsum(spec: str, *operands):
    """`jnp.einsum` at HIGHEST, which the reference states: fp32 products in fp32, where a TPU's default
    takes one bf16 pass, which hid the kernel's own default-precision matmuls from check 1 (template
    numerics review 2026-10-26 follow-up, P1-1)."""
    return jnp.einsum(spec, *operands, precision=jax.lax.Precision.HIGHEST)


def xla_chunk_scan(x, B, C, a, carried, chunk_size: int):
    """The scan over chunks in plain XLA, the oracle and the fallback for
    `dew.nn.kernels.ssd`, on the operands as `chunk_ssd` hands either: `x`
    `[B, T, H, P]` already scaled by `dt`, `B` and `C` `[B, T, H, N]` with the
    groups expanded, `a` `[B, T, H]` the per-step `A dt`, the length whole
    chunks of `chunk_size`, and `carried` `[B, H, P, N]` the state entering the
    sequence; returns the output `[B, T, H, P]` and the state leaving it. The
    chunks lead its own einsums."""
    batch, total, heads, head_dim = x.shape

    def chunks(t):  # [B, T, ...] -> [NC, B, C, ...]
        blocked = t.reshape(batch, total // chunk_size, chunk_size, *t.shape[2:])
        return jnp.moveaxis(blocked, 1, 0)

    x_c, B_c, C_c = chunks(x), chunks(B), chunks(C)         # [NC, B, C, H, ...]
    a_c = jnp.moveaxis(chunks(a), 3, 2)                     # [NC, B, H, C]
    a_cumsum = jnp.cumsum(a_c, axis=-1)
    # 1. The intra-chunk output: L[i, j] = exp(segsum) masks C_i . B_j.
    L = jnp.exp(segment_sum(a_c))                           # [NC, B, H, C, C]
    G = exact_einsum('nbihs,nbjhs->nbhij', C_c, B_c)
    y_diag = exact_einsum('nbhij,nbjhp->nbihp', G * L, x_c)
    # 2. Each chunk's own write into the state, decayed to the chunk's end.
    states = _chunk_writes(x_c, B_c, a_c)
    # 3. The state crossing the chunks: the reference's `decay_chunk @ states`
    # over the padded [NC+1, NC+1] segment sums is this product carried
    # chunk by chunk.
    final, previous = jax.lax.scan(_carry, carried, (states, a_cumsum[..., -1]))
    # 4. The state each chunk reads, decayed to every position of it.
    y_off = exact_einsum('nbihs,nbhps,nbhi->nbihp', C_c, previous, jnp.exp(a_cumsum))
    return jnp.moveaxis(y_diag + y_off, 0, 1).reshape(batch, total, heads, head_dim), final


def evaluated(scan, operands, seeded):
    """A scan's output, final state and every operand gradient under both cotangents, pulled back through
    the gate (`reference_error.with_gradients`)."""
    output, *gradients = with_gradients(scan)(*operands, seeded)
    return dict(zip(("output", "final", "x", "B", "C", "A dt", "state"),
                    (*output, *gradients), strict=True))


def parity_functions(chunk_size: int, roundings: int, platform: str = "tpu"):
    """The kernel's output, final state and all five gradients for `platform` (interpreted off it),
    XLA's, and XLA's independently checked float64 truth. The kernel and the scan, two Dew paths,
    compile without YNNPACK fusions on the CPU lane (`without_ynn`)."""
    mine = without_ynn(lambda operands, seeded: evaluated(
        lambda *o: _chunk_scan(*o, None, chunk_size, platform), operands, seeded))
    xla = without_ynn(lambda operands, seeded: evaluated(
        lambda *o: xla_chunk_scan(*o, chunk_size), operands, seeded))
    recurrence = jax.jit(lambda operands, seeded: evaluated(stepwise_scan, operands, seeded))

    @as_given
    def truth(operands, seeded):
        with jax.default_device(jax.devices("cpu")[0]):
            exact, twin = recurrence(operands, seeded), xla(operands, seeded)
        for name in exact:
            assert_computes_the_oracle(np.asarray(twin[name]), np.asarray(exact[name]), name,
                                      roundings=roundings)
        return exact

    return mine, xla, truth


def assert_kernel_parity(draw, chunk_size: int, *, compiled: bool, roundings: int, seeds: int, label: str):
    """Every forward and gradient leaf on par over fresh inputs and exact coordinate orbits.

    The float64 XLA scan must still compute the independent recurrence on every draw.
    """
    platform = jax.default_backend() if compiled else "tpu"
    if compiled:
        # pallas interprets only for a platform the process holds no device of
        assert any(device.platform == platform for device in jax.devices())

    mine, xla, truth = parity_functions(chunk_size, roundings, platform)
    assert_as_exact(mine, xla, draw, label, seeds=seeds, truth_fn=truth)


def shape_case(shape, chunk_size: int, seed: int = 0):
    """`mixer_operands` at `shape`: a nonzero entering state, steps that decay a chunk's state by
    about e (Mamba-2's small steps; at `mixer_operands`' own a chunk's carry vanishes and its gradient
    with it), and document resets at a chunk's first step and inside one, in chunks apart from ones
    that carry."""
    x, dt, A, B, C, _, state = mixer_operands(shape, seed)
    x, b, c, a, state = blocks(x, dt / chunk_size, A, B, C, state, chunk_size)
    # A reset zeroes its chunk's carry, so the chunks it misses keep one.
    if a.shape[0] > 1:
        a = a.at[-1, 5].set(RESET_DECAY)
    if a.shape[1] > chunk_size:
        a = a.at[0, chunk_size].set(RESET_DECAY)
    return (x, b, c, a, state), chunk_size, shape[1] + shape[3] + shape[4]


def case_draw(reference, kind, case):
    """Fresh inputs at each original geometry; exact joint head, P and N permutations.

    The `fixture` cases use recorded input geometry, but regenerate XLA's outputs on every draw.
    Their reset positions and padding, and the shape cases' carry-preserving steps, stay unchanged.
    """
    def draw(seed):
        if kind == "fixture":
            chunk, resets = case
            shape = (*reference["scan.x"].shape, reference["scan.B"].shape[-1],
                     reference["scan.B"].shape[2])
            x, dt, A, B, C, _, state = mixer_operands(shape, seed)
            operands = blocks(x, dt, A, B, C, state, chunk)
            x, b, c, a, state = operands
            if resets:
                a = a.at[0, 7].set(RESET_DECAY).at[1, 20].set(RESET_DECAY)
                if a.shape[1] > chunk:
                    a = a.at[0, chunk].set(RESET_DECAY)
            operands = x, b, c, a, state
        else:
            operands, _, _ = shape_case(*case, seed)
        seeded = cotangents(operands[0], operands[-1], seed)
        arrays = ssd_orbit(dict(zip(("x", "B", "C", "a", "h0", "dy", "dfinal"),
                                   (*operands, *seeded), strict=True)), seed)
        return (tuple(arrays[name] for name in ("x", "B", "C", "a", "h0")),
                tuple(arrays[name] for name in ("dy", "dfinal")))

    return draw


SEEDS = {
    ("fixture", (32, False)): 256,
    ("fixture", (32, True)): 256,
    ("fixture", (128, False)): 256,
    ("fixture", (128, True)): 256,
    ("shape", ((2, 63, 4, 8, 8, 2), 64)): 128,
    ("shape", ((2, 64, 4, 8, 8, 2), 64)): 64,
    ("shape", ((2, 65, 4, 16, 8, 2), 64)): 32,
    ("shape", ((2, 193, 4, 16, 8, 2), 64)): 32,
    ("shape", ((2, 257, 2, 64, 128, 1), 256)): 128,
    ("shape", ((1, 1024, 4, 64, 64, 1), 128)): 64,
    ("shape", ((1, 4096, 4, 64, 64, 1), 128)): 256,
}
"""Sized by seeds_for on XLA's output, final state and all five gradients (on armada), resolving at
these counts against the TPU's own XLA on a v5e (11 cases) and, interpreted without YNNPACK's
fusions, the nine host cases on an AMD x86-64-v4 host."""


on_device = pytest.mark.tpu(reason="needs a tpu, the one backend the kernel is chosen on")
host_only = pytest.mark.skipif(
    jax.default_backend() in ("gpu", "tpu"),
    reason="interpreted on the CPU lane; a TPU judges its compiled copies, and no user runs it on a GPU")

# (batch, steps, heads, head width, state, groups), chunk: a tail of one step short, whole chunks, a tail
# of one step over, four chunks with a ragged tail, at widths the kernel takes and fewer groups than heads;
# then the default chunk at a production head width and state; compiled on a TPU, 1,024 and 4,096 steps at
# a chunk of 128 over 4 heads of 64 channels and a state of 64, which `ssd_kernel_runs` takes.
CASES = [
    *(pytest.param("fixture", (chunk, resets), False, id=f"fixture-{label}{'-resets' if resets else ''}",
                   marks=host_only)
      for chunk, label in ((32, "three-chunks-ragged"), (128, "one-chunk")) for resets in (False, True)),
    pytest.param("shape", ((2, 63, 4, 8, 8, 2), 64), False, id="one-short", marks=host_only),
    pytest.param("shape", ((2, 64, 4, 8, 8, 2), 64), False, id="whole-chunk", marks=host_only),
    pytest.param("shape", ((2, 65, 4, 16, 8, 2), 64), False, id="one-over", marks=host_only),
    pytest.param("shape", ((2, 193, 4, 16, 8, 2), 64), False, id="four-chunks-ragged", marks=host_only),
    pytest.param("shape", ((2, 257, 2, 64, 128, 1), 256), False, id="default-chunk", marks=host_only),
    *(pytest.param("shape", ((1, length, 4, 64, 64, 1), 128), True, id=f"compiled-{length}-steps",
                   marks=on_device) for length in (1024, 4096)),
]


# The host geometries compiled on a TPU, marked so that the TPU tier, which selects its tests by mark,
# runs them.
TPU_COPIES = [pytest.param(*param.values, id=f"tpu-{param.id}", marks=on_device)
              for param in CASES if not param.values[2]]


@pytest.mark.parametrize(("kind", "case", "compiled"), CASES + TPU_COPIES)
def test_the_kernel_is_as_exact_as_the_xla_scan(reference, kind, case, compiled):
    """The kernel, interpreted on the host or compiled on a TPU, against float64: every forward and
    gradient leaf over declared draws (check 1)."""
    if kind == "fixture":
        chunk_size = case[0]
        _, length, _, width = reference["scan.x"].shape
        roundings = length + width + reference["scan.B"].shape[-1]
    else:
        shape, chunk_size = case
        roundings = shape[1] + shape[3] + shape[4]
    assert_kernel_parity(case_draw(reference, kind, case), chunk_size, compiled=compiled,
                         roundings=roundings, seeds=SEEDS[kind, case], label=f"{kind} {case}")


HOST_CASES = [pytest.param(*param.values[:2], id=param.id) for param in CASES if not param.values[2]]


@pytest.mark.parametrize(("kind", "case"), HOST_CASES)
def test_the_scan_preserves_resets_and_initial_state_gradients(reference, kind, case):
    """The original host geometries run with every output/gradient shape and dtype intact.

    Resets remove entering-state influence exactly, including its final-only cotangent gradient;
    before a reset a nonzero state still influences the outputs.
    """
    operands, seeded = case_draw(reference, kind, case)(0)
    chunk_size = case[0] if kind == "fixture" else case[1]
    run = jax.jit(lambda inputs, cotangents: evaluated(
        lambda *args: _chunk_scan(*args, None, chunk_size, "tpu"), inputs, cotangents))
    actual = jax.tree.map(np.asarray, run(operands, seeded))
    expected = {"output": operands[0], "final": operands[-1],
                **dict(zip(("x", "B", "C", "A dt", "state"), operands, strict=True))}
    for name, value in actual.items():
        assert value.shape == expected[name].shape, name
        assert value.dtype == expected[name].dtype, name
        assert np.isfinite(value).all(), name

    zero_state = (*operands[:-1], np.zeros_like(operands[-1]))
    without_state = jax.tree.map(np.asarray, run(zero_state, seeded))
    final_only = jax.tree.map(np.asarray, run(operands, (np.zeros_like(seeded[0]), seeded[1])))
    resets = np.all(operands[3] == RESET_DECAY, axis=-1)
    for row in range(resets.shape[0]):
        starts = np.flatnonzero(resets[row])
        prefix = int(starts[0]) if starts.size else resets.shape[1]
        if prefix:
            assert not np.array_equal(actual["output"][row, :prefix],
                                      without_state["output"][row, :prefix])
        if starts.size:
            np.testing.assert_array_equal(actual["output"][row, prefix:],
                                          without_state["output"][row, prefix:])
            np.testing.assert_array_equal(actual["final"][row], without_state["final"][row])
            np.testing.assert_array_equal(final_only["state"][row], np.zeros_like(final_only["state"][row]))


DOCUMENTS = ((0, 70, 100), (0, 40, 150))
"""Each row's documents' first steps, over rows of 190 steps: a document that ends inside a chunk, one
shorter than a chunk, and one longer than two."""

DOCUMENT_HEADS, DOCUMENT_WIDTH = 2, 16
"""`documents_draw`'s heads and their width: each head's values and state keys."""


def documents_draw(seed: int):
    """Two rows of three documents (`DOCUMENTS`) of a forked call (`FORKED`) over one given memory a row,
    each document's entry write (`recurrence_chunk.Chunk.entry_key`: two terms of a state's keys `[N]` and
    a head's values `[P]`, a weight a head), and cotangents of the output and the row's last memory."""
    rows, documents = len(FORKED), len(FORKED[0][0])
    heads, width = DOCUMENT_HEADS, DOCUMENT_WIDTH
    x, dt, A, B, C, _, _ = mixer_operands((rows, 190, heads, width, width, 1), seed)
    x, b, c, a = (jnp.asarray(t, jnp.float32) for t in ssd_operands(x, dt / 64, A, B, C, 1))
    keys = jax.random.split(jax.random.key(seed + 11), 6)
    given = 0.3 * jax.random.normal(keys[0], (rows, GIVEN, heads, width, width), jnp.float32)
    entry = (0.3 * jax.random.normal(keys[3], (rows, documents, 2, heads, width), jnp.float32),
             0.3 * jax.random.normal(keys[4], (rows, documents, 2, heads, width), jnp.float32),
             jax.random.uniform(keys[5], (rows, documents, heads), jnp.float32))
    seeded = (jax.random.normal(keys[1], x.shape, jnp.float32),
              jax.random.normal(keys[2], (rows, heads, width, width), jnp.float32))
    return (x, b, c, a, given, *entry), seeded


def documents_on_the_kernel(x, b, c, a, given, key, value, weight, added: bool = False, firsts=DOCUMENTS):
    """The kernel over a forked call, its documents walked in place, each taking its table slot's memory up
    at its first token, where `added` its `ADDS` slot's too (`Chunk.adds`), with its entry write added
    (`ssd.tpu_documents`), launched per shard of rows and heads as the rated scan launches it
    (`recurrence_chunk.ssd_specs`), so it runs under any mesh: the output and the row's last memory."""
    from dew.nn.kernels.chunked_launch import Forked
    from dew.nn.kernels.ssd import ssd_specs, tpu_documents
    from dew.nn.sharding import manual_map

    loads, stores = (jnp.asarray([row[part] for row in FORKED], jnp.int32) for part in (0, 1))
    forked = Forked(jnp.asarray(firsts, jnp.int32), loads, stores, (key, value, weight), HELD,
                    jnp.asarray(ADDS, jnp.int32) if added else None)
    length = x.shape[1]
    # The table's memories as a chunk's call holds them, `[N, P]`, the SSD's transposed.
    documents = tpu_documents(jnp.swapaxes(given, -1, -2), forked, length, 64, jnp.float32, (16, 16))
    # Whole chunks, a padded step the identity (no input, read or write, a unit decay).
    padding = -length % 64
    x, b, c, a = (jnp.pad(t, ((0, 0), (0, padding)) + ((0, 0),) * (t.ndim - 2)) for t in (x, b, c, a))
    start = jnp.zeros((x.shape[0], *given.shape[2:]), jnp.float32)

    def local(x, b, c, a, start, documents):
        return _chunk_scan(x, b, c, a, start, documents, 64, "tpu", 2)

    y, final = manual_map(local, *ssd_specs(x.shape, documents))(x, b, c, a, start, documents)
    return y[:, :length], final


def documents_one_by_one(x, b, c, a, given, key, value, weight, added: bool = False):
    """Each document a sequence of its own, a step at a time (`stepwise_scan`), in the row's order from its
    table slot's memory (a given one, or the final an earlier document stored), its `ADDS` slot's added
    where `added`, with its entry write added."""
    rows, lasts = [], []
    ends = np.concatenate([np.asarray(DOCUMENTS), np.full((2, 1), x.shape[1])], axis=1)
    for row in range(x.shape[0]):
        outs, table, final = [], [*given[row], None, None], None
        loads, stores = FORKED[row]
        for index, (first, end) in enumerate(zip(ends[row, :-1], ends[row, 1:], strict=True)):
            span = slice(int(first), int(end))
            entering = table[loads[index] - 1] if loads[index] else jnp.zeros_like(given[row, 0])
            if added and ADDS[row][index]:
                entering = entering + table[ADDS[row][index] - 1]
            entering = entering + weight[row, index][:, None, None] * jnp.einsum(
                'rhp,rhn->hpn', value[row, index], key[row, index])
            y, final = stepwise_scan(x[row:row + 1, span], b[row:row + 1, span], c[row:row + 1, span],
                                     a[row:row + 1, span], entering[None])
            outs.append(y[0])
            if stores[index]:
                table[given.shape[1] + stores[index] - 1] = final[0]
        rows.append(jnp.concatenate(outs, axis=0))
        lasts.append(final[0])
    return jnp.stack(rows), jnp.stack(lasts)


def _documents_arm(scan, added: bool = False):
    """A forked call's arm (`documents_on_the_kernel`, `documents_one_by_one`), where `added` each document
    adding its `ADDS` slot: its output, the row's last state and every operand's gradient by name."""
    def run(operands, seeded):
        output, *gradients = with_gradients(lambda *o: scan(*o, added=added))(*operands, seeded)
        return dict(zip(("output", "final", "x", "B", "C", "A dt", "given", "entry keys", "entry values",
                         "entry weights"), (*output, *gradients[:8]), strict=True))
    return run


def test_documents_entering_their_own_states_scan_as_each_alone():
    """The TPU kernel over a forked call (a request's questions over its shared prefix's state, a chain's
    each over its predecessor's, `Chunk.loads`): its documents walked in place, each taking its table slot's
    state up at its first token mid-chunk with its entry write added (`Chunk.entry_key`) and its resident
    table keeping the finals its documents store; its output, the row's last state and every operand's
    gradient, the given states' and the entry writes' included, as each
    document scanned alone a step at a time in the row's order, from float64 (check 1)."""
    assert_as_exact(without_ynn(_documents_arm(documents_on_the_kernel)),
                    jax.jit(_documents_arm(documents_one_by_one)), documents_draw,
                    "the TPU kernel's forked call", seeds=24)


LEVELS_SEEDS = cancelling_orbit(DOCUMENT_HEADS, DOCUMENT_HEADS, DOCUMENT_WIDTH)
"""`levels_documents_draw`'s seeds: its state's every value coordinate written once (`documents_draw`'s
heads, each a key head of its own)."""


def levels_documents_draw(seed: int):
    """`documents_draw`'s forked call whose documents' entry writes are `CANCELLING_LEVELS`' on the state's
    first key (`contract_support.cancelling_entries`, its cotangents too): no input, no decay, and each step's
    state's first key read by a unit reader, so its output, last state and entry writes' gradients are each
    a sum float32 holds exactly or rounds once, as float64's is."""
    (x, b, c, a, given, key, value, _), (out, last) = documents_draw(seed)
    *_, heads, width = value.shape
    entries = cancelling_entries(seed, heads, key.shape[-1], heads, width)
    reader = jnp.zeros_like(c).at[..., 0].set(1.0)
    operands = (jnp.zeros_like(x), jnp.zeros_like(b), reader, jnp.zeros_like(a), jnp.zeros_like(given),
                *(jnp.asarray(part) for part in (entries.key, entries.value, entries.weight)))
    return operands, tuple(jnp.asarray(entries.signed(t.shape)) for t in (out, last))


ENTRY_LEAVES = ("output", "final", "entry keys", "entry values", "entry weights")
"""The leaves a forked call's entry writes of cancelling levels are held on (`_documents_arm`'s)."""


def _entry_arm(scan):
    """A forked call's arm (`_documents_arm`) on the leaves its entry writes are held on (`ENTRY_LEAVES`)."""
    def run(operands, seeded):
        leaves = _documents_arm(scan)(operands, seeded)
        return {name: leaves[name] for name in ENTRY_LEAVES}
    return run


@pytest.mark.check1_shards(seeds=16, per_task=2)
def test_documents_entry_writes_of_cancelling_levels_are_exact_on_the_kernel(request):
    """The TPU kernel over a forked call whose documents' entry writes are three levels cancelling beside
    float32's largest (`levels_documents_draw`), interpreted: its output, the row's last state and its entry
    keys', values' and weights' gradients held by check 1 against each document scanned alone a step at a
    time in float64, rounded once (exact, so the kernel must be: a write summed in some order dropped a level
    at its tie as its negative survived, an ulp here and inf at float32's largest, row 8757; rows 8840,
    9463; sharded per 2 seeds so each task stays under CI's 120 s target, row 15079). The rated scan's
    selector routes the same call to it on a TPU (test_recurrence_chunk's `LEVELS_ROUTES`)."""
    assert LEVELS_SEEDS == 16, LEVELS_SEEDS
    truth = jax.jit(_entry_arm(documents_one_by_one))
    assert_as_exact(_entry_arm(documents_on_the_kernel), ROUNDED, levels_documents_draw,
                    "the TPU kernel's forked call's entry writes of cancelling levels",
                    seeds=marked_seeds(request), truth_fn=truth)


LEVELS_HOOKS = recurrence.Hooks(decay='scalar', rated=True, delta=False)
"""Mamba2's SSD without its skip, as the rated scan's selector takes the cancelling levels' forked call."""


def documents_as_selected(x, b, c, a, given, key, value, weight, added: bool = False):
    """`documents_on_the_kernel`'s forked call through the public chunked op (`recurrence_chunk.chunk` under
    `LEVELS_HOOKS`), its documents (`Chunk.firsts`, `loads`, `stores`) and entry writes forwarded and its
    kernel the rated scan's selector's: the TPU's Pallas scan on a TPU. Its decay `exp(A dt)` with each
    step's `dt` zero, as `levels_documents_draw` gives `a` and the inputs zero."""
    del a
    loads, stores = (jnp.asarray([row[part] for row in FORKED], jnp.int32) for part in (0, 1))
    rows, steps, heads, _ = x.shape
    operands = recurrence_chunk.Chunk(
        c, b, x, beta=jnp.zeros((rows, steps, heads), x.dtype), rate=-jnp.ones((heads,), x.dtype),
        state=jnp.swapaxes(given, -1, -2), firsts=jnp.asarray(DOCUMENTS, jnp.int32), loads=loads,
        stores=stores, entry_key=key, entry_value=value, entry_weight=weight, held=HELD,
        adds=jnp.asarray(ADDS, jnp.int32) if added else None)
    out, final = recurrence_chunk.chunk(LEVELS_HOOKS, operands, chunk_size=64)
    # The chunked op's memory `[N, P]`, the SSD's transposed.
    return out, jnp.swapaxes(final, -1, -2)


@on_device
def test_documents_entry_writes_of_cancelling_levels_take_the_selected_tpu_scan():
    """`test_documents_entry_writes_of_cancelling_levels_are_exact_on_the_kernel`'s call as a TPU runs it
    through the rated scan's selector (`documents_as_selected`): its forked documents and entry writes
    forwarded to the Pallas scan it takes, each leaf held as on the kernel (rows 9463, 9464)."""
    truth = jax.jit(_entry_arm(documents_one_by_one))
    with generation.routes() as found:
        assert_as_exact(_entry_arm(documents_as_selected), ROUNDED, levels_documents_draw,
                        "the selected TPU scan's forked call's entry writes of cancelling levels",
                        seeds=LEVELS_SEEDS,
                        truth_fn=truth)
    assert {taken.kernel for taken in found if taken.choice == recurrence_chunk.SCAN.choice} == {'tpu'}


@on_device
def test_a_forked_call_through_the_tpu_route_holds_every_order():
    """`levels_documents_draw`'s forked call (documents taking their memories up, entry writes of cancelling
    levels) through the route a model takes on a TPU (`documents_as_selected`, its Pallas scan taken): every
    order of it finite wherever float64's is a normal float32 (`assert_contract`), the kernel's own rule
    first-order reverse mode (`ssd._chunk_scan`) and forward mode and every higher order the route's
    portable chunked op's (`recurrence_chunk._per_product`, row 9698). Off a TPU the route is the portable
    op's at every order, which no routing of the kernel's reaches; its ten orders there took 1906 s on a CPU
    (each order set a case, 128 to 742 s, jsf-route-orders), past CI's budget."""
    operands, seeded = levels_documents_draw(0)
    with generation.routes() as found:
        assert_contract(documents_as_selected, operands, operands, seeded, "the route's forked call",
                        truth_fn=documents_one_by_one)
    assert {taken.kernel for taken in found if taken.choice == recurrence_chunk.SCAN.choice} == {'tpu'}


def test_documents_adding_a_slot_scan_as_each_alone():
    """The TPU kernel over a forked call whose documents each add a second table slot to the memory they take
    up (`Chunk.adds`, `ADDS`: a given memory, and a final stored two documents before): its output, the
    row's last state and every operand's gradient, the given states' included, as each document scanned
    alone from the two memories summed, from float64 (check 1)."""
    assert_as_exact(without_ynn(_documents_arm(documents_on_the_kernel, added=True)),
                    jax.jit(_documents_arm(documents_one_by_one, added=True)), documents_draw,
                    "the TPU kernel's forked call adding a slot", seeds=24)


@pytest.mark.parametrize(("key", "value", "weight", "final", "cancelled", "paired"),
                         [(80, 80, -100, -100, False, False), (-80, 100, -100, 0, False, False),
                          (-40, 100, -40, 56, False, False), (-100, 100, 30, 30, True, False),
                          (60, -20, 100, -100, False, True), (100, 100, -100, -60, False, True)],
                         ids=["overflowing pair", "underflowing pair", "overflowing adjoint",
                              "a continuation's adjoint", "cancelling terms", "cancelling weight cotangents"])
def test_an_entry_write_at_fp32s_edge_enters_its_document_as_float64_does(key, value, weight, final,
                                                                         cancelled, paired):
    """A forked call's entry write (`Chunk.entry_key`) and its adjoint in the TPU kernel, at powers of two (a
    key, a value and a weight of 2^`key`, 2^`value`, 2^`weight` on one term, the final memory's cotangent
    2^`final`, the outputs' none, unless `cancelled`): every output and gradient float64's exactly wherever
    float64's is a normal float32 (each a sum of equal powers of two, no rounding; `normal_float32`), and
    every order of the call finite there (`assert_contract`), through unit writes and readers, no inputs and
    no decay. Formed in one order, a partial product left fp32's range where the whole
    is in it: keys and values of 2^80 under a weight of 2^-100 wrote inf where the write is 2^60, keys of
    2^-80 under the same weight zero where it is 2^-80, and a value of 2^100 against a memory's gradient of
    2^56 gave the keys' and the weight's gradients inf (base reviews 200f6ca65, 7047162e7). `cancelled`, the
    first row's last document (steps 100 to 189, continued at the chunk's edge 128) reads a cotangent at
    step 127 that cancels the final memory's, so its opening memory's gradient is zero and its entry
    write's is too, while the memory continuing past 128 keeps the final's: its terms formed there and
    masked after, the weight and value's 2^130 against it, gave its key gradient NaN (base review 13abb0d6b
    F1). `cancelling terms` gives a second term the first's value and its key negated: each term's write
    2^140 and their sum zero, and its gradients' 2^-40 terms cancelling too, where a sum of terms formed
    one at a time was inf - inf, NaN (base review ead11c83a F1). `cancelling weight cotangents` pairs keys of
    2^100 and -2^100 under values of 2^100: each term's write 2^100, and the weight's gradient a term
    2^140 apiece that cancel, zero, where each term's rounded apart and summed was inf - inf (row 8666's
    head review)."""
    (x, b, c, a, given, keys, values, weights), (out, last) = documents_draw(0)
    keys, values = (jnp.zeros_like(t).at[:, :, 0].set(2.0 ** e) for t, e in ((keys, key), (values, value)))
    if paired:
        keys, values = keys.at[:, :, 1].set(-(2.0 ** key)), values.at[:, :, 1].set(2.0 ** value)
    operands = (jnp.zeros_like(x), jnp.ones_like(b), jnp.ones_like(c), jnp.zeros_like(a),
                jnp.zeros_like(given), keys, values, jnp.full_like(weights, 2.0 ** weight))
    read = jnp.zeros_like(out)
    if cancelled:
        # A unit reader's cotangent of -2^final over every value reads the final memory's back to zero.
        read = read.at[0, 127].set(-(2.0 ** final))
    seeded = (read, jnp.full_like(last, 2.0 ** final))

    def run(scan):
        return lambda operands, seeded: with_gradients(lambda *o: scan(*o))(*operands, seeded)

    mine = jax.tree.leaves(without_ynn(run(documents_on_the_kernel))(operands, seeded))
    with jax.enable_x64(new_val=True):
        wide = widened((operands, seeded))
        exact = jax.tree.leaves(jax.jit(run(documents_one_by_one))(*wide))
    for ours, theirs in zip(mine, exact, strict=True):
        theirs = np.asarray(theirs)
        normal = normal_float32(theirs)
        np.testing.assert_array_equal(np.asarray(ours, np.float64)[normal], theirs[normal])
    # Every order the kernel's rule takes finite wherever float64's is a normal float32 (the contract's
    # seams): its primal and its first-order reverse mode (`contract_support.REVERSE_ONLY`), every other
    # order the route's (`test_a_forked_call_through_the_route_holds_every_order`, row 9698).
    # The kernel as a program differentiates and places it (no compiler options, which refuse to nest in the
    # mesh run's program, `without_ynn`).
    assert_contract(documents_on_the_kernel, operands, operands, seeded,
                    "the TPU kernel's forked call at fp32's edge", truth_fn=documents_one_by_one,
                    without=REVERSE_ONLY)


def test_an_entry_writes_gradient_lowers_for_a_tpu():
    """A forked call's gradient with its documents' entry writes (`documents_on_the_kernel`), traced for an
    assumed v5p on its mesh under both default x32 and x64 (row 8807): it lowers on any host to Mosaic
    kernels (`ssd_forward` and `ssd_backward`, row 8741), where the entry write's aligned sums over its 16
    keys summed each halving with an empty tail, a slice Mosaic refuses, a vector of no rows (base review
    68c63603f F1)."""
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType

    from dew.nn.kernels.generation import TARGETS, assumed
    from dew.nn.kernels.lowered import kernel_calls

    operands, seeded = documents_draw(0)

    def gradient(operands, seeded):
        return with_gradients(lambda *o: documents_on_the_kernel(*o))(*operands, seeded)

    device = AbstractDevice(device_kind=TARGETS["v5p"].device_kind, num_cores=None, platform="tpu")
    mesh = AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,), abstract_device=device)
    for x64 in (False, True):
        with jax.enable_x64(x64), assumed("v5p"), jax.sharding.use_abstract_mesh(mesh):
            lowered = jax.jit(gradient).trace(operands, seeded).lower(lowering_platforms=("tpu",))
        names = {call.name for call in kernel_calls(lowered)}
        assert {"ssd_forward", "ssd_backward"} <= names, (x64, names)


def _narrowed_entries(hooks, seed: int):
    """`entered_draw(..., entries=True)` narrowed to bf16 on query, key, value and beta."""
    import dataclasses

    from test_recurrence_chunk import entered_draw

    operands, seeded = entered_draw(hooks, seed, entries=True)
    narrow = {name: getattr(operands, name).astype(jnp.bfloat16)
              for name in ("query", "key", "value", "beta") if getattr(operands, name) is not None}
    return dataclasses.replace(operands, **narrow), seeded


@pytest.mark.parametrize("case", ["siso", "mimo", "packed", "forked"])
def test_turned_calls_route_to_tpu_and_lower_for_v5e(case):
    """Row 7940: turned scalar-decay calls (Mamba-3 SISO `apart=1`, MIMO `apart=2`, packed, and forked with
    entry writes and load rotations) route to `'tpu'` under `GATED_DELTA` on an assumed v5e and lower both
    forward and backward to Mosaic TPU `ssd_forward` and `ssd_backward` kernels."""
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType
    from test_recurrence_chunk import TURNED, entering_documents

    from dew.nn.kernels.generation import TARGETS, assumed
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.recurrence_chunk import Chunk, chunk

    if case == "forked":
        base_op, seeded = _narrowed_entries(TURNED, 0)
        operands = entering_documents(base_op)
        seeded = (seeded[0].astype(operands.value.dtype), seeded[1])
        hooks = TURNED
    else:
        rows, length, heads, keys, values, pairs = 1, 128, 2, 16, 16, 4
        apart = 2 if case == "mimo" else 1
        hooks = recurrence.Hooks(decay="scalar", delta=False, write_gate=True, scale=1.0,
                                 reads="apart", ranks=apart, turns=pairs)
        starts = (jnp.zeros((rows, length), bool).at[:, 0].set(True).at[:, 64].set(True)
                  if case == "packed" else None)
        operands = Chunk(
            jnp.ones((rows, length, heads, keys), jnp.bfloat16),
            jnp.ones((rows, length, heads, keys), jnp.bfloat16),
            jnp.ones((rows, length, heads, values), jnp.bfloat16),
            log_decay=-jnp.ones((rows, length, heads), jnp.float32) * 0.1,
            beta=jnp.ones((rows, length, heads), jnp.float32) * 0.5,
            turn=jnp.ones((rows, length, heads, pairs), jnp.float32) * 0.2,
            starts=starts)
        seeded = (jnp.ones((rows, length, heads, values), jnp.bfloat16),
                  jnp.ones((rows, heads, keys, values), jnp.float32))

    def gradient(op, cot):
        return with_gradients(lambda given: chunk(hooks, given, chunk_size=64))(op, cot)

    device = AbstractDevice(device_kind=TARGETS["v5e"].device_kind, num_cores=None, platform="tpu")
    mesh = AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,), abstract_device=device)
    with assumed("v5e"), jax.sharding.use_abstract_mesh(mesh), generation.routes() as found:
        lowered = jax.jit(gradient).trace(operands, seeded).lower(lowering_platforms=("tpu",))
    routed = {taken.kernel for taken in found if taken.choice == recurrence_chunk.GATED_DELTA.choice}
    assert routed == {"tpu"}, (case, routed)
    names = {call.name for call in kernel_calls(lowered)}
    assert {"ssd_forward", "ssd_backward"} <= names, (case, names)


def _stepwise_apart(hooks: recurrence.Hooks, operands: recurrence_chunk.Chunk):
    """Group-by-group stepwise oracle for turned `reads='apart'` calls (Mamba-3 SISO `ranks=1` and MIMO
    `ranks=2`): each group of `ranks` tokens reads the memory before the group, then updates the memory with
    the group's writes and decays in order."""
    from dew.algebra import scan as alg_scan
    from dew.nn.attention_masks import repeat_kv_heads
    from dew.nn.precision import accurate_exp, at_least_fp32

    dtype = jnp.result_type(operands.query, operands.key, operands.value)
    work = at_least_fp32(dtype)
    rows, length, heads, head_dim = operands.value.shape
    keys = operands.key.shape[-1]
    ranks = hooks.ranks
    groups = length // ranks
    q = repeat_kv_heads(operands.query.astype(work), heads).reshape(rows, groups, ranks, heads, keys)
    k = repeat_kv_heads(operands.key.astype(work), heads).reshape(rows, groups, ranks, heads, keys)
    v = operands.value.astype(work).reshape(rows, groups, ranks, heads, head_dim)
    g = operands.log_decay.astype(work).reshape(rows, groups, ranks, heads)
    b = operands.beta.astype(work).reshape(rows, groups, ranks, heads)
    t = operands.turn.astype(work).reshape(rows, groups, ranks, heads, hooks.turns)
    scale = jnp.asarray(hooks.scale or 1.0, work)
    init = (jnp.zeros((rows, heads, keys, head_dim), work) if operands.state is None
            else operands.state.astype(work))

    def one_group(state, step):
        qg, kg, vg, gg, bg, tg = step
        outs = []
        # Read each rank against the state entering the group, decayed and rotated through its own token.
        cur = state
        for r in range(ranks):
            cur = (alg_scan.turned(cur, tg[:, r, :, None, :], axis=-2)
                   * accurate_exp(gg[:, r])[:, :, None, None])
            outs.append(scale * jnp.einsum("bhk,bhkv->bhv", qg[:, r], cur))
        # Update the state across the group's tokens in order.
        upd = state
        for r in range(ranks):
            upd = (alg_scan.turned(upd, tg[:, r, :, None, :], axis=-2)
                   * accurate_exp(gg[:, r])[:, :, None, None])
            upd = upd + (bg[:, r, :, None, None] * kg[:, r, :, :, None] * vg[:, r, :, None, :])
        return upd, jnp.stack(outs, axis=1)

    final, out = jax.lax.scan(one_group, init, tuple(jnp.moveaxis(x, 1, 0) for x in (q, k, v, g, b, t)))
    out = jnp.moveaxis(out, 0, 1).reshape(rows, length, heads, head_dim)
    if operands.skip is not None:
        out = out + operands.skip[None, None, :, None].astype(work) * operands.value.astype(work)
    return out.astype(dtype), final


@pytest.mark.parametrize("mode", ["after-bf16", "apart-1-bf16", "apart-2-bf16", "packed-bf16",
                                  "forked-bf16", "apart-1-fp32"])
def test_turned_calls_through_tpu_route_match_reference_check1(mode):
    """Row 7940: turned calls (after, Mamba-3 SISO `apart=1`, MIMO `apart=2`, packed, and forked with entry
    writes and load rotations) through `recurrence_chunk.chunk` with `'tpu'` (interpreted off TPU) match
    their stepwise/document oracle from float64 under check 1 across forward and backward."""
    import dataclasses

    from test_recurrence_chunk import (
        TURNED,
        chunk_on,
        document_by_document,
        entering_documents,
        token_by_token,
    )

    if mode == "forked-bf16":
        hooks = dataclasses.replace(TURNED, skip=False)

        def draw(seed: int):
            op, cot = _narrowed_entries(hooks, seed)
            return op, (cot[0].astype(op.value.dtype), cot[1])

        def ours(op, cot):
            return with_gradients(
                lambda given: chunk_on("tpu", hooks, entering_documents(given), chunk_size=64))(op, cot)

        def ref(op, cot):
            return with_gradients(lambda given: document_by_document(hooks, given))(op, cot)

        truth = ref
    else:
        modes = ("after-bf16", "apart-1-bf16", "apart-2-bf16", "packed-bf16", "apart-1-fp32")
        mode_id = modes.index(mode)
        dtype = jnp.float32 if mode.endswith("fp32") else jnp.bfloat16
        rows, length, heads, keys, values, pairs = 1, 128, 8, 16, 16, 4
        reads = "after" if mode.startswith("after") else "apart"
        ranks = 2 if mode.startswith("apart-2") else 1
        hooks = recurrence.Hooks(decay="scalar", delta=False, write_gate=True, skip=True, scale=0.5,
                                 reads=reads, ranks=ranks, turns=pairs)
        starts = (jnp.zeros((rows, length), bool).at[:, 0].set(True)
                  .at[:, 40].set(True).at[:, 90].set(True) if mode.startswith("packed") else None)
        g_hi = 0.04 if dtype == jnp.float32 else 0.3

        def draw(seed: int):
            rng = np.random.default_rng([7940, mode_id, seed])
            q = jnp.asarray(rng.standard_normal((rows, length, heads, keys)).astype(np.float32), dtype)
            k = jnp.asarray(rng.standard_normal((rows, length, heads, keys)).astype(np.float32), dtype)
            v = jnp.asarray(rng.standard_normal((rows, length, heads, values)).astype(np.float32), dtype)
            g = jnp.asarray(-rng.uniform(0.01, g_hi, (rows, length, heads)).astype(np.float32))
            beta = jnp.asarray(rng.uniform(0.1, 0.8, (rows, length, heads)).astype(np.float32), dtype)
            skip = jnp.asarray(rng.standard_normal((heads,)).astype(np.float32))
            state = jnp.asarray(rng.standard_normal((rows, heads, keys, values)).astype(np.float32))
            turn = jnp.asarray(rng.uniform(-0.5, 0.5, (rows, length, heads, pairs)).astype(np.float32))
            op = recurrence_chunk.Chunk(q, k, v, log_decay=g, beta=beta, state=state, skip=skip,
                                        turn=turn)
            cot = (jnp.asarray(rng.standard_normal((rows, length, heads, values)).astype(np.float32), dtype),
                   jnp.asarray(rng.standard_normal((rows, heads, keys, values)).astype(np.float32)))
            return op, cot

        def ours(op, cot):
            return with_gradients(
                lambda given: chunk_on("tpu", hooks, dataclasses.replace(given, starts=starts),
                                       chunk_size=64))(op, cot)

        oracle = _stepwise_apart if ranks > 1 else token_by_token

        def ref(op, cot):
            return with_gradients(
                lambda given: oracle(hooks, dataclasses.replace(given, starts=starts)))(op, cot)

        truth = ref

    assert_as_exact(without_ynn(ours), jax.jit(ref), draw,
                    f"turned call through TPU Pallas route ({mode})", seeds=8, truth_fn=jax.jit(truth))

@pytest.mark.tpu(reason="the recurrence matrix's TPU cells run on the TPU tier's own TPU")
def test_the_recurrence_matrix_holds_on_this_tpu():
    """The recurrence's check-1 matrix (tests/kernel_matrix.py) on a TPU: the rated scan's TPU kernel's
    training step on par with the portable math's, each cell on its own TPU (a v6e or a v5e)."""
    import recurrence_matrix
    from gpu_flow import cells_of, run_cells

    run_cells(cells_of(recurrence_matrix.a_recurrences_training_step_on_a_tpu_is_on_par))


def _compile_v5e(fn, args, *, expect_tpu: bool = True):
    """Lower and compile `fn` on compile-only libtpu v5e, asserting SSD Mosaic TPU kernel calls."""
    from kernel_compile import lower_tpu_case

    from dew.nn.kernels.lowered import kernel_calls

    lowered = lower_tpu_case(fn, args, "v5e")
    calls = [call for call in kernel_calls(lowered) if call.kind == "mosaic_tpu"]
    if expect_tpu:
        assert {"ssd_forward", "ssd_backward"} <= {call.name for call in calls}, [
            call.name for call in calls]
    else:
        assert not calls, [call.name for call in calls]
    lowered.compile()
    return calls


@COMPILES_FOR_TPU
def test_v5e_forked_cancelling_entries_and_packed_scan_compile_without_vmem_oom_or_approx_exp():
    """Both v5e TPU failure modes caught on CPU via compile-only libtpu, inspecting the exact lowered
    object through `lowered.kernel_calls`:
    (1) `documents_as_selected` over rank-7 cancelling entry writes lowers both `ssd_forward` and
    `ssd_backward` Mosaic TPU calls and compiles within v5e's 16 MiB scoped VMEM (rows 12124, 12125);
    (2) the packed fp32 rated scan (`v5e-rated scan-tpu-float32-packed`) lowers both SSD Mosaic TPU calls
    with no `math.exp` operation in their decoded MLIR (decays use `precision.accurate_exp`, rows 7063,
    12126) and compiles cleanly on v5e;
    (3) a narrow forked call (`C=64, P=N=16`, 1 given slot, 3,000 rank-1 documents) that fits logical words
    but exceeds physical `(8, 128)` VMEM tiles routes off TPU to XLA and compiles cleanly on v5e."""
    import base64

    import recurrence_matrix
    from jax.extend.mlir import ir

    from dew.nn.kernels.ssd import TPU_PROGRAM_WORDS, forked_tables, ssd_kernel_runs

    operands, seeded = levels_documents_draw(0)
    entry_shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), (operands, seeded))
    _compile_v5e(_entry_arm(documents_as_selected), entry_shapes)

    case = ("v5e", "rated scan", "tpu", "float32", "packed")
    named = dict(zip(recurrence_matrix.AXES["recurrence_tpu"], case, strict=True))
    drawn = recurrence_matrix._drawn(named, 0)
    scan_shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), drawn)
    scan_calls = _compile_v5e(recurrence_matrix._step(named, "tpu"), scan_shapes)
    approx_calls: list[str] = []
    for call in scan_calls:
        if call.name not in ("ssd_forward", "ssd_backward"):
            continue

        def visit(operation, call_name=call.name):
            if operation.name == "math.exp":
                approx_calls.append(call_name)
            return ir.WalkResult.ADVANCE

        with ir.Context() as context:
            context.allow_unregistered_dialects = True
            ir.Module.parse(base64.b64decode(call.ir)).operation.walk(visit, ir.WalkOrder.PRE_ORDER)
    assert not approx_calls, f"emitted approximate math.exp on v5e: {approx_calls}"
    # C=64, P=N=16, 1 given slot, 3,000 rank-1 documents: 775,680 logical words (<= 1<<20), but 23.45 MiB in
    # physical (8, 128) fp32 tiles (> v5e's 16 MiB scoped VMEM).
    chunk_size, width, docs, seq_len = 64, 16, 3000, 3008
    logical_words = chunk_size * chunk_size + chunk_size * 3 * width + (1 + 1 + docs) * width * width
    assert logical_words <= TPU_PROGRAM_WORDS
    narrow_shapes = (
        jax.ShapeDtypeStruct((1, seq_len, 1, width), jnp.float32),
        jax.ShapeDtypeStruct((1, seq_len, 1, width), jnp.float32),
        jax.ShapeDtypeStruct((1, seq_len, 1, width), jnp.float32),
        jax.ShapeDtypeStruct((1, seq_len, 1), jnp.float32),
        jax.ShapeDtypeStruct((1, 1, 1, width, width), jnp.float32),
        jax.ShapeDtypeStruct((1, docs), jnp.int32),
        jax.ShapeDtypeStruct((1, docs), jnp.int32),
        jax.ShapeDtypeStruct((1, docs), jnp.int32),
        jax.ShapeDtypeStruct((1, docs, 1, 1, width), jnp.float32),
        jax.ShapeDtypeStruct((1, docs, 1, 1, width), jnp.float32),
        jax.ShapeDtypeStruct((1, docs, 1), jnp.float32),
    )
    tables = forked_tables(1, 0, narrow_shapes[8:11], "forward")
    assert not ssd_kernel_runs(chunk_size, width, width, "tpu", dtype=jnp.float32, tables=tables)

    def narrow_forward(c, b, x, beta, state, firsts, loads, stores, e_key, e_val, e_weight):
        operands = recurrence_chunk.Chunk(
            c, b, x, beta=beta, rate=-jnp.ones((1,), jnp.float32), state=state, firsts=firsts, loads=loads,
            stores=stores, entry_key=e_key, entry_value=e_val, entry_weight=e_weight, held=0)
        return recurrence_chunk.chunk(LEVELS_HOOKS, operands, chunk_size=chunk_size)

    _compile_v5e(narrow_forward, narrow_shapes, expect_tpu=False)


@COMPILES_FOR_TPU
def test_v5e_turned_forked_and_oversized_rotations_compile():
    """Compile-only libtpu v5e qualification for the turned TPU route (row 7940):
    (1) a turned forked call with entry writes (`entries=True`) and load rotations lowers and compiles both
    `ssd_forward` and `ssd_backward` within v5e's 16 MiB scoped VMEM;
    (2) a 3,000-document turned forked call (`C=64, P=N=16`, 1 given slot, no held/entries) whose rotation
    tables alone exceed physical `(8, 128)` VMEM tiles routes off TPU to XLA and compiles cleanly on v5e."""
    from test_recurrence_chunk import TURNED, entering_documents

    turned_op, turned_cot = _narrowed_entries(TURNED, 0)
    turned_op = entering_documents(turned_op)
    turned_cot = (turned_cot[0].astype(turned_op.value.dtype), turned_cot[1])
    turned_shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
                                 (turned_op, turned_cot))
    _compile_v5e(
        lambda op, cot: with_gradients(lambda given: recurrence_chunk.chunk(TURNED, given, chunk_size=64))(
            op, cot),
        turned_shapes)

    chunk_size, width, docs, seq_len = 64, 16, 3000, 3008
    rot_hooks = recurrence.Hooks(decay="scalar", delta=False, write_gate=True, scale=1.0, turns=4)
    rot_shapes = (
        jax.ShapeDtypeStruct((1, seq_len, 1, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, seq_len, 1, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, seq_len, 1, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, seq_len, 1), jnp.float32),
        jax.ShapeDtypeStruct((1, seq_len, 1), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 1, 1, width, width), jnp.float32),
        jax.ShapeDtypeStruct((1, seq_len, 1, 4), jnp.float32),
        jax.ShapeDtypeStruct((1, docs), jnp.int32),
        jax.ShapeDtypeStruct((1, docs), jnp.int32),
        jax.ShapeDtypeStruct((1, docs), jnp.int32),
    )

    def rot_forward(q, k, v, g, beta, state, turn, firsts, loads, stores):
        op = recurrence_chunk.Chunk(q, k, v, log_decay=g, beta=beta, state=state, turn=turn,
                                    firsts=firsts, loads=loads, stores=stores, held=0)
        return recurrence_chunk.chunk(rot_hooks, op, chunk_size=chunk_size)

    _compile_v5e(rot_forward, rot_shapes, expect_tpu=False)


def test_oversized_forked_entry_tables_route_off_tpu_ssd():
    """Forked calls whose dense `_whole` entry/table windows exceed `TPU_PROGRAM_WORDS` (e.g. 576 one-token
    documents at C=64, P=64, N=1024, whose entry table alone is 144 MiB) are refused by TPU admission and
    routed to `xla`, while small forked calls still select `tpu`."""
    from dew.nn.kernels.recurrence_chunk import Forked, scan_kernel
    from dew.nn.kernels.ssd import forked_tables, ssd_kernel_runs

    chunk_size, head_dim, state_size, docs = 64, 64, 1024, 576
    assert ssd_kernel_runs(chunk_size, head_dim, state_size, "tpu", dtype=jnp.float32)
    entry_key = jax.ShapeDtypeStruct((1, docs, 1, 1, state_size), jnp.float32)
    entry_value = jax.ShapeDtypeStruct((1, docs, 1, 1, head_dim), jnp.float32)
    entry_weight = jax.ShapeDtypeStruct((1, docs, 1), jnp.float32)
    for product in ("forward", "training"):
        tables = forked_tables(1, 0, (entry_key, entry_value, entry_weight), product)
        assert not ssd_kernel_runs(chunk_size, head_dim, state_size, "tpu", dtype=jnp.float32,
                                   tables=tables)

    def route_for(seq_len: int, p_dim: int, n_dim: int, num_docs: int, given_slots: int, held: int):
        routed: dict[str, str] = {}
        shapes = (
            jax.ShapeDtypeStruct((1, seq_len, 1, n_dim), jnp.float32),
            jax.ShapeDtypeStruct((1, seq_len, 1, n_dim), jnp.float32),
            jax.ShapeDtypeStruct((1, seq_len, 1, p_dim), jnp.float32),
            jax.ShapeDtypeStruct((1, seq_len, 1), jnp.float32),
            jax.ShapeDtypeStruct((1, seq_len, 1), jnp.float32),
            jax.ShapeDtypeStruct((1, given_slots, 1, n_dim, p_dim), jnp.float32),
            jax.ShapeDtypeStruct((1, num_docs), jnp.int32),
            jax.ShapeDtypeStruct((1, num_docs), jnp.int32),
            jax.ShapeDtypeStruct((1, num_docs), jnp.int32),
            jax.ShapeDtypeStruct((1, num_docs, 1, 1, n_dim), jnp.float32),
            jax.ShapeDtypeStruct((1, num_docs, 1, 1, p_dim), jnp.float32),
            jax.ShapeDtypeStruct((1, num_docs, 1), jnp.float32),
        )

        def probe(q, k, v, g, beta, state, firsts, loads, stores, e_key, e_val, e_weight):
            forked = Forked(firsts, loads, stores, (e_key, e_val, e_weight), held)
            for product in ("forward", "training"):
                routed[product] = scan_kernel(q, k, v, g, beta, state, chunk_size=chunk_size,
                                              product=product, forked=forked)
            return jnp.zeros(())

        with generation.assumed("v5e"):
            jax.eval_shape(probe, *shapes)
        return routed

    assert route_for(576, 64, 1024, 576, 1, 0) == {"forward": "xla", "training": "xla"}
    assert route_for(128, 16, 16, 3, 3, 2) == {"forward": "tpu", "training": "tpu"}


def test_tpu_forked_padded_document_with_nonfinite_entry_has_zero_gradient():
    """A forked TPU scan with a padded document slot (`firsts == length`) carrying an infinite unused entry
    weight beside finite nonzero keys and values produces finite outputs and exact zero gradients on the
    padded slot (no `0 * inf` NaN from differentiating unmasked padded entry factors)."""
    (x, b, c, a, given, key, value, weight), (dy, dfinal) = documents_draw(0)
    steps = x.shape[1]
    firsts = ((0, 29, steps), (0, 64, steps))
    bad_weight = weight.at[:, 2, :].set(jnp.inf)

    def run(e_key, e_val, e_weight):
        out, final = documents_on_the_kernel(x, b, c, a, given, e_key, e_val, e_weight, firsts=firsts)
        return jnp.sum(out * dy) + jnp.sum(final * dfinal)

    val, (dkey, dval, dweight) = jax.jit(jax.value_and_grad(run, argnums=(0, 1, 2)))(key, value, bad_weight)
    assert np.isfinite(float(val))
    for grad in (dkey, dval, dweight):
        arr = np.asarray(grad)
        assert np.all(np.isfinite(arr)), arr
        np.testing.assert_array_equal(arr[:, 2], 0.0)


def _turned_zero_chunk():
    """Shared 64-token, 1-head, 16-wide fp32 turned chunk fixture for TPU numerical witnesses."""
    hooks = recurrence.Hooks(decay="scalar", delta=False, write_gate=True, scale=1.0, turns=4)
    zeros4 = jnp.zeros((1, 64, 1, 16), jnp.float32)
    zeros3 = jnp.zeros((1, 64, 1), jnp.float32)
    turn0 = jnp.zeros((1, 64, 1, 4), jnp.float32)
    return hooks, zeros4, zeros3, turn0


def test_a_large_turned_fork_keeps_its_physical_final_in_both_derivatives():
    """A scale chosen because of the entering memory is a representation, not a factor in its VJP."""
    from test_recurrence_chunk import chunk_on

    hooks, z, a, turns = _turned_zero_chunk()
    state = jnp.zeros((1, 1, 1, 16, 16), jnp.float32).at[0, 0, 0, 8, 0].set(2. ** 126)
    firsts = jnp.zeros((1, 1), jnp.int32)
    def final(given):
        c = recurrence_chunk.Chunk(z, z, z, log_decay=a, beta=a, state=given, turn=turns, firsts=firsts,
                                   loads=jnp.ones_like(firsts), stores=jnp.zeros_like(firsts))
        return chunk_on('xla', hooks, c, chunk_size=64)[1][0, 0, 8, 0]

    direction = jnp.zeros_like(state).at[0, 0, 0, 8, 0].set(1.)
    primal, tangent = jax.jit(lambda s: jax.jvp(final, (s,), (direction,)))(state)
    np.testing.assert_array_equal((primal, tangent), (2. ** 126, 1.))
    np.testing.assert_array_equal(jax.jit(jax.grad(final))(state), direction)
    _, back = jax.vjp(final, state)
    np.testing.assert_array_equal(back(jnp.float32(2. ** 127))[0], direction * np.float32(2. ** 127))


def test_a_small_tpu_ssd_reader_contracts_before_live_decay():
    from dew.nn.kernels import ssd

    x = jnp.zeros((64, 16), jnp.float32)
    c = x.at[0, 0].set(2. ** -58)
    h = jnp.zeros((16, 16), jnp.float32).at[0, 0].set(2. ** 35)
    g = jnp.zeros(64, jnp.float32).at[0].set(-65.)
    y, _ = jax.jit(ssd._chunk_forward)(x, x, c, g, h)
    # Compare with the same three rounded decay factors multiplied by the exact, normal dot.
    # This arithmetic order has a finite nonzero independently computed reference.
    f1, f2, f3 = ssd._split_exp(g[:1], jnp.ones(1, jnp.float32))
    expected = ((jnp.float32(2. ** -23) * f1) * f2) * f3
    np.testing.assert_array_equal(y[0, 0], expected[0])


@pytest.mark.parametrize('route', ['xla', 'tpu', 'mosaic_gpu'])
def test_a_turned_fork_decays_the_sum_of_two_large_slots_without_overflow(route):
    from test_recurrence_chunk import chunk_on

    hooks, z, a, turns = _turned_zero_chunk()
    state = jnp.zeros((1, 2, 1, 16, 16), jnp.float32).at[0, :, 0, 8, 0].set(2. ** 127)
    firsts = jnp.zeros((1, 1), jnp.int32)
    query = z.at[0, 0, 0, 8].set(1.)
    def apply(given):
        op = recurrence_chunk.Chunk(query, z, z, log_decay=a.at[0, 0, 0].set(-np.log(4.)), beta=a,
                                    state=given, turn=turns, firsts=firsts, loads=jnp.ones_like(firsts),
                                    adds=jnp.full_like(firsts, 2), stores=jnp.zeros_like(firsts))
        y, last = chunk_on(route, hooks, op, chunk_size=64)
        return y[0, 0, 0, 0], last[0, 0, 8, 0]
    y, end = jax.jit(apply)(state)
    np.testing.assert_array_equal((y, end), (2. ** 126, 2. ** 126))


def test_a_continuing_chunk_keeps_an_unlandable_fork_checkpoint_for_the_rate_adjoint():
    from test_recurrence_chunk import chunk_on

    hooks, z, a, turns = _turned_zero_chunk()
    z, a, turns = (jnp.concatenate((x, x), axis=1) for x in (z, a, turns))
    given = jnp.zeros((1, 2, 1, 16, 16), jnp.float32).at[0, :, 0, 8, 0].set(2. ** 127)
    firsts = jnp.zeros((1, 1), jnp.int32)
    def final(slots, g):
        op = recurrence_chunk.Chunk(z, z, z, log_decay=g, beta=a, state=slots, turn=turns, firsts=firsts,
                                    loads=jnp.ones_like(firsts), adds=jnp.full_like(firsts, 2),
                                    stores=jnp.zeros_like(firsts))
        return chunk_on('xla', hooks, op, chunk_size=64)[1][0, 0, 8, 0]

    grads = jax.jit(jax.value_and_grad(final, argnums=(0, 1)))
    y, (dslots, dg) = grads(given, a.at[0, 64, 0].set(-np.log(4.)))
    np.testing.assert_array_equal(y, 2. ** 126)
    np.testing.assert_array_equal(dslots[0, :, 0, 8, 0], [.25, .25])
    np.testing.assert_array_equal(dg[0, 64, 0], 2. ** 126)


def test_turned_tpu_forked_load_large_cotangent_stays_finite():
    """A one-chunk turned fork loading a given slot with zero decay and `dfinal = 2^127` on an unturned lane
    recovers exact `2^127` without overflowing `TURN_LOAD_SCALE * dnext`."""
    from test_recurrence_chunk import chunk_on

    hooks, zeros4, zeros3, turn0 = _turned_zero_chunk()
    big = np.float32(2.0 ** 127)
    given = jnp.zeros((1, 1, 1, 16, 16), jnp.float32)
    firsts = jnp.zeros((1, 1), jnp.int32)
    loads, stores = jnp.ones((1, 1), jnp.int32), jnp.zeros((1, 1), jnp.int32)
    dfinal = jnp.zeros((1, 1, 16, 16), jnp.float32).at[0, 0, 8, 0].set(big)

    def fork_loss(st_in):
        op = recurrence_chunk.Chunk(zeros4, zeros4, zeros4, log_decay=zeros3, beta=zeros3, state=st_in,
                                    turn=turn0, firsts=firsts, loads=loads, stores=stores, held=0)
        _, final = chunk_on("tpu", hooks, op, chunk_size=64)
        return jnp.sum(final * dfinal)

    dgiven = jax.jit(jax.grad(fork_loss))(given)
    assert float(dgiven[0, 0, 0, 8, 0]) == big, dgiven[0, 0, 0, 8, 0]
    assert np.all(np.isfinite(np.asarray(dgiven)))


@pytest.mark.parametrize(('first', 'second', 'carry'), [(1, -1, 1), (1, 1, -1)],
                         ids=['reads-cancel', 'carry-cancels'])
def test_the_tpu_ssd_chunk_sums_its_reads_before_its_carry_joins(first, second, carry):
    """The TPU SSD's chunk backward (`ssd._chunk_backward`, the TPU route's kernel body) with no decay: reads
    of `2^127` at tokens 8 and 0 (one 8-row tile each) and the leaving state's cotangent `2^127`, of the
    given signs, sum to the entering memory's gradient `2^127` exactly: reads that cancel do so before the
    carry joins them, where seeded with the carry the first read overflowed (row 15306), and reads of one
    sign past fp32's range come back with the carry that cancels them."""
    from dew.nn.kernels import ssd

    big = np.float32(2.0 ** 127)
    x = jnp.zeros((64, 16), jnp.float32)
    reader = x.at[(0, 8), 8].set(1.)
    d_out = x.at[8, 0].set(first * big).at[0, 0].set(second * big)
    d_next = jnp.zeros((16, 16), jnp.float32).at[0, 8].set(carry * big)
    *_, d_state = jax.jit(ssd._chunk_backward)(x, x, reader, jnp.zeros(64, jnp.float32),
                                               jnp.zeros((16, 16), jnp.float32), d_out, d_next)
    assert float(d_state[0, 8]) == big, d_state[0, 8]


def test_the_tpu_ssd_chunk_contracts_a_write_before_its_decay():
    """The TPU SSD's chunk backward (`ssd._chunk_backward`) for a write a decay of `exp(-65)` leaves before
    the chunk's end: its key's gradient, a value `2^-64` against the leaving state's cotangent `2^60`,
    contracts to `2^-4` before the decay's three factors take it to a normal value, where decayed first the
    value rounded to zero (row 15307)."""
    from dew.nn.kernels import ssd

    x = jnp.zeros((64, 16), jnp.float32)
    value = x.at[0, 0].set(2. ** -64)
    a = jnp.zeros(64, jnp.float32).at[1].set(-65.)
    d_next = jnp.zeros((16, 16), jnp.float32).at[0, 8].set(2. ** 60)
    _, d_keys, *_ = jax.jit(ssd._chunk_backward)(value, x, x, a, jnp.zeros((16, 16), jnp.float32), x, d_next)
    # The leaving decay's three rounded factors at token 0 applied in the backward's order to the exact,
    # normal contraction `2^-4`: an independently formed, finite, nonzero reference.
    *_, (f1, f2, f3), _, _ = ssd._chunk_weights(a, apart=0)
    expected = ((jnp.float32(2. ** -4) * f1[0]) * f2[0]) * f3[0]
    assert float(expected) > 0
    np.testing.assert_array_equal(d_keys[0, 8], expected)


def test_turned_tpu_apart_excludes_overflowing_diagonal_score():
    """With `apart=1` and `q[0] = k[0] = 2^70`, excluded diagonal scores are selected out before decay so the
    first read is exact 0.0 and all gradients stay finite."""
    from test_recurrence_chunk import chunk_on

    _, zeros4, zeros3, turn0 = _turned_zero_chunk()
    hooks_apart = recurrence.Hooks(decay="scalar", delta=False, write_gate=True, scale=1.0,
                                   reads="apart", ranks=1, turns=4)
    huge70 = np.float32(2.0 ** 70)
    op = recurrence_chunk.Chunk(zeros4.at[0, 0, 0, 8].set(huge70), zeros4.at[0, 0, 0, 8].set(huge70),
                                zeros4.at[0, 0, 0, 0].set(1.0), log_decay=zeros3,
                                beta=zeros3.at[0, 0, 0].set(1.0),
                                state=jnp.zeros((1, 1, 16, 16), jnp.float32), turn=turn0)
    (out, final), grads = jax.jit(with_gradients(
        lambda given_op: chunk_on("tpu", hooks_apart, given_op, chunk_size=64)))(
        op, (jnp.ones_like(zeros4), jnp.ones((1, 1, 16, 16), jnp.float32)))
    assert float(out[0, 0, 0, 0]) == 0.0, out[0, 0, 0, 0]
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves((out, final, grads)))


def test_turned_tpu_vanishing_decay_isolates_later_write():
    """A vanishing `log_decay = -inf` at token 0 cuts the entering state without poisoning `_segment_sums`,
    so token 1's write survives intact with finite gradients."""
    from test_recurrence_chunk import chunk_on

    hooks, zeros4, zeros3, turn0 = _turned_zero_chunk()
    op = recurrence_chunk.Chunk(zeros4, zeros4.at[0, 1, 0, 8].set(1.0), zeros4.at[0, 1, 0, 0].set(2.5),
                                log_decay=zeros3.at[0, 0, 0].set(-jnp.inf), beta=zeros3.at[0, 1, 0].set(1.0),
                                state=jnp.ones((1, 1, 16, 16), jnp.float32), turn=turn0)
    (out, final), grads = jax.jit(with_gradients(
        lambda given_op: chunk_on("tpu", hooks, given_op, chunk_size=64)))(
        op, (jnp.ones_like(zeros4), jnp.ones((1, 1, 16, 16), jnp.float32)))
    assert float(final[0, 0, 8, 0]) == 2.5, final[0, 0, 8, 0]
    assert float(grads.log_decay[0, 0, 0]) == 0.0, grads.log_decay[0, 0, 0]
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves((out, final, grads)))


def test_turned_tpu_carry_read_stays_in_range_at_reset_and_live_decay():
    """Two incoming lanes of `2^127` with query `[1, 1]`: (1) under a packed reset at token 0 the carry read
    is exact 0.0 with finite gradients; (2) under a live first-token decay of `log(1/4)` the decay enters the
    readout contraction before summing so the read stays `2^126` (matching tokenwise) with finite grads."""
    import dataclasses

    from test_recurrence_chunk import chunk_on

    hooks, zeros4, zeros3, turn0 = _turned_zero_chunk()
    big = np.float32(2.0 ** 127)
    state = jnp.zeros((1, 1, 16, 16), jnp.float32).at[0, 0, 8:10, 0].set(big)
    query = zeros4.at[0, 0, 0, 8:10].set(1.0)
    cot = (jnp.ones_like(zeros4), jnp.ones((1, 1, 16, 16), jnp.float32))

    starts = jnp.zeros((1, 64), bool).at[0, 0].set(True)
    op_reset = recurrence_chunk.Chunk(query, zeros4, zeros4, log_decay=zeros3, beta=zeros3, state=state,
                                      turn=turn0)
    (out_r, fin_r), grads_r = jax.jit(with_gradients(
        lambda given_op: chunk_on("tpu", hooks, dataclasses.replace(given_op, starts=starts),
                                  chunk_size=64)))(op_reset, cot)
    assert float(out_r[0, 0, 0, 0]) == 0.0, out_r[0, 0, 0, 0]
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves((out_r, fin_r, grads_r)))

    op_live = recurrence_chunk.Chunk(query, zeros4, zeros4,
                                     log_decay=zeros3.at[0, 0, 0].set(np.float32(np.log(0.25))),
                                     beta=zeros3, state=state, turn=turn0)
    (out_l, fin_l), grads_l = jax.jit(with_gradients(
        lambda given_op: chunk_on("tpu", hooks, given_op, chunk_size=64)))(op_live, cot)
    assert float(out_l[0, 0, 0, 0]) == float(np.float32(2.0 ** 126)), out_l[0, 0, 0, 0]
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves((out_l, fin_l, grads_l)))


def test_turned_tpu_underflowing_live_carry_decay_matches_tokenwise():
    """On a 64-token turned chunk with incoming `~2^90` on unturned lanes and three `~-40` log decays
    followed by zeros, each step's decay is normal and `~2^90 * exp(-120) ~= 2^-83` stays normal in final
    state, readout, and gradients on par with the portable scan from float64 (row 9660)."""
    from test_recurrence_chunk import chunk_on

    hooks = recurrence.Hooks(decay="scalar", delta=False, write_gate=True, scale=1.0, turns=4)
    incoming = np.float32(2.0 ** 90)

    def draw(seed: int):
        rng = np.random.default_rng([9660, 7940, seed])
        zeros4 = np.zeros((1, 64, 1, 16), np.float32)
        zeros3 = np.zeros((1, 64, 1), np.float32)
        turn0 = np.zeros((1, 64, 1, 4), np.float32)
        st = np.zeros((1, 1, 16, 16), np.float32)
        st[0, 0, 8:, :] = incoming * rng.uniform(1.0, 2.0, size=(8, 16)).astype(np.float32)
        q = np.zeros((1, 64, 1, 16), np.float32)
        q[0, 3:, 0, 8:] = rng.uniform(1.0, 2.0, size=(61, 8)).astype(np.float32)
        g = np.zeros((1, 64, 1), np.float32)
        g[0, :3, 0] = (np.round(rng.uniform(-41.0, -39.0, size=3) * 1024.0) / 1024.0).astype(np.float32)
        op = recurrence_chunk.Chunk(jnp.asarray(q), jnp.asarray(zeros4), jnp.asarray(zeros4),
                                    log_decay=jnp.asarray(g), beta=jnp.asarray(zeros3),
                                    state=jnp.asarray(st), turn=jnp.asarray(turn0))
        cot_y = jnp.asarray(rng.uniform(0.5, 1.5, size=(1, 64, 1, 16)).astype(np.float32))
        cot_s = jnp.asarray((incoming * rng.uniform(0.5, 1.5, size=(1, 1, 16, 16))).astype(np.float32))
        return (op, (cot_y, cot_s))

    def run_on(backend: str):
        evaluated = with_gradients(lambda op: chunk_on(backend, hooks, op, chunk_size=64))

        def wrapped(op, cot):
            (out, final), grads = evaluated(op, cot)
            return {"out": out[:, 3:], "final": final[:, :, 8:], "dg": grads.log_decay[:, :3],
                    "dq": grads.query[:, 3:, :, 8:], "dstate": grads.state[:, :, 8:]}
        return without_ynn(wrapped)

    assert_as_exact(run_on("tpu"), run_on("xla"), draw, "turned TPU underflowing live carry decay", seeds=8)
