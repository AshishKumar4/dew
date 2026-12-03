"""mamba_ssm's SSD scan on Dew's ported kernels (dew.nn.kernels.mamba_ssd) against the XLA scan.

Host tests interpret the kernels: they hold the grids, block specs, chunk recurrences and the
hand-written backward to `chunk_ssd`'s XLA scan in float64, every output and gradient within the
float64 gate (tests/reference_error.py) of the XLA scan's own distance. On a GPU the same tests run the
Triton kernels. The port's distance from float64 against mamba_ssm's own at training shapes is the GPU
gate (docs/performance.md, "The Mamba-2 SSD scan").
"""

import contextlib
import functools
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import interprets
from map_judge import marked_seeds
from port_support import row_names_port
from reference_error import (
    PRECISION,
    as_given,
    assert_as_exact,
    declared_seeds,
    indexed_recording,
    recording,
    widened,
    with_gradients,
    without_ynn,
)
from sharded import assert_runs_per_shard
from ssd_support import mamba_ssd_draw, mamba_ssd_operands, mamba_ssd_xla, ssd_value_and_grad
from test_recurrence_chunk import formed, on_route
from tool_support import load
from tuned import configs_by_kernel

from dew.batch import coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.kernels import generation, mamba_ssd, tuning
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.mixers.mamba2 import Mamba2, chunk_ssd

pytestmark = pytest.mark.kernel

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "mamba2"
INTERPRETED = interprets()
SEEDED = FIXTURES / "ssd_mamba_ssm_seeded.npz"


SHARDED_SEEDS = 256
"""The per-shard contract's declared draws (check 1, `sharded.assert_runs_per_shard`) at `SHARDED`, sized
by `seeds_for` on the port (2026-10-21, on armada): the fewest for which one device compared with itself
resolves the factor, its final state's leaf the last to."""

SKIPPED = (1, 64, 4, 16, 2, 16)
"""The packed skip site's rows, tokens, heads, head width, groups and state width: a row of documents whose
laid chunks, as many as its worst case, are more than its sequences take."""
SKIPPED_SEEDS = 8
"""The packed skip site's declared draws, sized by `seeds_for` on armada, paired."""

SHARDED = (4, 80, 8, 16, 2, 16)
"""The per-shard site's rows, tokens, heads, head width, groups and state width: the final state needs the
rows (at 2 rows it resolves at no seed count up to 512, at any length or heads), and 4 rows and 8 heads of 2
groups split two ways on either axis."""


def scan_operands(batch, length, heads, width, groups, state, *, documents: bool, seed: int = 0):
    """`chunk_ssd`'s operands as Mamba-2 hands them over, fp32: the step through softplus, A from
    -1 to -16 (the S4D init's span), an initial state, and with `documents` packed documents'
    first tokens, the first row starting on its first token."""
    keys = jax.random.split(jax.random.key(seed), 8)
    x = jax.random.normal(keys[0], (batch, length, heads, width))
    dt = jax.nn.softplus(jax.random.normal(keys[1], (batch, length, heads)) - 2.0)
    A = -jnp.exp(jax.random.uniform(keys[2], (heads,), maxval=np.log(16.0)))
    B = jax.random.normal(keys[3], (batch, length, groups, state))
    C = jax.random.normal(keys[4], (batch, length, groups, state))
    D = jax.random.normal(keys[5], (heads,))
    h0 = 0.1 * jax.random.normal(keys[6], (batch, heads, width, state))
    starts = None
    if documents:
        starts = (jax.random.uniform(keys[7], (batch, length)) < 4.0 / length).at[0, 0].set(True)
    return (x, dt, A, B, C, D, h0), starts


def through(chunk: int, starts, dy, dfinal):
    """`chunk_ssd`'s output, final state and its seven operands' gradients under the cotangents."""
    def run(*args):
        return ssd_value_and_grad(lambda *values: chunk_ssd(*values, chunk_size=chunk, starts=starts),
                                  args, dy, dfinal)

    return run


CASES = {"bf16": (None, 2), "ragged-documents": (None, 2), "whole-chunks": (None,),
         "wide-state-documents": (None,)}
"""tools/mamba_ssd_reference.py's cases, each with the heads a program its summing kernels take (None their
own): bf16 and fp32 operands over packed documents, a ragged last chunk and groups of three heads, a group's
three also split two and one; fp32 over whole chunks and one group; fp32 at a state wider than one 128-wide
product, as Falcon-H1's 256."""


def test_the_seeded_draw_preserves_the_mamba_ssm_native_inputs():
    """The torch-free draw keeps every bit of the original recorder's fp32 and bf16 operands."""
    recorder = load("mamba_ssd_reference")
    rng = np.random.default_rng(recorder.SEED)
    with np.load(FIXTURES / "ssd_mamba_ssm.npz") as stored:
        for case in recorder.CASES:
            batch, length, heads, width = stored[f"{case}.x"].shape
            groups, state = stored[f"{case}.B"].shape[2:]
            dtype = jnp.dtype(str(stored[f"{case}.dtype"]))
            inputs = mamba_ssd_operands(rng, (batch, length, heads, width, groups, state), dtype,
                                        f"{case}.seq" in stored)
            for name, value in inputs.items():
                other = stored[f"{case}.{name}"]
                assert (value.dtype == other.dtype and value.shape == other.shape
                        and value.tobytes() == other.tobytes()), f"{case}: {name} differs"


SEEDS = {128: ["bf16", "whole-chunks"], 256: ["ragged-documents", "wide-state-documents"]}
"""The port's cases by their recorded seeds, each past or at two minutes in one process: bf16 256 seconds,
ragged documents 130, wide-state documents 297 (train 270's CI on 66a222273, ledger 2119) and whole chunks
136 (ssd-shards on 052cc16d8), each seed 0.5 to 2 seconds of the interpreter's. Each runs as armada's map
tasks of seeds and their judge (`check1_shards`), every seed drawn and judged as one process would."""


@pytest.mark.parametrize("case", SEEDS[128])
@pytest.mark.check1_shards(seeds=128, per_task=16)
def test_the_port_is_as_exact_as_mamba_ssm(case):
    """Every output and gradient on par with recorded mamba_ssm on fresh input and exact orbit draws.

    The truth is mamba_ssm's minimal torch reference in float64. Each of the case's head counts (`CASES`:
    kernels summing a group's heads take that many a program) runs every declared draw, each draw's truth
    taken once for all of them. A map task draws 16 seeds of both cases: 79 s, where 24 took 100
    (ssd-shards2 on 2bd537430, 2.5 s a seed past 39 s of compiles).
    """
    _port_holds_check_1(case)


@pytest.mark.parametrize("case", SEEDS[256])
@pytest.mark.check1_shards(seeds=256, per_task=24)
def test_the_documents_port_cases_are_as_exact_as_mamba_ssm(case):
    """`test_the_port_is_as_exact_as_mamba_ssm` over the cases of 256 recorded seeds (`SEEDS`), a map task
    drawing 24 of both (32 took 69 to 91 s, ssd-shards on 052cc16d8)."""
    _port_holds_check_1(case)


def seeded_case(name: str, stored: dict | None = None) -> tuple[tuple[int, ...], int, jnp.dtype, bool]:
    """The seeded recording's `name` case: `(shape, chunk, dtype, documents)` as recorded in `SEEDED`
    (`tools/mamba_ssd_reference.py`), shared across the port, template and compile-only regressions."""
    loaded = recording(SEEDED) if stored is None else stored
    return (tuple(int(dim) for dim in loaded[f"{name}.shape"]), int(loaded[f"{name}.chunk"]),
            jnp.dtype(str(loaded[f"{name}.dtype"])), bool(loaded[f"{name}.documents"]))


def _port_holds_check_1(case):
    """The port case's check 1 (`test_the_port_is_as_exact_as_mamba_ssm`)."""
    stored = recording(SEEDED)
    precision = str(stored.pop(PRECISION, "no precision"))
    if precision != "ieee":
        raise ValueError(f"{SEEDED} records {precision!r} for its matmuls, not 'ieee'; "
                         "regenerate it with IEEE matmuls")
    seeds = declared_seeds(SEEDED)[case]
    shape, chunk, dtype, documents = seeded_case(case, stored)
    if dtype == jnp.float32 and not INTERPRETED:
        # mamba_ssm recorded at IEEE products, which the interpreted port's exact ones meet; natively the port
        # takes mamba_ssm's own default, one TF32 (`fla_gdn._dot`), about 600 times an IEEE product's
        # error at these cases (row 10860, M-JS-164-gh200), a bar the port does not claim.
        pytest.skip("an fp32 case holds the port to mamba_ssm's IEEE products, an interpreted run's bar")
    # The truth is Dew's float64 path, which the recorder held to mamba_ssm's float64 oracle at every seed.
    draw, reference, truth = indexed_recording(
        stored, case, seeds, inputs_of=lambda seed: mamba_ssd_draw(seed, shape, dtype, documents),
        truth_fn=jax.jit(lambda inputs: mamba_ssd_xla(inputs, chunk)))
    names = ("x", "dt", "A", "B", "C", "D", "h0")

    def run(index, arrays):
        inputs = tuple(jnp.asarray(arrays[name], dtype if name in ("x", "B", "C") else jnp.float32)
                       for name in names)
        seq = arrays.get("seq")
        return ssd_value_and_grad(lambda *values: mamba_ssd.ssd_scan(*values, seq, chunk, INTERPRETED),
                                  inputs, jnp.asarray(arrays["dy"], dtype), jnp.asarray(arrays["dfinal"]))

    _, inputs = draw(0)
    rows, state = min(64, chunk), min(32, inputs["B"].shape[-1])

    def pinned(pins):
        """`run` with its launches pinned to `pins` as it traces."""
        def form(index, arrays):
            with tuning.pinned(pins):
                return run(index, arrays)

        return form

    def heads_pins(heads):
        """The summing kernels taking `heads` a program, or their own where None."""
        return {} if heads is None else {
            mamba_ssd.ChunkStateBwdDb: mamba_ssd.Tiles(rows, state, 0, 4, 3, heads),
            mamba_ssd.ChunkScanBwdDc: mamba_ssd.Tiles(rows, state, 0, 4, 3, heads),
            mamba_ssd.ChunkScanBwdDcb: mamba_ssd.Tiles(rows, min(32, chunk), 0, 4, 3, heads)}

    forms = [pinned(heads_pins(heads)) for heads in CASES[case]]
    # Every variant a tuning run may pick (`mamba_ssd._Launch.variants`), each launch at its i-th in turn,
    # held to the gate as the derived configs are, wherever a launch has more than its derived one (the bf16
    # case's mamba_ssm A100 picks; offered the fp32 cases, they once passed no gate, row 10882): every one
    # pinned, the first among them, which sorts by its fields (`configs_by_kernel`), not as the heuristic's
    # (an A100 two-warp `ChunkState` pick sorted first at the seeded geometry, the default arm never taking
    # it).
    variants = configs_by_kernel(functools.partial(run, 0), inputs)
    if any(len(found) > 1 for found in variants.values()):
        forms += [pinned(dict(found[i] for found in variants.values() if len(found) > i))
                  for i in range(max(len(found) for found in variants.values()))]
    count = len(forms)
    assert_as_exact(jax.jit(lambda index, arrays: tuple(form(index, arrays) for form in forms)),
                    as_given(lambda *args: (reference(*args),) * count), draw,
                    f"mamba_ssm {case}, heads {CASES[case]}", seeds=seeds,
                    truth_fn=as_given(lambda *args: (truth(*args),) * count))


def the_template_is_as_exact_as_mamba_ssm():
    """The SSD on the recurrence template under the run's fast forms (`chunk_ssd` with the scan's selector
    named 'mosaic_gpu'), whose 16-bit numbers are mamba_ssm's (`chunk_forward.prepared`): every output and
    gradient on par with recorded mamba_ssm on its bf16 case's declared draws, mamba_ssm's own distance from
    float64 at the same inputs the bound (check 1), the truth Dew's float64 path as the port's test takes
    it. A GPU cell (tests/test_gpu_recurrence.py): interpreted, the template's training at the case's shape
    outlasts a test's budget. Its fp32 cases are the accurate forms' bar's
    (test_recurrence_template_stability)."""
    case = "bf16"
    stored = recording(SEEDED)
    stored.pop(PRECISION, None)
    seeds = declared_seeds(SEEDED)[case]
    shape, chunk, dtype, documents = seeded_case(case, stored)
    draw, reference, truth = indexed_recording(
        stored, case, seeds, inputs_of=lambda seed: mamba_ssd_draw(seed, shape, dtype, documents),
        truth_fn=jax.jit(lambda inputs: mamba_ssd_xla(inputs, chunk)))

    def run(index, arrays):
        del index
        with generation.chosen(ssd="mosaic_gpu"):
            return mamba_ssd_xla(arrays, chunk, dtype)

    # Dew's arm the gate's to compile, a GPU tier's prepare ahead of its run, beside the recording's
    # reference and truth as it gives them, which a prepare reads and never runs (row 8497; wrapped run as
    # given, the prepare ran the truth's program and the run compiled Dew's on its GPU).
    assert_as_exact(jax.jit(run), reference, draw, f"the template against mamba_ssm, {case}", seeds=seeds,
                    truth_fn=truth)


def receipt_shape(name: str) -> tuple[tuple[int, ...], int]:
    """An SSD receipt's shape (tools/benchmark_recurrence.py's `SHAPES[name]`, the one statement of a
    receipt's geometry) as `mamba_ssd_draw` takes it, `(rows, tokens, heads, head width, groups, state
    width)`, and its chunk."""
    shape = load("benchmark_recurrence").SHAPES[name]
    return ((shape.batch, shape.length, shape.value_heads, shape.value_width, shape.key_heads,
             shape.key_width), shape.chunk)


SSD_HEAD_AXES = {"x": 2, "dy": 2, "dt": 2, "a": 2, "A": 0, "D": 0, "dt_bias": 0, "h0": 1, "dfinal": 1, "y": 2,
                 "final": 1}
"""Each SSD draw's array's and each of `mamba_ssd_xla`'s outputs' heads axis; B's and C's groups are their
third."""


def one_group(arrays: dict, group) -> dict:
    """An SSD draw, or its outputs and gradients (`mamba_ssd_xla`'s), at group `group`'s heads and states
    alone (an int32 scalar, traced or not): the group's computation whole, every head of it reading only its
    group's B and C, so the call over the group alone gives them (heads a group's in order, `ssd_orbit`
    permuting heads within groups)."""
    heads = arrays["x"].shape[2] // arrays["B"].shape[2]
    taken = {name: jax.lax.dynamic_slice_in_dim(value, group * heads, heads, axis=SSD_HEAD_AXES[name])
             for name, value in arrays.items() if name in SSD_HEAD_AXES}
    groups = {name: jax.lax.dynamic_slice_in_dim(arrays[name], group, 1, axis=2) for name in ("B", "C")}
    return {**arrays, **taken, **groups}


def the_template_at_nemotron_h_30bs_widths_is_as_exact_natively_as_interpreted_on_an_a100():
    """BIBLE section 7's cutover check (row 13995; audit 2026-11-27 PT03): an A100's Nemotron-H 30B SSD
    training moved onto the template, its port cell retired (M-JS-271b-a100), so the template's native
    launches at the receipt's production widths and geometry (`receipt_shape`: one row of 4096 tokens, 64
    heads of 64, eight groups of 128-wide states, chunks of 128; bf16, no documents), its output, final state
    and every gradient at one group's heads (`one_group`, each draw's its seed's of the eight), on par with
    the same template interpreted at the A100's route on the host over that group alone
    (`generation.assumed("sm80", interpreted=True)` under the CPU's placement: on the GPU an interpreted
    assumption still issues native launches, `generation.backend` reading the placement; a head review) and
    run as given, outside the gate's GPU programs, from float64 (check 1, Dew's XLA path in float64 the
    truth), over eight draws; the host's lowering, once in its own context, launching no Mosaic GPU kernel.
    One group interpreted, the eighth of the receipt's heads: the whole call interpreted took 45.6 minutes of
    an A100's allocation for its 16.1 busy (M-JS-316e-a100, train 1521's review). A GPU cell
    (tests/test_gpu_recurrence.py, the native arm forcing the template): the interpreter cannot see a native
    compilation's defects."""
    shape, chunk = receipt_shape("nemotron-h-30b-ssd")
    host = jax.devices("cpu")[0]

    def native(arrays, group):
        with generation.chosen(ssd="mosaic_gpu"):
            return one_group(mamba_ssd_xla(arrays, chunk, jnp.bfloat16), group)

    # One compilation on the host, in the reference's own context at its first draw, every draw's after.
    hosted = jax.jit(lambda arrays: mamba_ssd_xla(arrays, chunk, jnp.bfloat16))
    compiled = []

    def interpreted(arrays, group):
        with _host_interpreted(host):
            placed = jax.device_put(one_group(arrays, group), host)
            if not compiled:
                lowered = hosted.lower(placed)
                # The reference's launches the interpreter's, none a Mosaic GPU kernel; the native arm forces
                # the template (`chosen`), the cell's `native` metadata classifying it for the GPU tier.
                assert not [call for call in kernel_calls(lowered, unrun=True) if call.kind == "mosaic_gpu"]
                compiled.append(lowered.compile())
            return compiled[0](placed)

    # The reference runs as it is given (`as_given`), on the host, outside the gate's GPU programs.
    def draw(seed: int):
        # Each draw's compared group its own, the seed's of the receipt's eight (train 1525's review).
        return mamba_ssd_draw(seed, shape, jnp.bfloat16, documents=False), np.int32(seed % shape[4])

    assert_as_exact(jax.jit(native), as_given(interpreted), draw,
                    "the template natively against interpreted at Nemotron-H 30B's widths, an A100", seeds=8,
                    truth_fn=jax.jit(lambda arrays, group: mamba_ssd_xla(one_group(arrays, group), chunk)))


@contextlib.contextmanager
def _host_interpreted(host):
    """The template interpreted at an A100's route under the host's placement, where its launches are the
    interpreter's (the A100 cutover cell's reference)."""
    with jax.default_device(host), generation.assumed("sm80", interpreted=True), \
            generation.chosen(ssd="mosaic_gpu"):
        yield


@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_a_packed_calls_skip_gradient_on_the_template_is_as_exact_as_on_mamba_ssms_port():
    """A bf16 SSD over packed documents on the recurrence template under the fast forms, its skip in the
    template's own walk (`recurrence_chunk._rated_scan`'s `fused`), interpreted at the interpreter's route:
    the skip's gradient on par with the port of mamba_ssm's kernels' (check 1; the portable math's sums it
    exactly). Summed over every laid row, it read the rows of chunks no sequence takes, which the walk never
    writes: not finite on every draw, natively on an H100 and interpreted (M-JS-63, jsf-ssdfin). Its eight
    draws (`SKIPPED_SEEDS`) two map tasks: in one, 127 s, past a group's 120, of which its traces, lowerings
    and compiles took 40 and its draws' interpreted runs the rest (jsf-timing3, row 12096)."""
    def skip_gradient(kernel):
        def run(arrays):
            with generation.chosen(ssd=kernel):
                return mamba_ssd_xla(arrays, 16, jnp.bfloat16)["D"]

        return formed("fast", run)

    def draw(seed):
        return (mamba_ssd_draw(seed, SKIPPED, jnp.bfloat16, documents=True),)

    def truth(arrays):
        # The portable math over the draw's own operands, uncast: float64 in the truth, where it sums the
        # skip's gradient exactly.
        with generation.chosen(ssd="xla"):
            return mamba_ssd_xla(arrays, 16)["D"]

    assert_as_exact(jax.jit(skip_gradient("mosaic_gpu")), jax.jit(skip_gradient("pallas")), draw,
                    "the packed skip's gradient on the template", seeds=SKIPPED_SEEDS,
                    truth_fn=jax.jit(truth))


RATED = (1, 512, 2, 80, 1, 128)
"""The rate site's rows, tokens, heads, head width, groups and state width: Nemotron-H 4B's widths (heads of
80, a state of 128) over two heads of one group and two of its chunks (`RATED_CHUNK`), across which the
template's 64-token chunks cross seven boundaries to the port's one."""
RATED_CHUNK = 256
"""Nemotron-H 4B's chunk (tools/benchmark_recurrence.py's `nemotron-h-4b-ssd`), the port's."""


@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_templates_ssd_training_at_the_4bs_widths_is_as_exact_as_the_ports(request):
    """Mamba-2's SSD training at Nemotron-H 4B's widths and chunk (`RATED`) on the recurrence template under
    the run's fast forms, interpreted on an A100's route (mma.sync's bundle at its facts): every output and
    gradient on par with the port of mamba_ssm's kernels' (check 1), the truth the portable math's in
    float64. Its boundaries at one bf16 limb, the rate's gradient `dA` lay 3.9 times the port's distance from
    float64 and 2.7 times at twelve heads of a group, 1.74 to 1.96 times natively on an A100 at T1024 to 4096
    (M-JS-300c), every other leaf on par; in two limbs 0.003 times (`mainloop.Call.limbed`, row 7877). Its
    declared draws (`seeds_for` on armada, paired) its mark's, eight as map tasks of four and a judge, the
    redraw its second stage's tasks where the first leaves a leaf unresolved: in one process the site took
    144 s, past a group's 120 (train 1520's CI, row 14234)."""
    def on(kernel):
        def run(arrays):
            with generation.chosen(ssd=kernel):
                return mamba_ssd_xla(arrays, RATED_CHUNK, jnp.bfloat16)

        return formed("fast", run)

    def draw(seed):
        return (mamba_ssd_draw(seed, RATED, jnp.bfloat16, documents=False),)

    def truth(arrays):
        with generation.chosen(ssd="xla"):
            return mamba_ssd_xla(arrays, RATED_CHUNK)

    with on_route("sm80"):
        assert_as_exact(jax.jit(on("mosaic_gpu")), jax.jit(on("pallas")), draw,
                        "Nemotron-H 4B's SSD training on the template", seeds=marked_seeds(request),
                        truth_fn=jax.jit(truth))


def test_the_grouped_ssd_read_is_the_default_of_its_timed_form_alone():
    """GH200 30B's grouped dB/dC read (`template._rate_schedule`) is the default of the form its timing
    qualified alone: 128-token chunks, a skip and a bf16 output on a GH200 (row 15308); each neighbour, a
    64-token chunk, no skip, an fp32 output or an A100, keeps entered alone."""
    import types

    from dew.nn.kernels.templates.recurrence import template

    shape = jax.ShapeDtypeStruct
    q = shape((1, 4096, 8, 128), jnp.bfloat16)
    v = shape((1, 4096, 64, 64), jnp.bfloat16)
    g = shape((1, 4096, 64), jnp.float32)
    gh200, a100 = (types.SimpleNamespace(device_kind=kind)
                   for kind in ('NVIDIA GH200 480GB', 'NVIDIA A100-SXM4-40GB'))

    def schedule(target, chunk=128, skip=True, wide=False):
        bound = template.MOSAIC.bind(q, q, v, g, g, None, None, delta=False, rounded=True, scale=1.0,
                                     skip=shape((64,), jnp.float32) if skip else None, wide=wide)
        return template._rate_schedule(bound, target, training=True, chunk=chunk)

    assert schedule(gh200) == ('entered', True)
    for neighbour in (schedule(gh200, chunk=64), schedule(gh200, skip=False), schedule(gh200, wide=True),
                      schedule(a100)):
        assert neighbour == ('entered', False), neighbour


@pytest.mark.parametrize('form', ['grouped-dB-dC', 'fused-score'])
def test_a_readout_apart_from_its_own_write_has_no_diagonal_gradient_on_a_measured_read(form):
    """A readout apart from its token's own write (`apart`, Mamba-3's) on the reads its measured cells take,
    the grouped SSD dB/dC and the fused Lightning score gradient, both of which keep the scores' diagonal: a
    write at token 0 and token 64, each a unit key and value, read at 64 by a unit query, reads the first
    alone, so the query's gradient there is 1 and the token's own key's 0, as the readout reads it, where a
    kept diagonal makes them 2 and 1 (row 15195)."""
    from dew.nn.kernels.templates.recurrence import mainloop, template

    grouped = form == 'grouped-dB-dC'
    heads = 2 if grouped else 1
    x = jnp.zeros((1, 128, 1, 64), jnp.bfloat16)
    k = x.at[0, (0, 64), 0, 0].set(1.)
    v = jnp.repeat(x.at[0, (0, 64), 0, 0].set(1.), heads, axis=2)
    q = x.at[0, 64, 0, 0].set(1.)
    beta = jnp.ones(v.shape[:-1], jnp.float32)
    g = jnp.zeros_like(beta)
    tiles = (mainloop.Tiles(16, 1, chunk=64, rate_boundary='entered', grouped_read=True) if grouped
             else mainloop.Tiles(16, 1, chunk=64, local_scores=True))

    def read(q, k):
        out = template.mosaic_rule(q, k, v, g, beta, rounded=True, delta=False, scale=1., apart=1,
                                   tiles=tiles, decayed=grouped, unit_write=not grouped)[0]
        return out[0, 64, 0, 0].astype(jnp.float32)

    with on_route('sm80'):
        out, (dq, dk) = jax.jit(jax.value_and_grad(read, argnums=(0, 1)))(q, k)
    np.testing.assert_array_equal(out, 1.)
    np.testing.assert_array_equal(dq[0, 64, 0, 0], 1.)
    np.testing.assert_array_equal(dk[0, (0, 64), 0, 0], [1., 0.])


@pytest.mark.parametrize('grouped', [False, True], ids=['local', 'grouped-dB-dC'])
def test_entered_only_ssd_keeps_the_low_state_limb_for_dA(grouped):
    """A BF16-midpoint checkpoint has a distinguishable rate derivative in its next chunk."""
    from test_recurrence_chunk import on_route

    from dew.nn.kernels.templates.recurrence import mainloop, template

    x = jnp.zeros((1, 128, 1, 64), jnp.bfloat16)
    k = x.at[0, 0, 0, 0].set(1.).at[0, 1, 0, 0].set(2. ** -8)
    v = jnp.repeat(x.at[0, :2, 0, 0].set(1.), 2, axis=2)
    q = x.at[0, 64, 0, 0].set(1.)
    beta = jnp.ones(v.shape[:-1], jnp.float32)
    def read(mode, g):
        tiles = mainloop.Tiles(16, 1, chunk=64, rate_boundary=mode,
                               grouped_read=grouped and mode == 'entered')
        return template.mosaic_rule(q, k, v, g, beta, rounded=True, delta=False, scale=1.,
                                    tiles=tiles)[0][0, 64, 0, 0].astype(jnp.float32)

    with on_route('sm80'):
        def run(mode):
            return jax.jit(jax.value_and_grad(functools.partial(read, mode)))(jnp.zeros_like(beta))
        normal, expected = run('both')
        out, rate = run('entered')
    np.testing.assert_array_equal(expected[0, 64, 0], 1. + 2. ** -8)
    np.testing.assert_array_equal(out, normal)
    np.testing.assert_array_equal(rate, expected)


def test_the_port_takes_widths_padded_to_powers_of_two():
    """A scan whose head and state widths are no powers of two (Nemotron-H 4B's 80-wide heads) runs on the
    port over its operands padded with zero columns (`recurrence_chunk._rated_scan`): its output, final
    state and every operand's gradient the port's over the padded operands, cut back, bit for bit."""
    (x, dt, A, B, C, D, h0), starts = scan_operands(2, 40, 4, 20, 2, 24, documents=True)
    keys = jax.random.split(jax.random.key(3))
    dy, dfinal = jax.random.normal(keys[0], x.shape), jax.random.normal(keys[1], h0.shape)

    def padded(t, *widths):
        """`t` padded with zero columns on its last axes to `widths`."""
        ends = [(0, wide - size) for wide, size in zip(widths, t.shape[-len(widths):], strict=True)]
        return jnp.pad(t, [(0, 0)] * (t.ndim - len(widths)) + ends)

    with row_names_port("ssd", "pallas"):
        got = jax.jit(through(16, starts, dy, dfinal))(x, dt, A, B, C, D, h0)
    wide = (padded(x, 32), dt, A, padded(B, 32), padded(C, 32), D, padded(h0, 32, 32))
    with row_names_port("ssd", "pallas"):
        want = jax.jit(through(16, starts, padded(dy, 32), padded(dfinal, 32, 32)))(*wide)
    cut = {"y": (..., slice(20)), "final": (..., slice(20), slice(24)), "x": (..., slice(20)),
           "B": (..., slice(24)), "C": (..., slice(24)), "h0": (..., slice(20), slice(24))}
    for name, value in got.items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(want[name][cut.get(name, ...)]),
                                      err_msg=name)


LAYER_SEEDS = {"float32": 256, "bfloat16": 32}
"""The layer site's declared draws in each dtype (`seeds_for`, paired: the port and the XLA scan read
the same rounded projections, so their upstream rounding is shared)."""


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_a_mamba2_layer_on_the_port_matches_it_on_xla(dtype):
    """The layer on the port, packed documents and all, hands the scan its compute dtype: over drawn
    inputs and cotangents, its output and every parameter's and input's gradient on par with the XLA
    scan's, both from the layer's float64 run (check 1). An fp32 layer's interpreted alone: natively the port
    takes mamba_ssm's own fp32 products, one TF32 (`fla_gdn._dot`), where the XLA scan's are IEEE's, 1929
    times its distance from float64 on an A100 at main and at every head since (row 11771, M-JS-200), a bar
    the port does not claim; the GPU tier holds it to mamba_ssm's own instead ([SSD port])."""
    if dtype == jnp.float32 and not INTERPRETED:
        pytest.skip("an fp32 layer's port and XLA scan share IEEE products interpreted alone")
    layer = Mamba2(emb_features=64, num_heads=4, head_dim=16, state_size=16, n_groups=2, chunk_size=32,
                   dtype=dtype)
    params = layer.init(jax.random.key(5), jnp.zeros((2, 72, 64), dtype))
    segments = jnp.asarray(np.repeat([[1, 2, 3]], [30, 2, 40], axis=1).repeat(2, axis=0), jnp.int32)
    metadata = AttentionMetadata(coordinates=coordinates(segments=segments))

    def forward(layer):
        return with_gradients(lambda params, x: jnp.asarray(layer.apply(params, x, MixerCall(metadata))))

    def on(*, port):
        def run(params, x, cotangent):
            with row_names_port("ssd", "pallas", port=port):
                return forward(layer)(params, x, cotangent)
        return without_ynn(run)

    ported, xla = on(port=True), on(port=False)

    wide = jax.jit(forward(layer.clone(dtype=jnp.float64)))

    @as_given
    def truth(params, x, cotangent):
        with jax.enable_x64(new_val=True), row_names_port("ssd", "pallas", port=False):
            return wide(*widened((params, x, cotangent)))

    def draw(seed):
        inputs, cotangent = jax.random.split(jax.random.key(seed))
        return (params, jax.random.normal(inputs, (2, 72, 64)).astype(dtype),
                jax.random.normal(cotangent, (2, 72, 64)).astype(dtype))

    assert ported(*draw(0))[0].dtype == xla(*draw(0))[0].dtype == dtype
    assert_as_exact(ported, xla, draw, f"Mamba-2 layer on the port, {jnp.dtype(dtype).name}",
                    seeds=LAYER_SEEDS[jnp.dtype(dtype).name], truth_fn=truth)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axis, split", [("data", (0,)), ("tensor", (2,))])
def test_the_port_keeps_the_kernel_contract_on_a_mesh(axis, split):
    """`chunk_ssd` on the port over rows split two ways, or heads split two ways with the groups they
    read, runs per shard (`assert_runs_per_shard`): its output, final state and gradients on par with
    one device's over the site's draws, and no operand moved between devices."""
    from jax.sharding import Mesh, PartitionSpec

    operands, starts = scan_operands(*SHARDED, documents=True)
    # The cotangents' key is one no draw's seed reaches: `scan_operands` draws a seed's x from its own
    # key, so a cotangent keyed by a small seed equals that seed's x, and its dD = sum dy * x is that
    # draw's alone, an outlier the comparison cannot resolve.
    keys = jax.random.split(jax.random.fold_in(jax.random.key(0), 1 << 20))
    dy = jax.random.normal(keys[0], operands[0].shape)
    dfinal = jax.random.normal(keys[1], operands[6].shape)
    run = through(32, starts, dy, dfinal)

    def draw(seed):
        return scan_operands(*SHARDED, documents=True, seed=seed)[0]

    # One float64 program for every seed's truth: the scan's reference math, the one float64 operands take.
    exact = jax.jit(through(32, starts, *widened((dy, dfinal))))

    def spec(rank: int, axes: tuple[int, ...]):
        return PartitionSpec(*(axis if dim in axes else None for dim in range(rank)))

    heads = (2,) if 2 in split else ()
    rows = (0,) if 0 in split else ()
    specs = [spec(4, rows + heads), spec(3, rows + heads), spec(1, (0,) if heads else ()),
             spec(4, rows + heads), spec(4, rows + heads), spec(1, (0,) if heads else ()),
             spec(4, rows + ((1,) if heads else ()))]
    mesh = Mesh(np.asarray(jax.devices()[:2]), (axis,))

    def ported(*operands):
        # The port entered inside the arm, under check 1's own scope (`summed_as_run`), which would hand
        # an fp32 call on to XLA (`row_names_port`).
        with row_names_port("ssd", "pallas"):
            return run(*operands)

    assert_runs_per_shard(ported, draw, specs, mesh, f"ssd split over {axis}", seeds=SHARDED_SEEDS,
                          truth_fn=exact)


def test_each_mamba_ssm_stability_site_draws_and_runs_its_leaves():
    """Every rated-scan stability site (tests/mamba_sites.py, row 6781) draws host arrays of mamba_ssm's
    operands and runs Dew's portable rule to its leaves: the output and final memory, and a gradient's
    site every operand's gradient, each the shape of what it differentiates: what
    tools/mamba_stability_reference.py records against, held on a CPU ahead of a GPU's session."""
    import mamba_sites
    from test_recurrence_chunk import chunk_on
    from test_recurrence_stability import SITES

    for name, site in mamba_sites.sites().items():
        arrays = site.arrays(0)
        found = mamba_sites.ruled(functools.partial(chunk_on, "xla", SITES["rated"]), arrays, site.leaves)
        assert tuple(found) == site.leaves, name
        for leaf in site.leaves[2:]:
            assert found[leaf].shape == arrays[leaf.removeprefix("d_")].shape, (name, leaf)


def test_the_recorders_import_path_takes_the_ssd_support(tmp_path):
    """The mamba_ssm recorders' import path, `PYTHONPATH=src:tests:tools` from outside the repository
    (tools/mamba_stability_reference.py's and tools/matrix_reference.py's), imports the SSD's support
    module, its reference worker loaded by path (`tool_support.load`), where its package import of `tools`
    found no package of that name on the path (train 1523's review)."""
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(str(root / part) for part in ("src", "tests",
                                                                                             "tools"))}
    subprocess.run([sys.executable, "-c", "import ssd_support"], env=environment, cwd=tmp_path, check=True)
