"""Mamba's selective scan on the recurrence template (`templates.recurrence.selective`): its output and every
input's gradient on par from float64 with its reference's (`held_to`, check 1): the portable scan's
(`dew.nn.mixers.mamba.selective_scan`) interpreted, whose arithmetic the interpreted template's is, and on a
GPU mamba_ssm's own, which the template ports; one row and packed documents, interpreted off a GPU over two
channel blocks (a block's view of a wider row strided in global memory), and at Falcon Mamba 7B's widths on
a GPU (`tests/test_gpu_recurrence.py`);
and a Mamba layer through its selector under the template's choice (`recurrence_chunk.SELECTIVE`) on par
with the layer's portable scan, at the mixer's own dtypes (its scan in fp32), with packed documents and
with a held state."""


import contextlib
import dataclasses
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tier_wire
from generation_support import COMPILES_ON_CPU, here, interprets, lowers
from map_judge import marked_seeds
from reference_error import (
    FEWEST_SEEDS,
    ahead_arm,
    as_given,
    assert_as_exact,
    declared_seeds,
    indexed_recording,
    recording,
    run_to_run,
    with_gradients,
)
from selective_support import (
    RATES_PAST_THE_RANGE,
    mamba_selective_side,
    rate_past_the_range,
    selective_draw,
    selective_xla,
    stepwise,
)
from test_recurrence_chunk import ROUTES, against_the_portable_math, on_route
from upstream_support import upstream_arm

from dew.batch import coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.kernels import generation, recurrence_algebra, recurrence_chunk, targets
from dew.nn.kernels.chunked_launch import Forked
from dew.nn.kernels.templates import bundles, mosaic_sm90, report
from dew.nn.kernels.templates.recurrence import selective
from dew.nn.mixers.mamba import Mamba, selective_scan as portable
from dew.parity import MOST_SEEDS
from dew.parity_stages import REDRAW

pytestmark = pytest.mark.kernel


INTERPRETED = interprets()
"""The template interprets off a GPU, by the wgmma bundle, whose rings and barriers the interpreter models;
a GPU tier part's prepare states it as the node's GPU runs it (`generation_support.interprets`)."""


SHAPES = {"interpreted": (1, 70, 256, 16), "planned": (1, 512, 128, 4),
          "falcon-mamba-7b": (2, 2048, 8192, 16)}
"""Each case's rows, tokens, channels and states: a ragged chunk over two channel blocks, a channel block of
512 tokens whose backward blocks the tuner's token counts set apart (`PLANNED_VARIANTS`) at four states, the
fewest whose rows the forward's bulk copies take whole (a variant's tiles set which thread and block take a
token, never a state), and Falcon Mamba 7B's widths."""


ATOMIC = "the selective scan's B and C gradients sum by atomic adds (4448)"
"""Why the template's arms vary run to run on a GPU (`reference_error.run_to_run`): its backward adds B's and
C's gradients atomically by default, each run within check 1 (row 4448's declared contract: a fixed order
2 to 2.2 times the step), and in their programs' order where a run asks its reductions ordered."""


def draw(dtype, seed: int, rows: int, length: int, channels: int, states: int, packed: bool):
    """A draw's inputs, their outputs' cotangents last, host arrays (NumPy's: a GPU tier part's prepare
    computes nothing on its compile-only device, where JAX's draws raised before a site, rows 8242-10588):
    steps after a softplus, decays `-exp(N(0, 1/4))`, input and readout gates normal, `x`, `dt`, `B`, `C` and
    the cotangents in `dtype`, documents starting at a third and two thirds of each row where `packed`."""
    rng = np.random.default_rng([4448, seed])

    def normal(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    x = normal(rows, length, channels).astype(dtype)
    dt = np.logaddexp(0.0, normal(rows, length, channels) - 3.0).astype(dtype)
    a = -np.exp(0.5 * normal(channels, states))
    b, c = (normal(rows, length, states).astype(dtype) for _ in range(2))
    skip = normal(channels)
    starts = None
    if packed:
        starts = np.zeros((rows, length), bool)
        starts[:, (0, length // 3, 2 * length // 3)] = True
    dy = normal(rows, length, channels).astype(dtype)
    return (x, dt, a, b, c, skip), starts, dy


REGIMES = ("decays near zero", "a document at every chunk")
"""The regimes the template's backward fixes were measured in (`selective.PARTIALS`, its pairwise sums):
steps of softplus(N(3, 1)), so each channel's state decays to near zero within a few tokens; and a document
starting at every chunk's first token, so every chunk's carried gradient is cut."""


def regime_draw(regime: str, dtype, seed: int, rows: int, length: int, channels: int, states: int):
    """`draw`'s inputs in `regime` (`REGIMES`), with their documents' starts."""
    (x, dt, a, b, c, skip), _, dy = draw(dtype, seed, rows, length, channels, states, packed=False)
    starts = None
    if regime == "decays near zero":
        stepped = np.random.default_rng([4448, seed, 1]).standard_normal(dt.shape).astype(np.float32)
        dt = np.logaddexp(0.0, stepped + 3.0).astype(dtype)
    else:
        starts = np.zeros((rows, length), bool)
        starts[:, ::selective.CHUNK] = True
    return (x, dt, a, b, c, skip), starts, dy


def scanned(fn, starts):
    """`fn`'s output alone, its documents' starts `starts`."""
    return lambda *inputs: fn(*inputs, starts=starts)[0]


def held_to(portable_arm, draws, starts, label: str, template_arm):
    """A site's reference (check 1) and the draw its check takes, `(reference, draw)`: on a GPU mamba_ssm's
    own selective scan run live (`mamba_selective_side`,
    a packed row's documents each a call from a zero state), the upstream the template ports, whose decay is
    `exp2f` under `--use_fast_math`, the hardware's `ex2.approx`, as an unforked call's decay lowers there
    (`selective.Scan.approx_math`, row 14282); the template's distance from float64 against the portable
    scan's reported beside the verdict, judged by nothing (testing.md, a port held to its upstream), in its
    run alone, as a GPU tier's prepare runs no program (`against_the_portable_math`). Off a GPU the portable
    scan: a lane is held to the tightest reference its own arithmetic can meet, and the interpreted
    template's `exp` is the portable scan's own; there `draws` itself, on a GPU `draws` through the live
    arm (`upstream_support.upstream_arm`)."""
    if INTERPRETED:
        return portable_arm, draws
    if not tier_wire.preparing() and (distance := against_the_portable_math(
            label, template_arm, portable_arm, draws, portable_arm, FEWEST_SEEDS)) is not None:
        print(f"{label}: its distance from float64 against the portable scan's (reported, not judged): "
              f"{distance}", flush=True)
    return upstream_arm(lambda drawn: mamba_selective_side(drawn, starts), draws, (1 + REDRAW) * FEWEST_SEEDS,
                        most=8 * MOST_SEEDS, keyed=lambda *args: args[:-1])


@pytest.mark.parametrize("case", RATES_PAST_THE_RANGE)
def test_a_rate_past_float32s_range_scans_as_the_recurrence_interpreted(case):
    """The template's output, final state and every input's gradient at a rate whose `A log2(e)` passes
    float32's range over a ragged chunk (`selective_support.rate_past_the_range`, both vanishing decays and
    `e^-3` decays at the least normal `dt = 2^-126`) on par from float64 with the recurrence a token at a
    time (`selective_support.stepwise`, check 1; rows 8491, 8722). At `dt = 2^-126` every term of `dx` lies
    within the backward's headroom of fp32's least normal, the fast form's edge (`selective.backward`, row
    15543), which the accurate forms' portable scan holds (test_mamba's rate past the range): there `dx` is
    left out of the judged leaves, and still finite."""
    template = jax.jit(with_gradients(taken_scan(jnp.float32)))
    exact = jax.jit(with_gradients(stepwise))

    def judged(fn):
        def within_the_edge(*arguments):
            out, _, *rest = fn(*arguments)
            return out, *rest

        return within_the_edge if case == "a decay of e^-3" else fn

    assert_as_exact(judged(template), judged(exact), functools.partial(rate_past_the_range, case),
                    f"the selective template at a rate past float32's range, {case}", seeds=FEWEST_SEEDS,
                    truth_fn=judged(exact))
    if case == "a decay of e^-3":
        _, dx, *_ = template(*rate_past_the_range(case, 0))
        assert np.all(np.isfinite(dx)), dx


LARGE_INPUTS = ("normal step", "zero step", "skip cancelling", "subnormal skip cancelling",
                "decaying skip cancelling")
"""The large-input gates' cases (`large_input_gates_keep_dx_finite`), each its draws' own stream."""


def large_input_gates_keep_dx_finite(case: str, seeds: int):
    """Large `B` across four states on a selector-supported shape (`length=32`, `states=4`) through the
    public `recurrence_chunk.selective_scan` route (`mosaic_gpu`) with normal (`2^-4`), zero (`0.0`),
    skip-cancelling (`dt = 1`, `D = -2^127`, `A = 0` or `-3`) or small skip-cancelling (`dt = 2^-110`,
    `D = -2^-10`, `B = (2^100, 2^71)`) steps: its output, final state and every input's gradient on par from
    float64 with an independent range-safe reference over `seeds` draws (check 1; rows 8722, 9072, 9089).
    A subnormal step's normal terms are held
    natively (`the_channel_walks_backward_holds_fp32s_range`), where an interpreter flushing subnormal
    operands takes them as zero (row 15543)."""
    def draw(seed):
        rng = np.random.default_rng([8722, seed, LARGE_INPUTS.index(case)])
        length, channels, states = 32, 128, 4
        x = np.zeros((1, length, channels), np.float32)
        a = np.full((channels, states), -3.0 if case == "decaying skip cancelling" else 0.0, np.float32)
        scale = rng.uniform(0.5, 1.0, (1, length, 2)).astype(np.float32)
        b = np.zeros((1, length, states), np.float32)
        b[:, :, :2] = (2.0 ** 127) * scale
        c = np.zeros((1, length, states), np.float32)
        c[:, :, :2] = 1.0
        entering = np.zeros((1, channels, states), np.float32)
        if case == "normal step":
            dt = np.full((1, length, channels), 2.0 ** -4, np.float32)
            skip = np.zeros((channels,), np.float32)
        elif case == "zero step":
            dt = np.zeros((1, length, channels), np.float32)
            skip = np.zeros((channels,), np.float32)
        elif case in ("skip cancelling", "decaying skip cancelling"):
            factor = np.float32(rng.uniform(0.5, 1.0))
            dt = np.ones((1, length, channels), np.float32)
            skip = np.full((channels,), -(2.0 ** 127) * factor, np.float32)
            b[:, :, :2] = (2.0 ** 127) * factor
        else:
            factor = np.float32(rng.uniform(0.5, 1.0))
            dt = np.full((1, length, channels), 2.0 ** -110, np.float32)
            skip = np.full((channels,), -(2.0 ** -10) * factor, np.float32)
            b[:, :, 0] = (2.0 ** 100) * factor
            b[:, :, 1] = (2.0 ** 71) * factor
        dy = np.zeros((1, length, channels), np.float32)
        dy[:, -1, :] = 1.0
        dfinal = np.zeros((1, channels, states), np.float32)
        return (jnp.asarray(x), jnp.asarray(dt), jnp.asarray(a), jnp.asarray(b), jnp.asarray(c),
                jnp.asarray(skip), jnp.asarray(entering), (jnp.asarray(dy), jnp.asarray(dfinal)))

    def routed(*operands):
        with generation.chosen(selective_scan="mosaic_gpu"):
            return recurrence_chunk.selective_scan(*operands, None, portable=portable)

    exact = jax.jit(with_gradients(stepwise))

    def range_safe(*operands):
        with jax.enable_x64(new_val=True):
            out = exact(*jax.tree.map(lambda arr: arr.astype(jnp.float64), operands))
        return jax.tree.map(lambda arr: arr.astype(jnp.float32), out)
    reference = range_safe if case == "subnormal skip cancelling" else exact
    assert_as_exact(jax.jit(with_gradients(routed)), reference, draw,
                    f"the selective template at large B, {case}", seeds=seeds, truth_fn=exact)


@pytest.mark.parametrize("case", LARGE_INPUTS[:-1])
def test_large_input_gates_with_normal_or_zero_steps_keep_dx_finite_interpreted(case):
    """`large_input_gates_keep_dx_finite` over check 1's fewest draws."""
    large_input_gates_keep_dx_finite(case, FEWEST_SEEDS)


@pytest.mark.check1_shards(seeds=192, per_task=48)
def test_a_decaying_skip_cancelling_large_input_keeps_dx_finite_interpreted(request):
    """`large_input_gates_keep_dx_finite` with `A = -3` decaying the skip-cancelling state, over the draws its
    mark declares (`map_judge.marked_seeds`): at 40 its ratio's interval was wider than check 1 resolves on a
    GH200 and an A100, at 192 green on a GH200 (rows 10579, 10701), in map tasks of 48 (whole, it exceeds
    a task's budget, row 13748)."""
    large_input_gates_keep_dx_finite("decaying skip cancelling", marked_seeds(request))


def taken_scan(dtype, **options):
    """The template's scan with `options` at the bundle it takes here (`Selective._fwd`'s): the interpreted
    target's off a GPU, interpreted, the device's on one (a GPU tier part's prepare the node's,
    `generation_support.here`), so no launch runs a family the host's multiprocessor does not (an A100
    interpreting wgmma's raised its consumers' registers past what it takes, the promotion tier's row 5413).
    An arm stated by the bundle's generation and dtype, the family built where it runs: a family object has
    no form an identity can state (`dew._stated`), and an arm closing over one ran unprepared on a GPU tier
    (rows 8491, 8722's 'its dew arm has no statement of what it computes')."""
    taken = generation.interpreted_target().generation if INTERPRETED else here()

    def scan(*operands, **given):
        return selective.selective_scan(*operands, family=bundles.of(taken, dtype), interpret=INTERPRETED,
                                        **options, **given)

    return scan


def the_template_is_as_exact_as_its_reference(case: str, packed: bool, dtype=jnp.bfloat16,
                                              tiles: selective.Tiles | None = None):
    """`case`'s output and every input's gradient through the template, at `tiles` where given (else the
    device's plan), on par from float64 with its reference's (`held_to`: mamba_ssm's on a GPU, the portable
    scan's interpreted), over check 1's fewest draws."""
    shape = SHAPES[case]
    planned = ({} if tiles is None else {"chunk": tiles.chunk, "plan": (tiles.positions, tiles.resident),
                                         "blocked": tiles.blocked, "affine": tiles.affine})
    template = taken_scan(dtype, **planned)

    def draws(seed):
        inputs, _, dy = draw(dtype, seed, *shape, packed)
        return (*inputs, dy)

    starts = draw(dtype, 0, *shape, packed)[1]
    label = f"the selective template, {case}{', packed' if packed else ''}"
    templated = jax.jit(with_gradients(scanned(template, starts)))
    reference, drawn = held_to(jax.jit(with_gradients(scanned(portable, starts))), draws, starts, label,
                               templated)
    assert_as_exact(run_to_run(templated, ATOMIC), reference, drawn, label, seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(with_gradients(scanned(portable, starts))))


FORKED = {
    "shared and chained": (((0, 25, 46), (0, 10, 48)), ((1, 2, 2), (1, 2, 3)), ((1, 0, 0), (1, 2, 0)), 2),
    "a slot a given state": (((0, 30, 50), (0, 20, 44)), ((1, 2, 2), (1, 0, 2)), ((1, 0, 0), (1, 0, 0)), 1)}
"""The interpreted shape's forked calls (`Chunk.loads`) as plain int tuples `(firsts, loads, stores, held)`
so no device-bound JAX array lives in a GPU check-1 arm's closure across CPU prepare and GPU run (row 15041):
two rows of three documents from one given state each, laid from chunks' edges."""
FORKED_SEEDS = {"shared and chained": 8, "a slot a given state": 16}
"""Each forked call's declared check-1 draws, sized by `seeds_for` (DEW_CHECK1_QUALIFY: 8 and 16; the
slot's given state at 8 was too few to resolve its interval)."""


def _forked(layout: str) -> Forked:
    """Materialize `FORKED[layout]` inside a traced call (`_forked_arms`, compile tests)."""
    firsts, loads, stores, held = FORKED[layout]
    return Forked(jnp.asarray(firsts, jnp.int32), jnp.asarray(loads, jnp.int32),
                  jnp.asarray(stores, jnp.int32), None, held)


def _forked_arms(layout: str, dtype):
    """Return `(template_arm, reference_arm)` for `FORKED[layout]`, closing over no JAX arrays so `arm_role`
    names the same program on CPU prepare and GPU run (row 15041)."""
    taken = generation.interpreted_target().generation if INTERPRETED else here()

    def template(*operands):
        return selective.selective_scan(*operands, family=bundles.of(taken, dtype), interpret=INTERPRETED,
                                        forked=_forked(layout))

    def reference(*operands):
        return portable(*operands, chunk_size=selective.CHUNK, forked=_forked(layout))

    return jax.jit(with_gradients(template)), jax.jit(with_gradients(reference))


def the_template_is_as_exact_over_a_forked_call(layout: str, dtype=jnp.bfloat16, channels: int | None = None,
                                                states: int | None = None):
    """`FORKED[layout]` through the template (`selective_scan`'s `forked`): its output, the row's last state
    and every input's gradient, its given states' included, on par from float64 with the portable scan's
    forked path (`dew.nn.mixers.mamba.selective_scan`'s), over check 1's fewest draws (row 5288), its
    `channels` and `states` the interpreted shape's where None."""
    _, length, shaped, held_states = SHAPES["interpreted"]
    channels = shaped if channels is None else channels
    states = held_states if states is None else states
    rows = len(FORKED[layout][0])
    template, reference = _forked_arms(layout, dtype)

    def draws(seed):
        inputs, _, dy = draw(dtype, seed, rows, length, channels, states, packed=False)
        rng = np.random.default_rng([4448, seed, 9])
        given = (0.3 * rng.standard_normal((rows, 1, channels, states))).astype(np.float32)
        # The row's last state's cotangent beside the output's, so the backward's final reaches its slots:
        # fp32, the state's own dtype (the scans hold it so whatever the operands').
        dfinal = rng.standard_normal((rows, channels, states)).astype(np.float32)
        return (*inputs, given, (dy, dfinal))

    suffix = "".join(f", {n} {what}" for n, full, what in ((channels, shaped, "channels"),
                                                          (states, held_states, "states")) if n != full)
    assert_as_exact(template, reference, draws,
                    f"the selective template, a forked call, {layout}{suffix}", seeds=FORKED_SEEDS[layout],
                    truth_fn=reference)


@pytest.mark.parametrize("layout", [
    pytest.param("shared and chained", id="shared-and-chained",
                 marks=pytest.mark.check1_shards(seeds=8, per_task=4)),
    pytest.param("a slot a given state", id="a-slot-a-given-state",
                 marks=pytest.mark.check1_shards(seeds=16, per_task=4))])
def test_the_template_is_as_exact_over_a_forked_call_interpreted(layout):
    """`the_template_is_as_exact_over_a_forked_call` off a GPU, over one forward program's block of 128
    channels: its backward interprets a program a row's channel, and at the shape's 256 a draw took 621 s
    of a CI task (row 6294), 99 s on an idle host against 50 at 128. A forked slot's reads and stores take
    the program's columns as its other operands do, which the unforked sites hold over two blocks; the GPU
    flow runs it at 256 (tests/test_gpu_recurrence.py). Its four states each a thread's own loop step, as
    sixteen are, the slots' reads and stores of every state the same code (a state loop the interpreter
    walked a callback an access, 229 of the cell's 379 cold CPU-s at sixteen, a CPU profile); the
    GPU flow runs sixteen."""
    the_template_is_as_exact_over_a_forked_call(layout, channels=128, states=4)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_template_is_as_exact_as_its_reference_interpreted(route):
    """`the_template_is_as_exact_as_its_reference` over one row, on the route's bundle (`on_route`)."""
    with on_route(route):
        the_template_is_as_exact_as_its_reference("interpreted", packed=False)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_template_is_as_exact_as_its_reference_over_packed_documents_interpreted(route):
    """`the_template_is_as_exact_as_its_reference` over packed documents, on the route's bundle
    (`on_route`)."""
    with on_route(route):
        the_template_is_as_exact_as_its_reference("interpreted", packed=True)


STEPPED = {"walk": None, "split": selective.Tiles(selective.CHUNK, 8, 3, blocked=True, affine=True)}
"""The forwards a stepped call takes (`selective.Scan.stepped`): the channel walk, and the split float2 scan
over token blocks with its blocked backward."""


def stepped_draw(seed: int, packed: bool, shape: tuple = SHAPES["interpreted"]):
    """`draw`'s inputs with the step's bf16 pre-activation and its fp32 bias `[D]` in the step's place, last
    among them (`algebra.selective_step`), at `shape` (rows, tokens, channels, states; the interpreted
    shape's by default): steps about softplus(N(-3, 1))."""
    (x, _, a, b, c, skip), starts, dy = draw(jnp.bfloat16, seed, *shape, packed)
    rng = np.random.default_rng([15339, seed])
    pre = rng.standard_normal(x.shape).astype(np.float32).astype(jnp.bfloat16)
    bias = (rng.standard_normal(x.shape[-1]) - 3.0).astype(np.float32)
    return (x, pre, a, b, c, skip, bias), starts, dy


@pytest.mark.parametrize("forward", list(STEPPED))
@pytest.mark.parametrize("packed", [False, True], ids=["one row", "packed"])
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_a_stepped_call_is_as_exact_as_the_step_formed_before_it_interpreted(forward, packed):
    """The template given the step's pre-activation and its bias (`selective_scan`'s `dt_bias`), its walks
    forming the step as they read it (`Scan.stepped`, mamba_ssm's `delta_bias` with `delta_softplus`): its
    output and every input's gradient, the pre-activation's and the bias's included, on par from float64 with
    the portable scan's of the step formed before it (`algebra.selective_step`, check 1), on each forward it
    takes (`STEPPED`), over one row and packed documents (row 15339)."""
    tiles = STEPPED[forward]
    planned = ({} if tiles is None else {"chunk": tiles.chunk, "plan": (tiles.positions, tiles.resident),
                                         "blocked": tiles.blocked, "affine": tiles.affine})
    template = taken_scan(jnp.bfloat16, **planned)
    starts = stepped_draw(0, packed)[1]

    def stepped(x, pre, a, b, c, skip, bias):
        return template(x, pre, a, b, c, skip, starts=starts, dt_bias=bias)[0]

    def formed(x, pre, a, b, c, skip, bias):
        return portable(x, recurrence_algebra.selective_step(pre, bias), a, b, c, skip, starts=starts)[0]

    def draws(seed):
        inputs, _, dy = stepped_draw(seed, packed)
        return (*inputs, dy)

    reference = jax.jit(with_gradients(formed))
    assert_as_exact(run_to_run(jax.jit(with_gradients(stepped)), ATOMIC), reference, draws,
                    f"the selective template forming its step, {forward}{', packed' if packed else ''}",
                    seeds=FEWEST_SEEDS, truth_fn=reference)


def the_template_holds_its_hardest_regime(regime: str):
    """The template's output and every input's gradient on par from float64 with its reference's (`held_to`:
    mamba_ssm's run live on a GPU, the portable scan's interpreted) in a regime its backward's fixes were
    measured in (`REGIMES`), over check 1's fewest draws of fp32 operands, whose rounding a bf16 draw's hides,
    one row of a ragged chunk over two channel blocks: a backward adding B's and C's gradients through one
    buffer put B's 1.95 times the portable scan's distance with a document at every chunk
    (`selective.PARTIALS`, row 3133)."""
    shape = SHAPES["interpreted"]
    template = taken_scan(jnp.float32)

    def draws(seed):
        inputs, _, dy = regime_draw(regime, jnp.float32, seed, *shape)
        return (*inputs, dy)

    starts = regime_draw(regime, jnp.float32, 0, *shape)[1]
    label = f"the selective template under {regime}"
    templated = jax.jit(with_gradients(scanned(template, starts)))
    reference, drawn = held_to(jax.jit(with_gradients(scanned(portable, starts))), draws, starts, label,
                               templated)
    assert_as_exact(run_to_run(templated, ATOMIC), reference, drawn, label, seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(with_gradients(scanned(portable, starts))))


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_template_holds_its_hardest_regimes_interpreted(regime):
    """`the_template_holds_its_hardest_regime` off a GPU, which no CPU test held once the regime cases went
    to the GPU flow alone (row 3133)."""
    the_template_holds_its_hardest_regime(regime)


@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_template_with_owned_partials_is_as_exact_as_its_reference_interpreted(
        with_deterministic_ops):
    """`the_template_is_as_exact_as_its_reference` over packed documents where the backward's programs
    own their partial sums and walk their channels in turn (`Scan.owned`, a run asking its reductions
    ordered)."""
    the_template_is_as_exact_as_its_reference("interpreted", packed=True)


@pytest.mark.gpu(reason="the backward's atomic adds land in a GPU's order, which an interpreter fixes")
def test_the_backward_repeats_its_state_gradients_bit_for_bit_where_reductions_are_ordered(
        with_deterministic_ops):
    """The template's backward over 512 channels, 16 of them to each partial buffer (`selective.PARTIALS`),
    under a run asking its reductions ordered (`--xla_gpu_deterministic_ops`): every gradient bit for bit
    the same over repeated runs of one compiled step, B's and C's too, which the default's atomic adds sum
    in whatever order their programs run (row 4448's declared contract)."""
    shape = (1, 256, 512, 16)
    # The template stated by its bundle's generation and dtype (`taken_scan`): closing over a family object,
    # which no identity states, its arm ran unprepared on a GPU tier (row 12662).
    template = taken_scan(jnp.float32)
    inputs, starts, dy = draw(jnp.float32, 0, *shape, packed=False)
    # The step as an arm of no site (`ahead_arm`): a GPU tier's prepare compiles it, its run calls it.
    step = ahead_arm(jax.jit(with_gradients(scanned(template, starts))), "the ordered backward, repeated")
    first = step(*inputs, dy)
    for _ in range(4):
        again = step(*inputs, dy)
        pairs = zip(jax.tree.leaves(first), jax.tree.leaves(again), strict=True)
        for leaf, (one, other) in enumerate(pairs):
            assert np.array_equal(np.asarray(one), np.asarray(other)), leaf


SEEDED = Path(__file__).resolve().parent / "fixtures" / "mamba" / "selective_mamba_ssm_seeded.npz"


def the_template_is_as_exact_as_mamba_ssm(case: str):
    """`case` of the recording (tools/mamba_selective_reference.py's) through the scan's selector with the
    template named, under the run's fast forms, its operands in the case's dtype: the output and every
    input's gradient on par with recorded mamba_ssm on the case's declared draws, mamba_ssm's own distance
    from float64 at the same inputs the bound (check 1), the truth Dew's float64 portable scan, which the
    recorder held to the oracle at every seed. A GPU cell (tests/test_gpu_recurrence.py), the template
    compiled."""
    stored = recording(SEEDED)
    seeds = declared_seeds(SEEDED)[case]
    dtype = jnp.dtype(str(stored[f"{case}.dtype"]))
    draw, reference, truth = indexed_recording(
        stored, case, seeds, inputs_of=functools.partial(selective_draw, case=case),
        truth_fn=jax.jit(selective_xla))
    scan = functools.partial(recurrence_chunk.selective_scan, portable=portable)

    def run(index, arrays):
        del index
        with generation.chosen(selective_scan="mosaic_gpu"):
            return selective_xla(arrays, dtype, scan=scan)

    assert_as_exact(run_to_run(jax.jit(run), ATOMIC), as_given(reference), draw,
                    f"the selective template against mamba_ssm, "
                    f"{case}", seeds=seeds, truth_fn=as_given(truth))


def test_the_training_forward_keeps_a_state_a_backward_block():
    """What the template's training forward keeps for its backward over 8192 tokens, eight backward blocks of
    1024 (`selective.block_positions`): beyond its operands, the entering state of each block's first chunk,
    not of every 32-token chunk, which kept 64 times the states 2048-token blocks read, 4.3 GB over Falcon
    Mamba 7B's step (row 2970)."""
    rows, length, channels, states = 1, 8192, 128, 16
    operands = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32))
    template = taken_scan(jnp.bfloat16)
    kept = jax.eval_shape(lambda *operands: jax.vjp(template, *operands)[1], *operands)
    beyond = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(kept)) - sum(
        operand.size * operand.dtype.itemsize for operand in operands)
    chunks = length // selective.CHUNK
    assert beyond < chunks * rows * states * channels * 4, beyond


LAYER = {"emb_features": 64, "intermediate_size": 128, "state_size": 16, "time_step_rank": 8,
         "chunk_size": 32}
"""A Mamba layer one channel block wide (`selective.block_scan.THREADS`), Mamba's 16 states."""


HELD = {"into the template": (False, True), "out of the template": (True, False),
        "through the template": (True, True)}
"""Where a held state's case takes the template (`the_layer_is_as_exact_under_the_template`), by name: on its
first call, which leaves the state, and on its second, which starts from it."""


def the_layer_is_as_exact_under_the_template(packed: bool, held: str | None, *, length: int = 70,
                                             dtype=jnp.bfloat16):
    """A Mamba layer in `dtype` (its scan widened to fp32, as the mixer runs it) over two rows of `length`
    tokens, through its selector with the template chosen (`generation.chosen`), on par from float64 with
    the layer's portable scan, output and every input's and parameter's gradient, over check 1's fewest
    draws: documents starting a third and two thirds in where `packed` (`MixerCall`'s segments), and the
    scan from a held state where `held` names one (`HELD`: the decode cache a first call of `length // 2`
    tokens leaves, the second call's tokens alone compared, the template on the first call, the second or
    both)."""
    layer = Mamba(**LAYER, dtype=dtype)

    def called() -> MixerCall:
        # Formed in the programs that read it, as the parameters in the draw: formed before the site, a GPU
        # tier's prepare ran them on its compile-only device, which runs no program (row 8098).
        metadata = None
        if packed:
            starts = jnp.zeros((2, length), jnp.int32).at[:, (length // 3, 2 * length // 3)].set(1)
            metadata = AttentionMetadata(coordinates=coordinates(segments=jnp.cumsum(starts, axis=1)))
        return MixerCall(metadata, decode=held is not None)

    def template_chosen():
        return generation.chosen(selective_scan="mosaic_gpu")

    def portable_chosen():
        return generation.chosen(selective_scan="xla")

    def run(module, *, template: bool):
        """The layer's arm: the template where `template` takes it (on the calls `held` names), else the
        portable scan."""
        taken = HELD.get(held, (True, True)) if template else (False, False)
        leaving, starting = (template_chosen if each else portable_chosen for each in taken)

        def mixed(variables, x):
            call = called()
            if held is None:
                with starting():
                    return module.apply(variables, x, call)
            first = length // 2
            with leaving():
                allocated = module.apply(variables, x[:, :1], call, mutable=["cache"])[1]
                _, cache = module.apply({**variables, **allocated}, x[:, :first], call, mutable=["cache"])
            with starting():
                return module.apply({**variables, **cache}, x[:, first:], call, mutable=["cache"])[0]

        return mixed

    # The layer's variables one fixed init for every draw (its key and zero input the same each draw), made
    # once: a draw's init compiled the layer's scan anew, ten of a cell's compiles.
    initialized = functools.cache(
        lambda: layer.init(jax.random.key(1), jnp.zeros((2, length, LAYER["emb_features"]), dtype)))

    def draws(seed):
        keys = jax.random.split(jax.random.key(seed))
        x = jax.random.normal(keys[0], (2, length, LAYER["emb_features"])).astype(dtype)
        out = (2, length if held is None else length - length // 2, LAYER["emb_features"])
        return initialized(), x, jax.random.normal(keys[1], out).astype(dtype)

    truth = layer.clone(dtype=jnp.float64)
    assert_as_exact(run_to_run(jax.jit(with_gradients(run(layer, template=True))), ATOMIC),
                    jax.jit(with_gradients(run(layer, template=False))), draws,
                    f"a Mamba layer under the template{', packed' if packed else ''}"
                    f"{f', a held state {held}' if held else ''}",
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(with_gradients(run(truth, template=False))))


# Every draw in one task: its setup and compiles outweigh its draws.
@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_a_mamba_layer_is_as_exact_under_the_template_interpreted():
    """`the_layer_is_as_exact_under_the_template` over one row."""
    the_layer_is_as_exact_under_the_template(packed=False, held=None)


def dispatched(forms: str, *, named: bool, c_dtype, target: str | None = None):
    """The selective scan's dispatch (`recurrence_chunk.selective_scan`) under the run's `forms`, the template
    named where `named` (interpreted off a GPU), `C` in `c_dtype` and every other operand as drawn, traced
    for `target` where given (lowered for it on any host, its mesh's abstract devices stating that GPU,
    `generation.gpu_mesh`: an A100 host's own device lowered a kernel for its cp.async copies, rows 6235 and
    6236; never run here): the output alone."""
    def run(x, dt, a, b, c, skip):
        named_template = generation.chosen(selective_scan="mosaic_gpu") if named else contextlib.nullcontext()
        lowered_for = contextlib.ExitStack()
        if target is not None:
            lowered_for.enter_context(generation.assumed(target))
            lowered_for.enter_context(jax.sharding.use_abstract_mesh(
                generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), target)))
        with (lowered_for, named_template,
              generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms))):
            return recurrence_chunk.selective_scan(x, dt, a, b, c.astype(c_dtype), skip, None, None,
                                                   portable=portable)[0]

    return run


ROUTE_CASES = [("fast", jnp.float32), ("accurate", jnp.float32), ("fast", jnp.bfloat16)]
"""The scans whose dispatch takes the template where a call names it, interpreted here as off any GPU: under
the fast forms and the accurate ones, and a bf16 `C` beside fp32 `x` and `B`, whose rows a bulk copy takes
whole at Mamba's 16 states. Which kernel an H100's or an A100's selector takes unnamed is the GPU flow's to
run (tests/test_gpu_recurrence.py), each held there to recorded mamba_ssm."""


@pytest.mark.parametrize(("forms", "c_dtype"), ROUTE_CASES,
                         ids=[f"{forms}-C {jnp.dtype(c).name}" for forms, c in ROUTE_CASES])
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_selective_scan_through_its_dispatch_is_as_exact_as_its_reference(forms, c_dtype):
    """The selective scan through its dispatch with the template named, its placement and operand dtypes as
    a call hands them over: its output and every input's gradient on par from float64 with its reference's
    (`held_to`: mamba_ssm's on a GPU, the portable scan's interpreted) over drawn fp32 operands, `C` drawn
    in `c_dtype` (check 1), one row of a ragged chunk over two channel blocks (KT5: no route held, the
    scan's behaviour)."""
    shape = SHAPES["interpreted"]

    def draws(seed):
        (x, dt, a, b, c, skip), _, dy = draw(jnp.float32, seed, *shape, packed=False)
        return x, dt, a, b, c.astype(c_dtype), skip, dy

    def reference(x, dt, a, b, c, skip):
        return portable(x, dt, a, b, c.astype(jnp.float32), skip, None, None)[0]

    label = (f"the selective scan's dispatch, the template named, under the {forms} forms, C in "
             f"{jnp.dtype(c_dtype).name}")
    templated = jax.jit(with_gradients(dispatched(forms, named=True, c_dtype=c_dtype)))
    held, drawn = held_to(jax.jit(with_gradients(reference)), draws, None, label, templated)
    assert_as_exact(run_to_run(templated, ATOMIC), held, drawn, label, seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(with_gradients(reference)))


@pytest.mark.parametrize("states", [2, 6])
def test_a_named_template_refuses_a_state_row_no_bulk_copy_takes(states):
    """`states` states, whose B and C rows as the forward stages them (`selective.STAGED`, fp32: 8 or 24
    bytes) a bulk copy's 16 bytes do not divide, whatever the call's dtypes: the template's streams copy each
    unpadded, so a call naming the template is refused for its rows, typed (row 2975), at the trust boundary
    of its operands' layout; two states more (16 or 32 bytes) are taken with a bf16 C, whose own rows of 8
    bytes no bulk copy took before the forward staged them in fp32 (rows 4304, 14282)."""
    from dew.nn.kernels.selection import KernelRefused

    rows, length, channels = 1, selective.CHUNK, selective.block_scan.THREADS

    def inputs(states):
        return tuple(jax.ShapeDtypeStruct(shape, jnp.float32) for shape in (
            (rows, length, channels), (rows, length, channels), (channels, states), (rows, length, states),
            (rows, length, states), (channels,)))

    jax.eval_shape(dispatched("fast", named=True, c_dtype=jnp.bfloat16, target="sm90"), *inputs(states + 2))
    with pytest.raises(KernelRefused) as refused:
        jax.eval_shape(dispatched("fast", named=True, c_dtype=jnp.bfloat16, target="sm90"), *inputs(states))
    assert [refusal.code for refusal in refused.value.refusals] == ["state rows"]


@COMPILES_ON_CPU
@lowers('sm90')
@pytest.mark.parametrize('packed', [False, True], ids=['one sequence', 'packed'])
def test_the_backward_holds_its_registers_at_the_residency_it_launches(packed):
    """The selective scan's backward over Mamba's 16 states compiled for an H100 (`kernel_compile`), its
    documents packed or not: its launch spills nothing at the registers its derived residency leaves a thread
    (`selective.backward_plan`, `mosaic.compiler_params`' `resident`), so a backward whose need grows past its
    share fails here rather than spilling on the GPU (rows 3589, 3801)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    rows, length, channels, states = 1, 2048, 256, 16
    operands = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32))
    starts = jax.ShapeDtypeStruct((rows, length), bool) if packed else None

    def call():
        def trained(x, dt, A, B, C, D, starts=None):
            def scanned(*given):
                return selective.selective_scan(*given, starts=starts, family=mosaic_sm90.WGMMA)[0]

            out, pull = jax.vjp(scanned, x, dt, A, B, C, D)
            return pull(out)

        return (trained, (*operands, starts)) if packed else (trained, operands)

    (record,) = compile_mosaic_kernels([KernelCase('selective backward', call)], 'sm90')
    assert not mosaic_failures([record]), mosaic_failures([record])
    assert [kernel for kernel in record['kernels'] if 'selective_scan_backward' in kernel['kernel']], record


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param(name, marks=lowers(name)) for name in ('sm80', 'sm90')])
def test_a_forked_calls_training_step_compiles(target):
    """The selective scan's training step over a forked call (`FORKED`'s, each row's documents from its
    table) compiled for an A100 and an H100 (`kernel_compile`): both launches lower, and on an H100 none
    spills (`mosaic_failures`), where a document's state taken up from its table selected each vector of it
    on a scalar (its slot's load), which no warpgroup lowering broadcasts (a GH200's forked exactness test,
    2026-11-19, and both compiles failed so, row 12904), and the backward's plan counted none of its
    documents' token vectors, its thread spilling 288 bytes on an H100 (row 12905). An A100's at the plan's 8
    tokens and two programs spills 8 bytes past them (1,200 before), which `Selective.derived` steps down from
    on its compile's refusal (row 12905 open)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, failures, mosaic_failures

    forked = _forked("shared and chained")
    rows, length, channels, states = 2, 2048, 256, 16
    operands = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32),
        # The table's one given state a row (`FORKED`'s).
        jax.ShapeDtypeStruct((rows, 1, channels, states), jnp.float32))
    family = bundles.of(target, jnp.bfloat16)

    def call():
        def trained(*given):
            out, pull = jax.vjp(lambda *a: selective.selective_scan(*a, family=family, forked=forked)[0],
                                *given)
            return pull(out)

        return trained, operands

    (record,) = compile_mosaic_kernels([KernelCase('selective forked training', call)], target)
    refused = (mosaic_failures if target == 'sm90' else failures)([record])
    assert not refused, refused
    names = [kernel['kernel'] for kernel in record['kernels']]
    assert [name for name in names if 'selective_scan_backward' in name], names
    assert [name for name in names if 'selective_scan' in name and 'backward' not in name], names


def _blocked_plan(affine: bool = False):
    from dew.nn.kernels import tuning

    target = generation.gpu_target() if generation.backend() == 'gpu' else generation.interpreted_target()
    # A pin bypasses cold spill certification. Leave the whole warpgroup register file available
    # for the blocked replay's log and write words; both dtype binaries are compiled below.
    positions, _ = selective.backward_plan(target)
    tiles = selective.Tiles(selective.CHUNK, positions, 1, blocked=True, affine=affine)
    return tuning.pinned({selective.Selective: tiles})


def _routed_selective_case(operands, *, forked=None, affine: bool = False):
    """Build a routed `recurrence_chunk.selective_scan` VJP case for `compile_mosaic_kernels`."""
    from dew.nn.mixers import mamba

    def portable(x, dt, A, B, C, D, state, starts, **kwargs):
        return mamba.selective_scan(x, dt, A, B, C, D, state=state, starts=starts, **kwargs)

    def trained(*given):
        def scanned(*args):
            with generation.chosen(selective_scan="mosaic_gpu"):
                if forked is None:
                    with _blocked_plan(affine):
                        return recurrence_chunk.selective_scan(*args, None, None, portable=portable)[0]
                return recurrence_chunk.selective_scan(*args, forked.firsts, portable=portable,
                                                       loads=forked.loads, stores=forked.stores,
                                                       held=forked.held)[0]

        out, pull = jax.vjp(scanned, *given)
        return pull(out)

    return trained, operands


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param(name, marks=lowers(name)) for name in ('sm80', 'sm90')])
def test_a_routed_forked_training_step_compiles_spill_free(target):
    """A forked call's training step through the selective scan's dispatch (`recurrence_chunk.selective_scan`,
    the template named) compiled for an A100 and an H100: its config the template's derived one
    (`Selective.derived`, which steps its backward's tokens down on its compile's refusal), so its backward
    spills nowhere (`mosaic_failures`), where the backward's own plan on an A100, 8 tokens at two programs,
    spills (row 12905)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    forked = _forked("shared and chained")
    rows, length, channels, states = 2, 512, 256, 16
    operands = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32),
        jax.ShapeDtypeStruct((rows, 1, channels, states), jnp.float32))

    (record,) = compile_mosaic_kernels(
        [KernelCase('selective forked training, routed',
                    lambda: _routed_selective_case(operands, forked=forked))],
        target)
    assert not mosaic_failures([record]), mosaic_failures([record])
    assert [kernel for kernel in record['kernels'] if 'selective_scan_backward' in kernel['kernel']], record


@lowers('sm90')
@pytest.mark.parametrize('split', [False, True], ids=['channel walk', 'split float2'])
def test_a_launchs_backward_kernel_carries_its_launch(split):
    """The selective scan's training step lowered for an H100 (`kernel_compile.lowered_for`), pinned to its
    channel walk and to its split float2 forward: its backward kernel, which JAX traces on the pullback after
    the launch's scope ended, carries the launch that traced its forward (`report.relaunched`), as every
    kernel of the launch does, the split forward's repair of flagged channels (`selective_repair`) beside its
    scan there, so a compile that finds it spilling refuses that launch and steps the backward's tokens down
    (row 3851). Each forward's kernels are its own: the split's scan, repair and backward, the walk's scan and
    backward alone (row 15664: a split forward losing its repair launch passed)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import tuning
    from dew.nn.kernels.lowered import kernel_calls

    rows, length, channels, states = 1, 2048, 256, 16
    operands = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32))

    pins = {selective.Selective: (selective.Tiles(32, 8, 1, blocked=True, affine=True) if split
                                  else selective.Tiles(64, 16, 2))}

    def trained(*given):
        out, pull = jax.vjp(lambda *a: selective.SELECTIVE(*a)[0], *given)
        return pull(out)

    with tuning.pinned(pins):
        lowered = lowered_for(trained, operands, 'sm90')
    calls = [(call.name, call.launched) for call in kernel_calls(lowered, unrun=True)
             if call.kind == 'mosaic_gpu']
    kernels = {'selective_scan', 'selective_scan_backward', *(('selective_repair',) if split else ())}
    assert {name for name, _ in calls} == kernels, calls
    (forward,) = {launched for name, launched in calls if name == 'selective_scan'}
    assert forward is not None
    assert all(launched == forward for _, launched in calls), calls


def _bound(length: int):
    """The selective scan's template launch bound to a bf16 call of `length` tokens (one row, 256 channels,
    Mamba's 16 states), interpreted."""
    operands = (jax.ShapeDtypeStruct((1, length, 256), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((256, 16), jnp.float32),
        *(jax.ShapeDtypeStruct((1, length, 16), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((256,), jnp.float32))
    return selective.SELECTIVE.bind(*operands, interpret=True)


def test_a_spill_steps_the_kernel_that_spilled():
    """`Selective.derived` past a compile's spill (`report.refuse`, a refusals scope): a backward kernel that
    spilled gives the call another config, legal and not the one refused; a forward kernel's spill, whose
    registers no tile sets, leaves the call no config (rows 3851, 3861). Interpreted, the stepped config
    lowers to the default's programs, so its output and gradients on par from float64 are
    `test_the_template_is_as_exact_as_its_reference_interpreted[None]`'s check 1, the same programs on the
    same draws (duplicate census D1); natively the GPU tier's."""
    bound = _bound(SHAPES["interpreted"][1])
    target = generation.gpu_target('sm90')
    with generation.assumed(target):
        derived = selective.SELECTIVE.derived(bound, target)
        identity = report._identity(selective.SELECTIVE, bound, generation.gpu_target())
        with report.refusals():
            report.refuse([(identity, derived, {'selective_scan_backward'})])
            stepped = selective.SELECTIVE.derived(bound, target)
        with report.refusals():
            report.refuse([(identity, derived, {'selective_scan'})])
            assert selective.SELECTIVE.derived(bound, target) is None
        assert stepped is not None and stepped != derived
        assert selective.SELECTIVE.legal(bound, stepped, target)


PLANNED_VARIANTS = (selective.Tiles(128, 8, 3), selective.Tiles(128, 1, 7), selective.Tiles(128, 2, 6),
                    selective.Tiles(128, 4, 4), selective.Tiles(128, 16, 2), selective.Tiles(64, 8, 3),
                    selective.Tiles(128, 8, 3, blocked=True),
                    selective.Tiles(128, 8, 3, blocked=True, affine=True),
                    selective.Tiles(64, 8, 3, blocked=True, affine=True),
                    selective.Tiles(128, 8, 2, blocked=True, affine=True))
"""The every-variant test's check-1 sites (below), one a config the tuner may pick that the scan runs apart,
`test_kernel_matrix.py`'s 13 s collection) and a TPU host's raised, its device no multiprocessor (rows 12453,
12461, 12467). `test_every_variant_the_tuner_derives_is_a_gated_site` holds every derived one among them."""


@pytest.mark.parametrize('tiles', PLANNED_VARIANTS, ids=lambda tiles: (
    f'{tiles.positions} tokens, {tiles.resident} programs, chunk {tiles.chunk}'))
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_every_tuner_variant_is_as_exact_interpreted(tiles):
    """Each config the opt-in tuner may pick (`Selective.variants`, `kernel-templates.md`: every config a
    tuning run may pick held to the gate) that the scan runs apart, interpreted at 512 tokens: the scan's
    output and every input's gradient on par from float64 with the portable scan's (check 1), its backward's
    block, residency and forward chunk each changing which thread and block computes a token (row 12343; at
    70 tokens every token count clamped to one block). Native arithmetic (FMAs, approximate exp2) is the GPU
    tier's to judge."""
    the_template_is_as_exact_as_its_reference("planned", packed=False, tiles=tiles)


def test_a_step_past_float32s_range_times_a_small_rate_decays_as_the_recurrence_interpreted():
    """A token whose step is `3 2^126` (finite in float32) decaying a live entering state with no write, its
    rates `-2^-126` and 0: each state `exp(-3)` and 1 times what entered, through the template and the
    portable scan alike, on par from float64 with the recurrence stepped by hand (check 1, every draw the
    same): the step taken to base 2 before its rate, `dt log2(e)` overflowed, decaying to 0 and NaN."""
    rows, length, channels, states = 1, 32, 128, 16
    rates = np.where(np.arange(channels)[:, None] % 2 == 0, -2.0 ** -126, 0.0) * np.ones((1, states))

    def draws(seed):
        del seed
        dt = np.zeros((rows, length, channels), np.float32)
        dt[:, 0] = 3 * 2.0 ** 126
        zeros = np.zeros((rows, length, channels), np.float32)
        ones = np.ones((rows, length, states), np.float32)
        # Host arrays, as `draw`'s: a GPU tier part's prepare computes nothing on its device.
        return (zeros.astype(jnp.bfloat16), dt.astype(jnp.bfloat16), rates.astype(np.float32),
                ones.astype(jnp.bfloat16), ones.astype(jnp.bfloat16), np.zeros((channels,), np.float32),
                np.ones((rows, channels, states), np.float32))

    def stepped(x, dt, A, B, C, D, state):
        del x, B, D
        h = np.asarray(state, np.float64)
        outputs = []
        for t in range(length):
            h = np.exp(np.asarray(dt, np.float64)[:, t, :, None] * np.asarray(A, np.float64)) * h
            outputs.append(np.einsum('rdn,rn->rd', h, np.asarray(C, np.float64)[:, t]))
        return np.stack(outputs, axis=1), h

    template = taken_scan(jnp.bfloat16)
    assert_as_exact(jax.jit(template), jax.jit(portable), draws, "a step past float32's range, small rates",
                    seeds=FEWEST_SEEDS, truth_fn=as_given(stepped))


@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_a_pullback_takes_each_operands_gradient_in_its_own_dtype_interpreted():
    """The template's scan with `x` in fp16 and the step `dt` in fp32, interpreted: its pullback's
    gradients in their operands' dtypes, the backward storing `dx` and `ddt` each in its own (row 1300: a
    custom derivative's cotangent of another dtype is refused), every gradient on par from float64 with the
    portable scan's (check 1)."""
    rows, length, channels, states = SHAPES["interpreted"]
    template = taken_scan(jnp.float16)

    def draws(seed):
        (x, dt, *rest), _, dy = draw(jnp.float16, seed, rows, length, channels, states, packed=False)
        return (x, dt.astype(jnp.float32), *rest, dy)

    templated = jax.jit(with_gradients(scanned(template, None)))
    reference = jax.jit(with_gradients(scanned(portable, None)))
    assert_as_exact(run_to_run(templated, ATOMIC), reference, draws, "the selective template, mixed dtypes",
                    seeds=FEWEST_SEEDS, truth_fn=reference)


@pytest.mark.parametrize('length', [129, 2048], ids=['129 tokens', '2048 tokens'])
def test_a_chunk_walks_no_more_padding_than_the_shortest(length):
    """The forward's derived chunk on an H100's facts walks the call's tokens padded to the shortest chunk's
    (`selective.CHUNK`) and no further, at tiles the template holds legal: 129 tokens walked 256 at a chunk of
    128 before row 3853, where 32 a chunk walks 160. Which chunk the derivation takes is its own."""
    target = generation.gpu_target('sm90')
    bound = _bound(length)
    with generation.assumed(target):
        tiles = selective.SELECTIVE.derived(bound, target)
        assert selective.SELECTIVE.legal(bound, tiles, target)
    shortest = -(-length // selective.CHUNK) * selective.CHUNK
    assert -(-length // tiles.chunk) * tiles.chunk == shortest


@pytest.mark.parametrize('generation_name', ['sm80', 'sm90'])
def test_a_short_ragged_inference_call_derives_a_config_it_may_take(generation_name):
    """An unpinned bf16 inference call of one row over 257 tokens under the fast forms, Mamba-2.8B's
    channels, derives a config its launch may take (`Selective.legal`): its derived plan's split blocks would
    hold three tokens a thread (a 384-token opening), which lower nowhere (`SplitBlocks.lowers`), so it walks
    its channels. Its derivation took the split where it priced below the walk and its sole config was
    refused, no kernel taking the call (row 15856)."""
    target = generation.gpu_target(generation_name)
    operands = (jax.ShapeDtypeStruct((1, 257, 5120), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((5120, 16), jnp.float32),
        *(jax.ShapeDtypeStruct((1, 257, 16), jnp.bfloat16),) * 2, jax.ShapeDtypeStruct((5120,), jnp.float32))
    fast = dataclasses.replace(generation.numerics(), forms='fast')
    with generation.assumed(target), generation.run_precision(fast):
        bound = selective.SELECTIVE.bind(*operands)
        tiles = selective.SELECTIVE.derived(bound, target)
        assert tiles is not None and selective.SELECTIVE.legal(bound, tiles, target), tiles


@pytest.mark.parametrize('generation_name', ['sm80', 'sm90'])
def test_the_forward_chunk_hides_latency_as_its_family_does(generation_name):
    """The forward's derived chunk on each GPU's facts at Mamba-2.8B's 2,048 tokens: on an A100 (mma.sync,
    latency hidden by resident warps) no shorter chunk holds more of its programs a multiprocessor by their
    shared memory (at 64 tokens it held one, its forward slower than at 32's three); on a GH200 (a producer
    warpgroup, its loads in flight in its ring) the longest chunk its block's ring holds (64 faster than
    32)."""
    from dew.nn.kernels.templates import resources

    target = generation.gpu_target(generation_name)
    operands = (jax.ShapeDtypeStruct((8, 2048, 5120), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((5120, 16), jnp.float32),
        *(jax.ShapeDtypeStruct((8, 2048, 16), jnp.bfloat16),) * 2, jax.ShapeDtypeStruct((5120,), jnp.float32))
    bound = selective.SELECTIVE.bind(*operands)
    with generation.assumed(target):
        tiles = selective.SELECTIVE.derived(bound, target)
        held = {chunk: resources.shared_programs(
            resources.resident_warpgroups(), selective.SELECTIVE._forward_bytes(bound, chunk, target),
            targets.shared_budget(target)) for chunk in (selective.CHUNK, 64, 128) if chunk <= tiles.chunk}
        longer = selective.SELECTIVE.staged_bytes(
            bound, dataclasses.replace(tiles, chunk=2 * tiles.chunk), target)
    if generation_name == 'sm80':
        assert all(held[tiles.chunk] >= count for count in held.values()), (tiles, held)
    else:
        assert 2 * tiles.chunk > 128 or longer > targets.shared_budget(target), (tiles, longer)
    assert 2048 % tiles.chunk == 0, tiles


@lowers('sm90')
@pytest.mark.parametrize('packed', [False, True], ids=['one sequence', 'packed'])
def test_the_forwards_shared_memory_is_what_mosaic_allocates(packed, tmp_path):
    """The forward's shared memory as the template counts it (`forward_scope`, `resources.scratch_bytes`) the
    scratch Mosaic GPU's resource estimate gives its kernel lowered for an H100, at the derived chunk; and
    counted for an A100's family, whose walks scope their streams (row 3854, 3859)."""
    from kernel_compile import SHARED, _dumped, _estimates, dumps, lowered_for

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import resources

    length, states = 2048, 16
    operands = (jax.ShapeDtypeStruct((1, length, 256), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((256, states), jnp.float32),
        *(jax.ShapeDtypeStruct((1, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((256,), jnp.float32), None,
        jax.ShapeDtypeStruct((1, length), bool) if packed else None)
    target = generation.gpu_target('sm90')
    with generation.assumed(target):
        tiles = selective.SELECTIVE.derived(selective.SELECTIVE.bind(*operands), target)
    chunk = tiles.chunk
    with _dumped(str(tmp_path)):
        lowered = lowered_for(lambda *given: selective.SELECTIVE(*given)[0], operands, 'sm90')
    calls = [call for call in kernel_calls(lowered, unrun=True) if call.kind == 'mosaic_gpu']
    estimates = _estimates(calls, dumps(str(tmp_path), '.resources.txt'))
    (estimate,) = [found for name, found in estimates.items() if name.startswith('selective_scan__')
                   or name == 'selective_scan']
    dtypes = (jnp.bfloat16,) * 2
    # An sm90's unpacked call splits its tokens across the threads (`selective.splits`), its program's
    # scratch the split's alone; else the channel walk's chunks' ring.
    scope = (resources.Scope(program=selective.forward_scratch(states, rates=tiles.affine), reduces=False)
             if tiles.blocked else selective.forward_scope(mosaic_sm90.WGMMA, chunk, states, dtypes, packed))
    counted = resources.scratch_bytes(mosaic_sm90.WGMMA, scope)
    assert counted == int(SHARED.search(estimate).group(1)), (counted, estimate)
    ampere = bundles.of('sm80', jnp.bfloat16)
    assert resources.shared_bytes(ampere, selective.forward_scope(ampere, chunk, states, dtypes, packed)) > 0


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param(name, marks=lowers(name))
                                    for name in ('sm80', 'sm90', 'sm100')])
@pytest.mark.parametrize('dtype', [jnp.bfloat16, jnp.float32], ids=['bf16', 'fp32'])
@pytest.mark.parametrize('affine', [False, True], ids=['log-prefix', 'float2'])
def test_unforked_blocked_forward_compiles_spill_free(target, dtype, affine):
    """Unforked `blocked_forward` and `backward` (row 7878) compile spill-free across sm80/sm90/sm100 in
    both bf16 and fp32 through routed `recurrence_chunk.selective_scan`, with `selective_scan` matching
    `forward_scratch` shared memory."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import resources

    rows, length, channels, states = 2, 2048, 256, 16
    operands = (jax.ShapeDtypeStruct((rows, length, channels), dtype),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), dtype),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32))

    (record,) = compile_mosaic_kernels(
        [KernelCase(f'selective unforked {jnp.dtype(dtype).name}',
                    lambda: _routed_selective_case(operands, affine=affine))],
        target)
    assert not mosaic_failures([record]), mosaic_failures([record])
    (fwd,) = [k for k in record['kernels']
              if 'selective_scan' in k['kernel'] and 'backward' not in k['kernel']]
    (bwd,) = [k for k in record['kernels'] if 'selective_scan_backward' in k['kernel']]
    family = bundles.of(target, dtype)
    expected_shared = resources.shared_bytes(
        family, resources.Scope(program=selective.forward_scratch(states, rates=affine), reduces=False))
    assert fwd['shared'] == expected_shared, (fwd, expected_shared)
    assert bwd['registers'] > 0


def _routed_selective(*operands, affine: bool = False):
    """Public `recurrence_chunk.selective_scan` route choosing `mosaic_gpu`, the split pinned."""
    with generation.chosen(selective_scan="mosaic_gpu"), _blocked_plan(affine):
        return recurrence_chunk.selective_scan(*operands, None, portable=portable)


_routed_gradients = jax.jit(lambda *args: with_gradients(_routed_selective)(*args[:-1], args[-1]))
"""`_routed_selective` and every operand's gradient under the cotangent passed last: one compiled program
for the calls of one shape and dtype a process makes, which differ in their operands' values alone."""


def the_channel_walks_backward_holds_fp32s_range() -> None:
    """The channel walk's backward through the public route (`recurrence_chunk.selective_scan`, the template
    chosen, its derived training plan) finite and exact where the reference's gradients are, at bf16
    operands on fp32's edges: (1) four states' `dx` terms each `g B dt = 2^127 2^-16`, whose unscaled sum
    `g B` over the states (`4 * 2^127`) is past fp32's range where the reference's `dx = 2^113` is not
    (row 15810); (2) a write `(dt x) B` of `x = 2^-64`, `dt = B = 2^64`, finite (`2^64`) in the forward's
    order of its product, where `x (B dt)`'s `B dt = 2^128` is not, so `dC` there is `2^64` (row 15809);
    (3) a skip of `-2^127` against two states' terms of `2^127`, `dx = 2^127`, where the states summed apart
    from the skip reached `2^128 = inf` before it cancelled, and (5) a skip of `-1` against terms `1` and
    `2^-24`, `dx = 2^-24`, which the states summed before the skip rounded away (row 15850); (4) a skip of
    `2^127` against states of `2^127` and `-2^127`, `dx = 2^127`, which the skip and the first state summed
    at no headroom took to `inf` (row 15860); (6) at fp32 operands a least-normal `B` under a step of
    `2^126` against a skip of `-1`, `dx = 2^-23`, and (7) a term `2^127 * 2` past fp32's largest against a
    skip of `-2^127`, `dx = 2^127` (row 15543); (6') four states' terms `g B dt = 2^110` at fp32 operands,
    `dx = 2^112`, the backward's carried cotangent restored before its headroom meets the step (row 15880);
    each `dx` its terms' exact sum rounded once (`aligned_sum`);
    and natively (8) a subnormal step's normal term. Runs interpreted on CPU and natively in
    `test_gpu_recurrence.selective_cells`."""
    def trained(*values):
        def scanned(*operands):
            with generation.chosen(selective_scan="mosaic_gpu"):
                return recurrence_chunk.selective_scan(*operands, None, portable=portable)

        return with_gradients(scanned)(*values[:-1], values[-1])

    run = jax.jit(trained)
    # Four states, the fewest whose fp32 rows of B and C a bulk copy takes whole (16 bytes).
    rows, length, channels, states = 1, 32, 128, 4
    bf16 = jnp.bfloat16
    d = jnp.zeros((channels,), jnp.float32)
    h0 = jnp.zeros((rows, channels, states), jnp.float32)
    dfinal = jnp.zeros_like(h0)
    dy = jnp.zeros((rows, length, channels), bf16).at[:, -1, :].set(1.0)

    # (1) Each state's last-token term `g B dt`, `g = C dy = 1`: dx there `4 * 2^127 * 2^-16`.
    x = jnp.zeros((rows, length, channels), bf16)
    dt = jnp.full((rows, length, channels), 2.0 ** -16, bf16)
    a = jnp.full((channels, states), -1.0, jnp.float32)
    b = jnp.full((rows, length, states), 2.0 ** 127, bf16)
    c = jnp.ones((rows, length, states), bf16)
    _, dx, *_ = run(x, dt, a, b, c, d, h0, (dy, dfinal))
    dx = np.asarray(dx, np.float64)
    assert np.all(np.isfinite(dx)), dx
    np.testing.assert_array_equal(dx[:, -1, :], 2.0 ** 113)

    # (2) The first token's write `(dt x) B = 2^64` at a decay `exp(dt A) = e^-1`, its read `dC = dy h`.
    x = jnp.zeros((rows, length, channels), bf16).at[:, 0, :].set(2.0 ** -64)
    dt = jnp.zeros((rows, length, channels), bf16).at[:, 0, :].set(2.0 ** 64)
    a = jnp.full((channels, states), -(2.0 ** -64), jnp.float32)
    b = jnp.zeros((rows, length, states), bf16).at[:, 0, :].set(2.0 ** 64)
    dy = jnp.zeros((rows, length, channels), bf16).at[:, 0, 0].set(1.0)
    *_, dc, _, _ = run(x, dt, a, b, jnp.ones((rows, length, states), bf16), d, h0, (dy, dfinal))
    dc = np.asarray(dc, np.float64)
    assert np.all(np.isfinite(dc)), dc
    np.testing.assert_array_equal(dc[:, 0, :], 2.0 ** 64)

    # (3) to (5): the last token's `dx`, the skip's term `skip dy` and each state's `g B dt` (`g = C dy = 1`,
    # `dt = 1`), as their exact sum rounds once (`aligned_sum`): its skip against states that cancel it, its
    # states against each other past a skip of their sign, a term past a cancelling pair.
    from dew.nn.aligned import aligned_sum

    x = jnp.zeros((rows, length, channels), bf16)
    dt = jnp.zeros((rows, length, channels), bf16).at[:, -1, :].set(1.0)
    a = jnp.full((channels, states), -1.0, jnp.float32)
    dy = jnp.zeros((rows, length, channels), bf16).at[:, -1, :].set(1.0)
    for skip, written in ((-(2.0 ** 127), (2.0 ** 127, 2.0 ** 127, 0.0, 0.0)),
                          (2.0 ** 127, (2.0 ** 127, -(2.0 ** 127), 0.0, 0.0)),
                          (-1.0, (1.0, 2.0 ** -24, 0.0, 0.0))):
        b = jnp.zeros((rows, length, states), bf16).at[:, -1, :].set(jnp.asarray(written, bf16))
        _, dx, *_ = run(x, dt, a, b, c, jnp.full((channels,), skip, jnp.float32), h0, (dy, dfinal))
        one = jnp.float32(1.0)
        exact = aligned_sum([[jnp.float32(skip), one], *([one, jnp.float32(w), one] for w in written)])
        np.testing.assert_array_equal(np.asarray(dx, np.float64)[:, -1, :], float(exact))

    # (6) fp32 operands: a least-normal `B = (1 + 2^-23) 2^-126` under a step of `2^126` against a skip of
    # `-1`, `dx = 2^-23`, which a term scaled to the headroom before its step lost to the subnormals.
    f32 = jnp.float32
    least = float(np.float32(1 + 2.0 ** -23) * np.float32(2.0 ** -126))
    dt = jnp.zeros((rows, length, channels), f32).at[:, -1, :].set(2.0 ** 126)
    b = jnp.zeros((rows, length, states), f32).at[:, -1, 0].set(least)
    _, dx, *_ = run(jnp.zeros((rows, length, channels), f32), dt, a, b, jnp.ones((rows, length, states), f32),
                    jnp.full((channels,), -1.0, f32), h0, (dy.astype(f32), dfinal))
    exact = aligned_sum([[f32(-1.0), f32(1.0)], [f32(1.0), f32(least), f32(2.0 ** 126)]])
    np.testing.assert_array_equal(np.asarray(dx, np.float64)[:, -1, :], float(exact))
    # (6') Four states' terms `g B dt = 2^110` at no decay, `dx = 2^112`, which a backward taking its
    # cotangents at a power of two below one, the headroom and its undoing on the step, overflowed.
    dt = jnp.zeros((rows, length, channels), f32).at[:, -1, :].set(2.0 ** 110)
    ones = jnp.ones((rows, length, states), f32)
    _, dx, *_ = run(jnp.zeros((rows, length, channels), f32), dt, jnp.zeros((channels, states), f32), ones,
                    ones, jnp.zeros((channels,), f32), h0, (dy.astype(f32), dfinal))
    np.testing.assert_array_equal(np.asarray(dx, np.float64)[:, -1, :], 2.0 ** 112)
    # (7) A term past fp32's largest, `g B dt = 2^127 * 2`, against a skip of `-2^127`, `dx = 2^127`, which a
    # term taken unscaled before the headroom overflowed.
    dt = jnp.zeros((rows, length, channels), bf16).at[:, -1, :].set(2.0)
    b = jnp.zeros((rows, length, states), bf16).at[:, -1, 0].set(2.0 ** 127)
    _, dx, *_ = run(jnp.zeros((rows, length, channels), bf16), dt, a, b, c,
                    jnp.full((channels,), -(2.0 ** 127), f32), h0, (dy, dfinal))
    exact = aligned_sum([[f32(-(2.0 ** 127)), f32(1.0)], [f32(1.0), f32(2.0 ** 127), f32(2.0)]])
    np.testing.assert_array_equal(np.asarray(dx, np.float64)[:, -1, :], float(exact))
    if INTERPRETED:
        return
    # (8) Natively, a subnormal step `2^-130` under `B = 2^120`: its term `g B dt = 2^-10` normal, which an
    # interpreter that flushes subnormal operands (XLA's CPU) takes as zero.
    dt = jnp.zeros((rows, length, channels), bf16).at[:, -1, :].set(2.0 ** -130)
    b = jnp.zeros((rows, length, states), bf16).at[:, -1, 0].set(2.0 ** 120)
    _, dx, *_ = run(jnp.zeros((rows, length, channels), bf16), dt, a, b, c, d, h0, (dy, dfinal))
    np.testing.assert_array_equal(np.asarray(dx, np.float64)[:, -1, :], 2.0 ** -10)


def test_the_channel_walks_backward_holds_fp32s_range_interpreted():
    """`the_channel_walks_backward_holds_fp32s_range` interpreted on CPU."""
    the_channel_walks_backward_holds_fp32s_range()


def the_accurate_forms_hold_the_fast_backwards_least_normal_states() -> None:
    """The selective scan's gradients through the public route under the accurate forms (the selector's
    portable math there, `recurrence_chunk.SELECTIVE`'s forms requirement) exact where the fast backward,
    its states walked at `selective.STATE_SCALE`, rounds a term below fp32's least normal as a subnormal
    (row 15894): (1) an entering state of `2^-125` read under an output cotangent of `2^126` (`dt = x = B =
    A = D = 0`, `C = 1`), its `dC = 2`; (2) a least-normal `C` under `x = 2^126` and `B = 2` at no step, its
    `ddt = g x B = 2`. Each is one product of its terms, exact in fp32 in any order. Runs on CPU and
    natively in `test_gpu_recurrence.selective_cells`, where the selector's choice is the GPU's."""
    def trained(*values):
        def scanned(*operands):
            return recurrence_chunk.selective_scan(*operands, None, portable=portable)

        with generation.run_precision(dataclasses.replace(generation.numerics(), forms='accurate')):
            return with_gradients(scanned)(*values[:-1], values[-1])

    run = jax.jit(trained)
    # The channel walk's shapes (`the_channel_walks_backward_holds_fp32s_range`), whole blocks of channels.
    rows, length, channels, states = 1, 32, 128, 4
    f32 = jnp.float32
    tokens, rates = jnp.zeros((rows, length, channels), f32), jnp.zeros((channels, states), f32)
    state_rows, skip = jnp.zeros((rows, length, states), f32), jnp.zeros((channels,), f32)
    h0 = jnp.zeros((rows, channels, states), f32)
    dfinal = jnp.zeros_like(h0)

    # (1) Channel 0's entering state `2^-125` held to the last token (no step), read there under `2^126`.
    dy = tokens.at[:, -1, 0].set(2.0 ** 126)
    ones = jnp.ones((rows, length, states), f32)
    *_, dc, _, _ = run(tokens, tokens, rates, state_rows, ones, skip, h0.at[:, 0, 0].set(2.0 ** -125),
                       (dy, dfinal))
    dc = np.asarray(dc, np.float64)
    assert np.all(np.isfinite(dc)), dc
    np.testing.assert_array_equal(dc[:, -1, 0], 2.0)
    np.testing.assert_array_equal(dc[:, -1, 1:], 0.0)

    # (2) The last token's write `x B` (`2^126 * 2`) read by a least-normal `C` under a unit cotangent.
    x = tokens.at[:, -1, 0].set(2.0 ** 126)
    b = state_rows.at[:, -1, 0].set(2.0)
    c = state_rows.at[:, -1, 0].set(2.0 ** -126)
    _, _, ddt, *_ = run(x, tokens, rates, b, c, skip, h0, (tokens.at[:, -1, 0].set(1.0), dfinal))
    ddt = np.asarray(ddt, np.float64)
    assert np.all(np.isfinite(ddt)), ddt
    np.testing.assert_array_equal(ddt[:, -1, 0], 2.0)


def test_the_accurate_forms_hold_the_fast_backwards_least_normal_states():
    """`the_accurate_forms_hold_the_fast_backwards_least_normal_states` on CPU."""
    the_accurate_forms_hold_the_fast_backwards_least_normal_states()


@COMPILES_ON_CPU
@lowers('sm80')
def test_the_channel_walks_backward_holds_three_programs_of_8_tokens_on_an_a100_spill_free():
    """The channel walk's backward at 8 tokens a thread and three programs a multiprocessor compiles
    spill-free for an A100: its state loop holds no step vector of dx's own, its terms taking the sum's
    headroom on the larger of their two factors (row 15543: a subnormal step's lifted step and its inverse
    held there spilled, and the derivation stepped to 16 tokens at two programs)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels import tuning

    rows, length, channels, states = 2, 2048, 256, 16
    operands = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32))

    def trained(*given):
        def scanned(*args):
            with (generation.chosen(selective_scan="mosaic_gpu"),
                  tuning.pinned({selective.Selective: selective.Tiles(64, 8, 3)})):
                return recurrence_chunk.selective_scan(*args, None, None, portable=portable)[0]

        out, pull = jax.vjp(scanned, *given)
        return pull(out)

    (record,) = compile_mosaic_kernels([KernelCase('selective backward, 8 tokens at 3 programs',
                                                   lambda: (trained, operands))], 'sm80')
    assert not mosaic_failures([record]), mosaic_failures([record])
    (backward,) = [kernel for kernel in record['kernels'] if 'selective_scan_backward' in kernel['kernel']]
    assert backward['spilled'] == 0, backward


MAMBA_STEP_TEMPORARIES = 18
"""Mamba-2.8B's mixer training step's planned temporaries on an A100 at eight rows of 2048 tokens
(`test_mamba_2_8bs_training_step_holds_no_fp32_step_on_an_a100`), in bf16 `[B, S, D]` tensors: its step
formed in fp32 before the scan planned past it (row 15339)."""


@COMPILES_ON_CPU
@lowers('sm80')
def test_mamba_2_8bs_training_step_holds_no_fp32_step_on_an_a100():
    """Mamba-2.8B's mixer training step (2560 wide, 5120 channels of 16 states, a rank-160 step) at eight
    rows of 2048 bf16 tokens, compiled for an A100: its planned temporaries within `MAMBA_STEP_TEMPORARIES`
    bf16 `[B, S, D]` tensors, its step formed inside the scan's walks from its pre-activation and bias
    (`selective.Scan.stepped`, mamba_ssm's `delta_bias` with `delta_softplus`): formed before the scan, the
    step `[B, S, D]` in fp32 was held in both the walks' layouts for the backward (row 15339)."""
    from kernel_compile import lowered_for

    layer = Mamba(emb_features=2560, intermediate_size=5120, state_size=16, time_step_rank=160,
                  dtype=jnp.bfloat16)
    rows, length, channels = 8, 2048, 5120
    x = jax.ShapeDtypeStruct((rows, length, 2560), jnp.bfloat16)
    with generation.assumed('sm80'):
        params = jax.eval_shape(layer.init, jax.random.key(0), x)

    def step(params, x):
        return jax.grad(lambda p, x: jnp.sum(jnp.asarray(layer.apply(p, x), jnp.float32)),
                        argnums=(0, 1))(params, x)

    held = lowered_for(step, (params, x), 'sm80').compile().memory_analysis().temp_size_in_bytes
    tensors = held / (rows * length * channels * jnp.dtype(jnp.bfloat16).itemsize)
    assert tensors <= MAMBA_STEP_TEMPORARIES, f"{tensors:.2f} bf16 [B, S, D] tensors of temporaries"


def the_unforked_blocked_forward_holds_edge_cases(*, affine: bool = False) -> None:
    """Native-capable public `recurrence_chunk.selective_scan` witnesses for `blocked_forward` (row 7878):
    deep single-token decay (`log_d = -128`) across warp boundaries and within a multi-item thread,
    opposing-bucket cancellation in a 4-item thread (`carry=2^111`, `[-2^110, -2^110, 1, 0]`), FP32
    overflow-edge rounding (`FLT_MAX`), and BF16 big-bucket compensation (`2^88`). Runs interpreted on CPU
    and natively through `_log_scanned` + `blocked_forward` in `test_gpu_recurrence.selective_cells`."""
    from reference_error import assert_fp32_reduction_bound

    def checked(*values):
        # Exact finite cancellation at extreme magnitudes belongs to the accurate form.
        with generation.run_precision(dataclasses.replace(generation.numerics(), forms='accurate')):
            return _routed_selective(*values, affine=affine)
    run = jax.jit(checked)
    rows, channels, states = 1, 128, 16
    carried = np.float32(2.0 ** 120)
    expected_deep = np.float64(carried) * np.exp(np.float64(-128.0))
    d_zero = jnp.zeros((channels,), jnp.float32)
    a_deep = jnp.full((channels, states), -128.0, jnp.float32)

    # 1. Single-token log_d = -128 across warp boundary (token 64 of 128) and in-thread write+decay
    # (write 2^120 at token 0, log_d = -128 at token 1 in a 256-token block, 2 items/thread).
    for length, at, write_first in ((128, 64, False), (256, 1, True)):
        x = jnp.zeros((rows, length, channels), jnp.float32)
        dt = jnp.zeros((rows, length, channels), jnp.float32).at[:, at, :].set(1.0)
        b = jnp.zeros((rows, length, states), jnp.float32)
        c = jnp.zeros((rows, length, states), jnp.float32).at[:, :, 0].set(1.0)
        h0 = jnp.zeros((rows, channels, states), jnp.float32)
        if write_first:
            x = x.at[:, 0, :].set(carried)
            dt = dt.at[:, 0, :].set(1.0).at[:, 1, :].set(128.0)
            b = b.at[:, 0, 0].set(1.0)
            a_case = jnp.zeros((channels, states), jnp.float32).at[:, 0].set(-1.0)
        else:
            h0 = h0.at[:, :, 0].set(carried)
            a_case = a_deep
        y, final = run(x, dt, a_case, b, c, d_zero, h0)
        y_tail = np.asarray(y[:, at:, :], np.float64)
        assert np.all(np.isfinite(y_tail)) and np.all(y_tail != 0.0)
        assert_fp32_reduction_bound(y_tail, np.full_like(y_tail, expected_deep),
                                    np.full_like(y_tail, abs(expected_deep)), length)
        f0 = np.asarray(final[:, :, 0], np.float64)
        assert_fp32_reduction_bound(f0, np.full_like(f0, expected_deep),
                                    np.full_like(f0, abs(expected_deep)), length)

    # A write-only thread prefix still needs the unit after a large write: the real entering state
    # cancels the large term. Threads with no writes must reproduce the preceding thread's state.
    length = 128
    x = jnp.zeros((rows, length, channels), jnp.float32).at[:, 0].set(carried).at[:, 1].set(1)
    coefficient = jnp.zeros((rows, length, states), jnp.float32).at[:, :, 0].set(1)
    h0 = jnp.zeros((rows, channels, states), jnp.float32).at[:, :, 0].set(-carried)
    a_zero = jnp.zeros((channels, states), jnp.float32)
    y, final = run(x, jnp.ones_like(x), a_zero, coefficient, coefficient, d_zero, h0)
    np.testing.assert_array_equal(np.asarray(y[:, :1]), 0)
    np.testing.assert_array_equal(np.asarray(y[:, 1:]), 1)
    np.testing.assert_array_equal(np.asarray(final[:, :, 0]), 1)

    # The first warp's opposing buckets sum to zero before the second warp writes a unit.
    x = jnp.zeros_like(x).at[:, 0].set(2. ** 111).at[:, 1:3].set(-2. ** 110).at[:, 32].set(1.)
    y, final = run(x, jnp.ones_like(x), a_zero, coefficient, coefficient,
                                         d_zero, jnp.zeros_like(h0))
    expected = np.zeros(length, np.float32)
    expected[:2], expected[32:] = (2. ** 111, 2. ** 110), 1.
    np.testing.assert_array_equal(y, np.broadcast_to(expected[None, :, None], y.shape))
    np.testing.assert_array_equal(final[:, :, 0], 1.)

    # Two warp highs are a midpoint at 2H. The rounded-away K belongs to the prefix's low word.
    high, remainder = np.float32(2. ** 120), np.float32(2. ** 97)
    x = jnp.zeros_like(x).at[:, 0].set(high).at[:, 1].set(remainder).at[:, 32].set(high)
    carry = jnp.zeros_like(h0).at[:, :, 0].set(-2 * high)
    y, final = run(x, jnp.ones_like(x), a_zero, coefficient, coefficient, d_zero, carry)
    expected[0], expected[1:32], expected[32:] = -high, remainder - high, remainder
    np.testing.assert_array_equal(y, np.broadcast_to(expected[None, :, None], y.shape))
    np.testing.assert_array_equal(final[:, :, 0], remainder)

    # 2. Opposing-bucket cancellation inside a 4-item thread (512 tokens): carry 2^111 with
    # [-2^110, -2^110, 1, 0] in the last thread must yield [2^110, 0, 1, 1] and final carry 1.
    length = 512
    half = np.float32(2.0 ** 110)
    x_b = jnp.zeros((rows, length, channels), jnp.float32).at[:, -4:, :].set(
        jnp.array([-half, -half, 1.0, 0.0], jnp.float32)[None, :, None])
    dt_b = jnp.zeros((rows, length, channels), jnp.float32).at[:, -4:, :].set(1.0)
    b_b = jnp.zeros((rows, length, states), jnp.float32).at[:, -4:, 0].set(1.0)
    c_b = jnp.zeros((rows, length, states), jnp.float32).at[:, :, 0].set(1.0)
    h0_b = jnp.zeros((rows, channels, states), jnp.float32).at[:, :, 0].set(np.float32(2.0 ** 111))
    y_b, final_b = run(x_b, dt_b, a_zero, b_b, c_b, d_zero, h0_b)
    np.testing.assert_array_equal(np.asarray(y_b[0, -4:, 0]), np.array([half, 0.0, 1.0, 1.0], np.float32))
    np.testing.assert_array_equal(np.asarray(final_b[0, 0, 0]), np.float32(1.0))

    # 3. FP32 overflow-edge rounding boundary: true sum 2^128 - 2^103 - 2^70 rounds to FLT_MAX, not inf.
    p = np.float32(3.0 * 2.0 ** 109)
    edge = np.array([2.0 ** 127, 2.0 ** 127, -p - 2.0 ** 102, p, -p - 2.0 ** 102 - 2.0 ** 87, p,
                     2.0 ** 87 - 2.0 ** 70], np.float32)
    h0_edge = jnp.zeros((rows, channels, states), jnp.float32).at[:, :, :len(edge)].set(edge)
    x0 = jnp.zeros((rows, 32, channels), jnp.float32)
    dt0 = jnp.zeros((rows, 32, channels), jnp.float32)
    b0 = jnp.zeros((rows, 32, states), jnp.float32)
    c_edge = jnp.zeros((rows, 32, states), jnp.float32).at[:, :, :len(edge)].set(1.0)
    y_edge, _ = run(x0, dt0, a_zero, b0, c_edge, d_zero, h0_edge)
    np.testing.assert_array_equal(np.asarray(y_edge), np.finfo(np.float32).max)

    # 4. Big-bucket compensation in BF16 readout: [2^126, 2^111 + 2^88, -2^126, -2^111] -> 2^88.
    big_c = np.array([2.0 ** 126, 2.0 ** 111 + 2.0 ** 88, -(2.0 ** 126), -(2.0 ** 111)], np.float32)
    h0_big = jnp.zeros((rows, channels, states), jnp.float32).at[:, :, :4].set(big_c)
    c4 = jnp.zeros((rows, 32, states), jnp.float32).at[:, :, :4].set(1.0)
    y_big, _ = run(
        x0.astype(jnp.bfloat16), dt0.astype(jnp.bfloat16), a_zero, b0.astype(jnp.bfloat16),
        c4.astype(jnp.bfloat16), d_zero, h0_big)
    np.testing.assert_array_equal(np.asarray(y_big, np.float32), np.float32(2.0 ** 88))


def test_fast_selective_replays_a_nonfinite_state_sum_inside_its_channel_block():
    """Two large positive terms overflow before four finite terms cancel in the public readout, on two
    channels of 128, each in its own repair program's group (`selective.REPAIRED`): those two walked again
    exactly, the rest read as the ordinary scan left them."""
    rows, length, channels, states = 1, 128, selective.block_scan.THREADS, 8
    large = np.float32(2. ** 127)
    x = jnp.zeros((rows, length, channels), jnp.float32)
    flagged = np.isin(np.arange(channels), [5, 77])[:, None]
    held = jnp.where(flagged, jnp.array([large] * 4 + [-large] * 4), 1.)
    h = jnp.broadcast_to(held, (rows, channels, states))
    c = jnp.ones((rows, length, states), jnp.float32)
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms='fast')):
        out, final = jax.jit(functools.partial(_routed_selective, affine=True))(
            x, jnp.ones_like(x), jnp.zeros((channels, states)), jnp.zeros_like(c), c,
            jnp.zeros(channels), h)
    np.testing.assert_array_equal(out, np.broadcast_to(np.where(flagged[:, 0], 0., states), out.shape))
    np.testing.assert_array_equal(final, h)


def test_fast_selective_backwards_state_terms_cancel_past_fp32s_range():
    """The fast selective scan's backward, its split forward pinned, where a state's terms pass fp32's range
    before they cancel: channel 5 holds `+-2^127` in eight states under rates of `-2^-7` and no step, every
    token's output cotangent one, so each state's `ddt` term `g A h` is `(T - t) 2^-7 (+-2^127)`, four of them
    past fp32's largest before the other four cancel them, and the rate's `g h dt` a product past fp32's
    largest times a zero step. The forward's outputs and final state as they were (its repair's), every
    gradient its exact value (row 15880: the step's and the rate's were NaN, `g h` formed at no headroom and
    summed so)."""
    rows, length, channels, states = 1, 128, selective.block_scan.THREADS, 8
    large = np.float32(2. ** 127)
    x = jnp.zeros((rows, length, channels), jnp.float32)
    flagged = np.isin(np.arange(channels), [5])[:, None]
    held = jnp.where(flagged, jnp.array([large] * 4 + [-large] * 4), 1.)
    h = jnp.broadcast_to(held, (rows, channels, states))
    c = jnp.ones((rows, length, states), jnp.float32)
    rates = jnp.full((channels, states), np.float32(-2. ** -7))
    dy = jnp.zeros_like(x).at[:, :, 5].set(1.)
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms='fast')):
        (out, final), dx, ddt, da, db, dc, dd, dh = jax.jit(
            lambda *args: with_gradients(functools.partial(_routed_selective, affine=True))(*args[:-1],
                                                                                           args[-1]))(
            x, jnp.zeros_like(x), rates, jnp.zeros_like(c), c, jnp.zeros(channels), h,
            (dy, jnp.zeros_like(h)))
    np.testing.assert_array_equal(out, np.broadcast_to(np.where(flagged[:, 0], 0., states), out.shape))
    np.testing.assert_array_equal(final, h)
    for gradient in (ddt, dx, da, db, dd):
        np.testing.assert_array_equal(gradient, 0.)
    np.testing.assert_array_equal(dc, np.broadcast_to(held[5], dc.shape))
    np.testing.assert_array_equal(dh[0, 5], np.float32(length))
    np.testing.assert_array_equal(np.delete(np.asarray(dh)[0], 5, axis=0), 0.)


def test_fast_selective_backward_replays_the_blocks_its_forward_flagged():
    """The fast forms' flags reach the backward (`Scan.native_io`'s stored table): channel 5's rate
    `A = -3 2^126` passes fp32's range in base 2 (`A log2(e)` is `-inf`), so its forward's ordinary decays
    `exp2(dt A log2(e))` are NaN at its first token's zero step, the forward flags its block and its repair
    walks it at `exp(dt A)`. The backward replays that block the same way: decays of 1 at the zero step and
    `e^-3` at the least normal one `2^-126` after it, every gradient finite (its states held at `1/16`, so the
    step's, four states' `g h A`, is) and C's, `dy h` with only channel 5's output cotangent, its held state
    decayed, `e^(-3 t) / 16` at token `t`: positive and falling while it stays normal at the backward's
    state scale (`selective.STATE_SCALE`). Replayed by the
    ordinary decays, as an unflagged block is, its first decay was NaN and every later one 0 (row 15666: a
    witness of zero steps and writes replayed both ways alike)."""
    rows, length, channels, states = 1, 128, selective.block_scan.THREADS, 4
    x = jnp.zeros((rows, length, channels), jnp.float32)
    dt = jnp.full_like(x, 2. ** -126).at[:, 0, :].set(0.)
    flagged = np.arange(channels) == 5
    rates = jnp.where(flagged[:, None], np.float32(-3. * 2. ** 126), np.float32(-1.))
    rates = jnp.broadcast_to(rates, (channels, states))
    b, c = jnp.zeros((rows, length, states), jnp.float32), jnp.ones((rows, length, states), jnp.float32)
    h = jnp.full((rows, channels, states), 1 / 16, jnp.float32)
    dy = jnp.zeros_like(x).at[:, :, 5].set(1.)
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms='fast')):
        _, *gradients = jax.jit(
            lambda *args: with_gradients(functools.partial(_routed_selective, affine=True))(*args[:-1],
                                                                                           args[-1]))(
            x, dt, rates, b, c, jnp.zeros(channels), h, (dy, jnp.zeros_like(h)))
    for gradient in gradients:
        assert np.all(np.isfinite(gradient)), gradient
    # The tokens whose decayed state stays normal at the backward's state scale (`e^(-3 t) / 16 2^-32 >=
    # 2^-126`, t <= 20): a decay of 0 after the first token, the ordinary's, left them 0, one of 1 held them
    # level.
    held = np.asarray(gradients[4])[:, :21]
    assert np.all(held > 0) and np.all(np.diff(held, axis=1) < 0), held


def _split_pinned(positions: int):
    """The public route (`recurrence_chunk.selective_scan`) on the template, its split scan pinned at
    `positions` tokens a backward thread (`Tiles(32, positions, 1, blocked=True, affine=True)`)."""
    from dew.nn.kernels import tuning

    def routed(*operands):
        tiles = selective.Tiles(32, positions, 1, blocked=True, affine=True)
        with generation.chosen(selective_scan="mosaic_gpu"), tuning.pinned({selective.Selective: tiles}):
            return recurrence_chunk.selective_scan(*operands, None, portable=portable)

    return routed


def _last_token_impulse(length: int):
    """`(operands, (dy, dfinal))` of a call of 128 channels and 16 states whose last token alone writes
    (`dt x B = 1`, every other token's `dt` zero), the final state's cotangent one."""
    rows, channels, states = 1, 128, 16
    bf16, last = jnp.bfloat16, length - 1
    x = jnp.zeros((rows, length, channels), bf16).at[:, last, :].set(1.0)
    b = jnp.zeros((rows, length, states), bf16).at[:, last, :].set(1.0)
    a = jnp.full((channels, states), -1.0, jnp.float32)
    c = jnp.ones((rows, length, states), bf16)
    d = jnp.zeros((channels,), jnp.float32)
    h0 = jnp.zeros((rows, channels, states), jnp.float32)
    return (x, x, a, b, c, d, h0), (jnp.zeros((rows, length, channels), bf16), jnp.ones_like(h0))


def test_a_split_pin_whose_blocks_lower_nowhere_is_refused_before_any_launch():
    """The split scan pinned at three tokens a thread over 2,049 tokens, whose blocks hold no power of two
    of tokens a thread (`selective.SplitBlocks.lowers`, as Mosaic GPU's vectors of them must), is refused
    before any launch (`tuning.Unpinnable`). Taken, its padding and its forward each derived their own
    blocks: padded to 2,304 tokens, its forward walked 2,048, the last token lost and the backward reading
    an entering state and a flag no forward block kept (row 15817)."""
    from dew.nn.kernels import tuning

    operands, cotangents = _last_token_impulse(2049)
    with pytest.raises(tuning.Unpinnable):
        jax.jit(lambda *args: with_gradients(_split_pinned(3))(*args[:-1], args[-1]))(*operands, cotangents)


def the_split_scan_walks_a_ragged_lengths_last_token() -> None:
    """The split scan pinned at eight tokens a thread over 2,049 tokens, its blocks one geometry for its
    padding, forward, flags and backward (`selective.split_blocks`: padded to 3,072, three blocks of 1,024
    each), through the public route, with an impulse at the last token alone: its write `dt x B = 1` lands
    in every state (the final state 1, the last output `C h = 16` over sixteen states), and the final
    state's pullback reaches it (`dx` there 16, each state's `dB` 128 over its channels; row 15817). Runs
    interpreted on CPU and natively in `test_gpu_recurrence.selective_cells`."""
    length = 2049
    last = length - 1
    operands, cotangents = _last_token_impulse(length)
    (y, final), dx, _, _, db, *_ = jax.jit(
        lambda *args: with_gradients(_split_pinned(8))(*args[:-1], args[-1]))(*operands, cotangents)
    np.testing.assert_array_equal(np.asarray(final, np.float64), 1.0)
    np.testing.assert_array_equal(np.asarray(y, np.float64)[:, last, :], 16.0)
    np.testing.assert_array_equal(np.asarray(dx, np.float64)[:, last, :], 16.0)
    np.testing.assert_array_equal(np.asarray(db, np.float64)[:, last, :], 128.0)


def test_the_split_scan_walks_a_ragged_lengths_last_token_interpreted():
    """`the_split_scan_walks_a_ragged_lengths_last_token` interpreted on CPU."""
    the_split_scan_walks_a_ragged_lengths_last_token()


def _deep_held_state(rate: float = -4.0, length: int = 32):
    """`blocked_forward`'s deep-decay regressions' operands (row 7878): one row of `length` fp32 tokens over
    128 channels of 4 states, a zero input, its step one, its rates `rate`, its readout the first state's,
    its entering state `2^120` in that state, and the last token's cotangent its first channel's;
    `(x, dt, A, B, C, D, h0)` and the cotangents `(dy, dfinal)`. Its other states hold and read nothing,
    each a thread's own loop step as sixteen are."""
    rows, channels, states = 1, 128, 4
    x = jnp.zeros((rows, length, channels), jnp.float32)
    dt = jnp.ones((rows, length, channels), jnp.float32)
    a = jnp.full((channels, states), rate, jnp.float32)
    b = jnp.zeros((rows, length, states), jnp.float32)
    c = jnp.zeros((rows, length, states), jnp.float32).at[:, :, 0].set(1.0)
    d = jnp.zeros((channels,), jnp.float32)
    h0 = jnp.zeros((rows, channels, states), jnp.float32).at[:, :, 0].set(np.float32(2.0 ** 120))
    dy = jnp.zeros_like(x).at[:, -1, 0].set(1.0)
    return (x, dt, a, b, c, d, h0), (dy, jnp.zeros_like(h0))


def test_a_deep_single_token_decay_keeps_held_state_finite():
    """The public `recurrence_chunk.selective_scan` at a single token's `log_d = -128` (`exp(-128)` is zero in
    fp32's normal range) over an entering state of `2^120` (`blocked_forward`, row 7878): its output, final
    state and last-token `dC` finite, non-zero and within fp32 reduction rounding of float64."""
    from reference_error import assert_fp32_reduction_bound

    (x, _, a_one, b, c, d, h0), cotangents = _deep_held_state(rate=-128.0)
    length = x.shape[1]
    # The deep decay at the first token alone.
    dt_one = jnp.zeros_like(x).at[:, 0, :].set(1.0)
    (y_one, final_one), *grads_one = _routed_gradients(x, dt_one, a_one, b, c, d, h0, cotangents)
    expected_deep = np.float64(np.float32(2.0 ** 120)) * np.exp(np.float64(-128.0))
    rows, channels = x.shape[0], x.shape[-1]
    assert np.all(np.isfinite(np.asarray(y_one))) and np.all(np.asarray(y_one) != 0)
    assert np.all(np.isfinite(np.asarray(final_one))) and np.all(np.asarray(final_one[:, :, 0]) != 0)
    assert_fp32_reduction_bound(np.asarray(y_one, np.float64), np.full(y_one.shape, expected_deep),
                                np.full(y_one.shape, abs(expected_deep)), length)
    assert_fp32_reduction_bound(np.asarray(final_one[:, :, 0], np.float64),
                                np.full((rows, channels), expected_deep),
                                np.full((rows, channels), abs(expected_deep)), length)
    dc_one = float(np.asarray(grads_one[4])[0, -1, 0])
    assert np.isfinite(dc_one) and dc_one > 0.0
    assert_fp32_reduction_bound(np.array([dc_one]), np.array([expected_deep]), np.array([abs(expected_deep)]),
                                length)


def test_a_deep_decay_over_many_tokens_keeps_held_state_finite():
    """The public `recurrence_chunk.selective_scan` over 32 tokens of `log_d = -4` from an entering state of
    `2^120` (`blocked_forward`, row 7878): its last output, final state and last-token `dC` finite and
    non-zero."""
    operands, cotangents = _deep_held_state()
    (y, final), *grads = _routed_gradients(*operands, cotangents)
    assert np.all(np.isfinite(np.asarray(y))) and np.all(np.asarray(y[:, -1, :]) != 0)
    assert np.all(np.isfinite(np.asarray(final))) and np.all(np.asarray(final[:, :, 0]) != 0)
    assert np.isfinite(float(np.asarray(grads[4])[0, -1, 0])) and float(np.asarray(grads[4])[0, -1, 0]) > 0.0


@pytest.mark.check1_shards(seeds=8, per_task=2)
def test_a_48_token_chunks_deep_held_state_decay_is_as_exact_as_the_portable_scan_interpreted():
    """`selective.selective_scan` in 48-token chunks (`blocked`, a chunk no power of two, not refused) over a
    deep decay (`log_d` about -4 a token) from an entering state about `2^120` (`blocked_forward`, row 7878):
    its output, final state and every gradient on par from float64 with the portable scan's (check 1)."""
    family = bundles.of('sm90', jnp.float32)
    (x, dt, _, b, c, d, _), cotangents = _deep_held_state()
    channels, states = x.shape[-1], c.shape[-1]

    def direct_chunk48(x_, dt_, a_, b_, c_, d_, h0_):
        return selective.selective_scan(x_, dt_, a_, b_, c_, d_, h0_, family=family, chunk=48,
                                        interpret=True, blocked=True)

    def draw(seed: int):
        rng = np.random.default_rng([7878, seed])
        mag = np.float32(rng.uniform(0.75, 1.25) * 2.0 ** 120) if seed else np.float32(2.0 ** 120)
        rate = jnp.full((channels, states), np.float32(rng.uniform(-4.1, -3.9)) if seed else -4.0,
                        jnp.float32)
        h_in = jnp.zeros((x.shape[0], channels, states), jnp.float32).at[:, :, 0].set(mag)
        return (x, dt, rate, b, c, d, h_in), cotangents

    def arm(fn):
        return lambda args, cot: with_gradients(fn)(*args, cot)

    assert_as_exact(jax.jit(arm(direct_chunk48)), jax.jit(arm(portable)), draw,
                    "blocked_forward deep held-state decay", seeds=8, truth_fn=jax.jit(arm(portable)))


@pytest.mark.parametrize('affine', [False, True], ids=['log-prefix', 'float2'])
def test_unforked_blocked_forward_keeps_write_prefix_and_state_cancellation_finite(affine):
    """Public `recurrence_chunk.selective_scan` cancellation regressions (row 7878):
    1. BF16 `[2^25, 1, -2^25, -1]` (and asymmetric `[2^25, 1, -2^25, 2]`) stays exact via compensated buckets.
    2. Skip-after-state controls: fp32 `[+2^127, -2^127]` + `D=2^127` -> `2^127`; bf16 `[+2^25, -2^25]`
       + `D=1` -> `1.0`.
    3. Write-only prefix `[2^127, 2^127, 0, ...]` with `h0 = -2^127` -> `[0, 2^127, ...]`.
    4. State-only cancellation `[2^127, 0, 2^127, -2^127]` -> `2^127`, not NaN."""
    rows, length, channels, states = 1, 32, 128, 16
    big = np.float32(2.0 ** 127)
    a_zero = jnp.zeros((channels, states), jnp.float32)
    d_zero = jnp.zeros((channels,), jnp.float32)
    x0 = jnp.zeros((rows, length, channels), jnp.float32)
    x1 = jnp.ones((rows, length, channels), jnp.float32)
    dt0 = jnp.zeros((rows, length, channels), jnp.float32)
    b0 = jnp.zeros((rows, length, states), jnp.float32)
    c2 = jnp.zeros((rows, length, states), jnp.float32).at[:, :, :2].set(1.0)
    c4 = jnp.zeros((rows, length, states), jnp.float32).at[:, :, :4].set(1.0)

    # BF16 [2^25, 1, -2^25, -1] -> exact 0.0 (preserving balanced readout) and [2^25, 1, -2^25, 2] -> 3.0.
    h_bf16_cancel = (jnp.zeros((rows, channels, states), jnp.float32)
                     .at[:, :, 0].set(np.float32(2.0 ** 25))
                     .at[:, :, 1].set(np.float32(1.0))
                     .at[:, :, 2].set(np.float32(-(2.0 ** 25)))
                     .at[:, :, 3].set(np.float32(-1.0)))
    y_bf16_zero, _ = jax.jit(_routed_selective)(
        x0.astype(jnp.bfloat16), dt0.astype(jnp.bfloat16), a_zero, b0.astype(jnp.bfloat16),
        c4.astype(jnp.bfloat16), d_zero, h_bf16_cancel)
    np.testing.assert_array_equal(np.asarray(y_bf16_zero, np.float32), 0.0)

    h_bf16_asym = h_bf16_cancel.at[:, :, 3].set(np.float32(2.0))
    y_bf16_three, _ = jax.jit(_routed_selective)(
        x0.astype(jnp.bfloat16), dt0.astype(jnp.bfloat16), a_zero, b0.astype(jnp.bfloat16),
        c4.astype(jnp.bfloat16), d_zero, h_bf16_asym)
    np.testing.assert_array_equal(np.asarray(y_bf16_three, np.float32), 3.0)
    the_unforked_blocked_forward_holds_edge_cases(affine=affine)

    # Original skip-after-state controls on public route: fp32 (+2^127, -2^127) + D=2^127 and bf16 + D=1.
    h_fp32 = jnp.zeros((rows, channels, states), jnp.float32).at[:, :, 0].set(big).at[:, :, 1].set(-big)
    y_fp32, _ = jax.jit(_routed_selective)(
        x1, dt0, a_zero, b0, c2, jnp.full((channels,), big, jnp.float32), h_fp32)
    np.testing.assert_array_equal(np.asarray(y_fp32), big)

    h_bf16 = (jnp.zeros((rows, channels, states), jnp.float32)
              .at[:, :, 0].set(np.float32(2.0 ** 25))
              .at[:, :, 1].set(np.float32(-(2.0 ** 25))))
    y_bf16, _ = jax.jit(_routed_selective)(
        x1.astype(jnp.bfloat16), dt0.astype(jnp.bfloat16), a_zero, b0.astype(jnp.bfloat16),
        c2.astype(jnp.bfloat16), jnp.ones((channels,), jnp.float32), h_bf16)
    np.testing.assert_array_equal(np.asarray(y_bf16, np.float32), 1.0)

    # Write-only prefix [2^127, 2^127, 0, ...] with h0 = -2^127 and zero decay.
    x_w = jnp.zeros((rows, length, channels), jnp.float32).at[:, :2, :].set(big)
    dt_w = jnp.ones((rows, length, channels), jnp.float32)
    b_w = jnp.zeros((rows, length, states), jnp.float32).at[:, :, 0].set(1.0)
    c_w = jnp.zeros((rows, length, states), jnp.float32).at[:, :, 0].set(1.0)
    h_neg = jnp.zeros((rows, channels, states), jnp.float32).at[:, :, 0].set(-big)
    y_w, final_w = jax.jit(_routed_selective)(x_w, dt_w, a_zero, b_w, c_w, d_zero, h_neg)
    np.testing.assert_array_equal(np.asarray(y_w)[:, 0, :], np.float32(0.0))
    np.testing.assert_array_equal(np.asarray(y_w)[:, 1:, :], big)
    np.testing.assert_array_equal(np.asarray(final_w)[:, :, 0], big)

    # State-only cancellation [2^127, 0, 2^127, -2^127] with dt = 0, D = 0.
    h_cancel = (jnp.zeros((rows, channels, states), jnp.float32)
                .at[:, :, 0].set(big).at[:, :, 2].set(big).at[:, :, 3].set(-big))
    y_c, _ = jax.jit(_routed_selective)(x0, dt0, a_zero, b0, c4, d_zero, h_cancel)
    np.testing.assert_array_equal(np.asarray(y_c), big)
