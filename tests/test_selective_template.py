"""Mamba's selective scan on the recurrence template (`templates.recurrence.selective`): its output and every
input's gradient on par from float64 with its reference's (`held_to`, check 1): the portable scan's
(`dew.nn.mixers.mamba.selective_scan`) interpreted, whose arithmetic the interpreted template's is, and on a
GPU mamba_ssm's own, which the template ports; one row and packed documents, interpreted off a GPU over two
channel blocks (a block's view of a wider row strided in global memory), and at Falcon Mamba 7B's widths on
a GPU (`tests/test_gpu_recurrence.py`);
and a Mamba layer through its selector under the template's choice (`recurrence_selective.SELECTIVE`) on par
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
from selective_support import mamba_selective_side, selective_draw, selective_xla
from test_recurrence_chunk import ROUTES, against_the_portable_math, on_route
from upstream_support import upstream_arm

from dew.layout import coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.kernels import generation, recurrence_algebra, recurrence_selective, targets
from dew.nn.kernels.chunked_launch import Forked
from dew.nn.kernels.templates import base, bundles, mosaic_sm90, refusals
from dew.nn.kernels.templates.recurrence import selective
from dew.nn.mixers.mamba import Mamba, selective_scan as portable
from dew.parity import MOST_SEEDS
from dew.parity_stages import REDRAW

pytestmark = pytest.mark.kernel


INTERPRETED = interprets()
"""The template interprets off a GPU, by the wgmma bundle, whose rings and barriers the interpreter models;
a GPU tier part's prepare states it as the node's GPU runs it (`generation_support.interprets`)."""


STATES = 4 if INTERPRETED else 16
"""The states a least-width case takes (`SHAPES`): natively Mamba's sixteen; interpreted four, the fewest
whose rows the forward's bulk copies take whole, each state a thread's own loop step as sixteen are, the same
code (the interpreter walks a state loop a callback an access: 229 of a forked cell's 379 cold CPU-s at
sixteen, a CPU profile)."""

SHAPES = {"interpreted": (1, 70, 256, STATES), "planned": (1, 512, 128, 4),
          "falcon-mamba-7b": (2, 2048, 8192, 16)}
"""Each case's rows, tokens, channels and states: a ragged chunk over two channel blocks (`STATES`), a channel
block of 512 tokens whose backward blocks the tuner's token counts set apart (`PLANNED_VARIANTS`) at four
states (a variant's tiles set which thread and block take a token, never a state), and Falcon Mamba 7B's
widths."""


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
    template = taken_scan(dtype, **_schedule(tiles))
    _check_scan(template, lambda seed: draw(dtype, seed, *SHAPES[case], packed),
                f"the selective template, {case}{', packed' if packed else ''}")


def _schedule(tiles):
    return ({} if tiles is None else {"chunk": tiles.chunk, "plan": (tiles.positions, tiles.resident),
                                      "blocked": tiles.blocked, "affine": tiles.affine,
                                      "walks_back": tiles.walks_back})


def _check_scan(template, sample, label):
    # Document starts are fixed structure for every draw, including each stage of the gate.
    _, starts, _ = sample(0)

    def draws(seed):
        inputs, _, dy = sample(seed)
        return (*inputs, dy)

    _check_gradient(scanned(template, starts), scanned(portable, starts), draws, starts, label)


def _check_gradient(template, reference, draws, starts, label):
    """Use the same executable for the portable comparison and the widened truth. Its argument
    dtypes keep the two computations distinct."""
    templated, truth = (jax.jit(with_gradients(fn)) for fn in (template, reference))
    held, drawn = held_to(truth, draws, starts, label, templated)
    assert_as_exact(run_to_run(templated, ATOMIC), held, drawn, label, seeds=FEWEST_SEEDS, truth_fn=truth)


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


def the_template_is_as_exact_over_a_forked_call(layout: str, dtype=jnp.bfloat16, channels: int | None = None):
    """`FORKED[layout]` through the template (`selective_scan`'s `forked`): its output, the row's last state
    and every input's gradient, its given states' included, on par from float64 with the portable scan's
    forked path (`dew.nn.mixers.mamba.selective_scan`'s), over check 1's fewest draws (row 5288), its
    `channels` the least-width shape's where None."""
    _, length, shaped, states = SHAPES["interpreted"]
    channels = shaped if channels is None else channels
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

    suffix = "" if channels == shaped else f", {channels} channels"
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
    flow runs it at 256 (tests/test_gpu_recurrence.py), at sixteen states (`STATES`)."""
    the_template_is_as_exact_over_a_forked_call(layout, channels=128)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_template_is_as_exact_as_its_reference_interpreted(route):
    """`the_template_is_as_exact_as_its_reference` over one row, on the route's bundle (`on_route`)."""
    with on_route(route):
        the_template_is_as_exact_as_its_reference("interpreted", packed=False)


def test_a_scan_shorter_than_a_chunk_is_the_templates():
    """A selective scan of fewer tokens than a chunk (`selective.CHUNK`, a decode step's) is the template's on
    the automatic route, as a longer one is, its forward walking the call's own tokens alone
    (`selective.Scan.tokens`); a scan of no tokens none's, handed over."""
    kernel = recurrence_selective.SELECTIVE.kernel("mosaic_gpu")
    f32, bf16 = jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)

    def case(length):
        return recurrence_selective.SelectiveCase(varying=False, dtype=bf16, state_dtypes=(f32, f32),
                                                  length=length, channels=256, states=16, fast=True,
                                                  family=targets.family("sm90"), call=_call(length))

    with generation.assumed("sm90", interpreted=True):
        assert kernel.refused(case(1)) is None
        assert kernel.refused(case(selective.CHUNK - 1)) is None
        empty = kernel.refused(case(0), forced=True)
    assert empty is not None and empty.code == "tokens", empty


def _most_states(target: str) -> int:
    """The most states, whole rows of B's and C's bulk copies (four fp32 words), whose channel walk a thread
    of `target` holds (`selective.walk_registers`)."""
    held = generation.gpu_target(target).multiprocessor.thread_registers
    return max(states for states in range(4, held, 4) if selective.walk_registers(states) <= held)


def test_a_scans_states_take_the_template_where_its_walk_holds_them():
    """A selective scan's gradient takes the template at as many states as its channel walk holds in a
    thread's registers (`selective.walk_registers`), its derivation's own fit (`Selective.fits`), where
    every scan past Mamba's 16 states once took the portable math; past them no config of the template
    holds it, and the route hands it to the portable math (`SELECTIVE`'s 'launch'). A forward alone past
    them takes the split forward, which holds its states in shared memory, on an H100 under the fast forms
    (`selective.splits`)."""
    kernel = recurrence_selective.SELECTIVE.kernel("mosaic_gpu")
    f32, bf16 = jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16)
    most = _most_states("sm90")

    def case(states, training: bool):
        return recurrence_selective.SelectiveCase(varying=False, dtype=bf16, state_dtypes=(f32, f32),
                                                  length=512, channels=256, states=states, fast=True,
                                                  family=targets.family("sm90"),
                                                  call=_call(512, states, training=training))

    with generation.assumed("sm90", interpreted=True):
        assert most > 16 and kernel.refused(case(most, training=True)) is None
        past = kernel.refused(case(most + 4, training=True))
        assert kernel.refused(case(most + 4, training=False)) is None
        split = selective.SELECTIVE.derived(_bound(512, most + 4), generation.gpu_target())
    assert past is not None and past.code == "launch", past
    assert split is not None and split.blocked, split


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param(name, marks=lowers(name)) for name in ('sm80', 'sm90')])
def test_a_training_step_at_the_most_states_its_walk_holds_compiles_spill_free(target):
    """A selective scan's training step at the most states the template's channel walk holds
    (`_most_states`), the template named and its derived config taken (`Selective.derived`), compiled for an
    A100 and an H100: no kernel of it spills (`mosaic_failures`), the walk's register model within what
    ptxas holds, where the route once refused every scan past 16 states."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    states = _most_states(target)
    operands = (*_operands(512, states)[:2], jax.ShapeDtypeStruct((256, states), jnp.float32),
                *_operands(512, states)[3:])

    def call():
        return _trained, operands

    (record,) = compile_mosaic_kernels([KernelCase(f'selective training, {states} states', call)], target)
    assert not mosaic_failures([record]), mosaic_failures([record])
    # Its forward the channel walk (`forward`'s kernel), whose states the model holds, and its backward.
    names = [kernel['kernel'] for kernel in record['kernels']]
    assert any('selective_scan_backward' in name for name in names), names
    assert any('selective_scan' in name and 'backward' not in name for name in names), names


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_template_is_as_exact_as_its_reference_over_packed_documents_interpreted(route):
    """`the_template_is_as_exact_as_its_reference` over packed documents, on the route's bundle
    (`on_route`)."""
    with on_route(route):
        the_template_is_as_exact_as_its_reference("interpreted", packed=True)


STEPPED = {"walk": None, "split": selective.Tiles(selective.CHUNK, 8, 3, blocked=True, affine=True),
           "walked back": selective.Tiles(selective.CHUNK, 8, 3, walks_back=True)}
"""The launches a stepped call takes (`selective.Scan.stepped`): the channel walk and its blocked backward,
the split float2 scan over token blocks with its own, and the channel walk with the backward walked as it
walks (`selective.walked_backward`)."""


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
@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_a_stepped_call_is_as_exact_as_the_step_formed_before_it_interpreted(forward, packed):
    """The template given the step's pre-activation and its bias (`selective_scan`'s `dt_bias`), its walks
    forming the step as they read it (`Scan.stepped`, mamba_ssm's `delta_bias` with `delta_softplus`): its
    output and every input's gradient, the pre-activation's and the bias's included, on par from float64 with
    the portable scan's of the step formed before it (`algebra.selective_step`, check 1), on each launch it
    takes (`STEPPED`), over one row and packed documents (row 15339)."""
    tiles = STEPPED[forward]
    template = taken_scan(jnp.bfloat16, **_schedule(tiles))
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


def the_template_holds_its_hardest_regime(regime: str, tiles: selective.Tiles | None = None):
    """The template's output and every input's gradient on par from float64 with its reference's (`held_to`:
    mamba_ssm's run live on a GPU, the portable scan's interpreted) in a regime its backward's fixes were
    measured in (`REGIMES`), over check 1's fewest draws of fp32 operands, whose rounding a bf16 draw's hides,
    one row of a ragged chunk over two channel blocks: a backward adding B's and C's gradients through one
    buffer put B's 1.95 times the portable scan's distance with a document at every chunk
    (`selective.PARTIALS`, row 3133); at `tiles` where given (else the device's plan)."""
    _check_scan(taken_scan(jnp.float32, **_schedule(tiles)),
                lambda seed: regime_draw(regime, jnp.float32, seed, *SHAPES["interpreted"]),
                f"the selective template under {regime}")


@pytest.mark.parametrize("backward", [None, selective.Tiles(selective.CHUNK, 8, 3, walks_back=True)],
                         ids=["blocked", "walked"])
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_template_holds_its_hardest_regimes_interpreted(regime, backward):
    """`the_template_holds_its_hardest_regime` off a GPU, which no CPU test held once the regime cases went
    to the GPU flow alone (row 3133), on the device's plan's blocked backward and on the channel walk's
    (`selective.walked_backward`), whose B and C sums take its warps' butterflies and a partial a program."""
    the_template_holds_its_hardest_regime(regime, backward)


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
    scan = functools.partial(recurrence_selective.selective_scan, portable=portable)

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

DECODE_STEPS = 6
"""A held state's case's tokens at a decode cache's steps (`the_layer_is_as_exact_under_the_template`): a
first call of three from a zero state, none laid for it, then three from the state it left, each call its
own chunk (`selective.Selective._chunk`) and its training step's backward the derivation's, the channel
walk's where it prices below the blocked one (`selective.walked_backward`)."""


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
                    f"{f', a held state {held}' if held else ''}"
                    f"{'' if length == 70 else f', {length} tokens'}",
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(with_gradients(run(truth, template=False))))


# Every draw in one task: its setup and compiles outweigh its draws.
@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_a_mamba_layer_is_as_exact_under_the_template_interpreted():
    """`the_layer_is_as_exact_under_the_template` over one row."""
    the_layer_is_as_exact_under_the_template(packed=False, held=None)


@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_a_mamba_layers_decode_steps_are_as_exact_under_the_template_interpreted():
    """`the_layer_is_as_exact_under_the_template` over a decode cache's steps through the template
    (`DECODE_STEPS`)."""
    the_layer_is_as_exact_under_the_template(packed=False, held="through the template", length=DECODE_STEPS)


def dispatched(forms: str, *, named: bool, c_dtype, target: str | None = None, starts=None):
    """The selective scan's dispatch (`recurrence_selective.selective_scan`) under the run's `forms`, the
    template named where `named` (interpreted off a GPU), `C` in `c_dtype` and every other operand as drawn,
    its documents starting where `starts` marks them (a host array, or None), traced for `target` where given
    (lowered for it on any host, its mesh's abstract devices stating that GPU, `generation.gpu_mesh`: an A100
    host's own device lowered a kernel for its cp.async copies, rows 6235 and 6236; never run here): the
    output alone."""
    def run(x, dt, a, b, c, skip):
        named_template = generation.chosen(selective_scan="mosaic_gpu") if named else contextlib.nullcontext()
        lowered_for = contextlib.ExitStack()
        if target is not None:
            lowered_for.enter_context(generation.assumed(target))
            lowered_for.enter_context(jax.sharding.use_abstract_mesh(
                generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), target)))
        with (lowered_for, named_template,
              generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms))):
            return recurrence_selective.selective_scan(x, dt, a, b, c.astype(c_dtype), skip, None, starts,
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
    scan's behaviour), at Mamba's 16 states (`ROUTE_CASES`)."""
    shape = (*SHAPES["interpreted"][:3], 16)

    def draws(seed):
        (x, dt, a, b, c, skip), _, dy = draw(jnp.float32, seed, *shape, packed=False)
        return x, dt, a, b, c.astype(c_dtype), skip, dy

    def reference(x, dt, a, b, c, skip):
        return portable(x, dt, a, b, c.astype(jnp.float32), skip, None, None)[0]

    label = (f"the selective scan's dispatch, the template named, under the {forms} forms, C in "
             f"{jnp.dtype(c_dtype).name}")
    _check_gradient(dispatched(forms, named=True, c_dtype=c_dtype), reference, draws, None, label)


SHORT = (1, 3, 8, 31)
"""Calls shorter than a chunk (`selective.CHUNK`), each its own chunk (`Selective._chunk`): a decode step's
one token, an odd count, a power of two and a chunk less one."""


@pytest.mark.parametrize("packed", [False, True], ids=["one row", "packed"])
@pytest.mark.parametrize("length", SHORT)
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_a_short_scan_through_its_dispatch_is_as_exact_as_its_reference(length, packed):
    """A scan of fewer tokens than a chunk through its dispatch with the template named (interpreted here),
    its config derived as a call's is: its forward walking the call's own tokens as its chunk, no zero state
    or resets laid for it, and its training step's backward the derivation's, the channel walk's where it
    prices below the blocked one (`selective.walked_backward`): its output and every input's gradient on par
    from float64 with the portable scan's (`held_to`, check 1), one row over two channel blocks, documents
    starting a third and two thirds in where `packed`."""
    rows, _, channels, states = SHAPES["interpreted"]
    starts = draw(jnp.bfloat16, 0, rows, length, channels, states, packed)[1]

    def draws(seed):
        inputs, _, dy = draw(jnp.bfloat16, seed, rows, length, channels, states, packed)
        return (*inputs, dy)

    def reference(x, dt, a, b, c, skip):
        return portable(x, dt, a, b, c, skip, None, starts)[0]

    label = f"the selective scan's dispatch, {length} tokens{', packed' if packed else ''}"
    _check_gradient(dispatched("fast", named=True, c_dtype=jnp.bfloat16, starts=starts), reference, draws,
                    starts, label)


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
@pytest.mark.parametrize('case', ['one sequence', 'packed', 'walked'])
def test_the_backward_holds_its_registers_at_the_residency_it_launches(case):
    """The selective scan's backward over Mamba's 16 states compiled for an H100 (`kernel_compile`): blocked
    over 2048 tokens at its derived residency (`selective.backward_plan`), its documents packed or not, and
    walked by its channels (`selective.walked_backward`) over Mamba-1 2.8B's eight rows of the most tokens
    whose registers its model holds a thread (`selective.walked_back_registers`), at the programs it plans
    there: its launch spills nothing at the registers that residency leaves a thread
    (`mosaic.compiler_params`' `resident`), so a backward whose need grows past its share fails here rather
    than spilling on the GPU (rows 3589, 3801)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    walked = case == 'walked'
    target = generation.gpu_target('sm90')
    held = target.multiprocessor.thread_registers
    most = max(t for t in range(1, selective.CHUNK) if selective.walked_back_registers(t) <= held)
    rows, length, channels, states = (8, most, 5120, 16) if walked else (1, 2048, 256, 16)
    operands = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32))
    starts = jax.ShapeDtypeStruct((rows, length), bool) if case == 'packed' else None
    programs = selective.backward_programs(selective.walked_back_registers(length), target)
    planned = ({"chunk": length, "walks_back": True, "plan": (selective.backward_plan(target)[0], programs)}
               if walked else {})

    def call():
        def trained(x, dt, A, B, C, D, starts=None):
            def scanned(*given):
                return selective.selective_scan(*given, starts=starts, family=mosaic_sm90.WGMMA, **planned)[0]

            out, pull = jax.vjp(scanned, x, dt, A, B, C, D)
            return pull(out)

        return (trained, (*operands, starts)) if starts is not None else (trained, operands)

    (record,) = compile_mosaic_kernels([KernelCase(f'selective backward, {case}', call)], 'sm90')
    assert not mosaic_failures([record]), mosaic_failures([record])
    name = 'selective_scan_backward_walked' if walked else 'selective_scan_backward'
    assert [kernel for kernel in record['kernels'] if name in kernel['kernel']], record


def _blocked_plan(affine: bool = False):
    from dew.nn.kernels import tuning

    target = generation.gpu_target() if generation.backend() == 'gpu' else generation.interpreted_target()
    # A pin bypasses cold spill certification. Leave the whole warpgroup register file available
    # for the blocked replay's log and write words; both dtype binaries are compiled below.
    positions, _ = selective.backward_plan(target)
    tiles = selective.Tiles(selective.CHUNK, positions, 1, blocked=True, affine=affine)
    return tuning.pinned({selective.Selective: tiles})


def _routed_selective_case(operands, *, forked=None, affine: bool = False):
    """Build a routed `recurrence_selective.selective_scan` VJP case for `compile_mosaic_kernels`."""
    from dew.nn.mixers import mamba

    def portable(x, dt, A, B, C, D, state, starts, **kwargs):
        return mamba.selective_scan(x, dt, A, B, C, D, state=state, starts=starts, **kwargs)

    def trained(*given):
        def scanned(*args):
            with generation.chosen(selective_scan="mosaic_gpu"):
                if forked is None:
                    with _blocked_plan(affine):
                        return recurrence_selective.selective_scan(*args, None, None, portable=portable)[0]
                return recurrence_selective.selective_scan(*args, forked.firsts, portable=portable,
                                                           loads=forked.loads, stores=forked.stores,
                                                           held=forked.held)[0]

        out, pull = jax.vjp(scanned, *given)
        return pull(out)

    return trained, operands


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param(name, marks=lowers(name)) for name in ('sm80', 'sm90')])
def test_a_routed_forked_training_step_compiles_spill_free(target):
    """A forked call's training step through the selective scan's dispatch
    (`recurrence_selective.selective_scan`, the template named) compiled for an A100 and an H100: its config
    the template's derived one (`Selective.derived`, which steps its backward's tokens down on its compile's
    refusal), so its backward spills nowhere (`mosaic_failures`), where the backward's own plan on an A100, 8
    tokens at two programs, spills (row 12905); a document's state taken up from its table, a slot's load,
    selects each vector of it on a scalar no warpgroup lowering broadcast (row 12904), and the backward's plan
    counts its documents' token vectors (288 bytes spilled on an H100 where it counted none, row 12905)."""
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
    the launch's scope ended, carries the launch that traced its forward (`launch_names.relaunched`), as every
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


@lowers("sm90")
def test_a_selective_scans_kernels_keep_programs_every_process_states():
    """A selective scan's training step's kernels (its forward's channel walk and its backward), lowered for
    an H100: each kernel's program is one every process states, so a hooked launch of it is kept: each
    inlined body of its block scans (`templates.scan`: a block's states, released or in their log form,
    their checkpoints, sums and stripes) a form keyed by its fields, and each loop's flat tree of its
    operands' parts (a scan's `ft_in`, JAX's `flattree`) keyed by its case's fields. Its scans' bodies
    functions local to their calls and its loops' flat trees no key's, its launches were keyed by none,
    lowered again in every process."""
    from kernel_compile import lowered_for

    from dew.nn import programs
    from dew.nn.kernels.templates import kept_lowerings

    traces: list = []
    lowered_for(_trained, _operands(512), "sm90", kept=traces)
    bodies = [equation.params["jaxprs"][0] if "jaxprs" in equation.params else equation.params["jaxpr"]
              for equation in programs.equations(traces[0].jaxpr.jaxpr)
              if equation.primitive in programs.NATIVE_KERNELS]
    assert len(bodies) >= 2 and all(kept_lowerings.hooked_program(body)[1] for body in bodies), [
        kept_lowerings.hooked_program(body)[1] for body in bodies]


def _scanned(*given):
    """A selective scan's output over `given` operands (`_operands`), the template named."""
    from dew.nn.mixers import mamba

    with generation.chosen(selective_scan="mosaic_gpu"):
        return recurrence_selective.selective_scan(*given, None, None, portable=mamba.selective_scan)[0]


def _trained(*given):
    """A selective scan's training step over `given` operands (`_operands`), the template named: its
    output's cotangents pulled back through its Mosaic GPU forward and backward."""
    out, pull = jax.vjp(_scanned, *given)
    return pull(out)


@pytest.mark.parametrize('target', [pytest.param(name, marks=lowers(name)) for name in ('sm90', 'sm100')])
@pytest.mark.parametrize('length', [1, 3, 8, 16, selective.CHUNK])
@pytest.mark.parametrize('product', ['forward', 'training'])
def test_a_decode_steps_scan_lowers_on_the_template(product, length, target):
    """A selective scan of a decode step's tokens, a chunk at most (`selective.CHUNK`), at Mamba-1 2.8B's
    eight rows of 5120 channels, the template named, its forward and its training step lowered for a
    compile-only H100 and B200: one chunk's walk of the call's own tokens (three among them), whose consumers
    prime their rings' first steps (`fed.Feed.primed`), forms no view of a second chunk past its operands,
    where every decode length's forward raised an out-of-bound slice tracing a B200's; the training step's
    backward the channel walk's (`selective.walked_backward`) below a chunk, which its derivation prices
    below the blocked backward's 128-token block a channel, and the blocked one at a chunk's 32 tokens, past
    a thread's registers (`selective.walked_back_registers`); and every kernel carries the launch that traced
    its forward (`launch_names.relaunched`), so a compile that finds one spilling refuses that launch."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    lowered = lowered_for(_scanned if product == 'forward' else _trained,
                          _operands(length, rows=8, channels=5120), target)
    calls = [(call.name, call.launched) for call in kernel_calls(lowered, unrun=True)
             if call.kind == 'mosaic_gpu']
    names = {name for name, _ in calls}
    if product == 'forward':
        # The channel walk, or the split forward with its repair where it prices below (`selective.splits`).
        assert 'selective_scan' in names and names <= {'selective_scan', 'selective_repair'}, calls
    else:
        backward = 'selective_scan_backward_walked' if length < selective.CHUNK else 'selective_scan_backward'
        assert names == {'selective_scan', backward}, calls
    (forward,) = {launched for name, launched in calls if name == 'selective_scan'}
    assert forward is not None and all(launched == forward for _, launched in calls), calls


def _operands(length: int, states: int = 16, *, rows: int = 1, channels: int = 256) -> tuple:
    """A bf16 call's operands as shapes: `rows` rows of `length` tokens, `channels` channels, `states`
    states."""
    return (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32))


def _bound(length: int, states: int = 16):
    """The selective scan's template launch bound to `_operands`' call, interpreted."""
    return selective.SELECTIVE.bind(*_operands(length, states), interpret=True)


def _call(length: int, states: int = 16, *, training: bool = False) -> base.Call:
    """The template bound to `_operands`' call (`templates.base.Call`), interpreted, as its route reads it: a
    gradient's (`training`) as reverse mode runs it."""
    return base.call((selective.SELECTIVE,), *_operands(length, states), interpret=True, training=training)


def test_a_spill_steps_the_kernel_that_spilled():
    """`Selective.derived` past a compile's spill (`refusals.refuse`, a refusals scope): a backward kernel
    that spilled gives the call another config, legal and not the one refused; a forward kernel's spill, whose
    registers no tile sets, leaves the call no config (rows 3851, 3861). Interpreted, the stepped config
    lowers to the default's programs, so its output and gradients on par from float64 are
    `test_the_template_is_as_exact_as_its_reference_interpreted[None]`'s check 1, the same programs on the
    same draws (duplicate census D1); natively the GPU tier's."""
    bound = _bound(SHAPES["interpreted"][1])
    target = generation.gpu_target('sm90')
    with generation.assumed(target):
        derived = selective.SELECTIVE.derived(bound, target)
        identity = refusals._identity(selective.SELECTIVE, bound, generation.gpu_target())
        with refusals.scope():
            refusals.refuse([(identity, derived, {'selective_scan_backward'})])
            stepped = selective.SELECTIVE.derived(bound, target)
        with refusals.scope():
            refusals.refuse([(identity, derived, {'selective_scan'})])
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
@pytest.mark.check1_shards(seeds=8, per_task=8)
def test_every_tuner_variant_is_as_exact_interpreted(tiles):
    """Each config the opt-in tuner may pick (`Selective.variants`, `kernel-templates.md`: every config a
    tuning run may pick held to the gate) that the scan runs apart, interpreted at 512 tokens: the scan's
    output and every input's gradient on par from float64 with the portable scan's (check 1), its backward's
    block, residency and forward chunk each changing which thread and block computes a token (row 12343; at
    70 tokens every token count clamped to one block). Native arithmetic (FMAs, approximate exp2) is the GPU
    tier's to judge."""
    the_template_is_as_exact_as_its_reference("planned", packed=False, tiles=tiles)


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


@pytest.mark.parametrize('length', [5, 129, 2048], ids=['5 tokens', '129 tokens', '2048 tokens'])
def test_a_chunk_walks_no_more_padding_than_the_shortest(length):
    """The forward's derived chunk on an H100's facts walks the call's tokens padded to the shortest chunk's
    (`selective.CHUNK`) and no further, at tiles the template holds legal: 129 tokens walked 256 at a chunk of
    128 before row 3853, where 32 a chunk walks 160; a call shorter than a chunk walks its own tokens as its
    chunk, none padded (`Selective._chunk`). Which chunk the derivation takes is its own."""
    target = generation.gpu_target('sm90')
    bound = _bound(length)
    with generation.assumed(target):
        tiles = selective.SELECTIVE.derived(bound, target)
        assert selective.SELECTIVE.legal(bound, tiles, target)
    shortest = length if length < selective.CHUNK else -(-length // selective.CHUNK) * selective.CHUNK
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
def test_the_forwards_shared_memory_is_what_mosaic_allocates(packed):
    """The forward's shared memory as the template counts it (`forward_scope`, `resources.scratch_bytes`) the
    scratch Pallas states its kernel lowered for an H100 allocates (`lowered_reads.mosaic_launch`), at the
    derived chunk, of a call from a zero state through the public dispatch
    (`recurrence_selective.selective_scan`, the template named), which hands the launch no state, so it streams
    none (`selective.Scan.entering`); and counted for an A100's family, whose walks scope their streams (row
    3854, 3859)."""
    from kernel_compile import lowered_for
    from lowered_reads import mosaic_launch

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import kernel_names, resources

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

    def dispatched(*given):
        with generation.chosen(selective_scan="mosaic_gpu"):
            return recurrence_selective.selective_scan(*given, portable=portable)[0]

    lowered = lowered_for(dispatched, operands, 'sm90')
    calls = [call for call in kernel_calls(lowered, unrun=True) if call.kind == 'mosaic_gpu']
    named = {kernel_names.launch_name(call.name, call.launch): call for call in calls}
    (stated,) = {mosaic_launch(call.ir).scratch for name, call in named.items()
                 if name.startswith('selective_scan__') or name == 'selective_scan'}
    dtypes = (jnp.bfloat16,) * 2
    # An sm90's unpacked call splits its tokens across the threads (`selective.splits`), its program's
    # scratch the split's alone; else the channel walk's chunks' ring.
    scope = (resources.Scope(program=selective.forward_scratch(states, rates=tiles.affine), reduces=False)
             if tiles.blocked else selective.forward_scope(mosaic_sm90.WGMMA, chunk, states, dtypes, packed,
                                                           entering=False))
    counted = resources.scratch_bytes(mosaic_sm90.WGMMA, scope)
    assert counted == stated, (counted, stated)
    ampere = bundles.of('sm80', jnp.bfloat16)
    assert resources.shared_bytes(ampere, selective.forward_scope(ampere, chunk, states, dtypes, packed,
                                                                  entering=False)) > 0


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param(name, marks=lowers(name))
                                    for name in ('sm80', 'sm90', 'sm100')])
@pytest.mark.parametrize('dtype', [jnp.bfloat16, jnp.float32], ids=['bf16', 'fp32'])
@pytest.mark.parametrize('affine', [False, True], ids=['log-prefix', 'float2'])
def test_unforked_blocked_forward_compiles_spill_free(target, dtype, affine):
    """Unforked `blocked_forward` and `backward` (row 7878) compile spill-free across sm80/sm90/sm100 in
    both bf16 and fp32 through routed `recurrence_selective.selective_scan`, with `selective_scan` matching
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
    """Public `recurrence_selective.selective_scan` route choosing `mosaic_gpu`, the split pinned."""
    with generation.chosen(selective_scan="mosaic_gpu"), _blocked_plan(affine):
        return recurrence_selective.selective_scan(*operands, None, portable=portable)


def the_accurate_forms_hold_the_fast_backwards_least_normal_states() -> None:
    """The selective scan's gradients through the public route under the accurate forms (the selector's
    portable math there, `recurrence_selective.SELECTIVE`'s forms requirement) exact where the fast backward,
    its states walked at `selective.STATE_SCALE`, rounds a term below fp32's least normal as a subnormal
    (row 15894): (1) an entering state of `2^-125` read under an output cotangent of `2^126` (`dt = x = B =
    A = D = 0`, `C = 1`), its `dC = 2`; (2) a least-normal `C` under `x = 2^126` and `B = 2` at no step, its
    `ddt = g x B = 2`. Each is one product of its terms, exact in fp32 in any order. Runs on CPU and
    natively in `test_gpu_recurrence.selective_cells`, where the selector's choice is the GPU's."""
    def trained(*values):
        def scanned(*operands):
            return recurrence_selective.selective_scan(*operands, None, portable=portable)

        with generation.run_precision(dataclasses.replace(generation.numerics(), forms='accurate')):
            return with_gradients(scanned)(*values[:-1], values[-1])

    run = jax.jit(trained)
    # The channel walk's shapes, whole blocks of channels.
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
                return recurrence_selective.selective_scan(*args, None, None, portable=portable)[0]

        out, pull = jax.vjp(scanned, *given)
        return pull(out)

    (record,) = compile_mosaic_kernels([KernelCase('selective backward, 8 tokens at 3 programs',
                                                   lambda: (trained, operands))], 'sm80')
    assert not mosaic_failures([record]), mosaic_failures([record])
    (backward,) = [kernel for kernel in record['kernels'] if 'selective_scan_backward' in kernel['kernel']]
    assert backward['spilled'] == 0, backward


MAMBA_STEP_TEMPORARIES = 12
"""Mamba-2.8B's mixer training step's planned temporaries on an A100 at eight rows of 2048 tokens
(`test_mamba_2_8bs_training_step_holds_no_fp32_step_on_an_a100`), in bf16 `[B, S, D]` tensors: 11.01 with
its step formed in the walks and its conv's output, the scan's input, in the layer's dtype (row 15339),
14.01 with that input and its gradient fp32, 20.25 with its step formed in fp32 before the scan: a tensor
of XLA's planner's own drift beside 11.01, the fp32 input's three past it."""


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
    """The public route (`recurrence_selective.selective_scan`) on the template, its split scan pinned at
    `positions` tokens a backward thread (`Tiles(32, positions, 1, blocked=True, affine=True)`)."""
    from dew.nn.kernels import tuning

    def routed(*operands):
        tiles = selective.Tiles(32, positions, 1, blocked=True, affine=True)
        with generation.chosen(selective_scan="mosaic_gpu"), tuning.pinned({selective.Selective: tiles}):
            return recurrence_selective.selective_scan(*operands, None, portable=portable)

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
