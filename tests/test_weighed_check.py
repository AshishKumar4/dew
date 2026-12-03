"""Check 1's conditioning (tests/reference_error.py's `assert_as_exact(..., conditioning=)`, ledger 1714):
where the unweighted check stays undecided with its budget spent, each arm's error weighed by the reference
program's own rounding there (tests/rounding_bound.py's `rounding_scale`), so a fault on the elements a
program computes well shows beside the one it amplifies.

The operation holds both in one row: `amplified`, a value pushed through 2^k and back, k drawn per seed from
0 to 24, whose rounding is up to 2^24 times its own size's and differs by orders from draw to draw, and the
products of the rest, each rounded once. Unweighed, a row's error is its amplified element's, heavy-tailed
across draws, and the check stays undecided over its seeds; weighed, every element's error is in units of
its own rounding."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import widened
from reference_error import GateFailure, Inconclusive, assert_as_exact, null_rate_bound, null_runs
from rounding_bound import rounding_scale

from dew import parity

ROWS, HALF = 1, 16

WEIGHED_SEEDS = 8
"""Check 1's declared seeds here, the unweighted check's and the weighed one's alike: over them and their
REDRAW stage the unweighted check stays undecided on every arm below that its rows do not decide."""

NULL_RUNS = 64
"""The null control's runs: the reference against its reformulation on the same draws, judged as a weighed
site is."""

WEIGHED_DECIDED = 35
"""The null runs the weighed check decides at least: 35 of 64 on armada at 256 conditioned seeds, each run's
draws past both budgets of the run before it (`null_runs`); the unweighted check decides the rest, its
worst-row rule failing some (row 3684; run gate-r12 at fa6c49b25a)."""

CONDITIONED_SEEDS = 256
"""The weighed check's declared seeds here: its heavy class holds one value a draw, some draws exact in both
arms (no paired ratio), so its pooled interval resolves within 1.5 at 256 over the null's runs (64 left 10
of 64 runs undecided; job 20261102233337, paired)."""


def draw(seed: int):
    """A seed's two `[ROWS, HALF]` standard normal operands, float32, and its amplification 2^k."""
    rng = np.random.default_rng([0x1714, 2, seed])
    a, b = (rng.standard_normal((ROWS, HALF)).astype(np.float32) for _ in range(2))
    return a, b, np.float32(2.0 ** int(rng.integers(0, 25)))


def amplified(a, big):
    """`a`'s first element through `big` and back: exact in float64, its float32 rounding big's."""
    return jax.lax.optimization_barrier(a[:, :1] + big) - big


def cancelled(a, big):
    """`amplified` the other way, `big` less `a` taken from `big`: exact in float64, rounded alike."""
    return -(jax.lax.optimization_barrier(big - a[:, :1]) - big)


def reference(a, b, big):
    """Each row's amplified element beside the products of the rest."""
    return jnp.concatenate([amplified(a, big), a[:, 1:] * b[:, 1:]], axis=-1)


def reformulated(a, b, big):
    """The reference's own math reformulated: its amplified element cancelled the other way, its products'
    operands swapped."""
    return jnp.concatenate([cancelled(a, big), b[:, 1:] * a[:, 1:]], axis=-1)


def biased(a, b, big):
    """The reformulated arm (`reformulated`'s cancellation) with every product 8 units of its rounding off."""
    return jnp.concatenate([cancelled(a, big), (a[:, 1:] * b[:, 1:]) * jnp.float32(1 + 2.0 ** -21)],
                           axis=-1)


def failed(dew, label: str, against=reference) -> GateFailure:
    """The failure check 1 decides `dew` against `against` with conditioning, never an Inconclusive."""
    with pytest.raises(GateFailure) as raised:
        assert_as_exact(jax.jit(dew), jax.jit(against), draw, label, seeds=WEIGHED_SEEDS,
                        conditioning=CONDITIONED_SEEDS)
    assert not isinstance(raised.value, Inconclusive) and raised.value.findings
    return raised.value


def test_a_fault_on_the_elements_a_program_computes_well_is_decided_weighed():
    """A product eight units of its rounding off beside the amplified element, cancelled the other way,
    leaves the unweighted check undecided over its seeds, and the weighed check decides it a failure of its
    ratio and rows, under the weighed check's own label."""
    with pytest.raises(Inconclusive):
        assert_as_exact(jax.jit(biased), jax.jit(reference), draw, "a biased product, unweighted",
                        seeds=WEIGHED_SEEDS)
    failure = failed(biased, "a biased product beside an amplified value")
    light = [finding for finding in failure.findings if "['light']" in finding.leaf]
    assert light and {finding.rule for finding in light} <= {"pooled", "row"}
    assert all(finding.leaf.startswith("a biased product beside an amplified value, conditioned")
               for finding in failure.findings)


def test_an_arm_as_exact_as_the_reference_passes_conditioned():
    """The reference's own math, the amplified element cancelled the other way and the products' operands
    swapped, passes as a weighed site is judged."""
    assert_as_exact(jax.jit(reformulated), jax.jit(reference), draw,
                    "the products swapped, cancelled the other way", seeds=WEIGHED_SEEDS,
                    conditioning=CONDITIONED_SEEDS)


def test_an_error_moved_onto_the_amplified_element_fails_decided():
    """An arm that doubles the amplified element's rounding (through 2^(k+1)), its products the reference's,
    the reference's errors (M, 1) against its (2M, 1), fails decided: an error on the amplified element never
    hides behind the rest's."""
    def moved(a, b, big):
        return jnp.concatenate([amplified(a, 2 * big), a[:, 1:] * b[:, 1:]], axis=-1)

    failure = failed(moved, "an error moved onto the amplified element")
    heavy = [finding for finding in failure.findings if "['heavy']" in finding.leaf]
    # A row of one heavy value is held by the gate's factor for one (NARROW_FACTORS): the pooled check
    # decides.
    assert heavy and {finding.rule for finding in heavy} == {"pooled"}


def test_an_element_no_rounding_reaches_must_be_exact_in_every_arm():
    """An element no rounding of the reference's program reaches (`a` copied) must be exact in every arm: an
    arm one unit of its rounding off there fails decided."""
    def copied(a, b, big):
        return jnp.concatenate([a[:, :1], a[:, 1:] * b[:, 1:]], axis=-1)

    def nudged(a, b, big):
        return jnp.concatenate([a[:, :1] * jnp.float32(1 + 2.0 ** -23), a[:, 1:] * b[:, 1:]], axis=-1)

    assert_as_exact(jax.jit(copied), jax.jit(copied), draw, "a copy", seeds=WEIGHED_SEEDS,
                    conditioning=CONDITIONED_SEEDS)
    failed(nudged, "a copy nudged", against=copied)


def test_the_weighed_check_passes_the_reference_against_its_reformulation():
    """The null control, judged as a weighed site is (paired, as the corner sites run): the reference
    against its own math reformulated, the amplified element cancelled the other way and the products'
    operands swapped, on the same draws. Over `NULL_RUNS` runs no verdict the weighed check decides is red,
    and it decides at least `WEIGHED_DECIDED` of them, so the control is never vacuous. The unweighted
    check's own verdicts are not asserted here: its worst-row rule decides some of these heavy-tailed runs
    falsely, the central gate's row 3684, whose own null judges it."""
    verdicts = null_runs(jax.jit(reference), draw, "the reference against its reformulation, weighed",
                         seeds=WEIGHED_SEEDS, runs=NULL_RUNS, dew_fn=jax.jit(reformulated), paired=True,
                         conditioning=CONDITIONED_SEEDS)
    weighed = [verdict for verdict, _, _ in verdicts if verdict.endswith(", conditioned")]
    reds = sum(verdict != "pass, conditioned" for verdict in weighed)
    assert reds == 0, (reds, null_rate_bound(reds, len(weighed)), verdicts)
    assert len(weighed) >= WEIGHED_DECIDED, (len(weighed), verdicts)


def judged_on_its_own(dew, label: str) -> None:
    """dew.parity's `judge` of `dew` against the reference weighed, as a caller of its own draws (the
    library's load-time check) runs it: each draw's two arms, its float64 truth and its inputs, the
    reference's heavy elements over the declared seeds' first draws, classed by its rounding scale at each
    as the suite classes them (`parity.modelled_heavy_masks`)."""
    ours, theirs = jax.jit(dew), jax.jit(reference)

    def truth(inputs):
        with jax.enable_x64(new_val=True):
            return jax.device_get(reference(*widened(inputs)))

    def drawn(seed):
        inputs = draw(seed)
        return jax.device_get(ours(*inputs)), jax.device_get(theirs(*inputs)), truth(inputs), inputs

    def scale(inputs, seed):
        return rounding_scale(reference, *inputs, seed=seed)[1]

    def modelled(seed):
        held = truth(draw(seed))
        return held, jax.tree.structure(held).flatten_up_to(scale(draw(seed), seed))

    conditioning = parity.Conditioning(scale, parity.modelled_heavy_masks(map(modelled,
                                                                              range(CONDITIONED_SEEDS))))
    parity.judge(drawn, CONDITIONED_SEEDS, label, conditioning=conditioning)


def test_leaves_whose_rows_hold_one_value_are_classed_from_the_first_draw_alone():
    """A leaf whose rows hold one value (a scalar loss, a last axis of one) has no heavy element, whatever
    its draws: the classes of a site of such leaves are decided by its first draw's shapes, and its later
    draws, each a run of its reference and its float64 truth, are not read. A leaf of wider rows beside
    them is classed over every draw: its heavy elements are those of the errors pooled, which here are
    not the first draw's."""
    def runs(*errors):
        # Each draw's reference off its truth (zeros) by `errors`' leaves at that draw.
        for draw in zip(*errors, strict=True):
            ran = [np.asarray(error, np.float64) for error in draw]
            yield ran, [np.zeros_like(leaf) for leaf in ran]

    narrow = runs([1.0, 2.0, 3.0, 4.0], [[[1.0], [5.0]]] * 4)
    assert parity.heavy_masks(narrow) == [None, None]
    assert len(list(narrow)) == 3
    # The wide leaf's first draw errs at its first element alone; pooled, each of the other three holds 12
    # of the row's 45 squared, past its uniform share, and the first 9, under it.
    rows = [[[3.0, 0.0, 0.0, 0.0]]] + [[[0.0, 2.0, 2.0, 2.0]]] * 3
    wide = runs([1.0, 2.0, 3.0, 4.0], [[[1.0], [5.0]]] * 4, rows)
    scalar, single, classed = parity.heavy_masks(wide)
    assert scalar is None and single is None and not list(wide)
    np.testing.assert_array_equal(classed, [[False, True, True, True]])


def test_the_librarys_judge_weighs_its_arms_as_the_suite_does():
    """dew.parity's `judge` with a conditioning decides alike: the reformulated arm passes, and the biased
    product, which the unweighted check leaves undecided, fails decided on its light elements."""
    judged_on_its_own(reformulated, "the products swapped, judged on its own")
    with pytest.raises(GateFailure) as raised:
        judged_on_its_own(biased, "a biased product, judged on its own")
    assert not isinstance(raised.value, Inconclusive)
    assert any("['light']" in finding.leaf for finding in raised.value.findings)


def test_a_rounding_reaches_an_element_its_first_derivative_does_not():
    """((a + 2^20) - 2^20 - a)^2 is zero in float64 and 2^-20 or so in float32: its rounding's first
    derivative is zero there, and the scale, read by moving each rounding a rounding's size, is not."""
    def cancelled(a):
        big = jnp.asarray(2.0 ** 20, a.dtype)
        return jnp.square(jax.lax.optimization_barrier(a + big) - big - a)

    value, scale = rounding_scale(cancelled, np.full((4,), 1 + 2.0 ** -10, np.float32))
    assert np.all(value == 0) and np.all(scale > 0)


def test_a_rounding_behind_a_stop_gradient_reaches_its_output():
    """stop_gradient(a * b) holds its product's rounding, which the scale reads, a stop gradient moving
    nothing of a value's own."""
    a, b, _ = draw(0)
    _, scale = rounding_scale(lambda a, b: jax.lax.stop_gradient(a * b), a, b)
    assert np.all(scale > 0)


def test_an_integer_rounds_where_its_float_is_too_narrow_to_hold_it():
    """An int32 past 2^24 converts to float32 with rounding the scale reads; one below converts exactly,
    at no scale."""
    _, scale = rounding_scale(lambda n: n.astype(jnp.float32), np.asarray([2 ** 24 + 1, 3], np.int32))
    assert scale[0] > 0 and scale[1] == 0


def test_a_programs_integer_output_has_no_scale_and_its_float_one_does():
    """A program of a float and an integer output (a product and an argmax) scales its float alone."""
    a, b, _ = draw(0)
    _, (product, chosen) = rounding_scale(lambda a, b: (a * b, jnp.argmax(a, axis=-1)), a, b)
    assert chosen is None and np.all(product > 0)


def test_a_bfloat16_program_is_weighed_at_its_own_rounding():
    """A bfloat16 product's scale is bfloat16's rounding: of the same values, each element's 2^16 times
    float32's (their unit roundoffs' ratio), the taps drawn alike, but for the float64 rounding of each
    displaced value, at most 2^-53 of the product a draw, 2^-36 of it once scaled by 2^16 and doubled for
    both programs."""
    a, b, _ = draw(0)
    narrow_a, narrow_b = a.astype(jnp.bfloat16), b.astype(jnp.bfloat16)
    _, narrow = rounding_scale(lambda a, b: a * b, narrow_a, narrow_b)
    _, wide = rounding_scale(lambda a, b: a * b, narrow_a.astype(jnp.float32), narrow_b.astype(jnp.float32))
    product = np.abs(np.asarray(narrow_a, np.float64) * np.asarray(narrow_b, np.float64))
    assert np.all(np.abs(np.asarray(narrow, np.float64) - np.asarray(wide, np.float64) * 2.0 ** 16)
                  <= 2.0 ** -36 * product)


def test_a_reduce_precision_rounds_at_its_stated_significand():
    """A float32 value rounded to bfloat16's significand in place (`reduce_precision`) is weighed at that
    format's rounding, as a cast to bfloat16 and back is, not at its float32 storage's."""
    a, _, _ = draw(0)
    _, reduced = rounding_scale(lambda a: jax.lax.reduce_precision(a, exponent_bits=8, mantissa_bits=7), a)
    _, cast = rounding_scale(lambda a: a.astype(jnp.bfloat16).astype(jnp.float32), a)
    np.testing.assert_array_equal(reduced, cast)


def test_a_float16_cast_to_bfloat16_rounds():
    """A float16 value cast to bfloat16, a format of the same width but fewer significand bits, rounds: its
    scale is nonzero wherever the value is."""
    a, _, _ = draw(0)
    _, scale = rounding_scale(lambda a: a.astype(jnp.bfloat16), a.astype(jnp.float16))
    assert np.all((np.asarray(scale) > 0) == (a.astype(jnp.float16) != 0))


@pytest.mark.mesh(devices=2)
def test_a_sum_across_devices_is_weighed_as_a_sum_and_a_gather_as_a_move():
    """A program sharded over two devices sums each device's partial product across them (`psum`) and
    gathers an operand (`all_gather`): the device sum's scale is a sum's, over its partial sums' rounding
    and its own, and the gathered operand, a move of an input, rounds nothing."""
    from jax.sharding import PartitionSpec as P

    mesh = jax.make_mesh((2,), ("x",), devices=jax.devices()[:2])
    sharded = jax.shard_map(lambda a, b: (jax.lax.psum(a @ b, "x"), jax.lax.all_gather(a, "x", tiled=True,
                                                                                         axis=1)),
                            mesh=mesh, in_specs=(P(None, "x"), P("x", None)), out_specs=(P(), P()),
                            check_vma=False)
    a, b, _ = draw(0)
    placed = (jax.device_put(a, jax.NamedSharding(mesh, P(None, "x"))),
              jax.device_put(b.T, jax.NamedSharding(mesh, P("x", None))))
    _, (summed, gathered) = rounding_scale(sharded, *placed)
    assert np.all(summed > 0) and np.all(gathered == 0)


def test_a_sharded_weighed_site_judges_its_weighed_check_from_its_own_map_tasks(monkeypatch, tmp_path):
    """A weighed site run as CI's map and judge: map tasks over the plan's units (tools/armada/ci.py
    `draws_of`), its unweighted units first, then its weighed check's past them, each task drawing and
    recording only its own check's units, so each check's tasks cost its own draws; its judge, drawing
    nothing, defers to the weighed check where the unweighted stays undecided and decides it from the
    weighed tasks' records, as a run that drew every unit itself does: the biased product fails on its light
    class, the reformulation passes."""
    from map_judge import DRAWS, POOL, RECORDS

    plain, weighed = 5 * WEIGHED_SEEDS, 5 * CONDITIONED_SEEDS

    for name, dew in (("biased", biased), ("reformulated", reformulated)):
        label = f"a sharded weighed site, {name}"
        for start in [*range(0, plain, 16), *range(plain, plain + weighed, 320)]:
            stop = min(start + (16 if start < plain else 320), plain if start < plain else plain + weighed)
            monkeypatch.setenv(DRAWS, f"{start}:{stop}")
            task = tmp_path / name / f"task {start}"
            monkeypatch.setenv(RECORDS, str(task))
            assert_as_exact(jax.jit(dew), jax.jit(reference), draw, label, seeds=WEIGHED_SEEDS,
                            conditioning=CONDITIONED_SEEDS)
            # A task draws its own check's units alone: one record, the other check's none.
            assert len(list(task.glob("*.pkl"))) == 1
        monkeypatch.delenv(DRAWS)
        monkeypatch.delenv(RECORDS)
        monkeypatch.setenv(POOL, str(tmp_path / name))
        judged = jax.jit(dew), jax.jit(reference), draw, label
        if name == "biased":
            with pytest.raises(GateFailure) as raised:
                assert_as_exact(*judged, seeds=WEIGHED_SEEDS, conditioning=CONDITIONED_SEEDS)
            assert not isinstance(raised.value, Inconclusive)
            assert any("['light']" in finding.leaf and finding.leaf.startswith(f"{label}, conditioned")
                       for finding in raised.value.findings)
        else:
            assert_as_exact(*judged, seeds=WEIGHED_SEEDS, conditioning=CONDITIONED_SEEDS)
        monkeypatch.delenv(POOL)


def test_a_compensated_sum_is_weighed_as_its_double_float_pair_rounds():
    """Dew's compensated sum (`dew.nn.precision.compensated_sum`, a reduction whose combine is a double-float
    pair's) is weighed by its pair's bound, `u |sum| + gamma_{n-1}^2 sum |x|` (row 9781: its reduction had no
    rule and refused every program holding one, Gemma 3n's norms among them): of rows whose large terms
    cancel, its scale is below a plain sum's, `(n - 1) u sum |x|`, at every row."""
    from dew.nn.precision import compensated_sum

    rng = np.random.default_rng(9781)
    large = rng.uniform(1e5, 1e6, (8, 32))
    x = jnp.asarray(np.concatenate([large, -large, rng.standard_normal((8, 64))], axis=1), jnp.float32)
    _, compensated = rounding_scale(lambda x: compensated_sum(x, (1,)), x)
    _, plain = rounding_scale(lambda x: jnp.sum(x, axis=1), x)
    assert np.all(np.asarray(compensated) < np.asarray(plain))


def test_a_one_pass_compensated_sum_is_weighed_as_its_pair_and_its_pair_alone_is_weighed():
    """Dew's compensated sum reads its input once (`precision.summed_total`: its double-float pair and the
    plain sum beside it in one reduction) and is weighed as its pair rounds: each draw moves its value by at
    most its two halves' bound, each the pair reduction's own (`summed_pairs`, weighed alone, the guidance
    projection's dot products' reduction, row 8498), and its final addition's one rounding, so its scale is
    within that at every row. A rule halving the one-pass reduction's operands into its pair read the plain
    sum as a third half and doubled the pair's weight; and the pair reduction alone, whose combine
    `compensated_sum` no longer runs, had no rule and was refused."""
    from dew.nn.precision import compensated_sum, summed_pairs

    unit = 2.0 ** -24
    x = jnp.asarray(np.random.default_rng(8498).uniform(-1, 1, (64, 48)), jnp.float32)
    total, scale = rounding_scale(lambda x: compensated_sum(x, (1,)), x)
    _, half = rounding_scale(lambda x: summed_pairs((x, jnp.zeros_like(x)), (1,))[0], x)
    assert np.all(np.asarray(scale) <= 2 * np.asarray(half) + unit * np.abs(np.asarray(total)))


def test_a_power_of_a_float_rounds_as_its_exponent_takes_it():
    """A float raised to a float power (`lax.pow`: Adam's bias correction, `1 - b**count`, row 8752 found its
    step had no rule) is weighed by the most any lowering of it rounds: at a constant exponent of 3, which
    XLA's simplifier writes as `x * x * x`, twice, as the integer power's chain (`lax.integer_pow`) does, so
    its scale is the integer power's; at a half, through XLA's library power (`rounding_bound.POWER`), as
    much, more than a square root's one correctly rounded result."""
    x = jnp.asarray(np.linspace(0.5, 1.5, 64), jnp.float32)
    _, powered = rounding_scale(lambda x: jax.lax.pow(x, jnp.float32(3)), x)
    _, cubed = rounding_scale(lambda x: jax.lax.integer_pow(x, 3), x)
    np.testing.assert_array_equal(np.asarray(powered), np.asarray(cubed))
    _, fractional = rounding_scale(lambda x: jax.lax.pow(x, jnp.float32(0.5)), x)
    _, rooted = rounding_scale(jnp.sqrt, x)
    assert np.all(np.asarray(fractional) > np.asarray(rooted))


def test_a_float_power_is_weighed_alike_at_every_exponent_and_covers_what_xla_errs_by():
    """`lax.pow` is weighed by the most any of its lowerings rounds, one `hlo.power` or the products XLA's
    simplifier writes at a constant exponent (row 10157: an integer exponent was weighed as an integer
    power's chain, so Adam's `1 - b2**t` was scaled a rounding more each step, 999 of them at t = 1000): at 4,
    whose powers here are powers of two (each relative scale computed alike to the bit), its scale relative
    to its value is one number at exponents 7, 50 and 2.5; and it covers what XLA's power errs by against
    float64 where its library's error is largest, results near float32's least normal, and where its
    exponent is a constant expression XLA folds to 3 and writes as `x * x * x`, whose replay reads the sum
    moved off 3 by its own rounding's tap (the review of 3580, F2: 1.48u where 1.31u was charged)."""
    x = jnp.full((3,), 4.0, jnp.float32)
    value, scale = rounding_scale(jax.lax.pow, x, jnp.asarray([7.0, 50.0, 2.5], jnp.float32))
    relative = np.asarray(scale) / np.abs(np.asarray(value))
    np.testing.assert_array_equal(relative, np.full(3, relative[0]))
    rng = np.random.default_rng(10157)
    base = np.asarray(1 - rng.uniform(0, 0.05, 4096), np.float32)
    exponent = np.asarray(rng.uniform(100, 126, 4096) / -np.log2(base.astype(np.float64)), np.float32)
    value, scale = rounding_scale(jax.lax.pow, jnp.asarray(base), jnp.asarray(exponent))
    erred = np.abs(np.asarray(jax.jit(jax.lax.pow)(base, exponent), np.float64) - np.asarray(value))
    assert np.all(erred <= np.asarray(scale))

    def cubed(x):
        return jax.lax.pow(x, jax.lax.add(jnp.ones_like(x), jnp.full_like(x, 2)))

    x = jnp.asarray(np.concatenate([[1 + 1440 * 2.0 ** -23], rng.uniform(0.5, 2, 255)]), jnp.float32)
    value, scale = rounding_scale(cubed, x)
    erred = np.abs(np.asarray(jax.jit(cubed)(x), np.float64) - np.asarray(value))
    assert np.all(erred <= np.asarray(scale))


def test_a_torch_power_is_weighed_with_its_exponent_narrowed_to_its_operands_format():
    """torch's CPU power narrows a scalar exponent to its operand's format before it computes
    (`_dew_torch.rounding._narrowed`, PowKernel.cpp): a bfloat16 4 to the 2 + 2^-7 takes its exponent as 2,
    16 where the power is 16.17, 2.76 of bfloat16's u (the review of 3580, F6), and its scale covers that, as
    a float32 one's covers its own narrowing, over drawn bases at exponents float32 does not hold."""
    torch = pytest.importorskip("torch")
    from _dew_torch.rounding import rounding_scale as torch_scale

    for dtype, unit, exponent, bases in (
            (torch.bfloat16, 2.0 ** -8, 2 + 2.0 ** -7, np.asarray([4.0])),
            (torch.float32, 2.0 ** -24, 1 / 3, np.random.default_rng(3580).uniform(0.01, 100, 4096))):
        narrow = torch.from_numpy(bases).to(dtype)
        wide = narrow.to(torch.float64)
        value, scale = torch_scale(lambda wide=wide, exponent=exponent: torch.pow(wide, exponent), unit)
        erred = np.abs(torch.pow(narrow, exponent).to(torch.float64).numpy() - value)
        assert np.all(erred <= scale)


@pytest.mark.parametrize(("format", "unit", "base", "exponent"), [
    ("bfloat16", 2.0 ** -8, 2.0 ** -60, 2 + 2.0 ** -7),
    ("bfloat16", 2.0 ** -8, -1.0, 257),
    ("bfloat16", 2.0 ** -8, 0.0, 2.0 ** -134),
    ("float32", 2.0 ** -24, 1.0, 1.7976931348623157e308)])
def test_a_torch_powers_scale_covers_the_power_at_its_converted_exponent(format, unit, base, exponent):
    """A torch power's scale is bounded by the power at the exponent its kernel converts to (rows 11844 and
    11845): a bfloat16 2^-60 to the 2 + 2^-7 off by 38% where a derivative's reach gave 33%; `(-1)**257`
    taken as `(-1)**256`, a sign where `log|-1|` is 0; `0**(2^-134)` taken as `0**0`, the exponent a bfloat16
    zero by way of float32, 1 where the power is 0; a float32 1 to float64's largest, its exponent an
    infinity, weighed where its exponent's rounding overflowed."""
    torch = pytest.importorskip("torch")
    from _dew_torch.rounding import rounding_scale as torch_scale

    narrow = torch.tensor([base], dtype=getattr(torch, format))
    wide = narrow.to(torch.float64)
    value, scale = torch_scale(lambda: torch.pow(wide, exponent), unit)
    erred = np.abs(torch.pow(narrow, exponent).to(torch.float64).numpy() - value)
    assert np.all(erred <= scale)


def test_a_torch_powers_move_near_float64s_largest_is_a_finite_distance():
    """A narrowed exponent's power near float64's largest moves its result by the two powers' distance, a
    float64 itself (the review of 3606, F1): a bfloat16 3 * 2^62 to the 16 - 1/32, its exponent taken as 16,
    is 2^1015.4 where its kernel's is 2^1017.4, and the minimum of it and 1 its program takes is weighed
    finitely where the distance divided by u overflowed, a move past every float to the minimum's -inf."""
    torch = pytest.importorskip("torch")
    from _dew_torch.rounding import rounding_scale as torch_scale

    narrow = torch.tensor([3 * 2.0 ** 62], dtype=torch.bfloat16)
    wide, exponent, one = narrow.to(torch.float64), 16 - 1 / 32, torch.ones(1, dtype=torch.float64)
    value, scale = torch_scale(lambda: torch.minimum(torch.pow(wide, exponent), one), 2.0 ** -8)
    erred = np.abs(torch.minimum(torch.pow(narrow, exponent), one.to(narrow.dtype)).to(torch.float64).numpy()
                   - value)
    assert np.all(erred <= scale)


@pytest.mark.parametrize("power", [-1, -2, -3, 2, 5])
def test_an_integer_powers_scale_covers_its_chain_and_a_negative_ones_reciprocal(power):
    """`lax.integer_pow` lowers to its chain of multiplications, and a negative power to the reciprocal of
    that chain, one rounding more: what float32 errs by against float64 over drawn values is within its
    scale (row 10157's sibling: `x**-2`, `1 / (x * x)`, was weighed one rounding, which its 1.5 u miss
    exceeds)."""
    x = np.random.default_rng(10158).uniform(0.5, 2.0, 4096).astype(np.float32)
    value, scale = rounding_scale(lambda x: jax.lax.integer_pow(x, power), jnp.asarray(x))
    erred = np.abs(np.asarray(jax.jit(lambda x: jax.lax.integer_pow(x, power))(x), np.float64)
                   - np.asarray(value))
    assert np.all(erred <= np.asarray(scale))


def test_the_rounding_scale_knows_an_operation_by_its_object():
    """The rounding scale reads each operation's rule by JAX's primitive object: a user's primitive named
    `add`, which doubles its operand, has no rule and is refused, where its name's rule weighed it as one
    rounding of JAX's sum; a correctly rounded division (`dew.nn.precision.divided`) rounds once, as JAX's
    own quotient does, an element's scale the same under either."""
    from jax.extend import core
    from jax.interpreters import mlir

    from dew.nn.precision import divided

    doubling = core.Primitive("add")
    doubling.def_impl(lambda value: value * 2)
    doubling.def_abstract_eval(lambda value: value)
    mlir.register_lowering(doubling, mlir.lower_fun(lambda value: value * 2, multiple_results=False))
    x = jnp.asarray(np.random.default_rng(5371).uniform(0.5, 2.0, (16,)), jnp.float32)
    with pytest.raises(ValueError):
        rounding_scale(lambda x: doubling.bind(x) * x, x)
    _, rounded_once = rounding_scale(lambda x: divided(x * x, x + 1), x)
    _, quotient = rounding_scale(lambda x: (x * x) / (x + 1), x)
    np.testing.assert_array_equal(rounded_once, quotient)


def test_a_reference_is_classed_alike_run_or_recorded():
    """A weighed site's heavy elements are classed by the reference's modelled rounding (its scale squared,
    as a recording keeps it, float32), whether the gate runs the reference (tests/reference_error.py) or a
    recording classed them (tools/recorded_references.py): the same masks over the same draws, however the
    reference's measured errors fall (row 15168: a recording classed by them, a run by its scale). Classed
    by its measured errors, this site's leaf of four (`[3, 0, 0, 0]` then `[0, 2, 2, 2]` thrice) holds its
    first element light; by a scale that reaches its first element most, heavy."""
    truths = [np.zeros((1, 4))] * 4
    scales = [[np.array([[4.0, 1.0, 1.0, 1.0]], np.float32)]] * 4
    modelled = parity.modelled_heavy_masks(zip(truths, scales, strict=True))
    np.testing.assert_array_equal(modelled, [[[True, False, False, False]]])
    measured = parity.heavy_masks(([np.asarray(row, np.float64)], [np.zeros((1, 4))]) for row in
                                  [[[3.0, 0.0, 0.0, 0.0]]] + [[[0.0, 2.0, 2.0, 2.0]]] * 3)
    np.testing.assert_array_equal(measured, [[[False, True, True, True]]])
