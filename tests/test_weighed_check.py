"""Check 1's conditioning (tests/reference_error.py's `assert_as_exact(..., conditioning=)`, ledger 1714):
where the unweighted check stays undecided with its budget spent, each arm's error weighed by the reference
program's own rounding there (tests/rounding_bound.py's `rounding_scale`), so a fault on the elements a
program computes well shows beside the one it amplifies.

The operation holds both in one row: `amplified`, a value pushed through 2^k and back, k drawn per seed from
0 to 24, whose rounding is up to 2^24 times its own size's and differs by orders from draw to draw, and the
products of the rest, each rounded once. Unweighed, a row's error is its amplified element's, heavy-tailed
across draws, and the check stays undecided over its seeds; weighed, every element's error is in units of
its own rounding."""

import collections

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


def test_a_null_run_both_checks_leave_undecided_on_one_leaf_stays_undecided():
    """The null control's runs at a weighed check of 8 seeds, too few to decide its heavy class: a run the
    unweighted check leaves undecided and the weighed check leaves undecided on that same leaf (the output, by
    its classes) is undecided, its findings the weighed check's own, named under its label
    (`parity.conditioned`), which the unweighted check's undecided leaves are read against
    (`parity.still_undecided`); named under the site's own label, they read as no leaf of it."""
    label = "the reference against its reformulation, a weighed check of 8 seeds"
    verdicts = null_runs(jax.jit(reference), draw, label, seeds=WEIGHED_SEEDS, runs=4,
                         dew_fn=jax.jit(reformulated), paired=True, conditioning=8)
    undecided = [findings for verdict, _, findings in verdicts if verdict == "inconclusive, conditioned"]
    assert undecided, verdicts
    named = parity.conditioned(label)
    assert all(finding.startswith(named) for found in undecided for finding in found), verdicts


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



def test_the_librarys_judge_weighs_its_arms_as_the_suite_does():
    """dew.parity's `judge` with a conditioning decides alike: the reformulated arm passes, and the biased
    product, which the unweighted check leaves undecided, fails decided on its light elements."""
    judged_on_its_own(reformulated, "the products swapped, judged on its own")
    with pytest.raises(GateFailure) as raised:
        judged_on_its_own(biased, "a biased product, judged on its own")
    assert not isinstance(raised.value, Inconclusive)
    assert any("['light']" in finding.leaf for finding in raised.value.findings)



@pytest.mark.parametrize("own", [False, True], ids=["program", "site's own scale"])
def test_a_sharded_weighed_site_judges_its_weighed_check_from_its_own_map_tasks(own, monkeypatch, tmp_path):
    """A weighed site run as CI's map and judge: map tasks over the plan's units (tools/armada/ci.py
    `draws_of`), its unweighted units first, then its weighed check's past them, each task drawing and
    recording only its own check's units, so each check's tasks cost its own draws; its judge, drawing
    nothing, defers to the weighed check where the unweighted stays undecided and decides it from the
    weighed tasks' records, as a run that drew every unit itself does: the biased product fails on its light
    class, the reformulation passes. Weighed by a scale of the site's own (`conditioning_scale`), a weighed
    task walks each draw's scale once, one it both classes and judges held from the one to the other, an
    unweighted task and the judge none."""
    from map_judge import DRAWS, POOL, RECORDS

    plain, weighed = 5 * WEIGHED_SEEDS, 5 * CONDITIONED_SEEDS
    walked: collections.Counter[int] = collections.Counter()

    def counted(inputs, seed):
        walked[seed] += 1
        return rounding_scale(reference, *inputs, seed=seed)[1]

    scaled = {"conditioning": CONDITIONED_SEEDS, **({"conditioning_scale": counted} if own else {})}
    for name, dew in (("biased", biased), ("reformulated", reformulated))[own:]:
        label = f"a sharded weighed site, {name}"
        for start in [*range(0, plain, 16), *range(plain, plain + weighed, 320)]:
            stop = min(start + (16 if start < plain else 320), plain if start < plain else plain + weighed)
            monkeypatch.setenv(DRAWS, f"{start}:{stop}")
            task = tmp_path / name / f"task {start}"
            monkeypatch.setenv(RECORDS, str(task))
            walked.clear()
            assert_as_exact(jax.jit(dew), jax.jit(reference), draw, label, seeds=WEIGHED_SEEDS, **scaled)
            # A task draws its own check's units alone: one record, the other check's none.
            assert len(list(task.glob("*.pkl"))) == 1
            assert (own and start >= plain) == bool(walked) and set(walked.values()) <= {1}, (start, walked)
        monkeypatch.delenv(DRAWS)
        monkeypatch.delenv(RECORDS)
        monkeypatch.setenv(POOL, str(tmp_path / name))
        judged = jax.jit(dew), jax.jit(reference), draw, label
        walked.clear()
        if name == "biased":
            with pytest.raises(GateFailure) as raised:
                assert_as_exact(*judged, seeds=WEIGHED_SEEDS, **scaled)
            assert not isinstance(raised.value, Inconclusive)
            assert any("['light']" in finding.leaf and finding.leaf.startswith(f"{label}, conditioned")
                       for finding in raised.value.findings)
        else:
            assert_as_exact(*judged, seeds=WEIGHED_SEEDS, **scaled)
        assert not walked, walked
        monkeypatch.delenv(POOL)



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


def test_a_reference_is_classed_by_its_modelled_errors_whatever_its_scales_layout():
    """The modelled classing is `heavy_masks`' rule over the reference's modelled errors, each scale (float32)
    against a truth of zeros: a scale broadcast over its leaf's rows or past it (a leading axis of one),
    one stated none on a leaf it classes (an error of none), and one laid out in Fortran order, whose rows
    sum as a C-ordered error's do, so an element at the boundary of its row's uniform share is classed
    alike (8 + 2**-49 against a row summing to 8 + 2**-48); a scalar leaf and a last axis of one have no
    class."""
    tiny = 2.0 ** -25
    rows = np.array([[2, 1, 1, 1, 1, tiny, tiny, tiny], [2, 1, 1, 1, 1, tiny, tiny, tiny]], np.float32)
    later = np.zeros((2, 8), np.float32)
    later[:, 1] = 2.0 ** -26
    truth = [np.zeros((2, 8)), np.zeros((2, 4)), np.zeros((2, 4)), np.zeros((2, 4)), np.zeros(()),
             np.zeros((3, 1))]
    draws = [(truth, [np.asfortranarray(rows), np.array([4.0, 1.0, 1.0, 1.0], np.float32), None,
                      np.array([[[1.0, 2.0, 1.0, 1.0]] * 2], np.float32), np.float32(1.0),
                      np.ones((3, 1), np.float32)]),
             (truth, [np.asfortranarray(later), np.array([4.0, 1.0, 1.0, 1.0], np.float32),
                      np.array([[1.0, 1.0, 1.0, 3.0]] * 2, np.float32),
                      np.array([[[1.0, 2.0, 1.0, 1.0]] * 2], np.float32), np.float32(1.0),
                      np.ones((3, 1), np.float32)])]
    modelled = parity.modelled_heavy_masks(draws)

    def errors(truth, scales):
        # Each scale as it is, unbroadcast, against its leaf's zeros: their difference broadcasts it.
        return ([np.asarray(0.0 if scale is None else scale, np.float32).astype(np.float64)
                 for scale in scales], truth)

    measured = parity.heavy_masks(errors(truth, scales) for truth, scales in draws)
    assert [None if mask is None else mask.tolist() for mask in modelled] == [
        None if mask is None else mask.tolist() for mask in measured]
    assert modelled[0] is not None and modelled[3] is not None and modelled[4] is None and modelled[5] is None


def test_a_program_holding_a_high_level_call_weighs_as_its_expansion_does():
    """The rounding scale reads JAX's high-level calls (`call_hi_primitive`: one of Dew's linear maps,
    `generation.linear_map`, which a model's kernels bind) as the program lowering expands them to
    (`float64_terms.lowered`), each rounding inside weighed as the expansion run bare weighs it: a product's
    one rounding, u times its magnitude. It refused the call by name, which left test_decoder_remat's
    weighed sites unsized."""
    from dew.nn.kernels import generation

    rng = np.random.default_rng(0)
    x, y = (rng.normal(size=8).astype(np.float32) for _ in range(2))

    def bare(x, y):
        return x * y

    def mapped(x, y):
        return generation.linear_map(bare, bare, x, y)

    assert jax.make_jaxpr(mapped)(x, y).jaxpr.is_high
    values, scales = rounding_scale(mapped, x, y)
    bare_values, bare_scales = rounding_scale(bare, x, y)
    np.testing.assert_array_equal(values, bare_values)
    np.testing.assert_array_equal(scales, bare_scales)
    assert (scales > 0).all()


def test_a_program_naming_a_dot_algorithm_weighs_its_products_in_float64():
    """A product that names its dot algorithm (an IEEE float32 one, `F32_F32_F32`) is weighed over the float64
    product of its widened operands at full precision, whatever shape XLA:CPU's elemental dot emits it at: the
    rounding scale named the float64 algorithm instead, which that emitter refused ("Algorithm not supported
    by the ElementalDotEmitter: ALG_DOT_F64_F64_F64"), the weighed check of test_loop_sampled's
    context-encoding decision with it."""
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(3, 5)).astype(np.float32), rng.normal(size=(5, 2)).astype(np.float32)

    def named(x, y):
        return jax.lax.dot(x, y, precision=jax.lax.DotAlgorithmPreset.F32_F32_F32,
                           preferred_element_type=jnp.float32)

    values, scales = rounding_scale(named, x, y)
    np.testing.assert_allclose(values, np.asarray(x, np.float64) @ np.asarray(y, np.float64), rtol=1e-13)
    assert np.isfinite(scales).all() and (scales > 0).all()


def test_a_polynomial_weighs_as_horners_rule_rounds_it():
    """A polynomial (`lax.polynomial`, a derived tangent's series) weighs at 2n times the sum of its terms'
    magnitudes in units of u, Horner's rule's bound for its n products and n sums: one tap of that weight, so
    its scale is that weight in units of u at every element. The rounding scale refused it by name ("no rule
    for polynomial"), test_loop_sampled's weighed check with it."""
    x = np.random.default_rng(2).normal(size=8).astype(np.float32)
    coefficients = (1.0, 0.5, 1 / 6)

    def series(x):
        return jax.lax.polynomial(x, coefficients)

    values, scales = rounding_scale(series, x)
    # The program's coefficients are its float32 constants.
    wide, held = np.asarray(x, np.float64), [np.float64(np.float32(c)) for c in coefficients]
    np.testing.assert_allclose(values, sum(c * wide ** power for power, c in enumerate(held)), rtol=1e-13)
    terms = sum(abs(c) * np.abs(wide) ** power for power, c in enumerate(held))
    # Each draw's displacement is read off the value in float64, 2^-29 of the tap at float32's u
    # (rounding_bound's module docstring).
    np.testing.assert_allclose(scales, 2 * 2 * terms * 2.0 ** -24, rtol=2.0 ** -29)


def _series(x, w):
    """`steps` products and tanh's of `x` through `w`, a static program (no branch its values pick)."""
    for _ in range(4):
        x = jnp.tanh(x @ w) + x
    return jnp.sum(x * x, axis=-1)


def _picked(x, w):
    """A program whose branch its values pick: walked a draw at a time."""
    return jax.lax.cond(jnp.sum(x) > 0, lambda: jnp.tanh(x @ w), lambda: x @ w)


@pytest.mark.parametrize("fn", [_series, _picked], ids=["static", "picked by its values"])
def test_draws_weighed_together_weigh_as_each_alone(fn, monkeypatch):
    """`rounding_scales` walks the draws of one static program together under `jax.vmap`, a chunk at a time,
    each keyed by its own seed, and every other program's a draw at a time: each draw's scales are those its
    own walk gives (`rounding_scale`) at float32, the width check 1 squares them at
    (`parity.modelled_heavy_masks`), a short last chunk among them, and so too where a program's walk runs
    its static steps in compiled spans (row 15628)."""
    import float64_terms
    import rounding_bound
    from rounding_bound import released_scales, rounding_scales

    rng = np.random.default_rng(15628)
    items = [(rng.standard_normal((3, 6)).astype(np.float32), rng.standard_normal((6, 6)).astype(np.float32))
             for _ in range(5)]
    seeds = [11, 12, 13, 14, 15]

    def scales_alike():
        alone = [rounding_scale(fn, *args, seed=seed)[1] for args, seed in zip(items, seeds, strict=True)]
        together = rounding_scales(fn, items, seeds)
        for one, batched in zip(alone, together, strict=True):
            np.testing.assert_array_equal(np.float32(batched), np.float32(one))
        released_scales()

    monkeypatch.setattr(rounding_bound, "BATCH_BYTES", 2 * 6 * 8 * (3 * 6 + 6 * 6 + 3))
    scales_alike()
    # A walk of more steps than a compiled whole holds runs in compiled spans (`float64_terms.SPAN_STEPS`).
    monkeypatch.setattr(rounding_bound, "SPAN_STEPS", 4)
    monkeypatch.setattr(float64_terms, "SPAN_STEPS", 4)
    scales_alike()


def test_a_draw_holding_a_large_value_inside_its_program_is_walked_alone(monkeypatch):
    """`rounding_scales` counts a draw's working set by its largest value anywhere in its program beside its
    inputs and outputs (`rounding_bound._chunk`): a scalar of two vectors' outer product, whose inputs and
    output are small and whose product is the square of their size, is walked a draw at a time where a batch
    of its products would outgrow `BATCH_BYTES` (row 15628)."""
    import rounding_bound
    from rounding_bound import batch_of, released_scales

    def outer(x, y):
        return jnp.sum(jnp.tanh(jnp.outer(x, y)))

    size = 64
    args = (np.ones(size, np.float32), np.ones(size, np.float32))
    # Room for a batch of the inputs and output alone, never for two draws' products.
    monkeypatch.setattr(rounding_bound, "BATCH_BYTES", 8 * (6 * (2 * size + 1) + size * size) * 2 - 8)
    assert batch_of(outer, args) == 1
    monkeypatch.setattr(rounding_bound, "BATCH_BYTES", 8 * (6 * (2 * size + 1) + size * size) * 2)
    assert batch_of(outer, args) == 2
    released_scales()


def test_a_conditioning_with_no_leaf_to_class_draws_once():
    """A reference whose truth holds no leaf to class (a scalar) stops its conditioning at its first draw
    (`parity.modelled_heavy_masks`), before any block of seeds is drawn (row 15628)."""
    from reference_error import _conditioning
    from rounding_bound import released_scales

    drawn = []

    def draw(seed):
        drawn.append(seed)
        return (np.full(4, seed, np.float32),)

    conditioning = _conditioning(lambda x: jnp.sum(x * x), None, draw, range(8))
    assert drawn == [0] and conditioning.heavy == [None]
    released_scales()
