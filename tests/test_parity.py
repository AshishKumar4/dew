"""dew.parity's check 1 over a library's own draws: `seeds_for` declares a site's seeds and `judge` judges
them, each draw ours, the reference's and the float64 truth's."""

import numpy as np
import pytest

from dew import parity


def rounded(factor: float = 1.0):
    """`draw(seed)`: 256 float64 values, the reference's and ours each off them by its own normal error of
    1e-6, ours `factor` times larger, both held in float32."""
    def draw(seed: int):
        rng = np.random.default_rng([1305, seed])
        truth = rng.standard_normal(256)
        ours = (truth + factor * 1e-6 * rng.standard_normal(256)).astype(np.float32)
        theirs = (truth + 1e-6 * rng.standard_normal(256)).astype(np.float32)
        return {"x": ours}, {"x": theirs}, {"x": truth}
    return draw


def test_an_equally_exact_arm_passes_at_its_declared_seeds_and_one_three_times_off_fails():
    """An arm as far from float64 as the reference passes check 1 at the count `seeds_for` declares, and
    one three times as far fails it."""
    seeds = parity.seeds_for(rounded(), "equally exact")
    parity.judge(rounded(), seeds, "equally exact")
    with pytest.raises(parity.GateFailure):
        parity.judge(rounded(3.0), seeds, "three times off")




def test_a_value_not_finite_on_the_last_draw_a_site_evaluates_fails_it():
    """A site whose every leaf passes at its first look (64 of its 256 declared seeds, `parity_stages.looks`)
    stops there, and a NaN on the last draw it evaluated fails it, not finite: the hard rules read every
    draw a site evaluates, whatever look its ratio decides at, its own draws or a pool
    past the look a judge holds (seed 100 of 128 pooled). Clean, the same draws pass at that look, drawing no
    seed past it."""
    from dew.parity_stages import looks

    declared = 256
    first = looks(declared)[0]
    drawn = []

    def draw(seed: int, planted: int | None):
        drawn.append(seed)
        ours, theirs, truth = rounded()(seed)
        if seed == planted:
            ours = {"x": ours["x"].copy()}
            ours["x"][3] = np.nan
        return ours, theirs, truth

    parity.judge(lambda seed: draw(seed, None), declared, "clean")
    assert max(drawn) == first - 1
    with pytest.raises(parity.GateFailure) as failed:
        parity.judge(lambda seed: draw(seed, first - 1), declared, "planted")
    assert {finding.rule for finding in failed.value.findings} == {"not finite"}
    for planted, rules in ((None, set()), (100, {"not finite"})):
        pool = parity._drawn_over(lambda seed, planted=planted: draw(seed, planted), examples=False)(0, 128)
        ((over, unresolved),), look, _ = parity.staged_site([pool.between], declared, ["pooled"], [1],
                                                            evaluated=128)
        assert (look, {finding.rule for finding in over}, unresolved) == (first, rules, [])


def _scalars(mine, theirs, worst=None, finite=None) -> parity._Draws:
    """A site's draws of one scalar leaf: Dew's and the reference's log squared errors a seed, each seed's
    worst rows' (`worst`, `[seed, 1, 2]`) and whether its value is finite, none failing where not given."""
    mine, theirs = np.asarray(mine, float)[:, None], np.asarray(theirs, float)[:, None]
    count = len(mine)
    return parity._Draws(["/x"], mine, theirs, np.zeros((count, 1, 2)) if worst is None else worst,
                         [[parity.NO_ZERO_ROWS] for _ in range(count)],
                         np.ones((count, 1), bool) if finite is None else finite, (1,))


def _stopped(draws: parity._Draws, seeds: int, **options) -> tuple[int, set[str], set[str]]:
    """Where check 1 stops a site of `seeds` declared seeds over `draws`, its over findings' rules and its
    unresolved ones'."""
    ((over, unresolved),), look, _ = parity.staged_site([draws.between], seeds, ["site"], [1], **options)
    return look, {finding.rule for finding in over}, {finding.rule for finding in unresolved}


def test_a_judgements_stages_line_names_what_each_look_left_undecided(tmp_path, monkeypatch):
    """A site's stages-log line (check1_judge's STAGES_LOG) names each look its judgement judged and what
    that look left undecided, each finding's leaf, rule, measure and message (its ratio, interval and
    bound): a site of 128 seeds whose Dew and reference errors are drawn alike is undecided at its first
    look (64) and passes at its second, so an owner reads why a site drew past its first look from the log
    alone."""
    import json

    from check1_judge import STAGES_LOG, Verdict, _verdicts

    log = tmp_path / "stages.jsonl"
    monkeypatch.setenv(STAGES_LOG, str(log))
    rng = np.random.default_rng(15409)
    draws = _scalars(rng.standard_normal(640), rng.standard_normal(640))
    _verdicts(lambda index: draws.between, Verdict(128, ("site",), (1,), library=False), [], lambda: None)
    [entry] = [json.loads(line) for line in log.read_text().splitlines()]
    assert entry["look"] == 128
    assert [(each["look"], [(finding["leaf"], finding["rule"]) for finding in each["findings"]])
            for each in entry["looks"]] == [(64, [("site/x", "inconclusive")]), (128, [])]


def test_no_seed_past_a_look_passes_a_look_its_own_seeds_refuse():
    """A judge's pool holds seeds past a look (`evaluated`), every rule but the ratio's reading them all: a
    look its own seeds refuse never passes by them. A site of 64 seeds whose worst row fails over its 64, and
    whose later seeds raise the reference's worst row past it while Dew's error grows ten times, is judged at
    its second stage over all 320, over, as the two stages judged it; and a site of 128 whose reference is
    exact on its first look's 64 seeds alone, Dew's error three times the reference's past them, has no
    ratio at that look and is over at the next (review of the sequential check, P1: each passed at its first
    look)."""
    rng = np.random.default_rng(15409)
    errors = rng.standard_normal(320)
    worst = np.zeros((320, 1, 2))
    worst[:64, 0, 0], worst[64:, 0, 1] = np.log(1e3), np.log(1e6)
    grown = np.concatenate([errors[:64], errors[64:] + 2 * np.log(10)])
    assert _stopped(_scalars(grown, errors, worst), 64, evaluated=320) == (320, {"pooled"}, set())
    exact_first = np.concatenate([np.full(64, -np.inf), np.zeros(576)])
    assert _stopped(_scalars(np.full(640, np.log(9)), exact_first), 128, evaluated=128) == (
        128, {"pooled"}, set())


def test_a_looks_interval_holds_errors_float64_scales_into_its_subnormals():
    """A look's resampled sums (`_look_intervals`) of errors spanning more of a log than float64 holds once
    scaled by their largest are summed by their logs: one seed's error 1.4 times the reference's and every
    other's 744 below it (2.35 times the reference's), the resamples without that seed read 2.35, where
    rounded to float64's least subnormal they read 1, and the first look of a site of 128 seeds passed a
    site it does not decide (review of the sequential check, P1)."""
    mine, theirs = np.full(640, -744.06), np.full(640, -2 * np.log(1.4) - 745.10)
    mine[0], theirs[0] = 0.0, -2 * np.log(1.4)
    from dew.parity_stages import looks

    look, over, unresolved = _stopped(_scalars(mine, theirs), 128)
    assert look > looks(128)[0], (look, over, unresolved)


def test_an_infinite_value_fails_a_look_not_finite_with_no_ratio_read():
    """An infinite value at a site of 128 seeds fails its first look not finite, its leaf left out of the
    look's resampled intervals, whose infinity less the largest was NaN, NumPy's warning raised before any
    finding (review of the sequential check, P1)."""
    errors = np.random.default_rng(10).standard_normal(640)
    mine, finite = errors.copy(), np.ones((640, 1), bool)
    mine[10], finite[10] = np.inf, False
    assert _stopped(_scalars(mine, errors, finite=finite), 128) == (64, {"not finite"}, set())


def test_a_host_class_judged_alone_takes_no_typical_draws_pass():
    """A host class judged alone over every draw it holds (`staged_site`'s `at`, check1_judge's
    `_passes_alone`) is judged as a first stage was, no typical draw passing a leaf its pooled ratio leaves
    undecided: one seed six times off among sixty-three equal ones stays inconclusive (review of the
    sequential check: at its last look, the typical draw passed it)."""
    mine, theirs = np.zeros(64), np.zeros(64)
    theirs[0], mine[0] = 30.0, 30.0 + 2 * np.log(6)
    assert _stopped(_scalars(mine, theirs), 64, at=(64,)) == (64, set(), {"inconclusive"})


def test_a_look_over_a_judges_pool_rates_its_seeds_once():
    """A site whose judge holds draws past a look (`staged_site`'s `evaluated`) judges the look over its own
    seeds and over the pool, each leaf's ratio rated over the look's seeds once for both (the ratio rule
    called once a leaf a look): the two judgements bootstrapped the one prefix twice, 40,000 resamples a
    reference at a sequential site's look (the 06:00 audit's #6)."""
    rated = []

    def passing(ratioed, index, leaf, tails, **_):
        rated.append((len(ratioed.mine), index))

    errors = np.random.default_rng(15520).standard_normal(640)
    for declared, pool in ((128, 640), (32, 160)):
        rated.clear()
        draws = _scalars(errors[:pool], errors[:pool])
        look, over, unresolved = _stopped(draws, declared, evaluated=pool, ratio_rule=passing)
        assert (over, unresolved) == (set(), set()) and rated == [(look, 0)], rated
