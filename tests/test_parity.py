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
    draw a site evaluates, whatever look its ratio decides at (owner, 2026-12-04). Clean, the same draws pass
    at that look, drawing no seed past it."""
    from dew.parity_stages import looks

    declared = 256
    first = looks(declared)[0]
    drawn = []

    def draw(seed: int, planted: bool):
        drawn.append(seed)
        ours, theirs, truth = rounded()(seed)
        if planted and seed == first - 1:
            ours = {"x": ours["x"].copy()}
            ours["x"][3] = np.nan
        return ours, theirs, truth

    parity.judge(lambda seed: draw(seed, planted=False), declared, "clean")
    assert max(drawn) == first - 1
    with pytest.raises(parity.GateFailure) as failed:
        parity.judge(lambda seed: draw(seed, planted=True), declared, "planted")
    assert {finding.rule for finding in failed.value.findings} == {"not finite"}
