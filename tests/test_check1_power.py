"""Check 1's power over a suite's own draws: sequential stopping (`parity.staged_site`, its looks
`parity_stages.looks`, testing.md, Numerical accuracy) passes no more faulted sites than check 1's two stages
did (TWO_STAGES), on each fault.

The fixture (tools/check1_power_draws.py) holds every third check-1 site of a cold suite, its first
reference's errors from float64 over the seeds its map tasks drew; a site's further seeds, to (1 + REDRAW)
times its declared ones, are its recorded seeds drawn again with replacement, so each procedure reads every
draw it asks for. Each of the gate's faults past PARITY (`parity.FAULTS`: ten times off on a tenth of the
draws, three times off on a fifth, every leaf) is planted in every site, and the sequential procedure's
passes of a faulted site counted against the two stages' (TWO_STAGES)."""

import numpy as np
import pytest
from reference_error import recording

from dew import parity
from dew.parity_stages import staged_units

FIXTURE = "tests/fixtures/check1/power_draws.npz"


def _draws(mine: np.ndarray, theirs: np.ndarray) -> parity._Draws:
    """A site's draws for its ratio alone: no worst row, zero row or value the hard rules would fail."""
    count, leaves = mine.shape
    return parity._Draws([f"/{leaf}" for leaf in range(leaves)], mine, theirs, np.zeros((count, leaves, 2)),
                         [[parity.NO_ZERO_ROWS] * leaves for _ in range(count)],
                         np.ones((count, leaves), bool), (1,) * leaves)


def _sites() -> list[tuple[np.ndarray, np.ndarray, int, int]]:
    """Each site's Dew and reference log squared errors to its last look, its declared seeds and its power."""
    stored = recording(FIXTURE)
    sites, rng = [], np.random.default_rng(0)
    for index in range(len(stored["sites"])):
        mine, theirs = stored[f"{index}.mine"], stored[f"{index}.theirs"]
        declared, power = int(stored[f"{index}.declared"]), int(stored[f"{index}.power"])
        drawn = rng.integers(0, len(mine), staged_units(declared) - len(mine))
        sites.append((np.concatenate([mine, mine[drawn]]), np.concatenate([theirs, theirs[drawn]]),
                      declared, power))
    return sites


def _sequential(draws: parity._Draws, declared: int, power: int) -> bool:
    (found,), _, _ = parity.staged_site([draws.between], declared, ["sequential"], [power])
    return not any(found)


TWO_STAGES = {(10.0, 0.1): 11, (3.0, 0.2): 10}
"""The faulted sites check 1's two stages passed of this fixture's, each fault at its placement (the draws it
is planted on, each a fixed generator's: a site's index and the placement, 0, so the counts are the same every
run): every leaf passing at the declared seeds (`parity._judgement` at check 1's tails), or else over
(1 + REDRAW) times as many, the typical-draw rule allowed there, as the gate's `_staged` judged before
sequential check 1. Recorded, not judged again: the two stages' bootstrap took 1,250 of the test's 1,650 s,
past the fifteen-minute rule. One placement a fault: placements 1 and 2 drew the same fault again and left
sequential check 1 the same room under the two stages' count as placement 0 does (ten times off on a tenth:
11 of 11, 9 of 9, 9 of 9; three times off on a fifth: 9 of 10, 14 of 15, 11 of 12), so a loss of its power
that fails one fails placement 0, at a third of the test's 536 s (train 1657)."""


@pytest.mark.parametrize(("factor", "share"), list(TWO_STAGES))
def test_sequential_check_1_passes_no_more_faulted_sites_than_its_two_stages(factor, share):
    """Of a fault of the gate's past PARITY, planted on a share of every site's draws: sequential check 1
    passes no more of the suite's faulted sites than its two stages did there (TWO_STAGES), so none on any
    fault over them all. A cell a fault, which one test held past the fifteen-minute rule on a core (c550's
    #120, 1,167 CPU-s)."""
    assert np.sqrt(1 - share + share * factor ** 2) > parity.PARITY
    passed = 0
    for at, (mine, theirs, declared, power) in enumerate(_sites()):
        hit = np.random.default_rng([at, 0]).random(len(mine)) < share
        faulted = _draws(np.where(hit[:, None], mine + 2 * np.log(factor), mine), theirs)
        passed += _sequential(faulted, declared, power)
    assert passed <= TWO_STAGES[factor, share], passed
