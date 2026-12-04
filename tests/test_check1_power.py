"""Check 1's power over a suite's own draws: sequential stopping (`parity.staged_site`, its looks
`parity_stages.looks`, BIBLE §7) passes no more faulted sites than check 1's two stages did, on each fault
and over them all.

The fixture (tools/check1_power_draws.py) holds every third check-1 site of a cold suite, its first
reference's errors from float64 over the seeds its map tasks drew; a site's further seeds, to (1 + REDRAW)
times its declared ones, are its recorded seeds drawn again with replacement, so both procedures read every
draw they ask for. Each of the gate's faults past PARITY (`parity.FAULTS`: ten times off on a tenth of the
draws, three times off on a fifth, every leaf) is planted in every site, and each procedure's passes of a
faulted site counted."""

import numpy as np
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


def _two_stages(draws: parity._Draws, declared: int, power: int) -> bool:
    """Whether check 1's two stages passed `draws`: every leaf at the declared seeds, at check 1's tails, or
    else over all (1 + REDRAW) times as many, the typical-draw rule allowed there."""
    if not any(parity._judgement(draws.between(0, declared), "two stages", power=power)):
        return True
    return not any(parity._judgement(draws, "two stages", typical=True, power=power))


def _sequential(draws: parity._Draws, declared: int, power: int) -> bool:
    (found,), _, _ = parity.staged_site([draws.between], declared, ["sequential"], [power])
    return not any(found)


PLACEMENTS = 3
"""The draws each fault is planted on, each a fixed generator's (a site's index and the placement), so the
counts are the same every run."""


def test_sequential_check_1_passes_no_more_faulted_sites_than_its_two_stages():
    """Of the gate's faults past PARITY, each planted on a share of every site's draws at PLACEMENTS
    placements: sequential check 1 passes no more of the suite's faulted sites than its two stages did, on
    each fault and over them all."""
    sites = _sites()
    passed = {}
    for factor, share in ((10.0, 0.1), (3.0, 0.2)):
        assert np.sqrt(1 - share + share * factor ** 2) > parity.PARITY
        counts = passed[factor, share] = {"two stages": 0, "sequential": 0}
        for at, (mine, theirs, declared, power) in enumerate(sites):
            for placement in range(PLACEMENTS):
                hit = np.random.default_rng([at, placement]).random(len(mine)) < share
                faulted = _draws(np.where(hit[:, None], mine + 2 * np.log(factor), mine), theirs)
                counts["two stages"] += _two_stages(faulted, declared, power)
                counts["sequential"] += _sequential(faulted, declared, power)
    for counts in passed.values():
        assert counts["sequential"] <= counts["two stages"], passed
    assert sum(counts["sequential"] for counts in passed.values()) <= sum(
        counts["two stages"] for counts in passed.values()), passed
