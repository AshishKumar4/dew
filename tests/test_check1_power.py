"""Check 1's power over a suite's own draws: sequential stopping (`parity.staged_site`, its looks
`parity_stages.looks`, testing.md, Numerical accuracy) passes no more faulted sites than check 1's two stages
did (TWO_STAGES), on each fault at each placement.

The fixture (tools/check1_power_draws.py) holds every third check-1 site of a cold suite, its first
reference's errors from float64 over the seeds its map tasks drew; a site's further seeds, to (1 + REDRAW)
times its declared ones, are its recorded seeds drawn again with replacement, so each procedure reads every
draw it asks for. Each of the gate's faults past PARITY (`parity.FAULTS`: ten times off on a tenth of the
draws, three times off on a fifth, every leaf) is planted in every site, and the sequential procedure's
passes of a faulted site counted against the two stages' (TWO_STAGES)."""

import functools
from collections.abc import Iterator

import numpy as np
import pytest
from reference_error import recording

from dew import parity
from dew.parity_stages import staged_units

FIXTURE = "tests/fixtures/check1/power_draws.npz"


@pytest.fixture(scope="module", autouse=True)
def resamples_drawn_once() -> Iterator[None]:
    """The judge's resamples of a look's seeds are one fixed key's at each count of them
    (`parity._resampled_counts`), so every site judged at a count reads the ones drawn for the first: drawn
    again at every look of every site they were 44% of the test."""
    drawn = parity._resampled_counts

    @functools.cache
    def held(count: int, resamples: int) -> list[tuple[slice, np.ndarray]]:
        return [(rows, counts.astype(np.min_scalar_type(int(counts.max()))))
                for rows, counts in drawn(count, resamples)]

    def read(count: int, resamples: int) -> Iterator[tuple[slice, np.ndarray]]:
        return ((rows, counts.astype(np.float64)) for rows, counts in held(count, resamples))

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(parity, "_resampled_counts", read)
        yield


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


TWO_STAGES = {(10.0, 0.1): (11, 9, 9), (3.0, 0.2): (10, 15, 12)}
"""The faulted sites check 1's two stages passed of this fixture's, each fault at each of its placements (the
draws it is planted on, each a fixed generator's: a site's index and the placement, so the counts are the
same every run): every leaf passing at the declared seeds (`parity._judgement` at check 1's tails), or else
over (1 + REDRAW) times as many, the typical-draw rule allowed there, as the gate's `_staged` judged before
sequential check 1. Recorded, not judged again: the two stages' bootstrap took 1,250 of the test's 1,650 s,
past the fifteen-minute rule."""


@pytest.mark.parametrize(("factor", "share", "placement"), [
    (factor, share, placement) for (factor, share), counts in TWO_STAGES.items()
    for placement in range(len(counts))])
def test_sequential_check_1_passes_no_more_faulted_sites_than_its_two_stages(factor, share, placement):
    """Of a fault of the gate's past PARITY, planted on a share of every site's draws at one placement:
    sequential check 1 passes no more of the suite's faulted sites than its two stages did there
    (TWO_STAGES), so none on any fault over them all. A cell a fault and a placement, each a sixth of the
    whole, which one test held past the fifteen-minute rule on a core (c550's #120, 1,167 CPU-s)."""
    assert np.sqrt(1 - share + share * factor ** 2) > parity.PARITY
    passed = 0
    for at, (mine, theirs, declared, power) in enumerate(_sites()):
        hit = np.random.default_rng([at, placement]).random(len(mine)) < share
        faulted = _draws(np.where(hit[:, None], mine + 2 * np.log(factor), mine), theirs)
        passed += _sequential(faulted, declared, power)
    assert passed <= TWO_STAGES[factor, share][placement], passed
