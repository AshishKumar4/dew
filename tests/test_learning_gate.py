"""The learning gate (tests/learning_gate.py): its verdicts fail a trainer as often as the t law says, a
trainer with room passes, one short of a claim fails, its sizing declares the units that keep a trainer
like its pilot's false reds under FALSE_RED, and a site that cannot be judged is refused."""

import numpy as np
import pytest
from gate_cases import sharded_site
from learning_gate import FEWEST_UNITS, LearningFailure, assert_learns


def test_a_trainer_with_room_passes_and_one_short_of_a_claim_fails():
    """Sixteen units meeting a claim with room pass; a second claim a unit's spread short of its margin
    on average fails, named; a claim every unit meets alike passes."""
    def units(shift):
        def contrasts(numbers):
            rng = np.random.default_rng([0x1EA3, *numbers.tolist()])
            return {"room": 0.05 + 0.005 * rng.standard_normal(numbers.size),
                    "short": shift + 0.005 * rng.standard_normal(numbers.size),
                    "exact": np.full(numbers.size, 0.01)}
        return contrasts

    assert_learns(units(0.05), "room", units=16)
    with pytest.raises(LearningFailure) as failed_claims:
        assert_learns(units(-0.005), "short", units=16)
    assert failed_claims.value.claims == ("short",)


def test_a_site_that_cannot_be_judged_is_refused():
    """Fewer than FEWEST_UNITS units, contrasts of another count than the units and a contrast that is not
    finite are refused, not judged."""
    with pytest.raises(ValueError):
        assert_learns(lambda numbers: {"claim": np.ones(numbers.size)}, "few", units=FEWEST_UNITS - 1)
    with pytest.raises(ValueError):
        assert_learns(lambda numbers: {"claim": np.ones(numbers.size + 1)}, "count", units=FEWEST_UNITS)
    with pytest.raises(ValueError):
        assert_learns(lambda numbers: {"claim": np.where(numbers == 2, np.nan, 1.0)}, "nan",
                      units=FEWEST_UNITS)


@pytest.mark.parametrize("later", ["adds a failing claim", "omits a claim"])
def test_a_judge_refuses_shards_that_claim_different_things(monkeypatch, tmp_path, later):
    """A sharded site's judge pooling map tasks whose claims differ: a later shard adding a failing claim (its
    contrasts all against it) had its values dropped and the judge passed, and one omitting a claim the
    first holds failed on the missing key; each is refused for what it is, the shards' claims unequal (spec
    alignment, 9047), the map tasks and their judge run as armada runs them (`sharded_site`)."""
    half = FEWEST_UNITS

    def contrasts(numbers):
        rising = np.linspace(0.5, 1.5, numbers.size)
        first = numbers[0] < half
        if later == "adds a failing claim":
            return {"holds": rising} if first else {"holds": rising, "fails": -rising}
        return {"holds": rising, "also": rising} if first else {"holds": rising}

    with pytest.raises(ValueError):
        sharded_site(monkeypatch, tmp_path, [(0, half), (half, 2 * half)],
                     lambda: assert_learns(contrasts, "shards", units=2 * half))


def test_a_judge_refuses_shards_whose_contrasts_fill_another_shards_units(monkeypatch, tmp_path):
    """A sharded site's map tasks each hold one contrast a unit of their own range: one whose contrasts are
    not refuses to publish them, and a judge pooling records that are (a long shard beside a short one, their
    total the units') refuses them rather than judging units one shard never drew (row 9047: an 8/0 split of
    `[0, 4)` and `[4, 8)` passed with t +inf and no evidence for units 4 to 7)."""
    import map_judge

    half = FEWEST_UNITS
    whole = np.linspace(0.5, 1.5, 2 * half)

    def complementary(numbers):
        return {"holds": whole if numbers[0] < half else whole[:0]}

    with pytest.raises(ValueError):
        sharded_site(monkeypatch, tmp_path / "published", [(0, half), (half, 2 * half)],
                     lambda: assert_learns(complementary, "complementary", units=2 * half))
    assert not list((tmp_path / "published").rglob("*.pkl"))
    # Records a map task wrote as it was (no hold of its units), judged as armada pools them.
    for (start, stop), values in {(0, half): whole, (half, 2 * half): whole[:0]}.items():
        monkeypatch.setenv(map_judge.DRAWS, f"{start}:{stop}")
        monkeypatch.setenv(map_judge.RECORDS, str(tmp_path / "pooled"))
        assert map_judge.record_units("complementary", lambda *_, values=values: {"holds": values})
    monkeypatch.delenv(map_judge.DRAWS)
    monkeypatch.setenv(map_judge.POOL, str(tmp_path / "pooled"))
    with pytest.raises(ValueError):
        assert_learns(lambda numbers: {"holds": np.ones(numbers.size)}, "complementary", units=2 * half)

