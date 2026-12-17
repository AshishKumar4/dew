"""Completed tools survive SIGKILL; pending actions and policy provenance survive too."""

from dataclasses import replace

import pytest
from episode_support import SAMPLING, build, cohort_snapshot, collect, environment
from tool_policy import GROUPS

from dew.objectives.rl import EpisodeJournal, Task


def kept_scores(state, logits):
    """A logits transform that keeps the scores: a function a journaled policy holds by its import path."""
    del state
    return logits


def test_a_journaled_policy_holding_a_function_is_recorded_by_its_path_and_read_back(tmp_path):
    """A journaled collection whose policy holds a function in its chain (the documented `favor_short`
    kind) writes each episode's policy as the registry records it, the function by its import path, and
    reads the same episodes back; a function no record can name (a lambda) is refused where the collector
    is built, not at its first turn's commit (Train 1208's review F2: the commit crashed in `asdict`'s
    JSON)."""
    from dew.registry import Unrecordable

    sampling = replace(SAMPLING, logits=(kept_scores,))
    trainer, collector = build(environment(), journal=EpisodeJournal(str(tmp_path)), sampling=sampling)
    state = trainer.initial_state()
    episodes = collect(collector, state)
    assert collect(collector, state) == episodes
    assert {episode.sampling.logits for episode in episodes} == {(kept_scores,)}
    with pytest.raises(Unrecordable):
        build(environment(), journal=EpisodeJournal(str(tmp_path / "unnamed")),
              sampling=replace(SAMPLING, logits=(lambda state, logits: logits,)))


def test_a_journaled_cohort_asked_at_another_count_of_its_policys_passes_is_refused(tmp_path):
    """A journaled cohort collected at every pass of its policy and asked again, its weights, step and key
    the same, at a count of a looped policy's passes (`Snapshot.loop_passes`) is refused as a cohort of other
    controls is, before any turn of it replays, and read back where asked as it was collected (row 17291's
    review: the count was no part of the cohort's identity, so its recorded actions replayed at another)."""
    trainer, collector = build(environment(), journal=EpisodeJournal(str(tmp_path)))
    state = trainer.initial_state()
    episodes = collect(collector, state)
    with pytest.raises(ValueError):
        collector.episodes(replace(cohort_snapshot(state), loop_passes=2), [Task("31")], GROUPS)
    assert collect(collector, state) == episodes
