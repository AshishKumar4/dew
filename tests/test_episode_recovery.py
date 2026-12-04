"""Completed tools survive SIGKILL; pending actions and policy provenance survive too."""

from dataclasses import replace

import pytest
from episode_support import SAMPLING, build, collect, environment

from dew.objectives.rl import EpisodeJournal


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


