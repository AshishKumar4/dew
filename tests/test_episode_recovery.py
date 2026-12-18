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


def test_a_journal_an_earlier_dew_wrote_recovers_its_cohort_as_collected(tmp_path):
    """A journal a Dew wrote before a cohort's count of a looped policy's passes named it (its one cohort of
    four turns, `fixtures/episode_journal`), collected at every pass: the same cohort asked again recovers
    under the signature it recorded, a default cohort's controls stating no count, and reads back the
    episodes it recorded, adding no cohort (row 17568: a signature naming the unset count refused every
    journal written before it)."""
    import contextlib
    import json
    import shutil
    import sqlite3
    from pathlib import Path

    from dew.objectives.rl.records import episode_from_record

    journal = tmp_path / "journal"
    shutil.copytree(Path(__file__).with_name("fixtures") / "episode_journal", journal)

    def read(query: str) -> list:
        with contextlib.closing(sqlite3.connect(journal / "rank-0.sqlite")) as connection:
            return connection.execute(query).fetchall()

    recorded = tuple(episode_from_record(json.loads(episode))
                     for (episode,) in read("SELECT episode FROM turns ORDER BY sample"))
    trainer, collector = build(environment(), journal=EpisodeJournal(str(journal)))
    assert collect(collector, trainer.initial_state()) == recorded
    assert read("SELECT COUNT(*) FROM cohorts") == [(1,)]


class _Drawn:
    """A policy's draws as the protocol before a looped model's counts stated them (`EpisodeInference`, no
    `loop_passes`), each call the bound policy's own."""

    def __init__(self, bound):
        self.bound = bound

    def __call__(self, inputs, max_new_tokens, /, *, key, sampling):
        return self.bound(inputs, max_new_tokens, key=key, sampling=sampling)

    def __getattr__(self, name):
        return getattr(self.bound, name)


class _Policy:
    """A policy whose draws are the protocol's before counts (`_Drawn`)."""

    def __init__(self, policy):
        self.policy = policy

    def bind(self, variables, progress):
        return _Drawn(self.policy.bind(variables, progress))

    def __getattr__(self, name):
        return getattr(self.policy, name)


def test_a_policy_of_the_protocol_before_counts_draws_a_default_cohort_and_is_refused_a_counted_one():
    """A policy whose draws take no `loop_passes` (the `EpisodeInference` protocol before a looped model's
    counts) draws a cohort at no count as Dew's own policy draws it (each episode's draws; its environment's
    observations are its own process's), each draw called as the protocol states it, and a cohort asked at a
    count of passes is refused before any environment opens
    (`rollouts.counted`, row 17569: every draw was passed `loop_passes=None` and refused); a count is
    asked of a call that takes it, by name or by its keywords, alone."""
    from dew.inference.rollouts import counted

    def draws(episodes) -> tuple:
        return tuple(tuple(transition.action for transition in episode.transitions) for episode in episodes)

    trainer, collector = build(environment())
    state = trainer.initial_state()
    episodes = collect(collector, state)
    before = replace(collector, policy=_Policy(collector.policy))
    assert draws(collect(before, state)) == draws(episodes)
    with pytest.raises(TypeError):
        before.episodes(replace(cohort_snapshot(state), loop_passes=2), [Task("31")], GROUPS)

    def named(*, key, loop_passes=None):
        del key, loop_passes

    def keywords(**given):
        del given

    assert counted(_Drawn.__call__, None, "a policy") == {}
    assert counted(named, 2, "a policy") == counted(keywords, 2, "a policy") == {"loop_passes": 2}
