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
    (`rollouts.counted`, row 17569: every draw was passed `loop_passes=None` and refused)."""

    def draws(episodes) -> tuple:
        return tuple(tuple(transition.action for transition in episode.transitions) for episode in episodes)

    trainer, collector = build(environment())
    state = trainer.initial_state()
    episodes = collect(collector, state)
    before = replace(collector, policy=_Policy(collector.policy))
    assert draws(collect(before, state)) == draws(episodes)
    with pytest.raises(TypeError):
        before.episodes(replace(cohort_snapshot(state), loop_passes=2), [Task("31")], GROUPS)


def test_a_cohort_collected_at_a_count_of_passes_records_it_on_each_action_live_and_recovered(tmp_path):
    """A journaled cohort of a looped policy (`LoopedToolPolicy`) collected at a count of its passes
    (`Snapshot.loop_passes`) draws each action as the policy whose loop runs that many passes draws it at
    every pass, another draw than every pass's, and records that count on each of its episodes' actions, as
    collected and as its journal recovers them (row 17699: each action stated every pass, its count dropped
    where the draw was read; row 17776: a policy looping none dropped the count it was handed, so a draw
    taking none passed)."""
    import contextlib
    import json
    import sqlite3

    from tool_policy import LoopedToolPolicy

    from dew.inference import TextGeneration
    from dew.nn.backbones.decoder_stack import Loop

    def drawn(episodes) -> tuple:
        return tuple((transition.action.tokens, transition.action.log_probs)
                     for episode in episodes for transition in episode.transitions)

    looped = LoopedToolPolicy()
    trainer, collector = build(environment(), journal=EpisodeJournal(str(tmp_path)))

    def policy(model) -> TextGeneration:
        return TextGeneration(model, collector.policy.variables)

    counting = replace(collector, policy=policy(looped))
    state = trainer.initial_state()
    snapshot = replace(cohort_snapshot(state), loop_passes=2)
    live = counting.episodes(snapshot, [Task("31")], GROUPS)
    recovered = counting.episodes(snapshot, [Task("31")], GROUPS)
    assert {transition.action.loop_passes for episode in live for transition in episode.transitions} == {2}
    assert recovered == live
    _, two = build(environment(), policy=policy(looped.clone(loop=Loop(2))))
    _, every = build(environment(), policy=policy(looped))
    assert drawn(live) == drawn(collect(two, state))
    assert drawn(live) != drawn(collect(every, state))
    # Its journal as a Dew before draws stated their count wrote it, each action stating none: recovered at
    # the cohort's count (row 17699's review: they were read back at every pass).
    with contextlib.closing(sqlite3.connect(next(tmp_path.rglob("*.sqlite")))) as connection, connection:
        rows = connection.execute("SELECT cohort, sample, episode FROM turns").fetchall()
        for cohort, sample, episode in rows:
            fields = json.loads(episode)
            for transition in fields["transitions"]:
                transition["action"].pop("loop_passes")
            connection.execute("UPDATE turns SET episode=? WHERE cohort=? AND sample=?",
                               (json.dumps(fields), cohort, sample))
    assert counting.episodes(snapshot, [Task("31")], GROUPS) == live


def test_a_journaled_heads_absent_entries_are_written_null_and_read_back(tmp_path):
    """A journaled collection whose sampler keeps fewer candidates than its head (`Sampling(head=4)` over a
    top-2 sampler) pads each draw's head with absent entries (an id of -1 at a likelihood of -inf), which its
    journal writes as JSON null and reads back as they were, its committed episodes and a pending action
    alike (row 17694: the padding refused the journal's write)."""
    import json

    from dew.objectives.rl.records import episode_from_record, record_json

    sampling = replace(SAMPLING, head=4)
    trainer, collector = build(environment(), journal=EpisodeJournal(str(tmp_path)), sampling=sampling)
    state = trainer.initial_state()
    episodes = collect(collector, state)
    assert collect(collector, state) == episodes
    action = episodes[0].transitions[0].action
    assert action.head_ids is not None and -1 in {index for row in action.head_ids for index in row}
    # A real draw saved pending beside its episode, its journal reopened: the pending draw read back whole.
    pending = EpisodeJournal(str(tmp_path / "pending"))
    episode = episodes[0]
    with pending.open("a cohort", "its signature", episode._binding_id) as run:
        run.save(episode, action, b"state")
    with pending.open("a cohort", "its signature", episode._binding_id) as run:
        saved = run.load(episode.identity)
    assert saved is not None and saved.pending == action and saved.episode == episode
    # A tool's own JSON naming head fields beside the draws, a flat list and nested nulls among them, kept as
    # it is (its review: every mapping holding them was read as a draw's).
    opaque = {"head_ids": [1, 2], "head_log_probs": [0.5, 0.25],
              "nested": {"head_ids": [[None]], "head_log_probs": [[None]]}}
    marked = replace(episodes[0], initial=replace(episodes[0].initial, request=opaque))
    assert episode_from_record(json.loads(record_json(marked))) == marked
