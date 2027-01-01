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
        return tuple((transition.action.tokens, transition.action.behavior_log_probs)
                     for episode in episodes for transition in episode.transitions)

    looped = LoopedToolPolicy()
    trainer, collector = build(environment(), journal=EpisodeJournal(str(tmp_path)))
    state = trainer.initial_state()

    def policy(model) -> TextGeneration:
        return TextGeneration(model, state.variables)

    counting = replace(collector, policy=policy(looped))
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
