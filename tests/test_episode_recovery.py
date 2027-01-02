"""Completed tools survive SIGKILL; pending actions and policy provenance survive too."""

from dataclasses import replace

from episode_support import build, cohort_snapshot, collect, environment
from tool_policy import GROUPS

from dew.objectives.rl import EpisodeJournal, Task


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
