"""Consistency groups (row 1504): an example's questions that ask the same thing are held to one answer
over a canonical option set, by the generalized Jensen-Shannon divergence of their answers
(`categorical.group_divergence`, checked in test_categorical); the groups ride a row's encoding and a
packed window, a weight of zero reads none of them, and the layouts that would split a group's members
across rows train as one unit."""

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from decision_support import brief_joint_row, decision_rows, fitted
from model_support import attending
from reference_error import assert_rows_near
from test_decision_objective import EXAMPLES, SPECIALS, TOKENIZER, tiny_backbone

from dew.data.dataset import DataPartition
from dew.decision import Choice, DecisionObjective, Example, Group, JointSchemaHead, Noul
from dew.decision.rows import NONE_OF_THE_ABOVE
from dew.decision.task import laid_out, whole_blocks_of
from dew.objectives.base import Step

NEGATED = Example("the customer was charged twice",
                  {"billing": Noul("Is this about billing?"), "other": Noul("Is this about something else?"),
                   "team": Choice("Which team?", ["billing", "tech", "sales"])},
                  {"billing": "true", "other": "false", "team": "billing"},
                  groups=(Group("billing", {"billing": {"true": "yes", "false": "no"},
                                            "other": {"true": "no", "false": "yes"}}),))
"""Two nouls of one question, one negated, in a group; and a question of no group."""
LAYOUT = fitted(brief_joint_row(), TOKENIZER, SPECIALS, [NEGATED, *EXAMPLES])


@attending("xla")
def test_a_looped_backbones_exit_gate_trains_under_ouros_exit_objective_and_steps_at_one_sampled_pass():
    """A decision over a backbone whose loop has an exit gate trains the gate under Ouro's exit objective
    (`exit_entropy`): each question's label loss at each pass, its answers read off that pass's states by
    the same head, weighted by the chance it exits there at the token its answer is read from, less β times
    that distribution's entropy (`looping.exit_objective`), reported as `exit_ce` and `exit_entropy`; the
    expectation equals the same weighting of the label losses of the backbone stopped at each pass
    (`with_passes`), each of which holds that pass's states. The gate takes a gradient from the term, and
    none without it, where it stays at its draw (the train review of trains 734-740: a decision run's gate
    trained under no objective).

    A run training it under a sampled pass count (`SampledPasses`) whose law draws one pass plans and steps
    (row 9691: the step of one pass held no `exit_ce` or `exit_entropy`, other than its cap's, and planning
    refused it): at one pass the loss's metrics are its cap's tree, `exit_ce` the one pass's label loss and
    `exit_entropy` none, one pass exiting surely."""
    import optax

    from dew.nn.backbones.decoder_stack import Loop
    from dew.training import Trainer
    from dew.training.phase_passes import SampledPasses

    backbone = tiny_backbone().clone(max_seq_len=LAYOUT.max_len, loop=Loop(steps=3, exit_gate=True))
    head = JointSchemaHead(32, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
    gated = DecisionObjective(backbone, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT, head=head,
                              exit_entropy=0.1)
    plain = DecisionObjective(backbone, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT, head=head)
    reader = decision_rows([NEGATED, NEGATED], None, objective=gated.data(), tokens=LAYOUT.max_len)
    [batch] = list(itertools.islice(reader.train(DataPartition()), 1))
    variables = gated.init(jax.random.key(0))
    # A gate drawn off its zeros, so the passes' exit chances differ.
    def drawn(path, leaf):
        moved = 0.3 * jax.random.normal(jax.random.key(len(str(path))), leaf.shape, leaf.dtype)
        return leaf + moved if "early_exit_gate" in jax.tree_util.keystr(path) else leaf

    params = jax.tree_util.tree_map_with_path(drawn, variables["params"])
    variables = {**variables, "params": params}
    step = Step(jnp.asarray(0), jax.random.key(1), None)
    _, aux = gated.loss(variables, batch, step)
    assert {"exit_ce", "exit_entropy"} <= set(aux.metrics)

    inputs = laid_out(batch, gated.bounds.segments, spans_in_context=gated.spans_in_context,
                      whole_blocks=whole_blocks_of(gated.layout), attention=gated.layout.attention)
    scored = np.asarray(batch["scored"], np.float64)
    charges = []
    for steps in (1, 2, 3):
        stopped = dataclasses.replace(backbone, loop=Loop(steps=steps, exit_gate=True))
        model = dataclasses.replace(gated.model, backbone=stopped)
        charge, _ = gated._charge(model.logits(variables, inputs), inputs, batch)
        charges.append(np.asarray(charge, np.float64))

    def scored_mean(values) -> float:
        return float(np.sum(values * scored) / np.sum(scored))

    # The expectation under each question's exit distribution lies between its passes' least and most
    # losses, and is no one pass's: the gate drawn off its zeros weighs them apart.
    stacked = np.stack(charges)
    expected = float(aux.metrics["exit_ce"])
    assert scored_mean(stacked.min(axis=0)) <= expected <= scored_mean(stacked.max(axis=0))
    assert all(expected != scored_mean(charge) for charge in charges)
    assert float(aux.metrics["exit_entropy"]) > 0

    def gate_gradient(objective):
        gradient = jax.grad(lambda params: objective.reduce_loss(objective.loss(
            {**variables, "params": params}, batch, step)[0])[0])(variables["params"])
        return [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(gradient)
                if "early_exit_gate" in jax.tree_util.keystr(path)]

    assert all(np.any(np.asarray(leaf) != 0) for leaf in gate_gradient(gated))
    assert all(not np.any(np.asarray(leaf)) for leaf in gate_gradient(plain))

    # The one pass's loss one compiled program: applied op by op, each of a looped loss's operations compiles
    # on its own (row 12804).
    once = DecisionObjective(backbone.with_passes(1), tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT,
                             head=head, exit_entropy=0.1)
    loss, once_aux = jax.jit(once.loss)(variables, batch, step)
    assert jax.tree.structure(once_aux.metrics) == jax.tree.structure(aux.metrics)
    assert [(leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(once_aux.metrics)] == [
        (leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(aux.metrics)]
    assert float(once_aux.metrics["exit_ce"]) == float(loss.mean()[0])
    assert float(once_aux.metrics["exit_entropy"]) == 0.0
    data = decision_rows(EXAMPLES, 8, objective=gated.data())
    # A law of mean 1.2 over at most three passes draws one pass at most of its steps.
    law = SampledPasses(mean=1.2, dispersion=0.5, cap=3)
    trainer = Trainer(gated, optax.adam(1e-3), key=0, sampled_passes=law)
    assert int(trainer.fit(data, steps=3, log_every=100).step) == 3


TWINS = Example("the site is down", {"team": Choice("Which team?", ["billing", "tech", "sales"]),
                                    "owner": Choice("Who owns it?", ["sales", "billing", "tech"])},
                {"team": "tech", "owner": "tech"},
                groups=(Group("team", {name: {key: key for key in ("billing", "tech", "sales")}
                                       for name in ("team", "owner")}),))
"""One question asked twice, its options re-ordered: a group of two choices of three options."""


@pytest.mark.parametrize("none", [0.0, 0.5], ids=["as asked", "none of the above drawn"])
def test_a_groups_members_are_shown_in_orders_no_other_member_of_it_shows(none):
    """A consistency group's members, two choices over one set of options, are drawn together (`TWIN_ORDERS`):
    every training row shows them in two orders of their canonical options, the first member in any of the
    six as often, where members drawn apart showed one order in a sixth of the rows. A "none of the above"
    drawn in place of a member's right option stands for it there as in its loss's slots
    (`_canonical_keys`): such a member and one asked as it is show two orders too."""
    # Room for a row whose questions each take a drawn option more, which a read then lays out as drawn.
    drawn = Example(TWINS.state, {name: Choice(question.instructions, {
        **question.wire_criteria(), NONE_OF_THE_ABOVE: "none of the other options fits, whichever is asked"})
        for name, question in TWINS.questions.items() if isinstance(question, Choice)}, TWINS.answers)
    layout = fitted(brief_joint_row(), TOKENIZER, SPECIALS, [drawn if none else TWINS])
    head = JointSchemaHead(32, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
    objective = DecisionObjective(tiny_backbone().clone(max_seq_len=layout.max_len), tokenizer=TOKENIZER,
                                  specials=SPECIALS, layout=layout, head=head, consistency=0.5,
                                  none_of_the_above=none)
    reader = decision_rows([TWINS] * 8, None, objective=objective.data(), tokens=layout.max_len)
    firsts, beside = [], 0
    for batch in itertools.islice(reader.train(DataPartition()), 192 if none else 96):
        groups = np.asarray(batch["groups"]).reshape(-1)
        canonical = np.asarray(batch["canonical"]).reshape(len(groups), -1)[groups >= 0]
        counts = np.asarray(batch["options"]).reshape(len(groups), -1).sum(axis=1)[groups >= 0]
        # The members over the group's three options, each mapped (a drawn none of the above standing for
        # the option it replaced among them); one added beside every option maps to none.
        shown = [tuple(int(key) for key in row[:3]) for row, count in zip(canonical, counts, strict=True)
                 if count == 3 and min(row[:3]) >= 0]
        assert len(canonical) == 2 and (len(shown) == 2 or none), shown
        assert len(shown) < 2 or shown[0] != shown[1], shown
        beside += int(max(counts) > 3)
        if not none:
            firsts.append(shown[0])
    if none:
        assert beside, "the read draws its none of the above"
    else:
        assert len(set(firsts)) == 6 and max(firsts.count(order) for order in set(firsts)) <= 32, firsts


@attending("xla")
def test_a_consistency_window_runs_each_microbatch_once_at_its_commit(tmp_path):
    """A consistency decision objective's label and consistency terms (`Weighted`) state their masses from
    the batch alone (`window_masses`): a window of four steps pools only those masses as its microbatches
    arrive and runs each one's forward and backward once at its commit, 8 of the objective's forwards over
    two windows where a window that replays them (one stating no masses) runs 16, into the update that one
    takes and one step over the window's rows read whole takes, float32 masters computed in bfloat16 (the
    default `Dtypes`) on the run's mesh. Its steps before a commit log no loss and no metrics; a commit logs
    the update's loss and metrics, the window's rows pooled, as the step read whole logs them. Read in two
    microbatches a step it trains as read in one; a window its stream ends inside (`examples=`) closes on
    what it holds as the replaying one does; a run ended inside a window resumes from where it began to
    where the unbroken run lands."""
    import optax
    from recording import RecordingTracker

    from dew.data import Memory
    from dew.decision import decisions
    from dew.training import Checkpoints, Trainer

    forwards = []

    class Counted(DecisionObjective):
        def loss(self, variables, batch, step):
            jax.debug.callback(lambda: forwards.append(None))
            return super().loss(variables, batch, step)

    class Replaying(Counted):
        def window_masses(self, batch, dtype):
            return None

    head = JointSchemaHead(32, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)

    def fit(kind, *, accumulation=4, split=1, rows=8, directory=None, steps: int | None = None,
            examples: int | None = None, checkpoint_every: int | None = None):
        objective = kind(tiny_backbone().clone(max_seq_len=LAYOUT.max_len), tokenizer=TOKENIZER,
                         specials=SPECIALS, layout=LAYOUT, head=head, consistency=0.5)
        tracker = RecordingTracker()
        trainer = Trainer(objective, optax.sgd(0.05), key=7, tracker=tracker, accumulation=accumulation,
                          split=split, checkpoints=None if directory is None else Checkpoints(str(directory)))
        forwards.clear()
        pool = [NEGATED, *EXAMPLES] * 8
        # A run bounded in examples is handed its chain, which the fit bounds and compiles.
        data = (Memory([{"example": example} for example in pool]).pipe(decisions).batch(rows)
                if examples is not None else decision_rows(pool, rows, objective=objective.data()))
        params = trainer.fit(data, log_every=1, steps=steps, examples=examples,
                             checkpoint_every=checkpoint_every).variables["params"]
        jax.effects_barrier()
        logs: dict[int, dict[str, float]] = {}
        for step, scalars in tracker.scalars:
            logs.setdefault(step, {}).update(scalars)
        return params, logs, len(forwards)

    def agree(ours, theirs, label: str) -> None:
        """`ours` and `theirs` alike, parameter trees or logged values, each entry within 1e-5 of its size."""
        for (path, held), other in zip(jax.tree_util.tree_leaves_with_path(ours), jax.tree.leaves(theirs),
                                       strict=True):
            where = f"{label}{jax.tree_util.keystr(path)}"
            assert_rows_near(np.asarray(held, np.float64).reshape(1, -1),
                             np.asarray(other, np.float64).reshape(1, -1), where, scaled=1e-5)

    reported = ("train/loss", "train/accuracy", "train/consistency")
    deferred, logs, ran = fit(Counted, steps=8)
    replayed, replayed_logs, replays = fit(Replaying, steps=8)
    whole, whole_logs, _ = fit(Counted, accumulation=1, rows=32, steps=2)
    assert (ran, replays) == (8, 16)
    agree(deferred, replayed, "replayed")
    agree(deferred, whole, "read whole")
    assert all(not set(reported) & set(logs[step]) for step in (1, 2, 3, 5, 6, 7))
    for commit, read_whole in ((4, 1), (8, 2)):
        agree(logs[commit]["train/loss"], replayed_logs[commit]["train/loss"], f"loss at {commit}")
        agree([logs[commit][name] for name in reported], [whole_logs[read_whole][name] for name in reported],
              f"logged at {commit}")

    halves, halves_logs, parts = fit(Counted, accumulation=2, split=2, rows=16, steps=4)
    assert parts == 8 and "train/loss" not in halves_logs[1]
    agree(halves, deferred, "halves")
    agree(halves_logs[2]["train/loss"], logs[4]["train/loss"], "halves' loss")

    closed, closed_logs, _ = fit(Counted, examples=24)
    replayed, replayed_logs, _ = fit(Replaying, examples=24)
    last = max(closed_logs)
    assert last % 4, last
    agree(closed, replayed, "closed")
    agree(closed_logs[last]["train/loss"], replayed_logs[last]["train/loss"], "closed loss")

    fit(Counted, directory=tmp_path, steps=6, checkpoint_every=4)
    resumed, _, _ = fit(Counted, directory=tmp_path, steps=8, checkpoint_every=4)
    agree(resumed, deferred, "resumed")
