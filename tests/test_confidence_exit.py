"""A looped decision model's scoring that stops each row's passes on its own answers (`ConfidenceExit`,
`DecisionModel.row_stop`, `loop_stopping.RowStop`): it answers every row as its first pass does where that
pass is sure and as its last does where not, which is asking every request at one pass and then the unsure
ones at every pass (check 1, against those two passes in float64); rows packed into one window stop apart, a
window of sure rows and the windows repeating others to fill the pass leave the later passes' batch, and a
loop that drives its own passes (`Loop.drive`) runs and stops alike."""

import collections
import dataclasses
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import TINY_DECODER, attending, model_draw
from PIL import Image
from reference_error import as_given, assert_as_exact, dew_path
from test_decision_packing import LABELS, PACKED, SEVERITY, SPECIALS, TEAM, TOKENIZER, URGENT

from dew.batch import unboxed
from dew.decision import (
    Calibration,
    Choice,
    ConfidenceExit,
    Decide,
    DecisionObjective,
    Schema,
    State,
    Temperatures,
    Text,
)
from dew.decision.head import JointSchemaHead, LabelReadout
from dew.decision.inputs import DecisionInputs
from dew.decision.layout import Encoded, SegmentLayout
from dew.decision.task import PassShape, PassTokens
from dew.inference.scoring import ScoringServer
from dew.interop.hf_decoders import translate_config
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.loop_stopping import RowStop
from dew.nn.cross_attention import CrossAttention
from dew.nn.protocols import EXIT_PASSES, EXITS

FIXTURES = Path(__file__).with_name("fixtures") / "hf"
STEPS = 3
"""The passes every looped backbone here runs."""
CALIBRATION = Calibration(Temperatures(types={"choice": 1.5, "noul": 0.7, "score": 2.0}))
"""Temperatures apart by type, which each question's answer reads its own of."""
SEEDS = {"labels": 8, "joint": 8, "driven": 8, "drive": 8, "kept": 8}
"""Check 1's declared seeds for each site of the file."""


class _Damped(CausalTransformer):
    """A decoder whose loop drives its own passes (`Loop.drive`): each later pass moves its state `damping`
    of the way to the block's output."""

    damping: float = 0.5

    def looped(self, x, *, passes=None, stop=None, **stack):
        assert passes is None, "a driven loop runs every pass"
        first, end = self.loop.span(self.num_layers)

        def block(model, h, stack):
            return model.stack(h, span=(first, end), **stack)

        def later(model, step, a, h, stack):
            return h + model.damping * (block(model, h, stack) - h)
        return self.loop.drive(self, x, stack, first=block, later=later, stop=stop)


ARMS = {
    "labels": (PACKED, CausalTransformer, lambda: LabelReadout(32, LABELS.ids(TOKENIZER, 3))),
    "joint": (SegmentLayout.joint_row(max_len=1536), CausalTransformer,
              lambda: JointSchemaHead(32, width=32, routing_layers=1, layers=1, heads=2, feedforward=64)),
    "driven": (PACKED, _Damped, lambda: LabelReadout(32, LABELS.ids(TOKENIZER, 3))),
    "context": (SegmentLayout.joint_row(max_len=1536, segments=(Text("STATE:\n"), State(),
                                                               Schema(stream="context"), Text("\n"))),
                functools.partial(CausalTransformer, cross_attention=CrossAttention((0, 1), 1536)),
                lambda: JointSchemaHead(32, width=32, routing_layers=1, layers=1, heads=2, feedforward=64)),
}
"""A request's every question in one row, each read under its labels at its own cue; a joint schema head,
which pools each question's span; the labels over a loop that drives its own passes, each judged by check 1;
and a joint schema read as its row's context, in a pass of the backbone's own its cross-attention reads, the
head pooling each question's span from that pass, which a server answers
(`test_a_served_confidence_exit_answers_a_joint_schema_read_as_its_context`)."""


def _objective(arm: str, dtype) -> DecisionObjective:
    """The arm's decision over a backbone looping its first two layers `STEPS` times before its third, in
    `dtype`."""
    layout, kind, head = ARMS[arm]
    looped = kind(vocab_size=256, **{**TINY_DECODER, "num_layers": 3, "max_seq_len": layout.max_len},
                  dtype=dtype, loop=Loop(STEPS, layers=(0, 2)))
    return DecisionObjective(looped, tokenizer=TOKENIZER, specials=SPECIALS, layout=layout,
                             head=head().clone(dtype=dtype))


@functools.cache
def _drawn(arm: str):
    """The arm's weights as drawn, flattened."""
    return jax.tree.flatten(_objective(arm, jnp.float32).init(jax.random.key(0)))


def _variables(arm: str, seed: int):
    """The arm's weights, every one moved off its draw by `seed`'s, so the rows' answers differ in how sure
    they are."""
    leaves, tree = _drawn(arm)
    keys = jax.random.split(jax.random.key(seed + 1), len(leaves))

    def moved(leaf, key):
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf
        return leaf + 0.2 * jax.random.normal(key, leaf.shape, leaf.dtype)
    return jax.tree.unflatten(tree, [moved(leaf, key) for leaf, key in zip(leaves, keys, strict=True)])


@functools.cache
def _held_tasks(arm: str, dtype) -> tuple[Decide, Decide]:
    """The arm's two tasks in `dtype` (`_tasks`), built once over its first draw's weights, each draw's own
    weights read by their passes (`Decide._pass`'s `variables`): one program a shape however many draws."""
    def cast(leaf):
        return np.asarray(leaf, dtype) if np.issubdtype(np.asarray(leaf).dtype, np.floating) else leaf
    return _tasks(arm, jax.tree.map(cast, _variables(arm, 0)), dtype)


def _tasks(arm: str, variables, dtype=jnp.float32) -> tuple[Decide, Decide]:
    """The arm's task over its looped backbone, and the same weights' task over the loop's first pass."""
    model = _objective(arm, dtype).model
    first = model.backbone.clone(loop=Loop(1, layers=(0, 2)))
    return tuple(Decide(held, variables, ARMS[arm][0], TOKENIZER, SPECIALS, calibration=CALIBRATION)
                 for held in (model, dataclasses.replace(model, backbone=first)))


def _requests(count: int = 12):
    """`count` requests of a few words each, asking a choice, a yes or no and a score in turn."""
    rng = np.random.default_rng(0xC0E)
    words = ["refund", "outage", "invoice", "login", "pricing", "error", "charge", "upgrade", "slow", "down"]
    asked = ({"team": TEAM}, {"urgent": URGENT}, {"team": TEAM, "urgent": URGENT},
             {"severity": SEVERITY, "team": TEAM}, {"team": TEAM, "urgent": URGENT, "severity": SEVERITY})
    return [(" ".join(rng.choice(words, int(rng.integers(2, 12)))), asked[index % len(asked)])
            for index in range(count)]


def _least_sure(requests, rows, scores) -> np.ndarray:
    """Each row's least sure answer's top probability, as its response computes the answer
    (`Calibration.probabilities` over its question's options)."""
    least = []
    for (_, questions), row, held in zip(requests, rows, scores, strict=True):
        tops = []
        for slot, laid in enumerate(row.questions):
            question = questions[laid.name]
            tops.append(CALIBRATION.probabilities(question, held.logits[slot, :len(question.options)]).max())
        least.append(min(tops))
    return np.asarray(least)


def _answered(requests, rows, scores) -> np.ndarray:
    """Every row's logits at its questions' options, in order, as one vector."""
    return np.concatenate([held.logits[slot, :len(questions[laid.name].options)]
                           for (_, questions), row, held in zip(requests, rows, scores, strict=True)
                           for slot, laid in enumerate(row.questions)])


def _candidates(least: np.ndarray) -> list[float]:
    """Thresholds between two rows' least sure answers, the widest gap first, at least two rows each side."""
    ordered = np.sort(least)
    gaps = sorted(range(1, len(ordered) - 2), key=lambda index: ordered[index] - ordered[index + 1])
    return [float((ordered[index] + ordered[index + 1]) / 2) for index in gaps]


@attending("xla")
@pytest.mark.parametrize("arm", ["labels", "joint", "driven"])
def test_a_confidence_exit_answers_each_row_at_its_first_pass_where_sure_and_its_last_where_not(arm):
    """Scoring under a confidence exit answers each row as the loop's first pass does where every answer of
    that pass is at least the threshold sure, and as its last pass does where not: its logits on par with
    those two passes' read so (check 1 against them in float64), each draw's threshold in the widest gap
    between its rows' least sure answers, the rows of a packed window stopping apart and a pass's windows
    padded by repeats."""
    requests = _requests()
    rows = [row for laid in _held_tasks(arm, jnp.float32)[0].rows(requests) for row in laid]
    assert len(rows) == len(requests)

    def draw(seed):
        # The threshold a draw's input, as an array the gate reads as it reads every input.
        variables = _variables(arm, seed)
        _, once = _held_tasks(arm, jnp.float32)
        threshold = _candidates(_least_sure(requests, rows, once._pass(once._planned(rows), variables)))[0]
        return variables, np.asarray(threshold, np.float32)

    @as_given
    def stopped(variables, threshold):
        looped, _ = _held_tasks(arm, jnp.float32)
        return _answered(requests, rows, looped._pass(looped._planned(rows), variables,
                                                      confidence_exit=ConfidenceExit(float(threshold))))

    def gated(variables, threshold, dtype):
        looped, once = _held_tasks(arm, dtype)
        first = once._pass(once._planned(rows), variables)
        last = looped._pass(looped._planned(rows), variables)
        sure = _least_sure(requests, rows, first) >= threshold
        return _answered(requests, rows, [alone if held else whole
                                          for alone, whole, held in zip(first, last, sure, strict=True)])

    @dew_path
    @as_given
    def reference(variables, threshold):
        return gated(variables, threshold, jnp.float32)

    @as_given
    def truth(variables, threshold):
        with jax.enable_x64(new_val=True):
            wide = jax.tree.map(lambda leaf: np.asarray(leaf, np.float64)
                                if np.issubdtype(np.asarray(leaf).dtype, np.floating) else leaf, variables)
            return gated(wide, float(threshold), jnp.float64)

    assert_as_exact(stopped, reference, draw, f"confidence exit: {arm}", seeds=SEEDS[arm], truth_fn=truth)


@attending("xla")
@pytest.mark.parametrize("arm", ["labels", "driven"])
def test_a_confidence_exits_rows_stop_apart_and_its_sure_windows_leave_the_later_passes(arm):
    """Under a threshold that splits a packed window's rows and leaves a window whose rows are all sure, each
    row answers at its first pass where it is sure and at its last where not, whatever its window's other
    rows, and each later pass runs over the smallest of the batch's halvings that holds the windows with an
    unsure row: a window of sure rows leaves it, and so do the windows repeating others to fill the pass."""
    looped, once = _tasks(arm, _variables(arm, 0))
    requests = _requests()
    rows = [row for laid in looped.rows(requests) for row in laid]
    least = _least_sure(requests, rows, once._pass(once._planned(rows)))
    _, windows, _, plan = looped._forwarded(looped._planned(rows))
    assert plan.count > len(windows), "the pass repeats a window to fill its rows"

    def kinds(threshold):
        return [{bool(least[index] >= threshold) for index in standing} for _, standing in windows]
    threshold = next(threshold for threshold in _candidates(least)
                     if {True, False} in kinds(threshold) and {True} in kinds(threshold))
    sure = least >= threshold
    counted = PassTokens()
    stopped = looped._pass(looped._planned(rows), counted=counted, confidence_exit=ConfidenceExit(threshold))
    for held, alone in zip(stopped, sure, strict=True):
        np.testing.assert_array_equal(held.exit_passes, np.full(len(held.logits), 1 if alone else STEPS))
    looping = sum(not all(sure[index] for index in standing) for _, standing in windows)
    width = plan.count
    while width > 1 and width // 2 >= looping:
        width //= 2
    assert list(counted.widths.values()) == [collections.Counter({width: STEPS - 1})]


@attending("xla")
def test_a_confidence_exits_stopped_pass_traces_once_at_any_threshold():
    """The stopped pass reads its threshold as an operand (`sure_rows`' bound): scoring rows already scored
    under one threshold traces no program again under another."""
    looped, _ = _tasks("labels", _variables("labels", 0))
    rows = [row for laid in looped.rows(_requests()) for row in laid]
    looped._pass(looped._planned(rows), confidence_exit=ConfidenceExit(0.61))
    traced = []

    def heard(event: str, seconds: float, **fields) -> None:
        if event == "/jax/core/compile/jaxpr_trace_duration" and fields.get("fun_name") == (
                "_confident_logits"):
            traced.append(seconds)

    jax.monitoring.register_event_duration_secs_listener(heard)
    try:
        looped._pass(looped._planned(rows), confidence_exit=ConfidenceExit(0.73))
    finally:
        jax.monitoring.unregister_event_duration_listener(heard)
    assert traced == []


@attending("xla")
def test_a_served_confidence_exit_reads_each_request_at_one_pass_and_the_unsure_at_every_pass():
    """A server under a confidence exit reads each request at its first pass where every answer a server at
    one pass gives it is at least the threshold sure (a choice's and a score's likeliest option, a yes or
    no's likelier side, as the responses state them) and at its last pass where not, each answer reporting
    that pass; its metrics count the windows each later pass of every pass it ran."""
    looped, once = _tasks("labels", _variables("labels", 0))
    bodies = [{"state": state, "questions": {name: question.wire() for name, question in questions.items()}}
              for state, questions in _requests()]

    def served(task: Decide, **options) -> tuple[list[dict], ScoringServer]:
        server = ScoringServer(*task.scoring(**options))
        futures = [server.submit(body) for body in bodies]
        server.run()
        return [future.result() for future in futures], server

    def least_sure(response: dict) -> float:
        return min(max(answer["probabilities"].values()) if "probabilities" in answer
                   else max(answer["noul"], 1 - answer["noul"]) for answer in response["answers"].values())
    alone, _ = served(once)
    least = np.asarray([least_sure(response) for response in alone])
    threshold = _candidates(least)[0]
    stopped, server = served(looped, confidence_exit=ConfidenceExit(threshold))
    for response, sure in zip(stopped, least >= threshold, strict=True):
        assert {answer["exit_pass"] for answer in response["answers"].values()} == {1 if sure else STEPS}
    metrics = server.metrics()
    later = sum(value for name, value in metrics.items() if "/loop_width/" in name)
    assert later == (STEPS - 1) * sum(value for name, value in metrics.items() if name.endswith("/passes"))


@attending("xla")
def test_a_served_confidence_exit_answers_a_joint_schema_read_as_its_context():
    """A server under a confidence exit over a looped backbone whose joint rows read their schemas as their
    contexts (`Schema(stream="context")`), its head pooling each question's span from the context's pass,
    warms and answers each request: at its first pass under a threshold every answer meets, at its last
    under one none does (row 15822: the stop was bound before the context's pass, which its head pools the
    spans from, and refused, the server's warm-up raising)."""
    # Its weights as they enter Dew (`dew.batch.unboxed`), as a server holds them.
    looped, _ = _tasks("context", unboxed(_variables("context", 0)))
    bodies = [{"state": state, "questions": {name: question.wire() for name, question in questions.items()}}
              for state, questions in _requests(4)]
    for threshold, passes in ((1e-6, 1), (1.0, STEPS)):
        server = ScoringServer(*looped.scoring(confidence_exit=ConfidenceExit(threshold)))
        futures = [server.submit(body) for body in bodies]
        server.run()
        responses: list[dict] = [future.result() for future in futures]
        assert all({answer["exit_pass"] for answer in response["answers"].values()} == {passes}
                   for response in responses)


def _sharing(kind, **loop) -> CausalTransformer:
    """Gemma 4's tiny release sharing its keys and values (its layers 2 and 3 read layers 0 and 1's), its
    block [1, 3) looped `STEPS` times with no norm between passes as `loop` says beside: layer 3, after the
    block, reads what layer 1, in it, publishes."""
    config = json.loads((FIXTURES / "gemma4-kvshare" / "config.json").read_text())
    return kind(**{**translate_config(config), "dtype": "float32",
                   "loop": Loop(STEPS, layers=(1, 3), step_norm=False, **loop)})


@attending("xla")
@pytest.mark.parametrize("plain", [True, False], ids=["plain", "sharing"])
def test_a_driven_loop_whose_rule_is_run_loops_computes_its_passes_and_their_exits(plain):
    """A loop driving its own passes (`Loop.drive`) whose later pass is the block over the last pass's state,
    the plain loop's own rule where it norms no state between passes, computes the plain loop's logits and
    gathers its earlier passes' exits as the plain loop does (check 1 against the plain loop, in float64):
    a plain decoder's, and Gemma 4's sharing its keys and values, whose layer after the block reads the last
    pass's publications and every pass the prelude's."""
    if plain:
        fields = {**TINY_DECODER, "vocab_size": 64, "num_layers": 4, "dtype": "float32",
                  "loop": Loop(STEPS, layers=(1, 3), step_norm=False, exits=True)}
        standard, driven = CausalTransformer(**fields), _Damped(**fields, damping=1.0)
    else:
        standard, driven = _sharing(CausalTransformer, exits=True), _Damped(**_sharing(dict, exits=True),
                                                                             damping=1.0)

    def run(model):
        def apply(variables, ids):
            logits, sown = model.apply(variables, ids, mutable=[EXITS])
            return logits, sown[EXITS]["states"]
        return jax.jit(apply)
    assert_as_exact(run(driven), dew_path(run(standard)), model_draw(standard, (2, 12), standard.vocab_size),
                    f"a driven loop: {'plain' if plain else 'sharing'}", seeds=SEEDS["drive"],
                    truth_fn=run(standard.clone(dtype=jnp.float64)))


def _even_rows(batch: int, length: int) -> RowStop:
    """A stop after the first pass of the rows of even place, a row's tokens together."""
    rows = jnp.arange(batch) % 2 == 0
    return RowStop(lambda exits: jnp.broadcast_to(rows[:, None], (batch, length)), frozenset({1}))


@attending("xla")
@pytest.mark.parametrize("compacted", [True, False], ids=["compacted", "whole"])
@pytest.mark.parametrize("driven", [False, True], ids=["block gate", "driven"])
def test_a_stopped_row_keeps_the_exit_its_stop_read_in_its_passs_own_publications(driven, compacted):
    """A stopped row hands on the exit its stop read, the layer after the block run on its stopping pass's
    state in that pass's own publications, and the rows still looping their last pass's: the logits of the
    rows a stop stops after the first pass are a loop of one pass's, the others' every pass's (check 1
    against them, in float64), over Gemma 4's decoder sharing its keys and values, whose layer after the
    block reads what a layer in it publishes. The loop gates its block's output with no threshold, whose
    exits hand on block states a threshold chooses but not a call's own stop; or it drives its own passes
    (`Loop.drive`), carrying each pass's publications. Its later passes run over the rows still looping
    alone, or over every row where the call writes beside its exit passes (`loop_stopping.compacted`), the
    rows stopped writing on with the rest."""
    model = (_Damped(**_sharing(dict)) if driven
             else _sharing(CausalTransformer, exit_gate=True, exit_at="block"))
    opened = [EXIT_PASSES] if compacted else [EXIT_PASSES, "intermediates"]
    batch, length = 4, 12
    rows = jnp.arange(batch) % 2 == 0

    def apply(model, stop=None):
        def run(variables, ids):
            return model.apply(variables, ids, loop_stop=stop, mutable=opened)[0]
        return run

    def gated(model):
        once = model.clone(loop=dataclasses.replace(model.loop, steps=1))

        def run(variables, ids):
            return jnp.where(rows[:, None, None], once.apply(variables, ids), model.apply(variables, ids))
        return jax.jit(run)
    label = (f"a stopped row's exit: {'driven' if driven else 'block gate'}, "
             f"{'compacted' if compacted else 'whole'}")
    assert_as_exact(jax.jit(apply(model, _even_rows(batch, length))), dew_path(gated(model)),
                    model_draw(model, (batch, length), model.vocab_size), label, seeds=SEEDS["kept"],
                    truth_fn=gated(model.clone(dtype=jnp.float64)))


@attending("xla")
@pytest.mark.parametrize("driven", [False, True], ids=["standard", "driven"])
def test_a_stopping_loop_compacts_its_rows_only_where_the_call_writes_nothing_beside_its_exit_passes(driven):
    """A stopping loop runs each later pass over the smallest of the batch's halvings holding its rows still
    looping (two of four rows: two) where the call writes nothing beside its exit passes, and over every row
    where it writes into another collection, whose rows no bucket's pass returns whole (`compacted`); the
    windows each later pass ran read off the loop's own record (`EXIT_PASSES`)."""
    fields = {**TINY_DECODER, "vocab_size": 64, "num_layers": 4, "dtype": "float32",
              "loop": Loop(STEPS, layers=(1, 3), step_norm=False)}
    model = _Damped(**fields) if driven else CausalTransformer(**fields)
    variables, ids = model_draw(model, (4, 12), model.vocab_size)(0)

    def widths(opened):
        _, sown = model.apply(variables, ids, loop_stop=_even_rows(4, 12), mutable=opened)
        return np.asarray(sown[EXIT_PASSES]["widths"][0]).tolist()
    assert widths([EXIT_PASSES]) == [2] * (STEPS - 1)
    assert widths([EXIT_PASSES, "intermediates"]) == [4] * (STEPS - 1)


ONLY = Choice("Is it this one?", {"only": "the one there is"})
PAIR = Choice("Which side?", {"left": "the left one", "right": "the right one"})
"""A choice of one option, which a choice may hold, and of two."""
SERVED = Calibration(Temperatures(types={"choice": 1.3, "noul": 0.7, "score": 2.0},
                                  buckets={"choice:2": 0.9, "choice:3-5": 1.7}))
"""Temperatures apart by type and by option count, none exact in float32."""


def _laid(asked):
    """Each request of `asked` (its questions by name) as the labels arm lays it out, a row of its own, and
    the rows' inputs."""
    looped, _ = _tasks("labels", _variables("labels", 0))
    rows = [row for laid in looped.rows([("the page is down", questions) for questions in asked])
            for row in laid]
    return rows, DecisionInputs.collate(rows, SPECIALS.pad)


def _sure(asked, rows, inputs, logits: np.ndarray, threshold: float) -> tuple[list[bool], list[bool]]:
    """Whether each row stops under a confidence exit at `threshold` (`ConfidenceExit.sure_rows`, read at
    its first token), and whether its every answer's served top probability clears `threshold`, as a
    response computes it (`Calibration.probabilities`, at the question's type and option count)."""
    from dew.decision.questions import KINDS

    table = SERVED.temperatures.table([kind.kind for kind in KINDS], inputs.options.shape[-1])
    stops = np.asarray(ConfidenceExit(threshold).sure_rows(jnp.asarray(logits), inputs, table))[:, 0]
    served = []
    with np.errstate(all="ignore"):
        for questions, row, held in zip(asked, rows, logits, strict=True):
            tops = [SERVED.probabilities(questions[laid.name],
                                         held[slot, :len(questions[laid.name].options)]).max()
                    for slot, laid in enumerate(row.questions)]
            served.append(bool(all(top >= threshold for top in tops)))
    return stops.tolist(), served


@attending("xla")
def test_a_confidence_exit_stops_a_row_only_where_its_served_probability_provably_clears_the_threshold():
    """A row stops (`ConfidenceExit.sure_rows`) only where its served top probability clears the threshold
    (`Calibration.probabilities`, float64), and a row at the boundary runs its full passes: under a yes or
    no's temperature of 0.7, at a threshold of 1 a top float32 rounds to 1 and float64 does not ([0, -20])
    runs on, and so does one float64 rounds to 1 ([0, -40], at the boundary); a top of exactly 0.5 ([0, 0])
    runs on under 0.5000000001 and under 0.5 (the boundary); about 0.9 either side as served; an option of
    logit -inf takes no mass, a top of exactly 1 stops at 1; a NaN or +inf logit never stops, nor does a
    one-option choice of logit -inf, whose served probability is NaN, while one of a finite logit stops at
    1."""
    cases = [(1.0, URGENT, (0.0, -20.0)), (1.0, URGENT, (0.0, -40.0)), (1.0, URGENT, (0.0, -np.inf)),
             (0.9, URGENT, (0.0, -1.5)), (0.9, URGENT, (0.0, -1.75)), (0.5000000001, URGENT, (0.0, 0.0)),
             (0.5, URGENT, (0.0, 0.0)), (0.9, URGENT, (np.nan, 0.0)), (0.9, URGENT, (np.inf, 0.0)),
             (0.9, ONLY, (-np.inf,)), (1.0, ONLY, (3.0,))]
    asked = [{"asked": question} for _, question, _ in cases]
    rows, inputs = _laid(asked)
    logits = np.full((len(cases), *inputs.options.shape[1:]), -np.inf, np.float32)
    for index, (_, _, values) in enumerate(cases):
        logits[index, 0, :len(values)] = values
    found, served = [], []
    for index, (threshold, _, _) in enumerate(cases):
        stops, held = _sure(asked, rows, inputs, logits, threshold)
        found.append(stops[index])
        served.append(held[index])
    assert served == [False, True, True, False, True, False, True, False, False, False, True]
    assert found == [False, False, True, False, True, False, False, False, False, False, True]


@attending("xla")
def test_every_row_a_confidence_exit_stops_clears_its_served_threshold():
    """Over calibrated rows of one to three questions of every type and of one to three options, each
    answer's temperature its type's and option count's, some options masked to logit -inf and the logits'
    scale drawn from a tenth to thirty, every row that stops (`ConfidenceExit.sure_rows`) has every served
    top at or above the threshold (`Calibration.probabilities`), at thresholds drawn at random, at 1, and
    at a row's served least top nudged by parts in 10^9 to 10^6 either side; and at a threshold midway
    across the widest gap between the rows' least served tops, where no row lies at the boundary (the
    bound's widening, a few parts in 10^4 at the largest logits drawn), every row stops exactly where it is
    served sure."""
    pool = {"only": ONLY, "pair": PAIR, "team": TEAM, "urgent": URGENT, "severity": SEVERITY}
    rng = np.random.default_rng(0x5E7)
    names = list(pool)
    asked = [{name: pool[name] for name in rng.choice(names, int(rng.integers(1, 4)), replace=False)}
             for _ in range(48)]
    rows, inputs = _laid(asked)
    stopped = 0
    for draw in range(48):
        scale = float(np.exp(rng.uniform(np.log(0.1), np.log(30.0))))
        logits = (scale * rng.standard_normal(inputs.options.shape)).astype(np.float32)
        logits[~np.asarray(inputs.options) | (rng.random(inputs.options.shape) < 0.1)] = -np.inf
        with np.errstate(all="ignore"):
            # Each row's least served top, NaN where any is.
            least = np.asarray([np.min([SERVED.probabilities(questions[laid.name],
                                                             held[slot, :len(questions[laid.name].options)])
                                        .max() for slot, laid in enumerate(row.questions)])
                                for questions, row, held in zip(asked, rows, logits, strict=True)])
        distinct = np.unique(least[np.isfinite(least)])
        anchor = float(rng.choice(distinct)) if len(distinct) else 0.5
        nudged = float(np.clip(anchor * (1 + rng.choice([-1e-6, -1e-9, 0.0, 1e-9, 1e-6])), 1e-6, 1.0))
        for threshold in (float(rng.uniform(0.3, 1.0)), 1.0, nudged):
            stops, served = _sure(asked, rows, inputs, logits, threshold)
            assert all(held for stop, held in zip(stops, served, strict=True) if stop), (draw, threshold)
            stopped += sum(stops)
        if len(distinct) > 1:
            # Midway across the widest gap between the rows' least served tops, no row is at the boundary.
            widest = int(np.argmax(np.diff(distinct)))
            stops, served = _sure(asked, rows, inputs, logits, float(distinct[widest:widest + 2].mean()))
            assert stops == served, draw
    assert stopped, "some row stops"


def test_a_servers_passes_alike_in_windows_and_length_are_counted_together():
    """A server's metrics name a pass shape by its windows and their length (`PassTokens.metrics`): passes
    alike in those, whatever question and option slots each collated (an image pass's own, `_seen_pass`),
    count their passes, their tokens and their later passes' windows together, none overwriting another's
    (row 15802), each pass counted whole in one record, so a reader on another thread reads every count of
    a shape at one moment: a snapshot taken between passes holds a pass's later passes' windows with it or
    neither (row 15917)."""
    row = Encoded(tokens=(1, 2, 3), questions=(), positions=None, slots=None, state_tokens=3, state_kept=3)
    counted = PassTokens()
    named = "served/passes/1x4"
    snapshots = []
    for options, widths in ((2, [1, 0]), (4, [1, 1])):
        shape = PassShape(length=4, rows=1, questions=1, options=options)
        counted.add(shape, 1, [row], np.asarray(widths))
        snapshots.append(counted.metrics())
    # Each snapshot's later passes' windows those of the passes it counts: two a pass.
    assert [(held[f"{named}/passes"], sum(value for name, value in held.items() if "/loop_width/" in name))
            for held in snapshots] == [(1.0, 2.0), (2.0, 4.0)], snapshots
    assert counted.metrics() == {"served/real_token_share": 6 / 8, f"{named}/real_token_share": 6 / 8,
                                 f"{named}/passes": 2.0, f"{named}/loop_width/0": 1.0,
                                 f"{named}/loop_width/1": 3.0}


@attending("xla")
def test_a_multimodal_backbones_rows_stop_through_its_language_model(tmp_path):
    """A released decision task over a multimodal backbone (`MultimodalTransformer`: Qwen 3.8's tiny
    release under a joint schema head), its language model looping its middle layers, stops its rows
    through the wrapper, which hands the stop to the language model: at a threshold every answer meets each
    row answers at its first pass and no later pass runs, at one none meets each answers at the last and
    every later pass runs over the smallest of the batch's halvings holding the request's windows, the
    windows repeating them to fill the pass left out; a server's pass of rows holding images records the
    windows its later passes ran as a text pass does."""
    from dew.nn.multimodal import MultimodalTransformer

    fixtures = Path(__file__).with_name("fixtures")
    release = fixtures / "joint_checkpoint" / "tiny"
    for source in [*(fixtures / "hf" / "qwen38-dense-tiny").iterdir(), release / "joint_head_config.json",
                   release / "joint_head.safetensors"]:
        (tmp_path / source.name).symlink_to(source.resolve())
    released = Decide.from_pretrained(tmp_path)
    wrapper = released.model.backbone
    assert isinstance(wrapper, MultimodalTransformer)
    looped = wrapper.clone(language_model=wrapper.language_model.clone(loop=Loop(STEPS, layers=(1, 3))))
    decide = dataclasses.replace(released, model=dataclasses.replace(released.model, backbone=looped))
    rows = [row for laid in decide.rows([("the card was charged twice", {"team": TEAM}),
                                         ("the site is down", {"team": TEAM, "urgent": URGENT})])
            for row in laid]
    _, windows, _, plan = decide._forwarded(decide._planned(rows))
    looping = plan.count
    while looping > 1 and looping // 2 >= len(windows):
        looping //= 2
    for threshold, passes, width in ((1e-6, 1, 0), (1.0, STEPS, looping)):
        counted = PassTokens()
        stopped = decide._pass(decide._planned(rows), counted=counted,
                               confidence_exit=ConfidenceExit(threshold))
        assert [held.exit_passes.tolist() for held in stopped] == [[passes] * len(held.logits)
                                                                   for held in stopped]
        assert list(counted.widths.values()) == [collections.Counter({width: STEPS - 1})]
    # A server's pass of rows holding images (`Decide._seen_pass`) records its shape and the windows each
    # later pass ran, as a text pass does (row 15802: an image pass's were dropped). Under a threshold no
    # answer meets, every later pass runs over every row of the pass.
    pictures = [Image.fromarray(array) for array in np.load(fixtures / "hf" / "qwen38-dense-tiny" /
                                                            "images.npy")][:2]
    server = ScoringServer(*decide.scoring(confidence_exit=ConfidenceExit(1.0)))
    futures = [server.submit({"state": "the card was charged twice", "questions": {"team": TEAM.wire()},
                              "images": [picture]}) for picture in pictures]
    server.run()
    responses: list[dict] = [future.result() for future in futures]
    assert all({answer["exit_pass"] for answer in response["answers"].values()} == {STEPS}
               for response in responses)
    metrics = server.metrics()
    passes = sum(value for name, value in metrics.items() if name.endswith("/passes"))
    widths = {name.rsplit("/", 1)[1]: value for name, value in metrics.items() if "/loop_width/" in name}
    assert passes and sum(widths.values()) == (STEPS - 1) * passes
    assert all(int(width) > 0 for width in widths)


@attending("xla")
def test_a_row_stop_stops_a_scoring_call_alone():
    """A call's own stop runs in scoring alone, and where a pass before the last leaves an exit: a training
    step, which runs every pass, a loop stopping at its gate's threshold, which chooses its passes by that
    rule, and a decoder passing messages over attention residuals, whose earlier passes leave the depth
    state no head reads (`decoder_fields.early_exits_refused`), are refused it."""
    from test_cross_pass import decoder

    looped, _ = _tasks("labels", _variables("labels", 0))
    inputs = DecisionInputs.collate([row for laid in looped.rows(_requests(2)) for row in laid], SPECIALS.pad)
    model, variables = looped.model, looped.variables

    def never_sure(logits):
        return jnp.zeros(inputs.segments.shape, bool)
    stop = model.row_stop(variables, inputs, never_sure)
    with pytest.raises(ValueError):
        model.observed_logits(variables, inputs, train=True, stop=stop)
    gated = dataclasses.replace(model, backbone=model.backbone.with_passes(exit_gate=True,
                                                                         exit_threshold=0.5))
    with pytest.raises(ValueError):
        gated.observed_logits(variables, inputs, stop=stop)
    depth = decoder("depth", steps=STEPS)
    drawn, ids = model_draw(depth, (2, 8), depth.vocab_size)(0)
    with pytest.raises(ValueError):
        depth.apply(drawn, ids, loop_stop=_even_rows(2, 8))
