"""A looped decision model's scoring that stops each row's passes on its own answers (`ConfidenceExit`,
`dew.decision.walking`, the loop's pieces driven between passes): it answers every row as its first pass does
where that pass is sure and as its last does where not, which is asking every request at one pass and then
the unsure ones at every pass (check 1, against those two passes in float64); rows packed into one window
stop apart, those not yet sure moving whole into the fewest windows the later passes run, and a loop that
drives its own passes (`Loop.drive`) runs and stops alike."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from decision_support import brief_joint_row
from model_support import TINY_DECODER, attending
from reference_error import as_given, assert_as_exact, dew_path
from test_decision_packing import LABELS, PACKED, SEVERITY, SPECIALS, TEAM, TOKENIZER, URGENT

from dew.decision import (
    Calibration,
    ConfidenceExit,
    Decide,
    DecisionObjective,
    Schema,
    State,
    Temperatures,
    Text,
)
from dew.decision.head import JointSchemaHead, LabelReadout
from dew.decision.layout import SegmentLayout
from dew.inference.scoring import ScoringServer
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.cross_attention import CrossAttention

STEPS = 3
"""The passes every looped backbone here runs."""
CALIBRATION = Calibration(Temperatures(types={"choice": 1.5, "noul": 0.7, "score": 2.0}))
"""Temperatures apart by type, which each question's answer reads its own of."""
SEEDS = {"labels": 8, "joint": 8, "driven": 8, "drive": 8, "keys": 8}
"""Check 1's declared seeds for each site of the file."""


class _Damped(CausalTransformer):
    """A decoder whose loop drives its own passes (`Loop.drive`): each later pass moves its state `damping`
    of the way to the block's output."""

    damping: float = 0.5

    def looped(self, x, *, passes=None, piece=None, **stack):
        assert passes is None, "a driven loop runs every pass"
        first, end = self.loop.span(self.num_layers)

        def block(model, h, stack):
            return model.stack(h, span=(first, end), **stack)

        def later(model, step, a, h, stack):
            return h + model.damping * (block(model, h, stack) - h)
        return self.loop.drive(self, x, stack, first=block, later=later, piece=piece)


ARMS = {
    "labels": (PACKED, CausalTransformer, lambda: LabelReadout(32, LABELS.ids(TOKENIZER, 3))),
    "joint": (brief_joint_row(max_len=1024), CausalTransformer,
              lambda: JointSchemaHead(32, width=32, routing_layers=1, layers=1, heads=2, feedforward=64)),
    "driven": (PACKED, _Damped, lambda: LabelReadout(32, LABELS.ids(TOKENIZER, 3))),
    "keys": (PACKED, CausalTransformer, lambda: LabelReadout(32, LABELS.ids(TOKENIZER, 3))),
    "context": (SegmentLayout.joint_row(max_len=1536, segments=(Text("STATE:\n"), State(),
                                                               Schema(stream="context"), Text("\n"))),
                functools.partial(CausalTransformer, cross_attention=CrossAttention((0, 1), 1536)),
                lambda: JointSchemaHead(32, width=32, routing_layers=1, layers=1, heads=2, feedforward=64)),
}
"""A request's every question in one row, each read under its labels at its own cue; a joint schema head,
which pools each question's span; the labels over a loop that drives its own passes, and over one whose
later passes read its first pass's keys, each judged by check 1; and a joint schema read as its row's
context, in a pass of the backbone's own its cross-attention reads, the head pooling each question's span
from that pass."""


def _objective(arm: str, dtype) -> DecisionObjective:
    """The arm's decision over a backbone looping its first two layers `STEPS` times before its third, in
    `dtype`, the labels' loop gated under no threshold, as a saved gated decoder is, and the keys' loop's
    later passes reading its first pass's keys beside their own (`Loop.pass_kv_window`)."""
    layout, kind, head = ARMS[arm]
    looped = kind(vocab_size=256, **{**TINY_DECODER, "num_layers": 3, "max_seq_len": layout.max_len},
                  dtype=dtype, loop=Loop(STEPS, layers=(0, 2), exit_gate=arm == "labels",
                                         pass_kv_window=3 if arm == "keys" else None))
    return DecisionObjective(looped, tokenizer=TOKENIZER, specials=SPECIALS, layout=layout,
                             head=head().clone(dtype=dtype))


@functools.cache
def _initial(arm: str):
    return _objective(arm, jnp.float32).init(jax.random.key(0))


@jax.jit
def _perturbed(variables, key):
    """Draw the whole tree in one call, still with a distinct random key per leaf."""
    leaves, tree = jax.tree.flatten(variables)
    keys = jax.random.split(key, len(leaves))

    def moved(leaf, key):
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf
        return leaf + 0.2 * jax.random.normal(key, leaf.shape, leaf.dtype)
    return jax.tree.unflatten(tree, [moved(leaf, key) for leaf, key in zip(leaves, keys, strict=True)])


def _variables(arm: str, seed: int):
    return _perturbed(_initial(arm), jax.random.key(seed + 1))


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
    first = model.backbone.clone(loop=dataclasses.replace(model.backbone.loop, steps=1))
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
@pytest.mark.parametrize("arm", ["labels", "joint", "driven", "keys"])
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_a_confidence_exit_answers_each_row_at_its_first_pass_where_sure_and_its_last_where_not(arm):
    """Scoring under a confidence exit answers each row as the loop's first pass does where every answer of
    that pass is at least the threshold sure, and as its last pass does where not: its logits on par with
    those two passes' read so (check 1 against them in float64), each draw's threshold in the widest gap
    between its rows' least sure answers, the rows of a packed window stopping apart and a pass's windows
    padded by repeats."""
    requests = _requests(8)
    looped, once = _held_tasks(arm, jnp.float32)
    rows = [row for laid in looped.rows(requests) for row in laid]
    assert len(rows) == len(requests)
    plan = looped._planned(rows)

    def draw(seed):
        # The threshold a draw's input, as an array the gate reads as it reads every input.
        variables = _variables(arm, seed)
        threshold = _candidates(_least_sure(requests, rows, once._pass(plan, variables)))[0]
        return variables, np.asarray(threshold, np.float32)

    @as_given
    def stopped(variables, threshold):
        return _answered(requests, rows, looped._pass(plan, variables,
                                                      confidence_exit=ConfidenceExit(float(threshold))))

    built = {jnp.dtype(jnp.float32): (looped, once)}

    def gated(variables, threshold, dtype):
        # Each dtype's two tasks built once (`_held_tasks`), each draw's weights read by their passes: one
        # program a shape however many draws, where a pair built for each draw compiled its passes again.
        if jnp.dtype(dtype) not in built:
            built[jnp.dtype(dtype)] = _held_tasks(arm, dtype)
        looped, once = built[jnp.dtype(dtype)]
        first = once._pass(plan, variables)
        last = looped._pass(plan, variables)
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
def test_a_served_confidence_exit_reads_each_request_at_one_pass_and_the_unsure_at_every_pass():
    """A fixed walk followed by a confidence exit shares its compiled pieces with a multi-depth
    server. Only the unsure rows continue. Fixed depths answer as separate servers do."""
    from dew.nn.kernels.options import keeping, release

    looped, once = _tasks("labels", _variables("labels", 0))
    bodies = [{"state": state, "questions": {name: question.wire() for name, question in questions.items()}}
              for state, questions in _requests()]

    def served(task: Decide, **options) -> tuple[list[dict], ScoringServer]:
        server = ScoringServer(*task.scoring(**options))
        futures = [server.submit(body) for body in bodies]
        server.compile_waiting()
        compiled = []
        with keeping(lambda program, *_: compiled.append(program.called)):
            server.run()
        assert not compiled, compiled
        return [future.result() for future in futures], server
    release()
    jax.clear_caches()

    def least_sure(response: dict) -> float:
        return min(max(answer["probabilities"].values()) if "probabilities" in answer
                   else max(answer["noul"], 1 - answer["noul"]) for answer in response["answers"].values())
    alone, _ = served(once)
    least = np.asarray([least_sure(response) for response in alone])
    threshold = _candidates(least)[0]
    every, _ = served(looped)
    stopped, server = served(looped, confidence_exit=ConfidenceExit(threshold))
    for response, sure in zip(stopped, least >= threshold, strict=True):
        assert {answer["exit_pass"] for answer in response["answers"].values()} == {1 if sure else STEPS}
    metrics = server.metrics()
    later = sum(value for name, value in metrics.items() if "/loop_width/" in name)
    assert later == (STEPS - 1) * sum(value for name, value in metrics.items() if name.endswith("/passes"))
    second, _ = served(dataclasses.replace(looped, model=dataclasses.replace(
        looped.model, backbone=looped.model.backbone.with_passes(2))))
    reads = (1, 2, STEPS)
    compiled = []
    with keeping(lambda program, *_: compiled.append(program.called)):
        answers, _ = served(looped, depths=reads)
        bodies = [dict(body, state=body["state"][::-1]) for body in bodies]
        served(looped, depths=(2, STEPS))
    assert not compiled, compiled
    assert answers == [dict(zip(map(str, reads), row, strict=True))
                       for row in zip(alone, second, every, strict=True)]
