"""A looped decision model's scoring that stops each row's passes on its own answers (`ConfidenceExit`,
`dew.decision.walking`, the loop's pieces driven between passes): it answers every row as its first pass does
where that pass is sure and as its last does where not, which is asking every request at one pass and then
the unsure ones at every pass (check 1, against those two passes in float64); rows packed into one window
stop apart, those not yet sure moving whole into the fewest windows the later passes run, and a loop that
drives its own passes (`Loop.drive`) runs and stops alike."""

import collections
import dataclasses
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from decision_support import brief_joint_row
from model_support import TINY_DECODER, attending
from PIL import Image
from reference_error import as_given, assert_as_exact, dew_path
from test_decision_packing import LABELS, PACKED, SEVERITY, SPECIALS, TEAM, TOKENIZER, URGENT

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
from dew.decision.layout import SegmentLayout
from dew.decision.task import PassTokens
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


@attending("xla")
def test_a_multimodal_backbones_rows_stop_through_its_language_model(tmp_path):
    """Text rows stop independently. An image pass warms the tower and the rest of the walk,
    then counts the windows each later pass read."""
    from dew.nn.kernels.options import keeping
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
    looping = min(size for size in (plan.count >> shift for shift in range(plan.count.bit_length()))
                  if size >= len(windows))
    for threshold, passes, width in ((1e-6, 1, 0), (1.0, STEPS, looping)):
        counted = PassTokens()
        stopped = decide._pass(decide._planned(rows), counted=counted,
                               confidence_exit=ConfidenceExit(threshold))
        assert [held.exit_passes.tolist() for held in stopped] == [[passes] * len(held.logits)
                                                                   for held in stopped]
        assert list(counted.widths.values()) == [collections.Counter({width: STEPS - 1})]
    pictures = [Image.fromarray(array) for array in np.load(fixtures / "hf" / "qwen38-dense-tiny" /
                                                            "images.npy")][:2]
    server = ScoringServer(*decide.scoring(confidence_exit=ConfidenceExit(1.0)))
    futures = [server.submit({"state": "the card was charged twice", "questions": {"team": TEAM.wire()},
                              "images": [picture]}) for picture in pictures]
    server.compile_waiting()
    compiled = []
    with keeping(lambda program, *_: compiled.append(program.called)):
        server.run()
    assert not compiled, compiled
    responses: list[dict] = [future.result() for future in futures]
    assert all({answer["exit_pass"] for answer in response["answers"].values()} == {STEPS}
               for response in responses)
    metrics = server.metrics()
    passes = sum(value for name, value in metrics.items() if name.endswith("/passes"))
    widths = {name.rsplit("/", 1)[1]: value for name, value in metrics.items() if "/loop_width/" in name}
    assert passes and sum(widths.values()) == (STEPS - 1) * passes
    assert all(int(width) > 0 for width in widths)
