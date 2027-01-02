"""A decision ablation workflow as a standing scenario (row 1890): a scaled-down real base read
by its real tokenizer (`real_tokenizers.backbone_reading`, GPT-2's), a task of sixty-four options whose
examples each ask two questions, trained through `dew train` in each cell of a pairwise covering set of
the workflow's decision axes (the head and its layout, context through cross-attention, consistency
groups) and run bounds (an examples budget, a share of one). Each cell holds the conservation contract
(docs/design/testing.md), observed from the run's own counts: its bound counts source examples, whatever
rows its layout makes of each; the examples it reads are counted once each, as trained or as refused under
the reason the run's own layout refuses them for, so none goes uncounted; and its saved task holds each
axis the cell sets and answers over every option its data asks."""

import dataclasses
import functools
import json
import math
from collections.abc import Mapping
from pathlib import Path

import jax
import numpy as np
import pytest
from model_support import attending
from real_tokenizers import backbone_reading
from reference_error import assert_fp32_reduction_bound
from run_kinds import cli_settings, saved_record, scalars
from scenario_contract import (
    Recorded,
    assert_resumes_onto_its_uninterrupted_run,
    assert_samples_from_its_cached_programs,
    assert_steps_finite,
    covering,
)

import dew
from dew.config import ObjectiveConfig
from dew.data import Files
from dew.data.dataset import Loading
from dew.data.text import HFTokenizer
from dew.decision import Choice, Example, decisions
from dew.decision.config import DecisionRunConfig, JointShape, Letters, RowBudgets
from dew.decision.data import Group
from dew.decision.head import DecisionHead, JointSchemaHead, LabelReadout
from dew.decision.layout import Labels, SegmentLayout, Specials
from dew.decision.objective import DecisionObjective
from dew.decision.sources import PretrainedDecision
from dew.decision.task import Decide
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.registry import ModelConfig

INTENTS = tuple(f"intent_{index}" for index in range(64))
"""64 options distinguished after a shared token prefix, including in the reversed label order."""

ASKED = Choice("Which intent does the customer's message express?", list(INTENTS))
AGAIN = Choice("Which of these does the message ask for?", list(reversed(INTENTS)))
"""The intent asked again, its options in another order: the consistency group's other member."""

ALIKE = Choice("Which team handles it?", [
    f"please route this message on to the one support team here that usually handles {name}"
    for name in ("billing", "refunds")])
"""A question whose two options read alike once a question row cuts each to `OPTION_TOKENS`: they part only
past their fourteenth token."""

LONG = Choice("Which intent does the customer's message express? " + "Read the message whole. " * 2000,
              list(INTENTS[:2]))
"""A single question beyond every head's window, which no row holds."""

OPTION_TOKENS, BATCH = 10, 4
"""A question row's option budget and the rows a step reads."""
CONTEXT_LAYERS = [0]
SHARE = 0.5


def example(index: int, extra: Mapping[str, Choice] | None = None) -> Example:
    """The `index`th message, its intent asked twice, the two questions one consistency group, beside a
    context of the customer's account, and `extra` questions asked beside them."""
    intent = INTENTS[(7 * index) % len(INTENTS)]
    asked = {"intent": ASKED, "again": AGAIN, **(extra or {})}
    return Example(f"message {index}: my card shows a problem with {intent}, please help", asked,
                   {"intent": intent, "again": intent, **{name: question.options[0]
                                                          for name, question in (extra or {}).items()}},
                   context={"plan": ("basic", "pro")[index % 2], "region": f"r{index % 3}"},
                   groups=(CONSISTENT,))


def line(each: Example) -> dict:
    """An example as a line of a decision set (`Example.of` reads it back): its questions in the wire
    format, its groups by name."""
    return {"state": each.state,
            "questions": {name: question.wire() for name, question in each.questions.items()},
            "answers": dict(each.answers), "context": each.context,
            "groups": {group.name: {name: dict(keys) for name, keys in group.members.items()}
                       for group in each.groups}}


CONSISTENT = Group("intent", {name: {key: key for key in INTENTS} for name in ("intent", "again")})


PLANTED = {"unfit": {"long": LONG}, "options_alike": {"team": ALIKE}}
"""The questions an example is planted with to be refused, by the reason it is."""


def corpus(first: int, count: int, planted: Mapping[int, str]) -> tuple[list[Example], dict[str, str]]:
    """`count` examples from `first`, those `planted` at their offsets asking their reason's question
    beside their own; and each planted example's state by the reason it was planted with."""
    examples = [example(first + offset, PLANTED[planted[offset]] if offset in planted else None)
                for offset in range(count)]
    return examples, {examples[offset].state: reason for offset, reason in planted.items()}


TRAIN, HELD = corpus(0, 20, {2: "unfit", 5: "options_alike", 9: "unfit", 13: "options_alike"}), \
    corpus(1000, 8, {3: "unfit", 5: "options_alike"})
"""The training and held-out examples and the reasons planted in each: none at a split's end, whose
refusal no later kept row would carry its consumption on (`Rejected.consumed`)."""


@dataclasses.dataclass(frozen=True)
class Cell:
    """One cell of the covering set: the head (`joint`, Laya's `question` head, `letters`), whether the
    backbone reads each example's context, the consistency term's weight, and the bound kind."""

    head: str
    context: bool
    consistency: float
    bound: str

    @property
    def name(self) -> str:
        return f"{self.head}-{'context' if self.context else 'plain'}-{self.consistency}-{self.bound}"

    @property
    def joint(self) -> bool:
        return self.head == "joint"

    @property
    def released(self) -> bool:
        """Whether a release format writes the cell's task (`Decide.release_plan`): Laya's, a question
        head's, holds a ModernBERT backbone, not this Qwen 3.5, and no format holds a backbone's
        cross-attention layers, which a context's reading adds; the joint head's and the slot readout's
        formats hold the rest."""
        return self.head != "question" and not self.context


AXES = {"head": ("joint", "question", "letters"), "context": (False, True), "consistency": (0.0, 0.5),
        "bound": ("examples", "share")}
"""The workflow's settings axes (docs/design/testing.md, decision runs): the head, whether the backbone reads
each example's context, the consistency term's weight, and the bound kind."""

CELLS = tuple(Cell(**cell) for cell in covering(AXES))
"""The workflow's covering set over its axes (`scenario_contract.covering`): every pair of two axes' values
meets in a cell."""

HEADS = {"joint": JointShape(width=32, routing_layers=1, layers=1, heads=2, feedforward=64), "question": None,
         "letters": Letters()}
HEAD_KINDS = {"joint": JointSchemaHead, "question": DecisionHead, "letters": LabelReadout}


@pytest.fixture(scope="module")
def backbone(tmp_path_factory) -> Path:
    """A tiny Qwen3.5 reading GPT-2's tokenizer (`backbone_reading`)."""
    return backbone_reading("gpt2", tmp_path_factory.mktemp("gpt2") / "backbone")


@functools.cache
def window(head: str, backbone: Path) -> int:
    """Room for the largest admitted question group. No scenario axis asks for unused attention padding."""
    # The run uses the assembled checkpoint's chat template as well as its vocabulary.
    encoder = HFTokenizer(str(backbone), local_files_only=True)
    specials = Specials.of(encoder)
    if head == "joint":
        layout = SegmentLayout.joint_row(max_len=1 << 16)
    else:
        labels = Labels().spelled(encoder, len(INTENTS)) if head == "letters" else None
        layout = SegmentLayout.state_first_row(max_len=1 << 16, option_text="described", labels=labels,
                                               option_tokens=OPTION_TOKENS, shared_state=1)
    admitted = (Example.of(line(each)) for examples, planted in (TRAIN, HELD) for each in examples
                if planted.get(each.state) != "unfit")
    lengths = (sum(len(row.tokens) for row in layout.rows(encoder, specials, each.state, each.questions))
               for each in admitted)
    return 32 * math.ceil(max(lengths) / 32)


def run_of(cell: Cell, backbone: Path, root: Path) -> DecisionRunConfig:
    """The cell's run over the scenario's examples, written under `root` as JSONL decision sets, before its
    bound and its command line's trainer."""
    def read(examples: list[Example], name: str):
        path = root / f"{name}.jsonl"
        path.write_text("".join(json.dumps(line(each)) + "\n" for each in examples))
        return (Files(str(path), format="jsonl").pipe(decisions).read("memory").batch(BATCH)
                .loading(Loading(workers=0)))
    return DecisionRunConfig(
        pretrained=str(
            backbone), model=ModelConfig(functools.partial(CausalTransformer,
                                                           dtype="float32")),
        head=HEADS[cell.head],
        # A question head's rows a question each, as Laya's release lays them; a letter readout's as its
        # layout derives them, a request's questions over one copy of its state.
        rows=RowBudgets(max_len=window(cell.head, backbone),
                        option_tokens=None if cell.joint else OPTION_TOKENS,
                        shared_state=1 if cell.head == "question" else None),
        objective=ObjectiveConfig(functools.partial(DecisionObjective,
                                                    consistency=cell.consistency)), calibrate=False,
        data=read(TRAIN[0], "train"), validation=read(HELD[0], "held"))


def refused_in(cell: Cell, planted: Mapping[str, str]) -> dict[str, int]:
    """The examples of `planted` the cell's layout refuses, by reason: a joint row lays its options out in one
    schema, which no option budget cuts, so it refuses no alike options."""
    reasons = [reason for reason in planted.values() if reason != "options_alike" or not cell.joint]
    return {reason: reasons.count(reason) for reason in set(reasons)}


def kept(cell: Cell) -> int:
    """The training examples the cell's layout keeps, which a decision run fits before its bound reads."""
    return len(TRAIN[0]) - sum(refused_in(cell, TRAIN[1]).values())


def recorded(cell: Cell, backbone: Path, root: Path) -> Recorded:
    """The cell's run as `dew train` replays it (`Recorded`), bounded to every training example its layout
    keeps or to a share of those (`stop`), its context
    read through cross-attention where the cell reads one, each step logged."""
    given = {"trainer.log_every": "1", "trainer.steps": "None",
             "trainer.examples": str(kept(cell)),
             **({"trainer.stop": {"class": "dew.training.budget:Pause", "fields": {"fraction": SHARE}}}
                if cell.bound == "share" else {}),
             **({"context": {"layers": CONTEXT_LAYERS}} if cell.context else {})}
    return Recorded(saved_record(run_of(cell, backbone, root), root, "cell"),
                    cli_settings(root, "cell", given), devices=1)


def asked(cell: Cell) -> tuple[list, list]:
    """The request each cell's task answers, the seventh message's intent, beside its context where the cell
    reads one."""
    return [(example(7).state, {"intent": ASKED})], [example(7).context if cell.context else None]


def answered(cell: Mapping, run: str) -> np.ndarray:
    """The probabilities the run's task (`dew.pipeline`) answers the cell's request with (`asked`)."""
    requests, contexts = asked(Cell(**cell))
    [answer] = dew.pipeline(run)(requests, contexts=contexts)
    return np.asarray(answer["intent"].probabilities)


@attending("xla")
@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.name)
def test_a_cell_of_the_workflow_holds_the_conservation_contract(cell, backbone, tmp_path):
    prepared = recorded(cell, backbone, tmp_path)
    if cell == ONCE:
        # Resumed from the checkpoint its uninterrupted run keeps at the pause's step: the workflow's share
        # cells stop at a share of their run (`Pause`), the stop a paused process would take.
        run = assert_resumes_onto_its_uninterrupted_run(prepared, tmp_path, pauses=False)
        assert_samples_from_its_cached_programs("test_decision_workflow", "answered",
                                                dataclasses.asdict(cell), str(run), root=tmp_path)
    else:
        run, _ = prepared.trained()
    task = dew.pipeline(str(run))
    logged = scalars(run)
    assert_steps_finite(logged.items(), cell.name)
    last = logged[max(logged)]
    consumed = int(last["train/examples_consumed"])
    # Each planted example is refused for its planted reason by the run's own layout, every other one fits:
    # its question rows apart, its joint row whole.
    refusal = {}
    for split in (TRAIN, HELD):
        for each in split[0]:
            rows = task.layout.rows(task.tokenizer, task.specials, each.state, each.questions)
            refused = {task.layout.refusal(row, task.context_length) for row in rows} - {None}
            refusal[each.state] = refused.pop() if refused else None
    planted = {state: reason for split in (TRAIN, HELD) for state, reason in split[1].items()
               if reason != "options_alike" or not cell.joint}
    assert {state: reason for state, reason in refusal.items() if reason} == planted
    # Every layout asks each of an example's questions once. A question head's lays them a row each, two
    # rows an example: a bound counting rows would end the run at half the examples it is given or sooner.
    # A joint row holds both, and a letter readout's row asks both over one copy of the state.
    first = example(0)
    rows = task.layout.rows(task.tokenizer, task.specials, first.state, first.questions)
    assert sorted(laid.name for row in rows for laid in row.questions) == sorted(first.questions)
    assert len(rows) == (2 if cell.head == "question" else 1)
    # The bound counts source examples, the ones the layout keeps, which it fits before the bound reads them:
    # all of them, one pass, or the first step's batch to reach the share's.
    if cell.bound == "examples":
        assert consumed == kept(cell)
    else:
        clock = [int(logged[step]["train/examples_consumed"]) for step in sorted(logged)
                 if "train/examples_consumed" in logged[step]]
        stride = max(later - earlier for earlier, later in zip([0, *clock], clock, strict=False))
        wanted = math.ceil(SHARE * kept(cell))
        assert wanted <= consumed < wanted + stride
    # The examples read are counted once each, as trained or as refused under the reason the layout refuses
    # them for: a bound of every kept example reads one pass, whose counts add to the examples written; a
    # share's counts reach as far as its reading ahead went.
    refused = {key.rsplit("/", 1)[1]: int(value) for key, value in last.items()
               if key.startswith("data/rejected/")}
    delivered = sum(int(value) for key, value in last.items() if key.startswith("data/rows/"))
    assert refused == refused_in(cell, TRAIN[1])
    if cell.bound == "examples":
        assert delivered == consumed
        assert delivered + sum(refused.values()) == len(TRAIN[0])
    else:
        assert consumed <= delivered <= kept(cell)
    # The held-out examples are each scored or refused, every question of each scored one: the run's final
    # validation, which a share pauses before, scores alike options as a server answers them, so it refuses
    # only an example no window holds.
    if cell.bound == "examples":
        [scored] = [int(value) for values in logged.values() for key, value in values.items()
                    if key.endswith("scored_questions")]
        assert scored == sum(len(each.questions) for each in HELD[0] if HELD[1].get(each.state) != "unfit")
    # The saved task holds each axis the cell sets, and answers over every option its data asks.
    assert isinstance(task.model.head, HEAD_KINDS[cell.head])
    assert (task.context_length is not None) == cell.context
    saved = json.loads((run / "run.json").read_text())["fields"]
    assert saved["objective"]["fields"]["consistency"] == cell.consistency
    assert (saved["trainer"]["stop"] is not None) == (cell.bound == "share")
    if cell.head == "letters":
        # Its readout letters every option a question of its data asks: its data's examples state no
        # option count, so it holds every label its tokenizer spells as one token (`Letters.count`).
        assert len(task.model.head.label_ids) >= len(INTENTS)
    requests, contexts = asked(cell)
    [answer] = task(requests, contexts=contexts)
    choice = answer["intent"]
    assert choice.options == INTENTS
    probabilities = np.asarray(choice.probabilities, np.float64)
    # A softmax's probabilities sum to one within an fp32 sum of their magnitudes.
    assert_fp32_reduction_bound(np.sum(probabilities), 1.0, np.sum(np.abs(probabilities)), len(INTENTS))
    # Export then reload is identical: a task a release format writes (`release_plan`) reads back from its
    # release as the bundle it released (`Decide.of`), every weight and answer bit for bit, as the joint
    # checkpoint's release does (tests/test_decision_joint_checkpoint.py); one none writes is released as
    # Dew's own record of the task, which answers as it did.
    if cell.released:
        assert_released_as_its_bundle(task, tmp_path / "release", requests, contexts)
    else:
        task.save_pretrained(tmp_path / "release")
        again = Decide.from_pretrained(tmp_path / "release")
        assert isinstance(task, Decide) and again.layout == task.layout
        [released] = again(requests, contexts=contexts)
        np.testing.assert_array_equal(np.asarray(released["intent"].probabilities),
                                      np.asarray(choice.probabilities))


def assert_released_as_its_bundle(task: Decide, directory: Path, requests: list, contexts: list) -> None:
    """`task` released under `directory` (`save_pretrained`) reads back (`Decide.from_pretrained`) as the
    bundle it releases (`Decide.of`), its weights on the host: every weight and its answers to `requests`
    bit for bit."""
    task.save_pretrained(directory)
    reloaded = Decide.from_pretrained(directory)
    host = dataclasses.replace(task, variables=jax.tree.map(np.asarray, task.variables))
    bundled = Decide.of(PretrainedDecision.of(host))
    # Every weight by its path: a head of no weights (a letter readout's) holds an empty collection or none.
    written, held = ({jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(
        tree)} for tree in (reloaded.variables, bundled.variables))
    assert written.keys() == held.keys(), set(written) ^ set(held)
    for path, leaf in written.items():
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(held[path]), err_msg=path, strict=True)
    [again], [released] = (each(requests, contexts=contexts) for each in (bundled, reloaded))
    np.testing.assert_array_equal(np.asarray(released["intent"].probabilities),
                                  np.asarray(again["intent"].probabilities))


ONCE = next(cell for cell in CELLS if cell.head == "letters" and not cell.context)
"""The workflow's cell where it holds the claims a run of their own shows: a letter readout's, one row an
example over one copy of its state, the workflow's shortest rows, whose runs two side by side fit a task's
memory (a joint row's `dew train` holds nearly 8 GB)."""
