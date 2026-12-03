"""A decision row's budgets (row 2006). A fresh layout keeps every question whole, the state taking what
the question leaves of max_len, at real intent-classification sizes (77 and 151 intents): each
option's line stands in the row as its text, told apart from every other. Only a declared budget cuts a
question, as Laya's release declares 192 and 48 tokens, and every cut is counted by what it cut
(instructions, options, state, a context no cross-attention reads), in source examples, rows and
tokens, by a run's data counters and a server's alike. A question that alone does not fit is refused as
unfit, by training and a server alike; a cut that leaves two options alike is a row training leaves out
under its own reason, which a server answers as its release does, the cut in its usage."""

import dataclasses
import functools
from pathlib import Path

import numpy as np
import pytest
from model_support import attending
from real_tokenizers import TOKENIZERS, backbone_reading, real_tokenizer

from dew.data.dataset import Loading
from dew.data.sources import Memory
from dew.data.text import ByteTokenizer, HFTokenizer
from dew.decision import Choice, Example
from dew.decision.config import DecisionRunConfig, Letters, RowBudgets
from dew.decision.data import decisions
from dew.decision.layout import Labels, SegmentLayout, Specials

BYTES = ByteTokenizer()
BYTE_SPECIALS = Specials(begin=254, separator=253, marker=0, marker_text="\x00", pad=255)


@pytest.fixture(scope="module", params=TOKENIZERS)
def tokenized(request, tmp_path_factory) -> tuple[HFTokenizer, Path]:
    """A real tokenizer (GPT-2's in every run, Qwen3.5-0.8B's where the Hub is reachable) and a tiny
    Qwen3.5 that reads it (`backbone_reading`)."""
    directory = tmp_path_factory.mktemp(request.param) / "backbone"
    return real_tokenizer(request.param), backbone_reading(request.param, directory)


@pytest.fixture(scope="module")
def tokenizer(tokenized) -> HFTokenizer:
    return tokenized[0]


@pytest.fixture(scope="module")
def backbone(tokenized) -> Path:
    return tokenized[1]


def intents(count: int) -> Choice:
    """A question of `count` intents, each its own name, as BANKING77's and CLINC150's labels are."""
    return Choice("Which intent does the customer's message express?",
                  [f"intent_{index}_of_the_customer" for index in range(count)])


# Options apart from their first word, and options alike but their last letter, which a budget of a few
# tokens an option keeps apart and leaves alike.


def _options(row: dict) -> list[tuple[int, ...]]:
    """Each real option's text in an encoded row of Laya's markers, which writes it after its marker and
    before the next marker or the separator that ends the options."""
    tokens = list(row["tokens"])
    markers = [int(start) for (start, _), real in zip(row["option_spans"][0], row["options"][0], strict=True)
               if real]
    ends = [*markers[1:], tokens.index(BYTE_SPECIALS.separator, markers[-1])]
    return [tuple(tokens[start + 1:end]) for start, end in zip(markers, ends, strict=True)]


@attending("xla")
def test_a_yes_or_no_draws_no_none_of_the_above_by_default_and_a_recorded_run_keeps_its_floor():
    """An objective left at its defaults draws no "none of the above" on a choice of two options, a yes
    or a no, which it would turn into another question, and draws it on one of three (row 2938); a run
    recorded when the floor defaulted to none builds with that floor, as it trained, and one saved before
    the floor existed reads it as none (`earlier_run`), as its rows drew."""
    from dew.config import ObjectiveConfig
    from dew.decision.objective import DecisionObjective
    from dew.decision.rows import NONE_OF_THE_ABOVE, QuestionRows
    from dew.nn.backbones.causal_transformer import CausalTransformer

    two = Choice("Is it on?", ["yes", "no"])
    three = Choice("Which colour?", ["red", "green", "blue"])
    example = Example("the lamp", {"two": two, "three": three}, {"two": "yes", "three": "red"})
    backbone = CausalTransformer(vocab_size=256, emb_features=32, num_layers=1, num_heads=2, mlp_features=48,
                                 max_seq_len=256)
    objective = DecisionObjective(backbone, tokenizer=BYTES, specials=BYTE_SPECIALS,
                                  layout=SegmentLayout.marker_row(max_len=256), none_of_the_above=1.0)
    fit, expand, configured = objective.data().train
    assert isinstance(expand, QuestionRows)
    read = configured.factory({"slots": {"options": 3, "questions": 1}})
    rows = {row["decision"].names[0]: row for row in expand.flat_map(fit.map({"example": example}))}
    rng = np.random.default_rng(0)
    assert {name: any(NONE_OF_THE_ABOVE in bytes(option).decode()
                      for _ in range(16) for option in _options(read.random_map(row, rng)))
            for name, row in rows.items()} == {"two": False, "three": True}
    defaulted = ObjectiveConfig(functools.partial(DecisionObjective, none_of_the_above=1.0))
    recorded = ObjectiveConfig(functools.partial(DecisionObjective, none_of_the_above=1.0),
                               defaults={**defaulted.defaults, "none_of_the_above_options": 0})
    assert defaulted.defaults["none_of_the_above_options"] == 3
    assert recorded.arguments["none_of_the_above_options"] == 0
    # A run saved before the argument records none of it, and reads as its rows drew: on every choice.
    from dew.config import earlier_run

    def saved(defaults):
        objective = {"name": "dew.decision.objective:DecisionObjective",
                     "fields": {"none_of_the_above": 1.0}, "defaults": defaults}
        return {"class": "dew.decision.config:DecisionRunConfig", "fields": {"objective": objective}}

    before = {name: value for name, value in defaulted.defaults.items()
              if name != "none_of_the_above_options"}
    read = earlier_run(saved(before))["fields"]["objective"]["defaults"]
    assert read["none_of_the_above_options"] == 0
    assert earlier_run(saved(defaulted.defaults))["fields"]["objective"]["defaults"] == defaulted.defaults


class Fitted(DecisionRunConfig):
    """A decision run that hands back the objective, the data and the summary it would train with."""

    def train(self, objective, dataset, **settings):
        return objective, dataset, settings["summary"]


def _run(backbone: Path, count: int, *, stated: bool = False, **budgets) -> Fitted:
    """A fresh lettered run of its own label count over a question of `count` intents, an example of
    each, its options `stated` by the data or read from its labels, at the run's own budgets but
    `budgets`."""
    options = list(intents(count).options)
    rows = [{"text": f"my message is about {option}", "label": option} for option in options]
    data = (Memory(rows).pipe(decisions, question="intent", options=options if stated else ())
            .read("memory").batch(8).loading(Loading(workers=0)))
    default = Fitted(data=data)
    trainer = dataclasses.replace(default.trainer, multi_host=False, compilation_cache_dir=None)
    # A window that holds a question of 151 intents whole under either tokenizer.
    return dataclasses.replace(default, pretrained=str(backbone), trainer=trainer, head=Letters(),
                               rows=RowBudgets(max_len=6144, **budgets))


@pytest.mark.parametrize("count", [77, 151])
def test_a_fresh_runs_rows_hold_their_whole_questions_and_count_each_declared_cut(backbone, count):
    """A fresh lettered run (a real tokenizer) over 77 or 151 intents lays out its questions whole at
    the run's own budgets: its layout holds every option's line as its text, and the run's data counters
    count no cut of a question and refuse no example. The same run declaring each option's line the
    longest line's tokens before the end every intent's name shares ("_of_the_customer", the tokens every
    line ends with) cuts some of that end from each line longer than that, the longest among them,
    keeping the index that tells each apart, however its tokenizer spells an index (GPT-2's "12" one
    token, Qwen3.5's a token a digit, which leaves its lines of two digits longer): it counts that cut of
    every example's options, in examples, rows and tokens, and refuses none. Declaring each line three
    tokens, which keep its label alone, leaves every option alike: training leaves each example out
    under that reason, counted."""
    objective, dataset, summary = _run(backbone, count).prepare().train("x")
    [counts] = dataset.counts.values()
    assert counts.accepted == count and counts.refused == {}
    assert not counts.cut_rows.keys() & {"instructions", "options"}
    question = intents(count)
    [row] = objective.layout.rows(objective.tokenizer, objective.specials, "my card", {"intent": question})
    names = objective.layout.labels.names_for(count)
    # Its readout holds every label its tokenizer letters, where the data states no option count.
    letters = Labels().capacity(objective.tokenizer)
    assert summary["capacities"]["labels"] == {"count": letters, "from": "tokenizer"} and letters >= count
    lines = [objective.tokenizer.decode(row.tokens[start:end]) for start, end in row.questions[0].options]
    assert lines == [f"\n{label}. {option}" for label, option in zip(names, question.options, strict=True)]
    # Each question budget whole, as the run states none.
    assert summary["capacities"]["question"] == {"tokens": None, "from": "whole"}
    assert summary["capacities"]["option"] == {"tokens": None, "from": "whole"}
    spans = [tuple(row.tokens[start:end]) for start, end in row.questions[0].options]
    shared = 0
    while len({span[len(span) - shared - 1:] for span in spans}) == 1:
        shared += 1
    kept = max(map(len, spans)) - shared
    assert shared > 0
    _, declared, stated = _run(backbone, count, option_tokens=kept).prepare().train("x")
    assert stated["capacities"]["option"] == {"tokens": kept, "from": "stated"}
    [cut] = declared.counts.values()
    assert cut.accepted == count and cut.refused == {}
    assert cut.cut_examples["options"] == cut.cut_rows["options"] == count
    assert cut.cut_removed["options"] > 0
    with pytest.raises(ValueError):
        # Every example's options read alike, which leaves the run no rows to train on.
        _run(backbone, count, option_tokens=3).prepare().train("x")
