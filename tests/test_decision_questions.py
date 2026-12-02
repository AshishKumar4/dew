"""Questions, answers and confidence, against Jev's published definitions (docs.typesafe.ai)."""


import numpy as np
import pytest

from dew.decision import Choice, EntropyConfidence, JevConfidence, Noul, Question, Score

DEPARTMENT = Choice("Which team should handle this?",
                    criteria={"billing": "Payments", "technical": "Bugs", "sales": None})
FRUSTRATION = Score("How frustrated is the customer?", criteria=["Calm", "Frustrated", "Very angry"])
URGENT = Noul("Does this convey urgency?", criteria={"true": "Explicitly time-sensitive"})


def test_answers_read_their_fields_off_the_distribution():
    choice = DEPARTMENT.answer(np.array([0.4, 0.4, 0.2]), JevConfidence())
    assert choice.choice == "billing"  # the first of two equally likely options
    score = FRUSTRATION.answer(np.array([0.0, 0.95, 0.05]), JevConfidence())
    assert score.score == pytest.approx(1.05)
    assert URGENT.answer(np.array([0.05, 0.95]), JevConfidence()).noul == pytest.approx(0.95)


@pytest.mark.parametrize("question", [DEPARTMENT, FRUSTRATION, URGENT,
                                      Choice({"question": "Same person?", "candidate": {"name": "J"}},
                                             criteria=["yes", "no"])])
def test_a_question_reads_back_from_its_wire_form(question):
    assert Question.from_wire(question.wire()) == question


@pytest.mark.parametrize("build, message", [
    (lambda: Choice("pick", criteria={}), "1 to 255"),
    (lambda: Choice("pick", criteria=[f"o{index}" for index in range(256)]), "1 to 255"),
    (lambda: Choice("pick", criteria=["a", "a"]), "distinct"),
    (lambda: Score("rate", criteria=[]), "at least one"),
    (lambda: Score("rate", criteria=["low", None]), "description"),
    (lambda: Question.from_wire({"type": "score", "instructions": "x", "criteria": {"high": "h", "1": "l"}}),
     "numeric"),
    (lambda: Question.from_wire({"type": "score", "instructions": "x", "criteria": {"NaN": "n", "1": "l"}}),
     "finite"),
    (lambda: Question.from_wire({"type": "score", "instructions": "x",
                                 "criteria": {"Infinity": "n", "1": "l"}}), "finite"),
    (lambda: Noul("yes?", criteria={"maybe": "x"}), "true and false"),
    (lambda: Noul(""), "instructions"),
    (lambda: Question.from_wire({"type": "rank", "instructions": "x"}), "noul, choice or score"),
])
def test_a_question_jev_would_refuse_is_refused(build, message):
    with pytest.raises(ValueError):
        build()


def test_a_score_reads_levels_keyed_by_number_in_their_numbers_order():
    """A score's criteria keyed by numeric level read lowest number first, not lowest text (`"10"` after
    `"2"`), equal numbers in the object's order, and are written back as the list; its expected level
    counts its levels from 0."""
    question = Question.from_wire({"type": "score", "instructions": "rate",
                                   "criteria": {"10": "ten", "2": "two", "0.5": "half", "2.0": "two again"}})
    assert isinstance(question, Score)
    assert question.criteria == ("half", "two", "two again", "ten")
    assert question.wire()["criteria"] == ["half", "two", "two again", "ten"]
    assert Question.from_wire(question.wire()) == question
    # Binary fractions, so the expected level 0 * 1/8 + 1 * 1/4 + 2 * 1/8 + 3 * 1/2 is exact.
    assert question.answer(np.array([0.125, 0.25, 0.125, 0.5]), JevConfidence()).score == 2.0
    # Two integers float would merge keep their order: 2**53 + 1 after 2**53.
    large = Question.from_wire({"type": "score", "instructions": "rate",
                                "criteria": {"9007199254740993": "higher", "9007199254740992": "lower"}})
    assert isinstance(large, Score) and large.criteria == ("lower", "higher")


@pytest.mark.parametrize("levels", [1, 11, 255])
def test_a_score_holds_as_many_levels_as_it_is_given(levels):
    """A score holds one level or more than Jev's ten: how many a model letters is its layout's. One level is
    certain under every confidence (none to spread over); an even spread over more is not; every answer's
    expected level counts from 0 (all its mass on the top level is `levels - 1`)."""
    question = Score("rate", criteria=[f"level {index}" for index in range(levels)])
    assert question.options == tuple(str(index) for index in range(levels))
    for confidence in (JevConfidence(), EntropyConfidence()):
        held = question.answer(np.full(levels, 1.0 / levels), confidence).confidence
        assert held == 1.0 if levels == 1 else 0.0 <= held < 1.0
    top = np.zeros(levels)
    top[-1] = 1.0
    assert question.answer(top, JevConfidence()).score == levels - 1
