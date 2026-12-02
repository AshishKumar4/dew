"""The three questions a decision model answers, and its answers to them.

The questions are TypeSafe Jev's (docs.typesafe.ai/api): a yes-or-no `Noul`, a
`Choice` among named options, or a `Score` over ordered levels. Each names its
options in a fixed order, and the model returns one probability per option in
that order. An answer holds that distribution and computes the reported
fields from it: a Noul's probability of yes, a Choice's most likely option, a
Score's expected level. Its `confidence` is a statistic of the distribution,
chosen by a `Confidence` value.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import ClassVar

import numpy as np

from dew._records import JSON, json_value, record, strings


class Question(ABC):
    """One question about a state, with its options in the order the model scores them."""

    kind: ClassVar[str]
    """Jev's name for the question type: noul, choice or score."""
    instructions: JSON

    @property
    @abstractmethod
    def options(self) -> tuple[str, ...]:
        """Return the answer keys, one per option, in the order the model scores them."""

    @property
    @abstractmethod
    def descriptions(self) -> tuple[JSON, ...]:
        """Return what each option means, as the request gave it, with None where it gave nothing."""

    @abstractmethod
    def answer(self, probabilities: np.ndarray, confidence: "Confidence") -> "Answer":
        """Return this question's answer for `probabilities`, one per option."""

    @abstractmethod
    def wire_criteria(self) -> JSON:
        """The question's criteria as a Jev request writes them, None where it writes none."""

    @classmethod
    @abstractmethod
    def from_criteria(cls, instructions: JSON, criteria: list[JSON] | dict[str, JSON] | None) -> "Question":
        """The question of this type with `instructions` and the `criteria` a Jev request gives it."""

    def wire(self) -> dict[str, JSON]:
        """Return the question in a Jev request's format: its type (`kind`), instructions and criteria
        (`wire_criteria`), which `from_wire` reads back."""
        criteria = self.wire_criteria()
        return {"type": self.kind, "instructions": self.instructions,
                **({} if criteria is None else {"criteria": criteria})}

    @staticmethod
    def from_wire(request: Mapping[str, object]) -> "Question":
        """Build the question from a Jev request's type, instructions and criteria (`wire`): its type the
        kind of one of `KINDS`."""
        kind = request.get("type")
        unknown = set(request) - {"type", "instructions", "criteria"}
        if not isinstance(kind, str):
            raise ValueError(f"a question's type is its name, got {kind!r}")
        if unknown:
            raise ValueError(f"a question has a type, instructions and criteria, not {sorted(unknown)}")
        kinds = {question.kind: question for question in KINDS}
        if kind not in kinds:
            raise ValueError(f"a question's type is {', '.join(sorted(kinds))}, got {kind!r}")
        criteria = json_value(request.get("criteria"), "criteria")
        if isinstance(criteria, bool | int | float | str):
            raise ValueError(f"a question's criteria are a record, a list or none, got {criteria!r}")
        return kinds[kind].from_criteria(json_value(request.get("instructions"), "instructions"), criteria)

    def index(self, label: object) -> int:
        """Return the position of the option that `label` names, given as its key or as an int index."""
        if isinstance(label, bool) or not isinstance(label, (int, str)):
            raise ValueError(f"an answer names an option by its key or its index, got {label!r}")
        if isinstance(label, int):
            if not 0 <= label < len(self.options):
                raise ValueError(f"option {label} is past this question's {len(self.options)} options")
            return label
        if label not in self.options:
            raise ValueError(f"{label!r} is none of this question's options {self.options}")
        return self.options.index(label)


@dataclass(frozen=True)
class Noul(Question):
    """A yes-or-no question. `criteria` may say what `true` and `false` mean.

    Its options are `false` then `true`, so an answer's second probability is
    the probability of yes.
    """

    instructions: JSON
    criteria: Mapping[str, JSON] = field(default_factory=dict)
    kind: ClassVar[str] = "noul"

    def __post_init__(self):
        _require_instructions(self.instructions)
        unknown = set(self.criteria) - {"true", "false"}
        if unknown:
            raise ValueError(f"a noul's criteria describe only true and false, got {sorted(unknown)}")
        object.__setattr__(self, "criteria", dict(self.criteria))

    @property
    def options(self) -> tuple[str, ...]:
        return ("false", "true")

    @property
    def descriptions(self) -> tuple[JSON, ...]:
        return (self.criteria.get("false"), self.criteria.get("true"))

    def answer(self, probabilities: np.ndarray, confidence: "Confidence") -> "NoulAnswer":
        return NoulAnswer(_distribution(probabilities, 2), confidence(self, probabilities))

    def wire_criteria(self) -> JSON:
        return dict(self.criteria) if self.criteria else None

    @classmethod
    def from_criteria(cls, instructions: JSON, criteria: list[JSON] | dict[str, JSON] | None) -> "Noul":
        return cls(instructions, {} if criteria is None else {
            key: json_value(value, f"criteria.{key}") for key, value in record(criteria, "criteria").items()})


@dataclass(frozen=True)
class Choice(Question):
    """A choice among named options, 1 to 255 of them.

    `criteria` maps each option's key to what it means, or to None where the
    key says enough; a list of keys describes none of them.
    """

    instructions: JSON
    criteria: Mapping[str, JSON] | Sequence[str]
    kind: ClassVar[str] = "choice"

    def __post_init__(self):
        _require_instructions(self.instructions)
        criteria = self.criteria
        if isinstance(criteria, str):
            raise ValueError("a choice's criteria are a mapping of option to description, "
                             "or a list of options")
        if isinstance(criteria, Mapping):
            pairs = tuple(criteria.items())
        else:
            pairs = tuple((key, None) for key in criteria)
            if len({key for key, _ in pairs}) != len(pairs):
                raise ValueError("a choice's options must be distinct")
        if any(not isinstance(key, str) for key, _ in pairs):
            raise ValueError("a choice's options are named by strings, which its answer reports")
        if not 1 <= len(pairs) <= 255:
            raise ValueError(f"a choice takes 1 to 255 options, got {len(pairs)}")
        object.__setattr__(self, "criteria", dict(pairs))

    @property
    def options(self) -> tuple[str, ...]:
        return tuple(self.criteria)

    @property
    def descriptions(self) -> tuple[JSON, ...]:
        assert isinstance(self.criteria, Mapping)
        return tuple(self.criteria.values())

    def answer(self, probabilities: np.ndarray, confidence: "Confidence") -> "ChoiceAnswer":
        return ChoiceAnswer(self.options, _distribution(probabilities, len(self.options)),
                            confidence(self, probabilities))

    def wire_criteria(self) -> JSON:
        return dict(zip(self.options, self.descriptions, strict=True))

    @classmethod
    def from_criteria(cls, instructions: JSON, criteria: list[JSON] | dict[str, JSON] | None) -> "Choice":
        if isinstance(criteria, (list, tuple)):
            return cls(instructions, strings(criteria, "criteria"))
        return cls(instructions, {key: json_value(value, f"criteria.{key}")
                                  for key, value in record(criteria, "criteria").items()})


JEV_SCORE_LEVELS = (1, 10)
"""The levels Jev's API takes of a score, at least and at most, as a list of their descriptions (its
OpenAPI schema, api.typesafe.ai/openapi.json at version 0.2.0: `ScoreQuestion.criteria` an array of
`minItems` 1 and `maxItems` 10), which its own endpoint refuses outside (`Decide.systemone` under
`strict`)."""


@dataclass(frozen=True)
class Score(Question):
    """A rating on ordered levels, at least one, lowest first.

    `criteria` describes each level; the answer's score is the expected
    level, from 0, so it can land between two. How many levels a model reads
    is its layout's: as many as its labels or readout letter (`Labels`, fastino
    GLiDE's 255 codes), or as its rows' room holds where it letters none (a
    marker or joint layout); Jev's API takes 1 to 10 as a list
    (`JEV_SCORE_LEVELS`), which its own endpoint holds (`Decide.systemone`
    under `strict`).
    """

    instructions: JSON
    criteria: Sequence[JSON]
    kind: ClassVar[str] = "score"

    def __post_init__(self):
        _require_instructions(self.instructions)
        if isinstance(self.criteria, (str, Mapping)):
            raise ValueError("a score's criteria are a list of level descriptions, lowest first")
        levels = tuple(self.criteria)
        if not levels:
            raise ValueError("a score takes at least one level")
        if any(level is None for level in levels):
            raise ValueError("every score level needs a description")
        object.__setattr__(self, "criteria", levels)

    @property
    def options(self) -> tuple[str, ...]:
        return tuple(str(level) for level in range(len(self.criteria)))

    @property
    def descriptions(self) -> tuple[JSON, ...]:
        return tuple(self.criteria)

    def answer(self, probabilities: np.ndarray, confidence: "Confidence") -> "ScoreAnswer":
        return ScoreAnswer(self.descriptions, _distribution(probabilities, len(self.options)),
                           confidence(self, probabilities))

    def wire_criteria(self) -> JSON:
        return list(self.descriptions)

    @classmethod
    def from_criteria(cls, instructions: JSON, criteria: list[JSON] | dict[str, JSON] | None) -> "Score":
        """The score of `criteria`: a list of level descriptions, lowest first, or an object keyed by numeric
        level, its levels in the order of their numbers (`{"10": ..., "2": ...}` reads 2 before 10), equal
        numbers in the object's order, as fastino GLiDE's engine reads one (glide/prompt.py `options_for`);
        either way written back as the list (`wire_criteria`). A key is read as the finite number it
        writes, exactly (`decimal.Decimal`): one not a number, or not finite (`NaN`, `Infinity`), is
        refused where the engine's `float` would order it nowhere, and two integers past float's
        precision keep their order where `float` would merge them."""
        if isinstance(criteria, Mapping):
            criteria = [criteria[level] for level in sorted(criteria, key=_level_number)]
        if not isinstance(criteria, (list, tuple)):
            raise ValueError("a score's criteria are a list of level descriptions, lowest first, or an "
                             "object keyed by numeric level")
        return cls(instructions, [json_value(level, "criteria") for level in criteria])


def _level_number(key: object) -> Decimal:
    """A score criteria key's level, the finite number it writes, exactly."""
    try:
        number = Decimal(key) if isinstance(key, str) else None
    except InvalidOperation:
        number = None
    if number is None or not number.is_finite():
        raise ValueError(f"a score's criteria object is keyed by finite numeric levels, got {key!r}")
    return number


@dataclass(frozen=True)
class NoulAnswer:
    """The answer to a Noul: P(false) and P(true), and a confidence computed from them."""

    probabilities: np.ndarray
    confidence: float
    abstained: bool = False
    """Whether a calibration's abstention threshold gated the answer out."""
    kind: ClassVar[str] = "noul"

    @property
    def noul(self) -> float:
        """The probability that the answer is yes."""
        return float(self.probabilities[1])


@dataclass(frozen=True)
class ChoiceAnswer:
    """One probability per option, and the most likely option."""

    options: tuple[str, ...]
    probabilities: np.ndarray
    confidence: float
    abstained: bool = False
    kind: ClassVar[str] = "choice"

    @property
    def choice(self) -> str:
        """The most likely option; the first of several equally likely ones."""
        return self.options[int(np.argmax(self.probabilities))]


@dataclass(frozen=True)
class ScoreAnswer:
    """One probability per level, lowest first, and the expected level."""

    legend: tuple[JSON, ...]
    probabilities: np.ndarray
    confidence: float
    abstained: bool = False
    kind: ClassVar[str] = "score"

    @property
    def score(self) -> float:
        """The expected level, which can land between two."""
        return float(np.dot(np.arange(len(self.probabilities)), self.probabilities))


type Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer

KINDS: tuple[type[Question], ...] = (Choice, Score, Noul)
"""The question types in the order a laid-out row numbers them, Laya's
(laya/common.py QTYPES: choice 0, score 1, noul 2). A head whose type
embedding orders them otherwise maps these numbers to its own rows."""


def kind_of(question: Question) -> int:
    """Return the number a laid-out row gives `question`'s type (`KINDS`)."""
    return KINDS.index(type(question))


class Confidence(ABC):
    """A statistic of an answer's distribution, between 0 and 1."""

    @abstractmethod
    def __call__(self, question: Question, probabilities: np.ndarray) -> float: ...


class JevConfidence(Confidence):
    """TypeSafe Jev's confidence (docs.typesafe.ai/confidence).

    For a Choice of n options, it is how far the top probability sits above an
    even split, (p_max - 1/n) / (1 - 1/n). For a Score, it weighs each level's
    distance from the most likely level m, 1 - sum_i p_i |i - m| / MAD, where MAD
    is the same average distance for an even spread measured from the middle
    level, floored at 0. Jev reports none for a Noul; this gives the Choice
    formula over its two options, |2 p - 1|, as Jev's page suggests. A choice
    with one option, or a score of one level, is certain.
    """

    def __call__(self, question: Question, probabilities: np.ndarray) -> float:
        p = np.asarray(probabilities, np.float64)
        n = len(p)
        if n == 1:
            return 1.0
        if isinstance(question, Score):
            peak = int(np.argmax(p))
            levels = np.arange(n)
            spread = float(np.dot(p, np.abs(levels - peak)))
            even = float(np.mean(np.abs(levels - (n - 1) / 2)))
            return min(1.0, max(0.0, 1.0 - spread / even))
        return min(1.0, max(0.0, (n * float(p.max()) - 1.0) / (n - 1)))


class EntropyConfidence(Confidence):
    """Laya's confidence: one minus the distribution's entropy over log n
    (laya/common.py, `confidence_from_probs`), for every type but a Noul,
    which Laya gives its top probability."""

    def __call__(self, question: Question, probabilities: np.ndarray) -> float:
        p = np.asarray(probabilities, np.float64)
        if isinstance(question, Noul):
            return float(p.max())
        if len(p) < 2:
            return 1.0
        entropy = -float(np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
        return min(1.0, max(0.0, 1.0 - entropy / math.log(len(p))))


class TopProbability(Confidence):
    """The answer's own probability, the largest one.

    This is what a temperature fit calibrates and what expected calibration error
    measures.
    """

    def __call__(self, question: Question, probabilities: np.ndarray) -> float:
        return float(np.max(probabilities))


def _distribution(probabilities: np.ndarray, count: int) -> np.ndarray:
    p = np.asarray(probabilities, np.float64)
    if p.shape != (count,):
        raise ValueError(f"the question has {count} options, the distribution {p.shape}")
    return p


def _require_instructions(instructions: JSON) -> None:
    # A mapping pattern matches every mapping that holds its keys, so `{}`
    # would match them all; an empty one is named by its length.
    match instructions:
        case None | "" | []:
            raise ValueError("a question needs instructions: the text, or the data, the model answers about")
        case dict() if not instructions:
            raise ValueError("a question needs instructions: the text, or the data, the model answers about")
