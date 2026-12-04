"""Questions, answers and confidence, against Jev's published definitions (docs.typesafe.ai)."""
import numpy as np
import pytest

from dew.decision import EntropyConfidence, JevConfidence, Score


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
