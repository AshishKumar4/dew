"""Continual learning measured (dew.eval.continual): an accuracy matrix's average accuracy, forgetting and
backward transfer as their papers define them, a run's matrix assembled stage by stage, and a language
model's choice among labels by the log-likelihood its objective gives them, in context or not."""

import jax.numpy as jnp
import pytest

from dew.eval.continual import label_scores


def test_label_scores_refuse_a_prompt_with_no_token_to_score_a_label_from():
    """A label's first token is scored from the token before it, which an empty prompt does not have:
    the scores refuse it, where a score read from position -1, the row's last, left the first token of
    every label unscored and a one-token label scored 0 (row 3941)."""
    with pytest.raises(ValueError):
        label_scores(lambda tokens, _: jnp.zeros(tokens.shape, jnp.float32), [[]], [[1], [2, 3]], share=True)


