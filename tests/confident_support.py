"""Confident-label rows and a label's loss derivative, for the categorical and head tests.

A label's loss derivative is Barron, Gnanapragasam and Tschannen's eq. 7 (arXiv:2610.31642): each
other class's probability, and the label's own entry the other classes' summed and negated, so every
row sums to 0. The tests hold each derivative to it from float64, a confident label's included.
"""

import numpy as np


def confident(margin: float, seed: int, label: int = 0, *, width: int = 7,
              count: int = 3) -> tuple[np.ndarray]:
    """`count` rows of `width` float32 logits whose `label` column leads the other classes' log
    partition by `margin` (arXiv:2610.31642, eq. 2)."""
    others = np.random.default_rng(seed).standard_normal((count, width - 1))
    peak = others.max(axis=-1, keepdims=True)
    lead = margin + peak + np.log(np.exp(others - peak).sum(axis=-1, keepdims=True))
    return (np.concatenate([others[:, :label], lead, others[:, label:]], axis=-1).astype(np.float32),)


def log_partition(rows: np.ndarray) -> np.ndarray:
    """Each row's log partition over the last axis in NumPy, in the rows' own dtype, kept as a column."""
    peak = rows.max(axis=-1, keepdims=True)
    return peak + np.log(np.exp(rows - peak).sum(axis=-1, keepdims=True))


def log_softmax(rows: np.ndarray) -> np.ndarray:
    """NumPy's log softmax over the last axis, in the rows' own dtype."""
    return rows - log_partition(rows)
