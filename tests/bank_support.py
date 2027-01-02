"""Nested decoder-bank fixtures and sources that record selected layer reads."""

import jax
import numpy as np


def identical(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for value, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert value.dtype == reference.dtype
        np.testing.assert_array_equal(value, reference)
