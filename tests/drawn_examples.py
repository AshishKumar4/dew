"""Hypothesis under the suite's profile (docs/design/testing.md), which a test of drawn examples takes from
here: the same examples on every run, so a red reproduces anywhere; no example database; 50 generated
examples, each under a soft 2 s deadline. A test whose examples compile sizes its own deadline and count from
its measured runtime, within a test's 120 s with room for generation and shrinking. What Hypothesis stores
besides (its constants and character caches) goes under the system temp directory, not the checkout. Imported
by the tests that draw alone, as Hypothesis took 0.6 s of every test process's start."""

import os
import tempfile
from datetime import timedelta

from hypothesis import given, settings, strategies

os.environ.setdefault("HYPOTHESIS_STORAGE_DIRECTORY", os.path.join(tempfile.gettempdir(), "hypothesis"))
settings.register_profile("dew", derandomize=True, database=None, deadline=timedelta(seconds=2),
                          max_examples=50, print_blob=True)
settings.load_profile("dew")

__all__ = ["given", "settings", "strategies"]
