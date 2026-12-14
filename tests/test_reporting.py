"""Reporting persists real results and releases owned sinks on failures."""


import jax
import numpy as np
import optax
from affine_run import FEATURES, TimingRegression as Regression, batches
from recording import RecordingTracker

from dew.data import Memory
from dew.data.dataset import Loader
from dew.data.pipeline import Pipeline
from dew.telemetry.records import FitStarted
from dew.training import Trainer


def fit(tracker, objective=None):
    """Two logged steps of the small regression through `tracker`."""
    trainer = Trainer(objective or Regression(), optax.sgd(0.01), key=jax.random.key(0),
                      tracker=tracker)
    return trainer.fit(Loader(lambda partition: batches(), None, None, 8), steps=2, log_every=1)


def test_a_clocked_fit_starts_its_display_on_its_bound_and_estimates_its_steps():
    """A clocked fit's start record carries its bound and no step or token count, and the display it
    starts reads its length as that bound, its steps estimated from the examples the run consumed, where
    it once read a token count it had none of (row 2528)."""

    from dew.training.display import TrainingDisplay

    x = np.random.default_rng(0).normal(size=(24, FEATURES)).astype(np.float32)
    tracker = RecordingTracker()
    Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), tracker=tracker).fit(
        Pipeline(Memory({"x": x, "y": 2 * x[:, :2]})).read("streamed").batch(8), examples=24, log_every=1)
    started = next(value for _, value in tracker.artifacts if isinstance(value, FitStarted))
    assert (started.examples, started.tokens, started.target_steps) == (24, None, None)
    display = TrainingDisplay()
    display.start(started, model="affine", batch=8, precision="float32", shown={}, averaged=False)
    assert (display.examples, display.total) == (24, None)
    display.current = 1
    display.interval(1, {"train/loss": 1.0, "train/examples_consumed": 8.0})
    assert display.steps_total() == (3, "≈3")




def test_a_fit_records_the_compilation_cache_its_process_reads_and_what_it_holds(tmp_path):
    """A fit's start record names the persistent compilation cache its process reads and the executables it
    holds then (`FitStarted.compilation_cache`), so a resume whose cache holds none shows it was handed one
    its earlier process's did not survive into (an 8 x H100 resume in a fresh container compiled its step
    again): JAX's entries counted, not their access times or a record kept beside them."""
    from jax.experimental.compilation_cache import compilation_cache

    kept = tmp_path / "xla"
    kept.mkdir()
    for name in ("a-cache", "a-atime", "b-cache"):
        (kept / name).write_bytes(b"")
    (kept / "rungs").mkdir()
    # No compile of this fit's is kept, so the record's count is the cache's as the fit found it.
    names = ("jax_enable_compilation_cache", "jax_compilation_cache_dir",
             "jax_persistent_cache_min_compile_time_secs")
    before = [getattr(jax.config, name) for name in names]
    x = np.random.default_rng(0).normal(size=(8, FEATURES)).astype(np.float32)
    tracker = RecordingTracker()
    try:
        for name, value in zip(names, (True, str(kept), 1e9), strict=True):
            jax.config.update(name, value)
        compilation_cache.reset_cache()
        Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), tracker=tracker).fit(
            Pipeline(Memory({"x": x, "y": 2 * x[:, :2]})).read("streamed").batch(8), examples=8, log_every=1)
    finally:
        for name, value in zip(names, before, strict=True):
            jax.config.update(name, value)
        compilation_cache.reset_cache()
    started = next(value for _, value in tracker.artifacts if isinstance(value, FitStarted))
    assert started.compilation_cache == {"directory": str(kept), "entries": 2}, started.compilation_cache
