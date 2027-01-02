"""Reporting persists real results and releases owned sinks on failures."""


import jax
import numpy as np
import optax
from affine_run import FEATURES, TimingRegression as Regression
from recording import RecordingTracker

from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.telemetry.records import FitStarted
from dew.training import Trainer


def test_a_resume_records_the_cache_it_found_before_compiling_and_says_an_empty_one(tmp_path, caplog):
    """A resumed fit's start record reads its compilation cache as the fit found it, before it traced or
    compiled anything (`Trainer._fit`), where its start's own compiles would have filled it, and says where
    that held no executable: a cache its earlier process's did not survive into, whose programs it compiles
    again (`dew._cache.cold_resume`)."""
    import logging

    from jax.experimental.compilation_cache import compilation_cache

    from dew.training import Checkpoints

    x = np.random.default_rng(0).normal(size=(16, FEATURES)).astype(np.float32)

    def trainer(tracker=None):
        return Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), tracker=tracker,
                       checkpoints=Checkpoints(str(tmp_path / "run")))

    def run(trained: Trainer, steps: int):
        return trained.fit(Pipeline(Memory({"x": x, "y": 2 * x[:, :2]})).read("streamed").batch(8),
                           steps=steps, checkpoint_every=1, log_every=1)

    # Every compile kept, so a start that compiled before it looked would find its own.
    names = ("jax_enable_compilation_cache", "jax_compilation_cache_dir",
             "jax_persistent_cache_min_compile_time_secs")
    before = [getattr(jax.config, name) for name in names]
    fresh, tracker = tmp_path / "fresh", RecordingTracker()
    try:
        for name, value in zip(names, (True, str(tmp_path / "first"), 0.0), strict=True):
            jax.config.update(name, value)
        compilation_cache.reset_cache()
        run(trainer(), 1)
        # The resume's process handed a cache directory its first's did not reach, as a fresh container is,
        # and holding none of its first's executables in memory: a resume traces its step as its save did
        # (`Startup.beside`), which this process's own caches would otherwise serve uncompiled. Its trainer
        # made first, whose key's own programs are no fit's.
        resumed = trainer(tracker)
        jax.config.update("jax_compilation_cache_dir", str(fresh))
        compilation_cache.reset_cache()
        jax.clear_caches()
        with caplog.at_level(logging.WARNING, logger="dew._cache"):
            run(resumed, 2)
    finally:
        for name, value in zip(names, before, strict=True):
            jax.config.update(name, value)
        compilation_cache.reset_cache()
    started = next(value for _, value in tracker.artifacts if isinstance(value, FitStarted))
    assert started.resumed_from is not None and started.start_step == 1, started
    assert started.compilation_cache == {"directory": str(fresh), "held": False}, started.compilation_cache
    warned = [record for record in caplog.records if record.name == "dew._cache"
              and record.levelno == logging.WARNING]
    assert any(fresh.glob("*-cache")) and warned, caplog.records
