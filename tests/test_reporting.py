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
    """A fit's start record names the persistent compilation cache its process reads and whether it holds an
    executable then (`FitStarted.compilation_cache`), so a resume whose cache holds none shows it was handed
    one its earlier process's did not survive into (an 8 x H100 resume in a fresh container compiled its step
    again): JAX's entries, not their access times or a record kept beside them."""
    from jax.experimental.compilation_cache import compilation_cache

    kept = tmp_path / "xla"
    kept.mkdir()
    for name in ("a-cache", "a-atime", "b-cache"):
        (kept / name).write_bytes(b"")
    (kept / "rungs").mkdir()
    # No compile of this fit's is kept, so the record says the cache's as the fit found it.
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
    assert started.compilation_cache == {"directory": str(kept), "held": True}, started.compilation_cache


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


def test_a_run_record_states_the_release_of_every_package_dew_requires():
    """What a run's record says trained it is each package Dew's project file requires, at its installed
    release, beside the Python: a requirement added there is recorded with no list of names kept apart."""
    import importlib.metadata
    import platform
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement

    from dew.telemetry.records import packages_installed

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    required = [requirement for requirement in map(Requirement, project["dependencies"])
                if requirement.marker is None or requirement.marker.evaluate()]
    held = packages_installed()
    assert held["python"] == platform.python_version()
    assert {requirement.name: held.get(requirement.name.lower().replace("_", "-"))
            for requirement in required} == {
        requirement.name: importlib.metadata.version(requirement.name) for requirement in required}
