"""A run resumed from its checkpoint: the microbatches, the plan and the rung its checkpoint trained on,
and the climb past that rung where the resumed devices need more (`StepCompiler.resume_rung`)."""

import dataclasses
import threading
import time

import grain.python as grain
import jax
import pytest
from placement_parity import assert_same_leaf
from test_plan import LIMIT, free, token_files, windowed, windows

from dew.data.dataset import DataPartition
from dew.training.tracker import LocalTracker


def test_a_checkpoint_whose_step_climbed_to_recompute_its_layers_resumes_at_that_rung(tmp_path, monkeypatch):
    """Resume the saved rung with room to spare, then climb past it on a smaller device. The state load and
    first data read meet while both are in flight. The second step and cursor match an uninterrupted run."""
    data = windows(token_files(tmp_path), seq_len=32)

    def run(name, room, remat=None):
        free(monkeypatch, room)
        return windowed(tmp_path / name, 1, remat=remat, seq_len=32, num_layers=4)

    def fitted(trainer):
        trainer.fit(data, steps=1, log_every=100, checkpoint_every=1)
        return trainer.plan

    blocked = grain.MapDataset.source([0]).map(lambda _: pytest.fail("read before resume admission"))
    with pytest.raises(ValueError):
        run("empty", LIMIT).fit(blocked, steps=1, resume="require")

    own = LIMIT - fitted(run("own", LIMIT))["probes"][0]["headroom"]
    full = LIMIT - fitted(run("full", LIMIT, "full"))["probes"][0]["headroom"]
    assert full < own
    room = (own + full) // 2
    climbed = fitted(run("climbed", room))
    assert climbed["remat"] is not None
    whole = run("whole", room)
    expected = whole.fit(data, steps=2, log_every=100, checkpoint_every=1)
    resumed = run("climbed", LIMIT)
    together = threading.Barrier(2, timeout=60)
    read, position = resumed.checkpoints.restore, resumed.checkpoints.position
    observed = []

    def load(*args, **kwargs):
        together.wait()
        return read(*args, **kwargs)

    def training(partition):
        together.wait()
        return data.train(partition)

    def read_position(step, share):
        began = time.perf_counter()
        saved = position(step, share)
        observed.append((step, time.perf_counter() - began))
        return saved

    monkeypatch.setattr(resumed.checkpoints, "restore", load)
    monkeypatch.setattr(resumed.checkpoints, "position", read_position)
    with LocalTracker(tmp_path / "startup") as tracker:
        resumed.tracker = tracker
        actual = resumed.fit(dataclasses.replace(data, train=training), steps=2, checkpoint_every=1)
        metrics = {name: value for _, row in tracker.scalars() for name, value in row.items()}
    [(step, elapsed)] = observed
    assert step == 1 and elapsed <= metrics["startup/resume_seconds"]
    assert metrics["startup/resume_end_s"] <= metrics["goodput/time_to_first_step_s"]
    assert metrics["startup/restore_begin_s"] <= metrics["startup/read_end_s"]
    assert metrics["startup/restore_end_s"] <= metrics["startup/place_end_s"]
    first = resumed.plan["probes"][0]
    assert first["remat"] == climbed["remat"] and first["fits"]
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_same_leaf(left, right)
    cursor = resumed.checkpoints.position(2, DataPartition())
    assert cursor is not None and cursor == whole.checkpoints.position(2, DataPartition())

    failed = run("climbed", LIMIT)

    def broken(*args, **kwargs):
        raise OSError("unreadable checkpoint")

    monkeypatch.setattr(failed.checkpoints, "restore", broken)
    with pytest.raises(OSError):
        failed.fit(data, steps=3)
    assert failed.checkpoints.latest == 2

    # The first start just misses. The resumed devices hold the step only past the rung it saved.
    plan = fitted(run("tight", own - 1))
    need = own - 1 - next(probe for probe in plan["probes"] if probe["fits"])["headroom"]
    assert plan["remat"] is not None and full < need
    tighter = run("tight", (full + need) // 2)
    tighter.fit(data, steps=2, log_every=100, checkpoint_every=1)
    assert tighter.plan["remat"] != plan["remat"] and any(p["fits"] for p in tighter.plan["probes"])


def test_a_checkpoint_an_earlier_ladder_climbed_to_save_dot_except_mlp_resumes_at_that_rung(tmp_path):
    """Preserve the retired remat policy and the uninterrupted run's state through resume."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES

    corpus = token_files(tmp_path)
    shape = {"seq_len": 32, "num_layers": 4}
    retired = REMAT_POLICIES["save_dot_except_mlp"]
    expected = windowed(tmp_path / "whole", 1, remat=retired, **shape).fit(
        windows(corpus, seq_len=32), steps=4, checkpoint_every=2)
    windowed(tmp_path / "earlier", 1, remat=retired, **shape).fit(
        windows(corpus, seq_len=32), steps=2, checkpoint_every=2)
    resumed = windowed(tmp_path / "earlier", 1, **shape)
    landed = resumed.fit(windows(corpus, seq_len=32), steps=4, checkpoint_every=2)
    assert resumed.plan["remat"] == "save_dot_except_mlp", resumed.plan
    for left, right in zip(jax.tree.leaves(landed), jax.tree.leaves(expected), strict=True):
        assert_same_leaf(left, right)
