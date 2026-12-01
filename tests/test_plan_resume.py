"""A run resumed from its checkpoint: the microbatches, the plan and the rung its checkpoint trained on,
and the climb past that rung where the resumed devices need more (`StepCompiler.resume_rung`)."""

import jax
import pytest
from placement_parity import assert_same_leaf
from test_plan import LIMIT, free, token_files, windowed, windows

from dew.distributed.placement import MeshSpec


def test_a_resumed_run_reads_its_batches_in_the_microbatches_its_checkpoint_trained_on(tmp_path):
    """A resumed run that leaves its split open takes the checkpoint's and trains bit for bit as the
    uninterrupted run. Saved at an update's end, where its checkpoint holds no window, it may state a finer
    split, a memory setting alone: its window is laid out afresh, and it lands where the uninterrupted run
    does, within the reductions' rounding. Saved inside an update, its window holds that many microbatches,
    and a resume that states another split is refused."""
    corpus = token_files(tmp_path)
    expected = windowed(tmp_path / "whole", 2).fit(windows(corpus), steps=4, checkpoint_every=2)
    windowed(tmp_path / "split", 2).fit(windows(corpus), steps=2, checkpoint_every=2)
    resumed = windowed(tmp_path / "split", "auto")
    actual = resumed.fit(windows(corpus), steps=4, checkpoint_every=2)
    assert resumed.plan["split"] == 2
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_same_leaf(left, right)
    windowed(tmp_path / "finer", 2).fit(windows(corpus), steps=2, checkpoint_every=2)
    finer = windowed(tmp_path / "finer", 4)
    landed = finer.fit(windows(corpus), steps=4, checkpoint_every=2)
    # Its accepted microbatches read in the finer window's: the same steps and updates.
    assert finer.plan["split"] == 4 and (int(landed.step), int(landed.microstep)) == (4, 4 * 4)
    windowed(tmp_path / "inside", 2, accumulation=2).fit(windows(corpus), steps=3, checkpoint_every=3)
    with pytest.raises(ValueError):
        windowed(tmp_path / "inside", 4, accumulation=2).fit(windows(corpus), steps=4, checkpoint_every=4)


@pytest.mark.mesh(devices=2)
def test_a_resumed_run_continues_its_admitted_plan_without_timing(tmp_path, monkeypatch):
    """A run over two devices keeps its admitted plan, and a checkpoint resumed from it continues
    that plan without compiling or timing optional alternatives."""
    corpus = token_files(tmp_path)

    def run(split):
        trainer = windowed(tmp_path / "frontier", split)
        trainer.device_mesh = MeshSpec().build(jax.devices()[:2])
        return trainer

    first = run(1)
    first.fit(windows(corpus), steps=2, checkpoint_every=2)
    assert first.plan["remat"] is None
    resumed = run("auto")
    resumed.fit(windows(corpus), steps=4, checkpoint_every=2)
    assert (resumed.plan["split"], resumed.plan["remat"]) == (first.plan["split"], first.plan["remat"])


def test_a_checkpoint_whose_step_climbed_to_recompute_its_layers_resumes_at_that_rung(tmp_path, monkeypatch):
    """A run whose devices hold its step only recomputing its layers (`remat`) climbs to that rung and
    checkpoints there, its model's record stating the recompute; a run resuming that checkpoint on devices
    that hold either computes the same step, a recompute saying how layers execute and not what they compute
    (`dew._records.RUNS`), so it resumes, at the rung its checkpoint holds (`Trainer.plan`'s first probe;
    a resume was refused as another computation, `model.fields.remat`)."""
    corpus = token_files(tmp_path)

    # Four layers over 32-token windows, where saved residuals outweigh a scanned block's recompute scratch
    # and the state's bytes.
    shape = {"seq_len": 32, "num_layers": 4}

    def run():
        return windowed(tmp_path / "climbed", 1, **shape)

    def fitted(trainer, steps):
        trainer.fit(windows(corpus, seq_len=32), steps=steps, log_every=100, checkpoint_every=1)
        return trainer

    free(monkeypatch, LIMIT)
    own = LIMIT - fitted(windowed(tmp_path / "own", 1, **shape), 1).plan["probes"][0]["headroom"]
    free(monkeypatch, LIMIT)
    full = LIMIT - fitted(windowed(tmp_path / "full", 1, remat="full", **shape),
                          1).plan["probes"][0]["headroom"]
    assert full < own, (full, own)
    free(monkeypatch, (own + full) // 2)
    climbed = fitted(run(), 1)
    assert climbed.plan["remat"] is not None, climbed.plan
    free(monkeypatch, LIMIT)
    resumed = fitted(run(), 2)
    first = resumed.plan["probes"][0]
    assert first["remat"] == climbed.plan["remat"] and first["fits"], (first, climbed.plan)


def test_a_resumed_run_climbs_past_its_checkpoints_rung_where_its_step_needs_more(tmp_path, monkeypatch):
    """A run whose planner settled a recomputation of its own (no remat stated) checkpoints at that rung; a
    run resuming that checkpoint on devices that hold its step only past that rung climbs on, as a first start
    does, and trains: the checkpoint's rung is Dew's own choice, not the run's pin (row 14435: a resume from a
    checkpoint at `minimal_with_scan_and_conv` asked no rung above it and was refused, where its first start
    had climbed three)."""
    corpus = token_files(tmp_path)
    shape = {"seq_len": 32, "num_layers": 4}

    def run():
        return windowed(tmp_path / "climbed", 1, **shape)

    def fitted(trainer, steps):
        trainer.fit(windows(corpus, seq_len=32), steps=steps, log_every=100, checkpoint_every=1)
        return trainer

    free(monkeypatch, LIMIT)
    own = LIMIT - fitted(windowed(tmp_path / "own", 1, **shape), 1).plan["probes"][0]["headroom"]
    free(monkeypatch, LIMIT)
    full = LIMIT - fitted(windowed(tmp_path / "full", 1, remat="full", **shape),
                          1).plan["probes"][0]["headroom"]
    # Just short of its own rung: the first start climbs to the first rung that fits, below the top.
    free(monkeypatch, own - 1)
    climbed = fitted(run(), 1)
    settled = next(probe for probe in climbed.plan["probes"] if probe["fits"])
    rung_need = own - 1 - settled["headroom"]
    assert climbed.plan["remat"] is not None and full < rung_need, (climbed.plan, full, rung_need)
    # The resume's devices hold the step only past the checkpoint's rung.
    free(monkeypatch, (full + rung_need) // 2)
    resumed = fitted(run(), 2)
    assert resumed.plan["remat"] != climbed.plan["remat"], (resumed.plan, climbed.plan)
    assert any(probe["fits"] for probe in resumed.plan["probes"]), resumed.plan


def test_a_checkpoint_an_earlier_ladder_climbed_to_save_dot_except_mlp_resumes_at_that_rung(tmp_path):
    """A checkpoint whose step trained at 'save_dot_except_mlp', a rung an earlier ladder climbed to that this
    one holds in 'save_dot_except_mlpwi''s place (`RETIRED_RUNGS`), resumes in a run that leaves its remat
    open at 'save_dot_except_mlp' itself, the rung its checkpoint records, and lands where the run it
    continues lands: the resumed run computes what that run did (train 1564 F1: the resume read no rung of
    the ladder in the record and started at none, silently)."""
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
