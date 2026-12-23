"""How a resume treats its data (`TrainerConfig.data_resume`, docs/design/data.md, resuming data): relaxed,
the default, reads on where the saved plan makes the same rows and starts the data again where it differs,
named in the run's records, its state resuming either way; exact refuses the difference."""

import dataclasses
import json

import jax.numpy as jnp
import numpy as np
import pytest
from recording import RecordingTracker
from test_run_budgets import BATCH, PEAK, Pulled, records

from dew.config import RunConfig
from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.optim import OptimConfig
from dew.training import Checkpoints, Trainer, TrainerAdvanced


class _ScalarPulled(Pulled):
    """Module-level scalar `Pulled` objective recordable in `run.json` for Parquet-backed configured runs."""

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.zeros(())}}


def _fit(directory, seed: int, steps: int, *, data_resume: str = "relaxed"):
    """`Pulled` trained over a shuffle of seed `seed` of one corpus to `steps`, checkpointed in `directory`
    at every step, and what its run reported."""
    (x,) = records(0)
    chain = Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)
    tracker = RecordingTracker()
    trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0,
                      checkpoints=Checkpoints(str(directory)), tracker=tracker,
                      advanced=TrainerAdvanced(data_resume=data_resume))
    state = trainer.fit(chain, steps=steps, log_every=1, checkpoint_every=1)
    return state, tracker



def test_a_step_compiled_ahead_over_a_resume_opens_its_shares_stream_once(tmp_path):
    """The batch a step compiled ahead of a resume starts on (`first_step_batch`) is read from its share's
    training stream opened once, its data resume decided, its position restored and its first batch read
    on that one stream (`dew.training._fit.resumed_first`), where a read to decide the resume and another
    to read the batch each opened and restored it (product audit, 2026-12-03): the batch the run reads on
    to, its third over unchanged data resumed at step 2, and over data shuffled otherwise the new order's
    first, as the run starts its data again."""
    from dew.data.compile import compile
    from dew.training.ahead import first_step_batch

    _fit(tmp_path, seed=1, steps=2)
    (x,) = records(0)
    for seed, at in ((1, 2), (2, 0)):
        loader, opened = compile(Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)), []

        def train(partition, loader=loader, opened=opened):
            opened.append(partition)
            return loader.train(partition)

        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)))
        batch = first_step_batch(trainer, dataclasses.replace(loader, train=train), steps=4)
        assert len(opened) == 1, opened
        stream = loader.train(opened[0])
        for _ in range(at):
            next(stream)
        np.testing.assert_array_equal(batch["x"], next(stream)["x"])


RAMP_RESUMES = {"8 records a step then 32, under one no step of which ends there": ((8, 24, 8), (16, 16, 32)),
                "8 records a step then 32, under one a step of which ends there, its next another":
                    ((8, 24, 8), (8, 8, 24)),
                "no ramp, under one a step of which ends there, its next another": (None, (8, 8, 48))}
"""Ramps a run is saved under at its first step's position and resumed under (each its start, increment and
samples; None, none): one ramping from 8 records a step to 32 at once, at 8 records, resumed from 16, and from
8 by 8, its next step 16 records; one of no ramp, at 32 records, resumed from 8 by 8 over 48, a step of which
ends at 32 and its next reads 24."""


@pytest.mark.parametrize("ramps", list(RAMP_RESUMES))
def test_a_ramped_run_resumed_under_another_ramp_restarts_or_is_refused(tmp_path, ramps):
    """A run of batches of 32 under a ramp or none, checkpointed at its first step, resumed under another ramp
    (`RAMP_RESUMES`): one no step of which ends at its position, or one a step of which does, whose next step
    reads other records than the run's would: a relaxed resume starts its data again and trains on to its
    steps, an exact one refuses the position as another plan's (`PlanChanged`, row 17437: the ramp's refusal
    was no plan's, which ended the relaxed resume too; row 17581: a ramp ending a step there resumed into its
    own steps, its plan stating none of them, and its review: a run of no ramp stated none, read as a position
    an earlier Dew saved); under its own, an exact resume trains on."""
    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)

    def fit(ramp: tuple[int, int, int] | None, steps: int, data_resume: str):
        read = compile(Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(32), resume=data_resume)
        loader = read if ramp is None else ramped(read, Ramp(*ramp))
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(loader, steps=steps, log_every=1, checkpoint_every=1)

    saved, other = RAMP_RESUMES[ramps]
    fit(saved, 1, "relaxed")
    with pytest.raises(PlanChanged):
        fit(other, 3, "exact")
    assert int(fit(saved, 2, "exact").step) == 2
    assert int(fit(other, 3, "relaxed").step) == 3


def every(row) -> bool:
    """Every row kept: a filter, which reads an elastic read's order per share."""
    return True


def test_a_ramped_position_saved_before_plans_stated_its_steps_restarts_or_is_refused(tmp_path, monkeypatch):
    """A run of batches of 32 ramping from 8 records a step to 32 at once, checkpointed at its first step's 8
    records by a Dew before plans stated a ramp's steps (`RAMP_STEPS`), resumed under a ramp from 8 by 8, a
    step of which ends there, its next another: nothing the position holds states the ramp that saved it, so
    an exact resume is refused, under its own ramp too, and a relaxed one starts its data again and trains on
    to its steps (row 17581's review: it resumed into the other ramp's steps, on a warning)."""
    from resumed_support import stating_no_ramp_steps

    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)

    def fit(ramp: tuple[int, int, int], steps: int, data_resume: str):
        read = compile(Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(32), resume=data_resume)
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(ramped(read, Ramp(*ramp)), steps=steps, log_every=1, checkpoint_every=1)

    with stating_no_ramp_steps(monkeypatch):
        fit((8, 24, 8), 1, "relaxed")
    for ramp in ((8, 8, 24), (8, 24, 8)):
        with pytest.raises(PlanChanged):
            fit(ramp, 3, "exact")
    assert int(fit((8, 8, 24), 3, "relaxed").step) == 3


_OBSERVED_SAVES: list[str] = []
_FOREIGN_SAVE_DIR: list[str | None] = [None]


@dataclasses.dataclass(frozen=True)
class _ObservedSaveRunConfig(RunConfig):
    def save(self, directory: str) -> str:
        _OBSERVED_SAVES.append(directory)
        if _FOREIGN_SAVE_DIR[0] is not None:
            RunConfig.save(self, _FOREIGN_SAVE_DIR[0])
        return super().save(directory)


@dataclasses.dataclass(frozen=True)
class _NoSuperSaveRunConfig(RunConfig):
    def save(self, directory: str) -> str:
        import json
        from pathlib import Path

        _OBSERVED_SAVES.append(directory)
        target = Path(directory) / "run.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.record(), indent=2, sort_keys=True), encoding="utf-8")
        return str(target)


def _configured_ramped_train(tmp_path, rows_path, name: str, ramp: tuple[int, int, int] | None,
                             steps: int, data_resume: str, *, keep=None, local_dir=None,
                             checkpoint_every: int = 1, checkpoint_final: bool = True,
                             local_every: int | None = None, eval_every: int | str | None = "passes",
                             config_cls=None):
    """Run `RunConfig.train` whose `self.data` records batch 64 while the supplied Parquet `dataset` trains
    batch 32 (proving backfill reads each saved plan's `BatchStage`, not `self.data`)."""
    from dew.checkpoints import Keep
    from dew.config import RunConfig, TrainerConfig
    from dew.data.dataset import Ramp
    from dew.data.sources import Files

    supplied = Pipeline(Files(str(rows_path), format="parquet")).shuffle(seed=1).repeat().batch(32)
    recorded = Pipeline(Files(str(rows_path), format="parquet")).shuffle(seed=1).repeat().batch(64)
    cls = RunConfig if config_cls is None else config_cls
    config = cls(
        data=recorded,
        optim=OptimConfig(lr=PEAK),
        trainer=TrainerConfig(
            name=name, checkpoint_dir=str(tmp_path), steps=steps, log_every=1, eval_every=eval_every,
            checkpoint_every=checkpoint_every, checkpoint_final=checkpoint_final,
            local_directory=None if local_dir is None else str(local_dir), local_every=local_every,
            batch_ramp=None if ramp is None else Ramp(*ramp), data_resume=data_resume,
            keep=Keep() if keep is None else keep, run_profile=None,
        ),
    )
    return config.train(_ScalarPulled(), supplied, name=name)


def _set_run_ramp(path, ramp: dict | None, *, keep_mtime: bool) -> None:
    """Atomically replace `run.json` with a mutated `batch_ramp`, matching `RunConfig.save`."""
    import json
    import os
    import time

    stat = path.stat()
    payload = json.loads(path.read_text())
    payload["fields"]["trainer"]["batch_ramp"] = ramp
    staged = path.with_name(f"{path.name}.tmp")
    staged.write_text(json.dumps(payload))
    if keep_mtime:
        os.utime(staged, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    else:
        future = time.time() + 10.0
        os.utime(staged, (future, future))
    os.replace(staged, path)


def _configured_ramped_fixture(tmp_path, monkeypatch):
    """Write the Parquet fixture, uninterrupted step-2 `whole` reference, and legacy step-1 `saved` run."""
    import functools

    import pyarrow as pa
    import pyarrow.parquet as pq
    from resumed_support import stating_no_ramp_steps

    (x,) = records(0, count=64)
    rows_path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"x": pa.array(x[:, 0], type=pa.float32())}), rows_path)
    train = functools.partial(_configured_ramped_train, tmp_path, rows_path)
    whole = train("whole", (8, 24, 8), 2, "relaxed")
    with stating_no_ramp_steps(monkeypatch):
        train("saved", (8, 24, 8), 1, "relaxed")
    return rows_path, train, whole


def _assert_ramp_steps_refused(call, label) -> None:
    from dew.data.plan import PlanChanged

    with pytest.raises(PlanChanged) as refused:
        call()
    assert "derived.ramp_steps" in refused.value.differs, (label, refused.value.differs)


def test_a_configured_ramped_run_saved_before_plans_stated_its_steps_resumes_exactly_under_its_ramp(
        tmp_path, monkeypatch):
    """A pre-train configured non-`WorkBalance` ramped run whose cursor lacks `RAMP_STEPS` derives its
    legacy steps from attested generation provenance and each saved plan's own `BatchStage` size so exact
    resume succeeds under its unchanged ramp (even when `self.data` recorded another batch size), while
    refusing changed ramps, missing or unramped records, pre-train overwritten `run.json`, interrupted
    relaxed ramp changes, and older retained steps."""
    import contextlib
    import json
    import shutil

    from dew import _position
    from dew.checkpoints import Keep
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Ramp
    from dew.data.ramp import ramped
    from dew.data.sources import Files

    rows_path, train, whole = _configured_ramped_fixture(tmp_path, monkeypatch)
    _assert_ramp_steps_refused(lambda: train("saved", (8, 8, 24), 2, "exact"), "changed")

    for variant, ramp_args, mutate in (
        ("no_record", (8, 24, 8), lambda path: path.unlink()),
        ("unramped_record", (8, 24, 8), lambda path: _set_run_ramp(path, None, keep_mtime=True)),
        ("overwritten_record", (8, 8, 24),
         lambda path: _set_run_ramp(path, {"start": 8, "increment": 8, "samples": 24}, keep_mtime=False)),
    ):
        copied = tmp_path / variant
        shutil.copytree(tmp_path / "saved", copied)
        mutate(copied / "run.json")
        _assert_ramp_steps_refused(lambda v=variant, r=ramp_args: train(v, r, 2, "exact"), variant)

    interrupted = tmp_path / "interrupted"
    shutil.copytree(tmp_path / "saved", interrupted)
    with monkeypatch.context() as patched:
        def interrupt(*args, **kwargs):
            raise RuntimeError("interrupted")

        patched.setattr(Trainer, "_fit", interrupt)
        with pytest.raises(RuntimeError):
            train("interrupted", (8, 8, 24), 2, "relaxed")
    overwritten = json.loads((interrupted / "run.json").read_text())
    assert overwritten["fields"]["trainer"]["batch_ramp"]["samples"] == 24
    _assert_ramp_steps_refused(lambda: train("interrupted", (8, 8, 24), 2, "exact"), "interrupted")
    recovered = train("interrupted", (8, 24, 8), 2, "exact")
    assert int(recovered.step) == 2
    np.testing.assert_array_equal(np.asarray(recovered.variables["params"]["w"]),
                                  np.asarray(whole.variables["params"]["w"]))

    retained = tmp_path / "retained"
    shutil.copytree(tmp_path / "saved", retained)
    train("retained", (8, 8, 24), 2, "relaxed", keep=Keep(latest=2))
    supplied = Pipeline(Files(str(rows_path), format="parquet")).shuffle(seed=1).repeat().batch(32)
    ramp_b = ramped(compile(supplied, resume="exact"), Ramp(8, 8, 24))
    ramp_a = ramped(compile(supplied, resume="exact"), Ramp(8, 24, 8))
    step1_frozen = Checkpoints(str(retained)).position(1, DataPartition())
    assert step1_frozen is not None
    with contextlib.closing(ramp_a.train(DataPartition())) as stream_a:
        stream_a.set_state(step1_frozen)
    for remove_frozen in (False, True):
        if remove_frozen and (legacy_file := retained / "legacy_ramp.json").exists():
            legacy_file.unlink()
        step1_pos = Checkpoints(str(retained)).position(1, DataPartition())
        assert step1_pos is not None
        with contextlib.closing(ramp_b.train(DataPartition())) as stream_b:
            _assert_ramp_steps_refused(lambda s=stream_b, p=step1_pos: s.set_state(p), remove_frozen)

    resumed = train("saved", (8, 24, 8), 2, "exact")
    assert int(resumed.step) == 2
    np.testing.assert_array_equal(np.asarray(resumed.variables["params"]["w"]),
                                  np.asarray(whole.variables["params"]["w"]))
    stated = Checkpoints(str(tmp_path / "saved")).position(2, DataPartition())
    assert stated is not None
    assert _position.replanned_at(stated, lambda plan, _: plan) == stated


def _check_dual_tier_and_remote_provenance(tmp_path, rows_path, whole, monkeypatch) -> None:
    """Verify same-step dual-tier direct `RunConfig.save` with distinct save IDs within one logical run
    (`z_durable` > `a_scratch`) preserves both outgoing generations without blessing a repointed foreign
    local root, concurrent atomic `run.json` replacement reads the fstated descriptor's bytes, and remote
    URIs require `legacy_ramp.json`."""
    import json
    import os
    import shutil

    from resumed_support import stating_no_ramp_steps

    from dew.checkpoints import _step_records as step_records
    from dew.config import RunConfig
    from dew.data.dataset import DataPartition
    from dew.data.ramp import needs_ramp_steps

    z_durable, a_scratch, b_foreign = tmp_path / "z_durable", tmp_path / "a_scratch", tmp_path / "b_foreign"
    with stating_no_ramp_steps(monkeypatch):
        state1 = _configured_ramped_train(z_durable, rows_path, "dual", (8, 24, 8), 1, "relaxed",
                                          local_dir=a_scratch, checkpoint_every=1, checkpoint_final=False,
                                          local_every=1)
        _configured_ramped_train(tmp_path / "foreign_run", rows_path, "dual", (8, 8, 24), 1, "relaxed",
                                 local_dir=b_foreign, checkpoint_every=100, checkpoint_final=False,
                                 local_every=1)
    ckpt_dual = Checkpoints(str(z_durable / "dual"), local_directory=str(a_scratch / "dual"), local_every=1)
    with monkeypatch.context() as patched:
        patched.setattr(step_records, "_step_ramp_record", lambda _prov: None)
        raw_pos = ckpt_dual.position(1, DataPartition())
    assert raw_pos is not None and needs_ramp_steps(raw_pos)
    # Independent save_local within the same logical run produces a distinct local generation ID at step 1.
    ckpt_dual.save_local(1, state1, raw_pos, share=DataPartition(), control=ckpt_dual.control(1),
                         artifact=ckpt_dual.artifact(1))
    ckpt_dual.wait()
    pers_save = (ckpt_dual._header(1, local=False).custom_metadata or {}).get("save")
    local_save = (ckpt_dual._header(1, local=True).custom_metadata or {}).get("save")
    foreign_save = (Checkpoints(str(tmp_path / "foreign_run" / "dual"),
                                local_directory=str(b_foreign / "dual"),
                                local_every=1)._header(1, local=True).custom_metadata or {}).get("save")
    assert isinstance(pers_save, str) and isinstance(local_save, str) and pers_save != local_save
    assert isinstance(foreign_save, str) and foreign_save not in {pers_save, local_save}
    # RunConfig.train rewriting run.json while selecting local_save must freeze both local_save and
    # durable pers_save so later loss of the local tier still permits unchanged exact resume from durable.
    t_dur, t_loc = tmp_path / "train_dur", tmp_path / "train_loc"
    shutil.copytree(z_durable / "dual", t_dur / "dual")
    shutil.copytree(a_scratch / "dual", t_loc / "dual")
    t_run = json.loads((t_dur / "dual" / "run.json").read_text())
    t_run["fields"]["trainer"]["local_directory"] = str(t_loc)
    t_run_path = t_dur / "dual" / "run.json"
    orig_st = os.stat(t_run_path)
    t_run_path.write_text(json.dumps(t_run, indent=2, sort_keys=True))
    os.utime(t_run_path, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    class _Cut(RuntimeError):
        pass

    with monkeypatch.context() as patched:
        patched.setattr(Trainer, "_fit", lambda self, *_a, **_kw: (_ for _ in ()).throw(_Cut()))
        with pytest.raises(_Cut):
            _configured_ramped_train(t_dur, rows_path, "dual", (8, 8, 24), 2, "relaxed",
                                     local_dir=t_loc, checkpoint_every=1, checkpoint_final=False,
                                     local_every=1)
    train_frozen = {entry["save"] for entry in json.loads(
        (t_dur / "dual" / "legacy_ramp.json").read_text())["steps"]["1"]}
    assert {pers_save, local_save} <= train_frozen
    shutil.rmtree(t_loc / "dual")
    resumed_after_loss = _configured_ramped_train(t_dur, rows_path, "dual", (8, 24, 8), 2, "exact",
                                                  checkpoint_every=1, checkpoint_final=False)
    np.testing.assert_array_equal(np.asarray(resumed_after_loss.variables["params"]["w"]),
                                  np.asarray(whole.variables["params"]["w"]))
    # Repointing incoming config to b_foreign must only preserve outgoing run's own tiers, never foreign_save.
    loaded_dual = RunConfig.load(str(z_durable / "dual" / "run.json"))
    dataclasses.replace(
        loaded_dual,
        trainer=dataclasses.replace(loaded_dual.trainer, local_directory=str(b_foreign), local_every=1),
    ).save(str(z_durable / "dual"))
    frozen_ids = {entry["save"] for entry in json.loads(
        (z_durable / "dual" / "legacy_ramp.json").read_text())["steps"]["1"]}
    assert {pers_save, local_save} <= frozen_ids and foreign_save not in frozen_ids
    _assert_ramp_steps_refused(
        lambda: _configured_ramped_train(z_durable, rows_path, "dual", (8, 8, 24), 2, "exact",
                                         local_dir=a_scratch, checkpoint_every=1, local_every=1),
        "dual_changed",
    )
    resumed_dual = _configured_ramped_train(z_durable, rows_path, "dual", (8, 24, 8), 2, "exact",
                                            local_dir=a_scratch, checkpoint_every=1,
                                            checkpoint_final=False, local_every=1)
    np.testing.assert_array_equal(np.asarray(resumed_dual.variables["params"]["w"]),
                                  np.asarray(whole.variables["params"]["w"]))
    shutil.rmtree(a_scratch / "dual")
    shutil.rmtree(z_durable / "dual" / "2")
    resumed_pers = _configured_ramped_train(z_durable, rows_path, "dual", (8, 24, 8), 2, "exact",
                                            checkpoint_every=1, checkpoint_final=False)
    np.testing.assert_array_equal(np.asarray(resumed_pers.variables["params"]["w"]),
                                  np.asarray(whole.variables["params"]["w"]))
    _check_mixed_cadence_and_direct_position(tmp_path, rows_path, monkeypatch)
    _check_raced_and_remote_provenance(tmp_path, monkeypatch)


def _check_mixed_cadence_and_direct_position(tmp_path, rows_path, monkeypatch) -> None:
    """With independent cadences (durable step 2, local step 3), `RunConfig.train` freezes both tiers before
    overwriting `run.json`, so losing local storage still allows unchanged exact resume from durable step 2
    (and still refuses a changed ramp); current-format cursors resolve without invoking `step_provenance`."""
    import json
    import shutil

    from resumed_support import stating_no_ramp_steps

    import dew.checkpoints as ckpt_mod
    from dew.checkpoints import _step_records as step_records
    from dew.data.dataset import DataPartition
    from dew.data.ramp import needs_ramp_steps

    u_dur, u_loc = tmp_path / "unequal_dur", tmp_path / "unequal_loc"
    with stating_no_ramp_steps(monkeypatch):
        state3 = _configured_ramped_train(u_dur, rows_path, "run", (8, 24, 8), 3, "relaxed",
                                          local_dir=u_loc, checkpoint_every=2, checkpoint_final=False,
                                          local_every=1)
    assert (u_dur / "run" / "2").exists() and not (u_dur / "run" / "3").exists()
    assert (u_loc / "run" / "process0" / "3").exists()
    # A newer durable weights-only best snapshot at step 3 hides durable resumable step 2 from filename scans.
    from dew.checkpoints import Ranking

    ckpt_dur = Checkpoints(str(u_dur / "run"))
    ckpt_dur.save(3, state3, metrics={"val/loss": 0.0},
                  ranking=Ranking("val/loss", 0.0, weights_only=True), weights_only=True)
    ckpt_dur.wait()
    ckpt_cold = Checkpoints(str(u_dur / "run"))
    with monkeypatch.context() as patched:
        def _forbid_cold_meta(*_args, **_kwargs):
            raise AssertionError("split-payload role checks must not read step metadata")

        patched.setattr(ckpt_cold, "_custom", _forbid_cold_meta)
        patched.setattr(ckpt_mod.ocp.metadata, "get_step_metadata", _forbid_cold_meta)
        assert (u_dur / "run" / "3").exists() and ckpt_cold.latest == 2 and ckpt_cold.resumed() == 2
    assert step_records.step_provenance(ckpt_dur, 2).is_latest
    ckpt_u = Checkpoints(str(u_dur / "run"), local_directory=str(u_loc / "run"), local_every=1)
    pers2_save = (ckpt_u._header(2, local=False).custom_metadata or {}).get("save")
    w3_save = (ckpt_u._header(3, local=False).custom_metadata or {}).get("save")
    loc3_save = (ckpt_u._header(3, local=True).custom_metadata or {}).get("save")
    assert isinstance(pers2_save, str) and isinstance(w3_save, str) and isinstance(loc3_save, str)
    assert len({pers2_save, w3_save, loc3_save}) == 3

    class _Interrupted(RuntimeError):
        pass

    with monkeypatch.context() as patched:
        patched.setattr(Trainer, "_fit", lambda self, *_a, **_kw: (_ for _ in ()).throw(_Interrupted()))
        with pytest.raises(_Interrupted):
            _configured_ramped_train(u_dur, rows_path, "run", (16, 8, 16), 4, "relaxed",
                                     local_dir=u_loc, checkpoint_every=2, checkpoint_final=False,
                                     local_every=1)
    frozen_steps = json.loads((u_dur / "run" / "legacy_ramp.json").read_text())["steps"]
    assert pers2_save in {entry["save"] for entry in frozen_steps["2"]}
    assert loc3_save in {entry["save"] for entry in frozen_steps["3"]}
    assert w3_save not in {entry["save"] for entry in frozen_steps["3"]}
    shutil.rmtree(u_loc / "run")
    _assert_ramp_steps_refused(
        lambda: _configured_ramped_train(u_dur, rows_path, "run", (16, 8, 16), 4, "exact",
                                         checkpoint_every=2, checkpoint_final=False),
        "unequal_changed_after_local_loss",
    )
    whole4 = _configured_ramped_train(tmp_path / "whole4", rows_path, "ref", (8, 24, 8), 4, "exact",
                                      checkpoint_every=100, checkpoint_final=False)
    resumed4 = _configured_ramped_train(u_dur, rows_path, "run", (8, 24, 8), 4, "exact",
                                        checkpoint_every=2, checkpoint_final=False, eval_every=None)
    assert int(resumed4.step) == 4
    np.testing.assert_array_equal(np.asarray(resumed4.variables["params"]["w"]),
                                  np.asarray(whole4.variables["params"]["w"]))

    def _forbid(*_args, **_kwargs):
        raise AssertionError("step_provenance must stay lazy on non-legacy cursors")

    def _forbid_meta(*_args, **_kwargs):
        raise AssertionError("split-payload role checks must not read step metadata")

    ckpt_step4 = Checkpoints(str(u_dur / "run"))
    with monkeypatch.context() as patched:
        patched.setattr(ckpt_step4, "_custom", _forbid_meta)
        patched.setattr(ckpt_mod.ocp.metadata, "get_step_metadata", _forbid_meta)
        assert ckpt_step4.latest == 4 and ckpt_step4.resumed() == 4
    with monkeypatch.context() as patched:
        patched.setattr(ckpt_mod, "step_provenance", _forbid)
        patched.setattr(step_records, "step_provenance", _forbid)
        pos4 = ckpt_step4.position(4, DataPartition())
        _, restored_pos4 = ckpt_step4.restore(None, step=4, share=DataPartition())
    assert pos4 is not None and restored_pos4 == pos4 and not needs_ramp_steps(pos4)
    _check_moved_local_unramped_and_corrupt_header(tmp_path, rows_path, monkeypatch, whole4)


def _check_moved_local_unramped_and_corrupt_header(tmp_path, rows_path, monkeypatch, whole4) -> None:
    """Verify Train 1949 fixes: (17939) moved legacy local-only tier frozen when admitted by `RunConfig.train`
    without trusting un-admitted saves at the incoming path; (17941) current unramped indexed-Parquet cursor
    skips provenance while legacy unknown-ramp cursor consults it; (17942) shared committed-step selector
    surfaces an unreadable newest durable header instead of skipping to an older step."""
    import json
    import shutil

    from resumed_support import stating_no_ramp_steps

    import dew.checkpoints as ckpt_mod
    from dew.checkpoints import _step_records as step_records
    from dew.data.dataset import DataPartition
    from dew.data.ramp import needs_ramp_steps

    # 17939: move a legacy local-only tier to a new path, update `trainer.local_directory`, stop after
    # `RunConfig.train` rewrites `run.json`, and verify unchanged exact resume succeeds (changed refuses).
    m_dur, m_old, m_new = tmp_path / "moved_dur", tmp_path / "moved_old", tmp_path / "moved_new"
    with stating_no_ramp_steps(monkeypatch):
        _configured_ramped_train(m_dur, rows_path, "run", (8, 24, 8), 2, "relaxed",
                                 local_dir=m_old, checkpoint_every=100, checkpoint_final=False,
                                 local_every=1, eval_every=None)
    assert not (m_dur / "run" / "2").exists() and (m_old / "run" / "process0" / "2").exists()
    m_new.mkdir()
    shutil.move(str(m_old / "run"), str(m_new / "run"))
    moved_save = (Checkpoints(str(m_dur / "run"), local_directory=str(m_new / "run"), local_every=1)
                  ._header(2, local=True).custom_metadata or {}).get("save")
    assert isinstance(moved_save, str)

    class _Stopped(RuntimeError):
        pass

    with monkeypatch.context() as patched:
        patched.setattr(Trainer, "_fit", lambda self, *_a, **_kw: (_ for _ in ()).throw(_Stopped()))
        with pytest.raises(_Stopped):
            _configured_ramped_train(m_dur, rows_path, "run", (8, 24, 8), 4, "exact",
                                     local_dir=m_new, checkpoint_every=100, checkpoint_final=False,
                                     local_every=1)
    moved_frozen = json.loads((m_dur / "run" / "legacy_ramp.json").read_text())["steps"]
    assert moved_save in {entry["save"] for entry in moved_frozen["2"]}
    _assert_ramp_steps_refused(
        lambda: _configured_ramped_train(m_dur, rows_path, "run", (16, 8, 16), 4, "exact",
                                         local_dir=m_new, checkpoint_every=100, checkpoint_final=False,
                                         local_every=1),
        "moved_local_changed",
    )
    resumed_moved = _configured_ramped_train(m_dur, rows_path, "run", (8, 24, 8), 4, "exact",
                                             local_dir=m_new, checkpoint_every=100, checkpoint_final=False,
                                             local_every=1, eval_every=None)
    assert int(resumed_moved.step) == 4
    np.testing.assert_array_equal(np.asarray(resumed_moved.variables["params"]["w"]),
                                  np.asarray(whole4.variables["params"]["w"]))

    _check_save_override_and_moved_local(tmp_path, rows_path, monkeypatch)

    # 17939 linked-save recovery: an unattested `extra` provenance (`attestation_ns=None`, as on a
    # rank-0-lost local recovery) sharing a generation ID with a valid durable step must not shadow it.
    linked_dir = tmp_path / "linked_recovery"
    with stating_no_ramp_steps(monkeypatch):
        _configured_ramped_train(linked_dir, rows_path, "run", (8, 24, 8), 1, "relaxed",
                                 checkpoint_every=1, eval_every=None)
    linked_hdr = Checkpoints(str(linked_dir / "run"))._header(1, local=False)
    linked_save = (linked_hdr.custom_metadata or {}).get("save")
    assert isinstance(linked_save, str)
    step_records.preserve_legacy_ramp(
        str(linked_dir / "run"),
        extra=(step_records.StepProvenance(
            run_directory=str(linked_dir / "run"), step=1, save=linked_save,
            commit_ns=linked_hdr.commit_timestamp_nsecs, is_latest=True, attestation_ns=None,
        ),),
    )
    linked_frozen = json.loads((linked_dir / "run" / "legacy_ramp.json").read_text())["steps"]
    assert linked_save in {entry["save"] for entry in linked_frozen["1"]}

    # 17941: current unramped indexed-Parquet cursor skips provenance; legacy unramped cursor consults it.
    unramped_dir = tmp_path / "unramped_current"
    _configured_ramped_train(unramped_dir, rows_path, "run", None, 1, "exact",
                             checkpoint_every=1, eval_every=None)
    ckpt_unramped = Checkpoints(str(unramped_dir / "run"))
    with monkeypatch.context() as patched:
        def _forbid(*_args, **_kwargs):
            raise AssertionError("step_provenance must stay lazy on known-unramped current cursors")

        patched.setattr(ckpt_mod, "step_provenance", _forbid)
        patched.setattr(step_records, "step_provenance", _forbid)
        pos_u = ckpt_unramped.position(1, DataPartition())
        _, restored_u = ckpt_unramped.restore(None, step=1, share=DataPartition())
    assert pos_u is not None and restored_u == pos_u and not needs_ramp_steps(pos_u)

    # 18824: legacy unramped cursors preserve exact original bytes on no-op without mutating the payload.
    legacy_unramped_dir = tmp_path / "unramped_legacy"
    with stating_no_ramp_steps(monkeypatch):
        _configured_ramped_train(legacy_unramped_dir, rows_path, "run", None, 1, "exact",
                                 checkpoint_every=1, eval_every=None)
    ckpt_legacy = Checkpoints(str(legacy_unramped_dir / "run"))
    pos_l = ckpt_legacy.position(1, DataPartition())
    assert pos_l is not None and needs_ramp_steps(pos_l)

    # 17942: shared committed-step selector surfaces an unreadable newest durable header rather than skipping.
    corrupt_dir = tmp_path / "corrupt_newest"
    shutil.copytree(unramped_dir / "run", corrupt_dir)
    shutil.copytree(corrupt_dir / "1", corrupt_dir / "2")
    (corrupt_dir / "2" / "_CHECKPOINT_METADATA").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        step_records.preserve_legacy_ramp(str(corrupt_dir))
    _check_modern_and_remote_preservation(tmp_path, rows_path, monkeypatch, unramped_dir, legacy_unramped_dir)


def _check_modern_and_remote_preservation(tmp_path, rows_path, monkeypatch, unramped_dir,
                                          legacy_unramped_dir) -> None:
    """Rows 18805, 19090, 19180: modern unramped `RunConfig.train` resume and standalone `RunConfig.save`
    write no `legacy_ramp.json`; `gs://` without a sidecar writes no empty sidecar; legacy ramped resume
    preserves `legacy_ramp.json` across exact continuation."""
    import shutil

    from resumed_support import stating_no_ramp_steps

    from dew.checkpoints import _step_records as step_records
    from dew.config import RunConfig

    _configured_ramped_train(unramped_dir, rows_path, "run", None, 2, "exact",
                             checkpoint_every=1, eval_every=None)
    RunConfig.load(str(unramped_dir / "run" / "run.json")).save(str(unramped_dir / "run"))
    assert not (unramped_dir / "run" / "legacy_ramp.json").exists()
    # Remote URI without sidecar writes no empty `legacy_ramp.json`.
    gs_backing = tmp_path / "gs_no_sidecar"
    shutil.copytree(legacy_unramped_dir / "run", gs_backing)
    real_epath = step_records.epath.Path

    def redirected_epath(target):
        text = str(target)
        if text.startswith("gs://bucket/run"):
            return real_epath(text.replace("gs://bucket/run", str(gs_backing), 1))
        return real_epath(target)

    with monkeypatch.context() as patched:
        patched.setattr(step_records.epath, "Path", redirected_epath)
        step_records.preserve_legacy_ramp("gs://bucket/run")
    assert not (gs_backing / "legacy_ramp.json").exists()
    # Legacy ramped `RunConfig.train` writes `legacy_ramp.json` on exact continuation.
    once_dir = tmp_path / "legacy_once"
    with stating_no_ramp_steps(monkeypatch):
        _configured_ramped_train(once_dir, rows_path, "run", (8, 24, 8), 1, "relaxed",
                                 checkpoint_every=1, eval_every=None)
    _configured_ramped_train(once_dir, rows_path, "run", (8, 24, 8), 2, "exact",
                             checkpoint_every=1, eval_every=None)
    assert (once_dir / "run" / "legacy_ramp.json").exists()

    # Row 19090: public `RunConfig.train` resuming from a modern durable header (`admitted_modern=True`)
    # still freezes a coexisting legacy local tier referenced by outgoing `run.json` before overwriting
    # `run.json` with a moved `local_dir`.
    import json

    mixed_dur, mixed_loc, mixed_loc_moved = (
        tmp_path / "mixed_dur", tmp_path / "mixed_loc", tmp_path / "mixed_loc_moved")
    _configured_ramped_train(mixed_dur, rows_path, "run", (8, 24, 8), 1, "relaxed",
                             local_dir=mixed_loc, checkpoint_every=1, local_every=1, eval_every=None)
    loc_meta_p = mixed_loc / "run" / "process0" / "1" / "_CHECKPOINT_METADATA"
    loc_meta = json.loads(loc_meta_p.read_text())
    loc_save = loc_meta["custom_metadata"]["save"]
    loc_meta["custom_metadata"].pop("ramp_stated", None)
    loc_meta_p.write_text(json.dumps(loc_meta))
    _configured_ramped_train(mixed_dur, rows_path, "run", (8, 24, 8), 2, "relaxed",
                             local_dir=mixed_loc_moved, checkpoint_every=1, local_every=1, eval_every=None)
    legacy_ramp_p = mixed_dur / "run" / "legacy_ramp.json"
    assert legacy_ramp_p.exists()
    frozen_saves = {entry["save"] for entry in json.loads(legacy_ramp_p.read_text())["steps"]["1"]}
    assert loc_save in frozen_saves, (loc_save, frozen_saves)


def _check_save_override_and_moved_local(tmp_path, rows_path, monkeypatch) -> None:
    """Verify `RunConfig` subclasses overriding `save` run on fresh and resumed `RunConfig.train` while
    preserving admitted moved-local provenance before replacing `run.json`, without leaking provenance to a
    second directory saved inside the override or skipping preservation when the override omits `super()`
    (row 17990)."""
    import json
    import shutil

    from resumed_support import stating_no_ramp_steps

    from dew.checkpoints import _step_records as step_records

    class _Cut(RuntimeError):
        pass

    _OBSERVED_SAVES.clear()
    _FOREIGN_SAVE_DIR[0] = None
    sub_dur, sub_old, sub_new = tmp_path / "sub_dur", tmp_path / "sub_old", tmp_path / "sub_new"
    foreign_dir = tmp_path / "foreign_run"
    foreign_dir.mkdir(parents=True, exist_ok=True)
    with stating_no_ramp_steps(monkeypatch):
        _configured_ramped_train(sub_dur, rows_path, "run", (8, 24, 8), 2, "relaxed",
                                 local_dir=sub_old, checkpoint_every=100, checkpoint_final=False,
                                 local_every=1, eval_every=None, config_cls=_ObservedSaveRunConfig)
    observed = list(_OBSERVED_SAVES)
    assert observed == [str(sub_dur / "run")], observed
    shutil.copy2(sub_dur / "run" / "run.json", foreign_dir / "run.json")
    sub_ckpt = Checkpoints(str(sub_dur / "run"), local_directory=str(sub_old / "run"), local_every=1)
    sub_hdr = sub_ckpt._header(2, local=True)
    sub_save = (sub_hdr.custom_metadata or {}).get("save")
    sub_commit = sub_hdr.commit_timestamp_nsecs
    assert isinstance(sub_save, str) and isinstance(sub_commit, int)
    sub_new.mkdir(parents=True, exist_ok=True)
    shutil.move(str(sub_old / "run"), str(sub_new / "run"))
    _FOREIGN_SAVE_DIR[0] = str(foreign_dir)
    try:
        with monkeypatch.context() as patched:
            patched.setattr(Trainer, "_fit", lambda self, *_a, **_kw: (_ for _ in ()).throw(_Cut()))
            with pytest.raises(_Cut):
                _configured_ramped_train(sub_dur, rows_path, "run", (16, 8, 16), 4, "relaxed",
                                         local_dir=sub_new, checkpoint_every=100, checkpoint_final=False,
                                         local_every=1, config_cls=_ObservedSaveRunConfig)
    finally:
        _FOREIGN_SAVE_DIR[0] = None
    observed = list(_OBSERVED_SAVES)
    assert observed == [str(sub_dur / "run"), str(sub_dur / "run")], observed
    sub_frozen = json.loads((sub_dur / "run" / "legacy_ramp.json").read_text())["steps"]
    assert sub_save in {entry["save"] for entry in sub_frozen["2"]}
    assert not (foreign_dir / "legacy_ramp.json").exists()
    # Direct preserve_legacy_ramp also rejects foreign extra provenances targeting another run directory.
    other_dir = tmp_path / "other_run"
    other_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tmp_path / "saved" / "run.json", other_dir / "run.json")
    step_records.preserve_legacy_ramp(str(other_dir), extra=(step_records.StepProvenance(
        run_directory=str(sub_dur / "run"), step=2, save=sub_save,
        commit_ns=sub_commit, is_latest=True, attestation_ns=sub_commit,
    ),))
    assert not (other_dir / "legacy_ramp.json").exists()

    # Subclass overriding `save` without calling `super().save` still gets admitted freeze beforehand.
    _OBSERVED_SAVES.clear()
    ns_dur, ns_old, ns_new = tmp_path / "ns_dur", tmp_path / "ns_old", tmp_path / "ns_new"
    with stating_no_ramp_steps(monkeypatch):
        _configured_ramped_train(ns_dur, rows_path, "run", (8, 24, 8), 2, "relaxed",
                                 local_dir=ns_old, checkpoint_every=100, checkpoint_final=False,
                                 local_every=1, eval_every=None, config_cls=_NoSuperSaveRunConfig)
    ns_ckpt = Checkpoints(str(ns_dur / "run"), local_directory=str(ns_old / "run"), local_every=1)
    ns_save = (ns_ckpt._header(2, local=True).custom_metadata or {}).get("save")
    assert isinstance(ns_save, str)
    ns_new.mkdir(parents=True, exist_ok=True)
    shutil.move(str(ns_old / "run"), str(ns_new / "run"))
    with monkeypatch.context() as patched:
        patched.setattr(Trainer, "_fit", lambda self, *_a, **_kw: (_ for _ in ()).throw(_Cut()))
        with pytest.raises(_Cut):
            _configured_ramped_train(ns_dur, rows_path, "run", (16, 8, 16), 4, "relaxed",
                                     local_dir=ns_new, checkpoint_every=100, checkpoint_final=False,
                                     local_every=1, config_cls=_NoSuperSaveRunConfig)
    ns_frozen = json.loads((ns_dur / "run" / "legacy_ramp.json").read_text())["steps"]
    assert ns_save in {entry["save"] for entry in ns_frozen["2"]}


def _check_raced_and_remote_provenance(tmp_path, monkeypatch) -> None:
    """Concurrent atomic replacement of `run.json` after fstat returns the fstated descriptor's bytes,
    and remote URIs require save-owned `legacy_ramp.json`."""
    import json
    import os
    import shutil
    import types

    from etils import epath

    from dew.checkpoints._step_records import StepProvenance, _step_ramp_record

    raced = tmp_path / "raced"
    shutil.copytree(tmp_path / "saved", raced)
    raced_hdr = Checkpoints(str(raced))._header(1, local=False)
    assert isinstance(raced_hdr.commit_timestamp_nsecs, int)
    raw_save = (raced_hdr.custom_metadata or {}).get("save")
    raced_prov = StepProvenance(
        str(raced), 1, raw_save if isinstance(raw_save, str) else None,
        raced_hdr.commit_timestamp_nsecs, is_latest=True, attestation_ns=raced_hdr.commit_timestamp_nsecs,
    )
    real_fstat, real_stat = os.fstat, os.stat
    expected_run = json.loads((tmp_path / "saved" / "run.json").read_text())
    raced_file = raced / "run.json"
    orig_ino = real_stat(raced_file).st_ino
    replaced = [False]

    def trigger_once(stat_res) -> None:
        if not replaced[0] and stat_res.st_ino == orig_ino:
            replaced[0] = True
            _set_run_ramp(raced_file, {"start": 8, "increment": 8, "samples": 24}, keep_mtime=False)

    def replace_on_fstat(fd: int):
        stat_res = real_fstat(fd)
        trigger_once(stat_res)
        return stat_res

    def replace_on_stat(target, *args, **kwargs):
        stat_res = real_stat(target, *args, **kwargs)
        trigger_once(stat_res)
        return stat_res

    with monkeypatch.context() as patched:
        patched.setattr(os, "fstat", replace_on_fstat)
        patched.setattr(os, "stat", replace_on_stat)
        read_raced = _step_ramp_record(raced_prov)
    assert replaced[0], "race witness must trigger atomic replacement during timestamp check"
    assert json.loads(raced_file.read_text())["fields"]["trainer"]["batch_ramp"]["samples"] == 24
    assert read_raced == expected_run

    sample_run = (tmp_path / "saved" / "run.json").read_text()
    sidecar = json.dumps({"steps": {"1": [{"save": "save-1", "record": expected_run}]}})

    class _RemotePath:
        def __init__(self, uri: str, *, has_sidecar: bool):
            self._uri, self._has_sidecar = uri, has_sidecar

        def __str__(self) -> str:
            return self._uri

        def __truediv__(self, part: str):
            return _RemotePath(f"{self._uri}/{part}", has_sidecar=self._has_sidecar)

        def exists(self) -> bool:
            return self._uri.endswith("/run.json") or (
                self._has_sidecar and self._uri.endswith("/legacy_ramp.json"))

        def stat(self):
            return types.SimpleNamespace(mtime=1_700_000_004)

        def read_text(self) -> str:
            return sidecar if self._uri.endswith("/legacy_ramp.json") else sample_run

    prov = StepProvenance("gs://bucket/run", 1, "save-1", 1_700_000_005_500_000_000, is_latest=True,
                          attestation_ns=1_700_000_005_500_000_000)
    with monkeypatch.context() as patched:
        patched.setattr(epath, "Path", lambda uri: _RemotePath(str(uri), has_sidecar=False))
        assert _step_ramp_record(prov) is None
        patched.setattr(epath, "Path", lambda uri: _RemotePath(str(uri), has_sidecar=True))
        assert _step_ramp_record(prov) == json.loads(sample_run)


def test_legacy_ramp_provenance_handles_malformed_sidecars_direct_save_local_tiers_and_remote_mtimes(
        tmp_path, monkeypatch):
    """Legacy ramp provenance refuses malformed existing `legacy_ramp.json` without falling back to mutable
    `run.json`, preserves unchanged-config exact resume across `RunConfig.save` (persistent, local-tier-only,
    and same-step dual-tier), requires rank-0 clock attribution for mutable `run.json` fallback during lost
    local-replica recovery, and refuses unattested remote `run.json` without save-owned sidecars."""
    import shutil

    import jax
    from resumed_support import stating_no_ramp_steps

    from dew.checkpoints import _Recovery, _step_records as step_records
    from dew.config import RunConfig
    from dew.data.dataset import DataPartition
    from dew.data.ramp import needs_ramp_steps

    rows_path, train, whole = _configured_ramped_fixture(tmp_path, monkeypatch)

    # Malformed existing legacy_ramp.json must refuse exact resume rather than falling back to run.json.
    corrupt = tmp_path / "corrupt"
    shutil.copytree(tmp_path / "saved", corrupt)
    (corrupt / "legacy_ramp.json").write_text("{malformed")
    _assert_ramp_steps_refused(lambda: train("corrupt", (8, 24, 8), 2, "exact"), "corrupt")

    # Direct RunConfig.save on an unchanged pre-train directory freezes step 1's ramp instead of writing {}.
    resaved = tmp_path / "resaved"
    shutil.copytree(tmp_path / "saved", resaved)
    RunConfig.load(str(resaved / "run.json")).save(str(resaved))
    _assert_ramp_steps_refused(lambda: train("resaved", (8, 8, 24), 2, "exact"), "resaved_changed")
    resumed_saved = train("resaved", (8, 24, 8), 2, "exact")
    np.testing.assert_array_equal(np.asarray(resumed_saved.variables["params"]["w"]),
                                  np.asarray(whole.variables["params"]["w"]))

    # Local-tier-only legacy checkpoint: rank-0 holder recovery attests via run.json; foreign-host recovery
    # (rank 0 lost, holder 1 only) refuses mutable run.json clock comparison until legacy_ramp.json exists.
    local_root = tmp_path / "local_tier"
    with stating_no_ramp_steps(monkeypatch):
        train("local_only", (8, 24, 8), 1, "relaxed", local_dir=local_root, checkpoint_every=100,
              checkpoint_final=False, local_every=1)
    assert (local_root / "local_only" / "process0" / "1").exists()
    if (persistent_step := tmp_path / "local_only" / "1").exists():
        shutil.rmtree(persistent_step)
    assert not (tmp_path / "local_only" / "1").exists()
    ckpt_local = Checkpoints(str(tmp_path / "local_only"),
                             local_directory=str(local_root / "local_only"), local_every=1)
    with monkeypatch.context() as patched:
        patched.setattr(ckpt_local, "_recovering", lambda step: _Recovery(step, frozenset({0}), ()))
        recovered_r0 = ckpt_local.position(1, DataPartition())
    assert recovered_r0 is not None and not needs_ramp_steps(recovered_r0)
    with monkeypatch.context() as patched:
        patched.setattr(ckpt_local, "_recovering", lambda step: _Recovery(step, frozenset({1}), ()))
        patched.setattr(ckpt_local, "_from_holder", lambda _holders, read: read())
        recovered_r1 = ckpt_local.position(1, DataPartition())
    assert recovered_r1 is not None and needs_ramp_steps(recovered_r1)
    # Healthy nonzero rank uses rank 0's broadcast attestation timestamp, never its own ahead local clock.
    r1_commit = ckpt_local._header(1, local=True).commit_timestamp_nsecs
    assert isinstance(r1_commit, int)
    proc1 = local_root / "local_only" / "process1"
    shutil.copytree(local_root / "local_only" / "process0", proc1)
    try:
        with monkeypatch.context() as patched:
            patched.setattr(step_records, "pool_size", lambda: 2)
            patched.setattr(jax, "process_index", lambda: 1)
            patched.setattr(step_records, "from_every_process",
                            lambda _v: [r1_commit - 10_000_000_000, None])
            got_commit, got_attest = step_records._commit_origin(ckpt_local, 1, local=True)
    finally:
        shutil.rmtree(proc1)
    assert got_commit == r1_commit and got_attest == r1_commit - 10_000_000_000
    RunConfig.load(str(tmp_path / "local_only" / "run.json")).save(str(tmp_path / "local_only"))
    assert (tmp_path / "local_only" / "legacy_ramp.json").exists()
    with monkeypatch.context() as patched:
        patched.setattr(ckpt_local, "_recovering", lambda step: _Recovery(step, frozenset({1}), ()))
        patched.setattr(ckpt_local, "_from_holder", lambda _holders, read: read())
        recovered_r1_attested = ckpt_local.position(1, DataPartition())
    assert recovered_r1_attested is not None and not needs_ramp_steps(recovered_r1_attested)
    _assert_ramp_steps_refused(
        lambda: train("local_only", (8, 8, 24), 2, "exact", local_dir=local_root,
                      checkpoint_every=100, checkpoint_final=False, local_every=1),
        "local_only_changed",
    )
    resumed_local = train("local_only", (8, 24, 8), 2, "exact", local_dir=local_root,
                          checkpoint_every=100, checkpoint_final=False, local_every=1)
    assert int(resumed_local.step) == 2
    np.testing.assert_array_equal(np.asarray(resumed_local.variables["params"]["w"]),
                                  np.asarray(whole.variables["params"]["w"]))

    _check_dual_tier_and_remote_provenance(tmp_path, rows_path, whole, monkeypatch)


def test_a_run_over_a_global_order_resumed_over_an_elastic_read_restarts_or_is_refused(tmp_path):
    """A run over a corpus's global order, checkpointed at its first step, resumed over the same corpus read
    elastically (`Pipeline.elastic`), with no ramp: its position is another lowering's, which a relaxed
    resume starts the data again past, training on to its steps, and an exact one refuses (`PlanChanged`,
    row 17475's review: the elastic read took the global position for a damaged share's)."""
    from dew.data.compile import compile
    from dew.data.plan import PlanChanged

    (x,) = records(0)

    def fit(chain, steps: int, data_resume: str):
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(compile(chain, resume=data_resume), steps=steps, log_every=1, checkpoint_every=1)

    fit(Pipeline(Memory({"x": x})).repeat().batch(32), 1, "relaxed")
    elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
    with pytest.raises(PlanChanged):
        fit(elastic, 3, "exact")
    assert int(fit(elastic, 3, "relaxed").step) == 3


@pytest.mark.parametrize(("earlier", "phased"), [("plan version", False), ("plan version", True),
                                                 ("staging", True)])
def test_a_run_an_earlier_dew_saved_restarts_its_data_or_is_refused(tmp_path, earlier, phased):
    """A run whose position an earlier Dew saved, under the plan version before this Dew's, which may hold
    less than a position holds now, or of phases it staged by the rule before this Dew's, under this Dew's
    version too: an exact resume refuses it by what differs, and a relaxed one goes on from its weights and
    step, its data started again at the phase its progress stands in, past a phase it finished."""
    from dew import _position
    from dew.data import Phase, Steps, phases
    from dew.data.compile import compile
    from dew.data.plan import PLAN_VERSION, PlanChanged

    corpora = [Pipeline(Memory({"x": records(key)[0]}), name=f"corpus-{key}").repeat().batch(32)
               for key in (0, 1)]
    chain = phases(Phase(corpora[0], Steps(2)), Phase(corpora[1])) if phased else corpora[0]

    class Earlier(Checkpoints):
        def save(self, step, state, saved=None, *args, **kwargs):
            assert saved is not None
            held = json.loads(saved)
            place = held[_position.ENVELOPE]
            if earlier == "staging":
                place["stages"] = None
            else:
                del place["stages"]
                for plan in place["plan"]["phases"] if phased else [place["plan"]]:
                    plan["version"] = PLAN_VERSION - 1
            return super().save(step, state, json.dumps(held).encode(), *args, **kwargs)

    def fit(steps: int, data_resume: str, tier: type[Checkpoints] = Checkpoints):
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=tier(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(compile(chain, resume=data_resume), steps=steps, log_every=1, checkpoint_every=1)

    trained = fit(3, "relaxed", Earlier)
    with pytest.raises(PlanChanged) as refused:
        fit(5, "exact")
    assert refused.value.differs == (("stages",) if earlier == "staging" else ("version",))
    np.testing.assert_array_equal(np.asarray(fit(3, "relaxed").variables["params"]["w"]),
                                  np.asarray(trained.variables["params"]["w"]))
    assert int(fit(5, "relaxed").step) == 5


@pytest.mark.parametrize("saved", ["a ramp over an elastic read", "a per-share read", "arrays handed whole"])
def test_a_ramped_run_over_another_read_resumed_over_a_global_order_restarts_or_is_refused(tmp_path, saved):
    """A run whose position is another read's, checkpointed at its first step: its ramp's over an elastic read
    (`Pipeline.elastic`), a per-share read's own, its bare cursor (`read="streamed"`), or a run's handed its
    arrays whole, its count of steps (`dew.data.handed`), resumed with a ramp over the corpus's global order:
    its position is another lowering's, which a relaxed resume starts the data again past, training on to
    its steps, and an exact one refuses (`PlanChanged`, row 17437: the global ramp read the elastic one's
    position as a global count and refused it plainly; row 17579 and its review: it took a per-share read's,
    and a handed batch's count, for damaged bytes, a hard error a relaxed resume ended at too)."""
    from dew.data.compile import compile
    from dew.data.dataset import Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)
    ramp = Ramp(start=8, increment=24, samples=8)

    def fit(loader, steps: int, data_resume: str):
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(loader, steps=steps, log_every=1, checkpoint_every=1)

    if saved == "a per-share read":
        fit(compile(Pipeline(Memory({"x": x})).repeat().batch(32), read="streamed"), 1, "relaxed")
    elif saved == "arrays handed whole":
        fit({"x": records(0, 32)[0]}, 1, "relaxed")
    else:
        elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
        fit(ramped(compile(elastic, resume="relaxed"), ramp), 1, "relaxed")
    globally = Pipeline(Memory({"x": x})).repeat().batch(32)
    with pytest.raises(PlanChanged):
        fit(ramped(compile(globally, resume="exact"), ramp), 3, "exact")
    assert int(fit(ramped(compile(globally, resume="relaxed"), ramp), 3, "relaxed").step) == 3


def test_a_ramps_places_tell_apart_reads_its_restarts_opened_at_other_records():
    """Two positions of a batch ramp over an elastic read that differ only in the record a restart opened its
    read at (`Ramped.origin`), which the ramp restores two ways (`RampedStream.set_state`), are two places,
    as every field it restores by is (`_position.place`, as `replanned` keeps them; row 17823: the origin
    was left out of the place, and positions so differing compared as one)."""
    import contextlib

    from dew import _position
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Ramp
    from dew.data.ramp import ramped

    (x,) = records(0)
    elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
    reading = ramped(compile(elastic, resume="relaxed"), Ramp(start=8, increment=24, samples=8))
    with contextlib.closing(reading.train(DataPartition())) as stream:
        next(stream)
        saved = stream.get_state()
    read = _position.ramped(saved)
    assert read is not None
    restarted = _position.encode_ramped(dataclasses.replace(read, origin=read.origin + 8))
    assert _position.place(saved) == _position.place(_position.encode_ramped(read))
    assert _position.place(restarted) != _position.place(saved)


def test_a_ramp_handed_a_share_cursor_that_lost_its_plan_refuses_it_as_damaged():
    """A batch ramp over the corpus's global order, resuming relaxed, handed a per-share read's cursor
    (`read="streamed"`) that lost its plan (`dew_data_plan`), its counters' format and Grain iterator
    standing: the cursor is a Dew read's, read by its own decoder and refused as damaged, never taken for
    another lowering's position (`PlanChanged`), which a relaxed resume starts the data again past, as a
    custom reader's own cursor counting its reads is (row 17824: the damaged cursor was taken for a reader's
    own and silently discarded)."""
    import contextlib
    import json

    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Ramp
    from dew.data.plan import PlanChanged
    from dew.data.ramp import ramped

    (x,) = records(0)
    corpus = Pipeline(Memory({"x": x})).repeat().batch(32)
    with contextlib.closing(compile(corpus, read="streamed").train(DataPartition())) as saving:
        next(saving)
        cursor = json.loads(saving.get_state())
    del cursor["dew_data_plan"]
    ramp = ramped(compile(corpus, resume="relaxed"), Ramp(start=8, increment=24, samples=8))
    with contextlib.closing(ramp.train(DataPartition())) as resumed, pytest.raises(ValueError) as refused:
        resumed.set_state(json.dumps(cursor).encode())
    assert not isinstance(refused.value, PlanChanged), refused.value
    # A custom reader's own cursor, its progress and its child's position under the names a share's takes,
    # holds no mark of Dew's: another lowering's.
    custom = {"counters": 3, "iterator": {"offset": 7}}
    with contextlib.closing(ramp.train(DataPartition())) as resumed, pytest.raises(PlanChanged):
        resumed.set_state(json.dumps(custom).encode())
