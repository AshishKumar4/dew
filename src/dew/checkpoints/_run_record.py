"""The record at the root of every run directory that makes it a run (`RUN_FILE`), and its write: a configured
run's own (`Checkpoints.hold_run`), else `PYTHON_RUN` for a run defined in Python."""

from __future__ import annotations

import errno
import json
from typing import TYPE_CHECKING

import jax
from etils import epath

from dew._files import write_atomically, written_once
from dew._records import JSON

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints

RUN_FILE = "run.json"
"""The one file at the root of every run directory, beside its steps, that
makes it a run: what `dew.pipeline` looks for, locally and on the Hub, and
what `dew.io.publish` ships with a step. A run built from a config holds the
class record `RunConfig.save` writes, which rebuilds it; a run defined in
Python holds `PYTHON_RUN`, which its first checkpoint writes."""

PYTHON_RUN: dict[str, JSON] = {
    "rebuildable": False,
    "defined": "in Python, without a recorded RunConfig: each checkpoint records the inference "
               "declaration it loads by, and no record rebuilds the run. A run built as a "
               "dew.config.RunConfig in Python, and trained by its run(), writes a run.json that rebuilds it "
               "(docs/recipes.md, Python experiments)",
}
"""The root record of a run defined in Python (`RUN_FILE`), beside which the trainer's checkpoints say
why its record cannot rebuild it (`Checkpoints.python_run`)."""


class ForeignRun(FileExistsError):
    """A run's own directory holding another run's record (`RUN_FILE`), made there since the run admitted it
    (`identified`): a fault of the run's storage, past which the run writes nothing there, never clearing what
    the other run wrote (`dew.checkpoints._room.recovered`; row 21728)."""


HELD_RUN = "run_record"
"""Where a local step's record holds the configured run's record as it saved it (`RUN_FILE`'s text), which a
resume choosing that step reads in place of the persistent tier's (`dew.config.trainer.ResumeRead.of`; row
21783: a resume from the local tier, the persistent one failing, read its record there)."""


def held_record(checkpoints: Checkpoints) -> dict[str, JSON]:
    """A local step's record of the configured run it saves (`HELD_RUN`), none of a run defined in Python."""
    return {} if checkpoints._run_record is None else {HELD_RUN: record_text(checkpoints)}


def run_record(checkpoints: Checkpoints) -> dict[str, JSON]:
    """The record the run `checkpoints` keep writes at its root (`RUN_FILE`): a configured run's own
    (`Checkpoints.hold_run`), else `PYTHON_RUN`, with why the run is not rebuildable
    (`Checkpoints.python_run`)."""
    if checkpoints._run_record is not None:
        return checkpoints._run_record
    return {**PYTHON_RUN, "reasons": list(checkpoints._reasons)}


def record_text(checkpoints: Checkpoints) -> str:
    """The run's record (`run_record`) as its root's file holds it (`RUN_FILE`)."""
    return json.dumps(run_record(checkpoints), indent=2, sort_keys=True)


def identified(checkpoints: Checkpoints) -> None:
    """The run's record (`run_record`) written at the root of `checkpoints`'s directory by process 0, where
    none stands, by a write refused where one does (`dew._files.written_once`): a configured run's once in
    each directory the run saves to, in place of the record the run admitted there (`Checkpoints.hold_run`)
    alone, another refused as a fault of its storage; `PYTHON_RUN` unless a run record is already there (the
    review of row 21680's fix: a record another run made there since the run's admission was replaced)."""
    root = epath.Path(checkpoints.directory)
    if jax.process_index() != 0 or checkpoints._recorded == checkpoints.directory:
        return
    held, path, text = checkpoints._run_record is not None, root / RUN_FILE, record_text(checkpoints)
    root.mkdir(parents=True, exist_ok=True)
    if held and not written_once(str(path), text) and (standing := path.read_text()) != text:
        # The record the run admitted, or, a run started afresh, one no step stands beside (row 21726: the
        # run read it outside every recovery as it started).
        fresh = not checkpoints._admitted and checkpoints._newest(None, None) is None
        if standing not in checkpoints._admitted and not fresh:
            raise ForeignRun(errno.EEXIST, f"{root} holds another run's record, which this run did not admit "
                                           f"({RUN_FILE})")
        write_atomically(path, text)
    elif not held:
        written_once(str(path), text)
    if held:
        checkpoints._recorded = checkpoints.directory
