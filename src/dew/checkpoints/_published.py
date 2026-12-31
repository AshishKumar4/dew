"""Scores published for a committed step after its save (`Checkpoints.scored`): one JSON file a step
beside the step directories (`SCORES`), written whole or not at all by process 0 and naming the save it
scores (`generation`), which every reader merges into that save's record as it reads the run's steps
(`published_records`), so a step its save left unscored is ranked without its saved state being written
again or deleted (row 15994). Readers only read; process 0, which writes them, drops those of a save or a
step no longer kept (`swept`)."""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import json
import secrets
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import jax
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint.checkpoint_managers import preservation_policy as preservation

from dew._coordination import agreed
from dew._files import write_atomically
from dew._records import record
from dew.checkpoints._room import landed, maintained
from dew.checkpoints._step_records import PROGRESS_FIELDS

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints, Ranking

SCORES = "scores"
"""The directory beside a run's steps holding each step's published scores, `<step>.json`: its metrics,
the rankings they give it, the first of them and the save they score (`Checkpoints.scored`)."""


@dataclasses.dataclass
class Retained:
    """A committed step as Orbax's retention reads it (`preservation.PolicyCheckpointInfo`): its metrics
    as its record holds them, the scores published for its save among them (`published_records`)."""

    step: int
    metrics: dict[str, Any] | None
    time: datetime.datetime


def generation() -> str:
    """A save's own id among every save of its step, which its custom metadata holds (`Checkpoints.save`)
    and the scores published for it name: process zero's on every process."""
    from dew._coordination import broadcast_from_process_zero

    return broadcast_from_process_zero(secrets.token_hex(8))


def _path(directory: str, step: int) -> epath.Path:
    return epath.Path(directory) / SCORES / f"{step}.json"


def _read(path: epath.Path) -> Mapping[str, object] | None:
    """The published scores at `path`, read once; None where there are none, gone since they were listed."""
    text = None
    with contextlib.suppress(FileNotFoundError):
        text = path.read_text()
    return None if text is None else record(json.loads(text), SCORES)


def published_for(directory: str, step: int) -> Mapping[str, object] | None:
    """The scores published for `step` in the run at `directory`, its one file read (`_read`); None where none
    are."""
    return _read(_path(directory, step))


def published_beside(checkpoints: Checkpoints, step: int) -> Mapping[str, object] | None:
    """The scores published for `step` beside the run's persistent steps (`published_for`); none read for the
    step a resume chose from the local tier as the persistent one's listing failed, every process alike
    (`Selected.apart`), which resumes as its local save recorded it (row 21743: the read of the tier its
    storage failed ended the local resume row 21711 made)."""
    return None if step == checkpoints._apart else published_for(checkpoints.directory, step)


def published_records(checkpoints: Checkpoints, steps: Iterable[int], *, opened: bool = True
                      ) -> dict[int, tuple[dict, dict]]:
    """The metrics and custom metadata of each of `steps` that has committed, as its save recorded them
    (`Checkpoints._committed`, read where it is not yet, through the store, or, not `opened`, through the one
    open, else none, `Checkpoints.kept`), with the scores published for that save merged in (`merged`), as
    they stand now: read afresh at each call, so a reader open when another checkpointer published them reads
    them."""
    root = epath.Path(checkpoints.directory) / SCORES
    late = {int(path.stem): _read(path) for path in (root.glob("*.json") if root.exists() else ())
            if path.stem.isdigit()}
    records = {}
    for step in steps:
        if checkpoints._known(step) is None and checkpoints._complete(step):
            checkpoints._cache_step(step, checkpoints._open() if opened else checkpoints._manager)
        if (saved := checkpoints._committed.get(step)) is not None:
            records[step] = merged(saved.metrics, saved.custom, late.get(step))
    return records


def published_scores(checkpoints: Checkpoints, step: int, metrics: Mapping[str, float],
                     rankings: Sequence[Ranking], control: Mapping[str, object] | None = None) -> None:
    """`Checkpoints.scored`: `metrics` with the scores of the `rankings` that score them, their rules
    held for the run's retention (`Checkpoints._ranked`), and the run's `control` as their evaluation left
    it (its stop rule's count), naming the committed save they score, written by
    process 0 once `step`'s save has landed, agreed by every process; then the run's retention decided
    again with them (`_RankedSteps.plan`, over the steps Orbax retained) and the run cut to it, the
    step no longer held whole for them (`Checkpoints.save`'s `provisional`). With no
    `metrics`, the step's provisional hold alone ends, where it is held so."""
    from dew.checkpoints import _RankedSteps

    provisional = checkpoints._provisional == step
    if not metrics and not provisional:
        return
    landed(checkpoints)
    skipped = step in checkpoints._lacking
    if metrics and not skipped:
        def prepared() -> dict:
            # Each process's read of the step's record and its check of the scores, changing nothing.
            persistent = checkpoints._open()
            if step not in checkpoints._committed:
                checkpoints._cache_step(step, persistent)
            scores = dict(metrics)
            rules = checkpoints._ranked(rankings, scores, held=False)
            return {"metrics": scores, "rankings": rules, "primary": next(iter(rules), None),
                    "save": checkpoints._committed[step].custom.get("save"),
                    **({} if control is None else {"control": dict(control)})}

        def written(late: dict) -> None:
            if jax.process_index() == 0:
                path = _path(checkpoints.directory, step)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_atomically(path, json.dumps(late, sort_keys=True))

        # Prepared on every process in one agreement, published by process 0 in a second once all have, and
        # its rankings held for the run's retention once that has passed on every one, so a read one process
        # fails publishes nothing and changes no process's state (the review of row 21655's fix: process 0
        # published scores its peer failed to read for). One its storage fails anywhere is said, the step's
        # scores unpublished and the run going on; a refusal of the scores (a ranking turned) is raised on
        # every process.
        try:
            late = agreed("a late score prepared", prepared)
            agreed("published scores", lambda: written(late))
        except Exception as failed:
            maintained(checkpoints, "a late score's publication", failed, seam=False)
        else:
            checkpoints._ranked(rankings, dict(metrics))
    if provisional:
        checkpoints._provisional = None
    if skipped:
        return

    def planned() -> tuple:
        checkpoints._program = False  # Set while the run's own retention predicate runs (`Keep.where`).
        # Orbax's callback included candidates it has since evicted. After a
        # reopen, take the commit times from the same step metadata Orbax reads.
        active = set(checkpoints._open().all_steps())
        inventory = checkpoints._planned
        if inventory is None:
            stored = ocp.step.standard_name_format().find_all(checkpoints.directory)
            inventory = ([Retained(save.step, None, save.commit_timestamp) for save in stored
                          if save.step in active], preservation.PreservationContext())
        candidates, context = inventory
        kept = [save for save in candidates if save.step in active]
        newest = max((save.step for save in kept), default=None)
        return inventory, None if newest is None else (newest, _RankedSteps(checkpoints).plan(kept, context))

    # Inventoried and planned on every process in one agreement, installed only once it has passed on every
    # one: whatever ends it anywhere, a failure or an interrupt, leaves every process the plan it held, so
    # none goes on to its wait, or to the cut a plan asks (`Checkpoints._project`), apart from its peers. A
    # failure its storage made is said, the retention decided again at the next save; the program's own
    # predicate's, whatever it raised, ends the run on every process (the review of row 21655's fix: a
    # predicate, a read or an interrupt on one rank left its peers at the wait, or at a cut the failed rank
    # never came to).
    try:
        checkpoints._planned, checkpoints._plan = agreed("the run's retention planned anew", planned)
    except Exception as failed:
        maintained(checkpoints, "the run's retention planned with its late scores", failed, seam=False,
                   program=checkpoints._program)
    checkpoints._metadata = None
    checkpoints.wait()


def swept(checkpoints: Checkpoints, steps: set[int]) -> None:
    """Drop the published scores of each step the run keeps no longer (`steps`, those it holds), and of
    a save of a committed step that is not its committed one (`Checkpoints._custom`, cached or not), as
    process 0 cuts the run's steps (`Checkpoints._project`)."""
    root = epath.Path(checkpoints.directory) / SCORES
    for path in root.glob("*.json") if root.exists() else ():
        step = int(path.stem) if path.stem.isdigit() else None
        if step in steps:
            scores = _read(path) if checkpoints._complete(step) else None
            if scores is None or scores.get("save") == checkpoints._custom(step).get("save"):
                continue
        path.unlink(missing_ok=True)


def merged(metrics: Mapping[str, float], custom: Mapping[str, object],
           scores: Mapping[str, object] | None) -> tuple[dict, dict]:
    """A step's metrics and custom metadata as its save recorded them, with the scores published for that
    save after it (`scores`; none of another save of its step): their metrics beside its own, their
    rankings' rules beside its own, the first of them its primary ranking where its save named none, and the
    control updated by their evaluation. The step's progress always belongs to the saved state."""
    if scores is None or custom.get("save") is None or scores.get("save") != custom.get("save"):
        return dict(metrics), dict(custom)
    rankings = {**record(custom.get("rankings") or {}, "rankings"), **record(scores["rankings"], "rankings")}
    merged = {**custom, "rankings": rankings, "primary": custom.get("primary") or scores.get("primary")}
    if "control" in scores:
        updates = record(scores["control"], "evaluation control")
        merged["control"] = {**record(custom.get("control", {}), "checkpoint control"),
                             **{k: v for k, v in updates.items() if k not in PROGRESS_FIELDS}}
    return {**metrics, **record(scores["metrics"], "metrics")}, merged
