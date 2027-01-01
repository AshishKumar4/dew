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

from dew._coordination import agreed, agreed_from_process_zero
from dew._files import write_atomically
from dew._interrupts import interrupts_let
from dew._records import JSON, duration, integer, json_value, record, strings
from dew.checkpoints._payloads import _NEEDS, MODEL, PROFILES, RESUME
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
    step a resume chose from the local tier as the persistent one's listing failed, every process alike, while
    that choice stands (`Selected.apart`, `_step_records.chose`), which resumes as its local save recorded it
    (row 21743: the read of the tier its storage failed ended the local resume row 21711 made; row 21785: the
    step's scores published past it were never read again)."""
    return None if checkpoints.apart(step) else published_for(checkpoints.directory, step)


def published_records(checkpoints: Checkpoints, steps: Iterable[int], store: ocp.CheckpointManager | None
                      ) -> dict[int, tuple[dict, dict]]:
    """The metrics and custom metadata of each of `steps` that has committed, as its save recorded them
    (`Checkpoints._committed`, read where it is not yet, through `store`, or, none, off the step's own
    record, `Checkpoints._cache_step`), with the scores published for that save merged in (`merged`), as they
    stand now: read afresh at each call, so a reader open when another checkpointer published them reads
    them."""
    root = epath.Path(checkpoints.directory) / SCORES
    late = {int(path.stem): _read(path) for path in (root.glob("*.json") if root.exists() else ())
            if path.stem.isdigit()}
    records = {}
    for step in steps:
        if checkpoints._known(step) is None and checkpoints._complete(step):
            checkpoints._cache_step(step, store)
        if (saved := checkpoints._committed.get(step)) is not None:
            records[step] = merged(saved.metrics, saved.custom, late.get(step))
    return records


class RankedSteps(preservation.PreservationPolicy):
    """Plan the readers of each save (the run's retention, by its `Keep` and the scores its saves and their
    late evaluations published). Orbax retains the steps and `Checkpoints._project` keeps the items they
    read."""

    def __init__(self, checkpoints):
        self.checkpoints = checkpoints

    def should_preserve(self, checkpoints: Sequence[preservation.PolicyCheckpointInfo], *,
                        context: preservation.PreservationContext) -> Sequence[bool]:
        # Process 0's plan, which every process's store takes before any goes on to Orbax's meeting past
        # this callback, which runs once the save's write is under way: one its storage fails is said, every
        # step kept whole for now and the retention decided again at the next save, the save going on; the
        # predicate's own failure (`_program`) raised on every process (`maintained`; row 21781: one
        # process's failed read left its peers at that meeting; row 21786: a transport's failure in it ended
        # the run; row 21816: each process planned by its own view of the scores, and a stale one dropped a
        # step its peers kept). A step process 0's store does not list is kept whole.
        owner = self.checkpoints
        try:
            told = agreed_from_process_zero("the run's retention planned", lambda: _plan_written(
                self.plan(checkpoints, context, owner._manager)))
        except Exception as failed:
            maintained(owner, "the run's retention planned as it saves", failed, program=owner._program)
            owner._plan = None
            return [True] * len(checkpoints)
        held = _plan_read(told)
        owner._plan = (max(checkpoint.step for checkpoint in checkpoints), held) if held else None
        deleting = owner._deleting
        # Orbax deletes a step no reader keeps once this save lands (its `_finalize`): one the last cut's
        # deletion is still in waits for it to end first, any other leaves it running. Orbax asks after
        # it dispatches the save's write, so what the deletion failed on waits for the run's next join.
        deletion, cut = (None, frozenset()) if deleting is None else deleting
        kept = [checkpoint.step not in held or bool(held[checkpoint.step]) for checkpoint in checkpoints]
        if deletion is not None and any(not holds and checkpoint.step in cut
                                        for checkpoint, holds in zip(checkpoints, kept, strict=True)):
            interrupts_let(deletion.ended.wait)
        owner._planned = checkpoints, context
        return kept

    def plan(self, checkpoints: Sequence[preservation.PolicyCheckpointInfo],
             context: preservation.PreservationContext, store: ocp.CheckpointManager | None
             ) -> dict[int, frozenset[str]]:
        """Plan each step's items using the same scores for rankings and predicates, read through `store`,
        setting nothing: the caller installs it (`_plan`) once every process has it
        (`dew.checkpoints._published`)."""
        from dew.checkpoints import _kept  # Which builds this module's own plan.

        owner, keep = self.checkpoints, self.checkpoints.keep
        records = published_records(owner, [checkpoint.step for checkpoint in checkpoints], store)

        def custom(step: int) -> dict:
            return records[step][1] if step in records else owner._custom(step)

        # What a deletion cut short left of a step (`stands`) serves no reader: planned no items, it goes with
        # the steps this save's retention deletes.
        left: dict[int, frozenset[str]] = {checkpoint.step: frozenset() for checkpoint in checkpoints
                                           if owner._known(checkpoint.step) is None}
        checkpoints = [Retained(checkpoint.step, records[checkpoint.step][0], checkpoint.time)
                       if checkpoint.step in records else checkpoint for checkpoint in checkpoints
                       if checkpoint.step not in left]
        ordered = sorted(checkpoints, key=lambda checkpoint: checkpoint.step)
        roles: dict[int, set[str]] = {checkpoint.step: set() for checkpoint in ordered}

        def chosen(steps, policy, role):
            for checkpoint, kept in zip(steps, policy.should_preserve(steps, context=context), strict=True):
                if kept:
                    roles[checkpoint.step].add(role)

        kept_whole = MODEL if keep.weights_only else RESUME
        available = {step: owner._roles_held(step) for step in roles}
        if keep.latest:
            for role in (RESUME, MODEL):
                held_by = [checkpoint for checkpoint in ordered if role in available[checkpoint.step]]
                chosen(held_by, preservation.LatestN(n=keep.latest), role)
        if keep.every:
            chosen(ordered, preservation.EveryNSteps(interval_steps=keep.every), kept_whole)
        ranks = {key for checkpoint in checkpoints for key in checkpoint.metrics or {}
                 if key.startswith('checkpoint/rank/')}
        for rank in ranks:
            name = rank.removeprefix('checkpoint/rank/')
            scored = sorted(
                (checkpoint for checkpoint in checkpoints
                 if rank in (checkpoint.metrics or {})
                 and owner._rank_active((custom(checkpoint.step).get('rankings') or {}).get(name))),
                key=lambda checkpoint: -checkpoint.step,
            )
            if not scored:
                continue
            best = preservation.BestN(
                get_metric_fn=lambda metrics, rank=rank: metrics[rank], reverse=True,
                n=owner._rank_limits.get(name, 1))
            for checkpoint, kept in zip(scored, best.should_preserve(scored, context=context), strict=True):
                if kept:
                    rule = (custom(checkpoint.step).get('rankings') or {}).get(name) or {}
                    roles[checkpoint.step].add(MODEL if rule.get('weights_only') else RESUME)
        previous = None
        interval = duration(keep.interval) if isinstance(keep.interval, str) else keep.interval
        # Orbax's EveryNSeconds takes whole seconds; Keep.interval is a timedelta, kept exact here.
        for checkpoint in ordered:
            if interval and (previous is None or checkpoint.time - previous >= interval):
                roles[checkpoint.step].add(kept_whole)
                previous = checkpoint.time
            if keep.where:
                # The program's own predicate: whatever it raises is its, never storage's (`_room.attempted`).
                owner._program = True
                try:
                    selected = keep.where(_kept(checkpoint.step, checkpoint.metrics or {},
                                                custom(checkpoint.step), owner._payloads(checkpoint.step)))
                except KeyError:
                    selected = False
                owner._program = False
                if selected:
                    roles[checkpoint.step].add(kept_whole)
            if checkpoint.step in owner._profile_snapshots:
                roles[checkpoint.step].add(PROFILES)
            if checkpoint.step == owner._provisional:
                roles[checkpoint.step].add(RESUME)
        return {**left, **{step: frozenset().union(*(_NEEDS[role] for role in held)) & available[step]
                           for step, held in roles.items()}}


def published_scores(checkpoints: Checkpoints, step: int, metrics: Mapping[str, float],
                     rankings: Sequence[Ranking], control: Mapping[str, object] | None = None) -> None:
    """`Checkpoints.scored`: `metrics` with the scores of the `rankings` that score them, their rules
    held for the run's retention (`Checkpoints._ranked`), and the run's `control` as their evaluation left
    it (its stop rule's count), naming the committed save they score, written by
    process 0 once `step`'s save has landed, agreed by every process; then the run's retention decided
    again with them (`RankedSteps.plan`, over the steps Orbax retained) and the run cut to it, the
    step no longer held whole for them (`Checkpoints.save`'s `provisional`). With no
    `metrics`, the step's provisional hold alone ends, where it is held so."""
    provisional = checkpoints._provisional == step
    if not metrics and not provisional:
        return
    landed(checkpoints)
    skipped = step in checkpoints._lacking
    if metrics and not skipped:
        scores = dict(metrics)

        def prepared() -> dict:
            # Each process's read of the step's record through the store opened, changing nothing.
            if step not in checkpoints._committed:
                checkpoints._cache_step(step, checkpoints._manager)
            return {"save": checkpoints._committed[step].custom.get("save")}

        def checked(read: dict) -> dict:
            # The scores' check against the directions the store holds, the program's own: a ranking turned
            # refused on every process before anything is published (row 21780: checked before the store
            # opened, a turned ranking was published, then refused).
            rules = checkpoints._ranked(rankings, scores, held=False)
            return {"metrics": scores, "rankings": rules, "primary": next(iter(rules), None), **read,
                    **({} if control is None else {"control": dict(control)})}

        def written(late: dict) -> None:
            if jax.process_index() == 0:
                path = _path(checkpoints.directory, step)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_atomically(path, json.dumps(late, sort_keys=True))

        # Prepared on every process in one agreement, published by process 0 in a second once all have, and
        # its rankings held for the run's retention once that has passed on every one, so a read one process
        # fails publishes nothing and changes no process's state (the review of row 21655's fix: process 0
        # published scores its peer failed to read for). Its reads and its write are storage's alone, its
        # store reopened, a bucket's transport among it: one failing anywhere is said, the step's scores
        # unpublished and the run going on (row 21747: a transport's failure, no `OSError`, ended the run).
        # The store opened first, the run's rankings' directions with it, in its own agreements (row 21817:
        # opened within this one, one process's failed read left its peers at Orbax's own meeting).
        try:
            checkpoints._open()
            read = agreed("a late score prepared", prepared)
        except Exception as failed:
            maintained(checkpoints, "a late score's publication", failed)
        else:
            late = agreed("a late score's rankings", lambda: checked(read))
            try:
                agreed("published scores", lambda: written(late))
            except Exception as failed:
                maintained(checkpoints, "a late score's publication", failed)
            else:
                checkpoints._ranked(rankings, dict(metrics))
    if provisional:
        checkpoints._provisional = None
    if skipped:
        return

    inventories: list[tuple] = []

    def planned() -> JSON:
        checkpoints._program = False  # Set while the run's own retention predicate runs (`Keep.where`).
        # Orbax's callback included candidates it has since evicted. After a
        # reopen, take the commit times from the same step metadata Orbax reads.
        store = checkpoints._open()  # Open already, on every process, before the plan's agreement.
        active = set(store.all_steps())
        inventory = checkpoints._planned
        if inventory is None:
            stored = ocp.step.standard_name_format().find_all(checkpoints.directory)
            inventory = ([Retained(save.step, None, save.commit_timestamp) for save in stored
                          if save.step in active], preservation.PreservationContext())
        candidates, context = inventory
        kept = [save for save in candidates if save.step in active]
        newest = max((save.step for save in kept), default=None)
        inventories.append(inventory)
        plan = None if newest is None else RankedSteps(checkpoints).plan(kept, context, store)
        return None if plan is None else {"newest": newest, "plan": _plan_written(plan)}

    # Inventoried and planned by process 0, every process told its plan in one agreement, installed only once
    # it has passed on every one: whatever ends it anywhere, a failure or an interrupt, leaves every process
    # the plan it held, so none goes on to its wait, or to the cut a plan asks (`Checkpoints._project`),
    # apart from its peers. A failure its storage made is said, the retention decided again at the next
    # save; the program's own predicate's, whatever it raised, ends the run on every process (the review of
    # row 21655's fix: a predicate, a read or an interrupt on one rank left its peers at the wait, or at a
    # cut the failed rank never came to; row 21816: each process planned by its own view of the scores).
    try:
        checkpoints._open()
        told = agreed_from_process_zero("the run's retention planned anew", planned)
    except Exception as failed:
        maintained(checkpoints, "the run's retention planned with its late scores", failed,
                   program=checkpoints._program)
    else:
        checkpoints._planned = inventories[0] if inventories else checkpoints._planned
        planned_at = None if told is None else record(told, "a late score's retention plan")
        checkpoints._plan = None if planned_at is None else (
            integer(planned_at["newest"], "a plan's newest step"),
            _plan_read(json_value(planned_at["plan"], "a late score's retention plan")))
    checkpoints._metadata = None
    checkpoints.wait()


def _plan_written(plan: Mapping[int, frozenset[str]]) -> dict[str, JSON]:
    """A retention plan (`RankedSteps.plan`: each step's items kept) as one process tells it the others."""
    return {str(step): [*sorted(kept)] for step, kept in plan.items()}


def _plan_read(told: JSON) -> dict[int, frozenset[str]]:
    """A retention plan as told (`_plan_written`)."""
    return {int(step): frozenset(strings(kept, "a step's kept items"))
            for step, kept in record(told, "a retention plan").items()}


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
