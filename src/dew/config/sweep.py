"""Hyperparameter search that trains each trial through the ordinary training path.

`RunConfig.sweep` overrides fields of a config through its record, passes
each trial to the recipe's train function, and records the score that
function returns. Each trial is written to a JSON ledger before it is
reported, so an interrupted sweep resumes at the trial it stopped on and
does not retrain the finished ones. `RandomSearch` and `GridSearch` need
only numpy. `OptunaSearch` gives Optuna's sampler the trials in the ledger
and asks it for the next point; it needs `dewml[hpo]`.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import math
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, Self

import numpy as np

from dew._files import write_atomically
from dew._records import JSON
from dew._stated import Unestablished, config_key
from dew.telemetry.records import TrialFinished, tracker_json

_log = logging.getLogger(__name__)

type Choice = None | bool | int | float | str
"""One candidate value for a swept field, of a type both JSON and Optuna can hold."""

type Space = Mapping[str, Sequence[Choice]]
"""A mapping from dotted paths in a run record to the values a trial draws from there."""

type Point = dict[str, Choice]


class Search(Protocol):
    """Chooses the next point in a space, given the trials already finished."""

    def __call__(self, space: Space, finished: Sequence[TrialFinished]) -> Point: ...


@dataclasses.dataclass(frozen=True)
class RandomSearch(Search):
    """Draws one value per field independently, reproducibly from `seed` and the trial's number."""

    seed: int = 0

    def __call__(self, space: Space, finished: Sequence[TrialFinished]) -> Point:
        rng = np.random.default_rng([self.seed, len(finished)])
        return {path: values[int(rng.integers(len(values)))] for path, values in space.items()}


@dataclasses.dataclass(frozen=True)
class GridSearch(Search):
    """Walks the space's cartesian product in order. Asking for more trials
    than the grid has points raises `ValueError`."""

    def __call__(self, space: Space, finished: Sequence[TrialFinished]) -> Point:
        size = math.prod(len(values) for values in space.values())
        if len(finished) >= size:
            raise ValueError(f'the grid holds {size} points and trial '
                             f'{len(finished)} was asked for; lower the budget')
        # The product's point at the trial's place, its last field varying fastest, as
        # `itertools.product` orders it, without building the points before it.
        point, place = {}, len(finished)
        for path, values in reversed(list(space.items())):
            place, chosen = divmod(place, len(values))
            point[path] = values[chosen]
        return {path: point[path] for path in space}


@dataclasses.dataclass(frozen=True)
class OptunaSearch(Search):
    """Asks Optuna's TPE sampler for the next point in the space.

    Each call builds a new study from the finished trials, its sampler seeded
    with `seed` and the trial's number, as `RandomSearch` draws, so a resumed
    sweep asks from the same trials as a sweep that never stopped, and each
    trial draws apart: TPE draws its first trials at random, and a study's
    finished trials are added to it without drawing, so one seed would give
    every such trial the same point.
    """

    seed: int = 0

    def __call__(self, space: Space, finished: Sequence[TrialFinished]) -> Point:
        import optuna

        distributions: dict[str, optuna.distributions.BaseDistribution] = {
            path: optuna.distributions.CategoricalDistribution(list(values))
            for path, values in space.items()}
        seed = int(np.random.SeedSequence([self.seed, len(finished)]).generate_state(1)[0])
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
        for trial in finished:
            study.add_trial(optuna.trial.create_trial(
                params=dict(trial.overrides), distributions=distributions, value=trial.value))
        return dict(study.ask(distributions).params)


def _recorded(space: Space) -> dict[str, list[Choice]]:
    """Return the space as the ledger holds it. JSON has no tuple."""
    return {field: list(values) for field, values in space.items()}


def _form(search):
    """What tells a caller's `search` from another: a function itself, a partial's function and arguments, a
    method's and its receiver's, any other object's class and state (`__getstate__`)."""
    if isinstance(search, functools.partial):
        return _form(search.func), search.args, search.keywords
    if isinstance(search, types.MethodType):
        return search.__func__, _form(search.__self__)
    if isinstance(search, (types.FunctionType, types.BuiltinFunctionType, type)):
        return search
    return type(search), search.__getstate__()


def _searched(search: Search) -> dict[str, JSON]:
    """The search as the ledger names it: one of Dew's own by its class and fields, which a later Dew reads
    alike, and a caller's by its code and everything it holds (`_form`, `dew._stated.config_key`). One
    nothing can state (it holds an open study) is named by the reason why."""
    kind = type(search)
    if kind in (RandomSearch, GridSearch, OptunaSearch):
        return {"class": f"{kind.__module__}:{kind.__qualname__}", "fields": tracker_json(search)}
    try:
        return {"stated": config_key("dew.config.sweep.search.v1", _form(search), "the sweep's search")}
    except Unestablished as reason:
        return {"unstated": str(reason)}


def _alike(mine: JSON, theirs: JSON | Space) -> bool:
    """Whether two records are one JSON text, mappings in any order: a `True` is no 1 there, nor a 1 a 1.0,
    which compare equal here and train apart."""
    return json.dumps(mine, sort_keys=True) == json.dumps(theirs, sort_keys=True)


@dataclasses.dataclass(frozen=True)
class Ledger:
    """A sweep's record at `path`: the `space` it searches, its fields in the order its trials were drawn in,
    how it searches it, and the trials finished."""

    path: Path
    space: Space
    search: dict[str, JSON]
    trials: tuple[TrialFinished, ...] = ()

    @classmethod
    def opened(cls, path: Path, space: Space, search: Search) -> Self:
        """The sweep `path` holds, or a new one over `space` by `search`. A held sweep goes on over the space
        as it started it, in its own order of fields: a grid's point is its place in that order, so another
        order would train one point twice and miss another. One of another space or another search is
        refused, and so is a search nothing could state, which no process can tell from another: a sweep
        by one says as it starts that it does not resume. A ledger written before ledgers named their search
        goes on by the one given, which its next trial records."""
        held = cls(path, _recorded(space), _searched(search))
        ledger = json.loads(path.read_text()) if path.exists() else None
        drawn = None if ledger is None else ledger.get("search")
        unstated = held.search.get("unstated") or (drawn or {}).get("unstated")
        if drawn is None and unstated:
            _log.warning("the sweep %s records cannot be resumed once it stops: %s", path, unstated)
        if ledger is None:
            return held
        if not _alike(ledger["space"], held.space):
            raise ValueError(f"{path} holds a sweep over {sorted(ledger['space'])}, not this space; "
                             "a resumed sweep continues the space it started")
        if drawn is not None and unstated:
            raise ValueError(f"{path} cannot be resumed: whether the search given started it cannot be told "
                             f"({unstated}); a search is known again as a function or a class a module "
                             "defines, holding plain values")
        if drawn is not None and not _alike(drawn, held.search):
            raise ValueError(f"{path} holds a sweep drawn by {drawn}, not by {held.search}; a resumed sweep "
                             "continues the search it started")
        return dataclasses.replace(held, space=ledger["space"],
                                   trials=tuple(TrialFinished.read(row) for row in ledger["trials"]))

    def finished(self, trial: TrialFinished) -> Self:
        """This ledger with `trial`, written whole, so an interrupt cannot leave half of it behind."""
        ledger = dataclasses.replace(self, trials=(*self.trials, trial))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(self.path, json.dumps({
            "space": ledger.space, "search": self.search,
            "trials": [tracker_json(each) for each in ledger.trials]}, indent=2))
        return ledger


__all__ = ["Choice", "GridSearch", "OptunaSearch", "Point", "RandomSearch", "Search", "Space"]
