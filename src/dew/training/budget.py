"""How long a run trains and what ends it early: its one budget, in steps, epochs, examples or tokens
(`Horizon`, `run_steps`), the stop policies `Trainer.fit` takes beside it (`Plateau`, `Pause`), and
its cadences resolved against it (`pass_point`, `every_step`)."""

from __future__ import annotations

import dataclasses
import datetime
import logging
import math
import types
from collections.abc import Iterable
from typing import Annotated, Literal

import tyro

from dew._records import JSON, is_share, recorded_duration, share
from dew.data.dataset import Loader
from dew.data.staging import Stage
from dew.objectives.base import Metric, TrainingScalar
from dew.scores import Summary
from dew.training.cadence import AtSteps, Cadence, Counted, PassEnds, parse_step_list

_log = logging.getLogger(__name__)

EPOCH = "epoch"
"""A validation or checkpoint cadence at each pass's end, which a run whose data counts no pass refuses."""

PASSES = "passes"
"""The default validation and checkpoint cadence of a configured run: at each pass's end where the run counts
its data's passes (as `epoch`), otherwise once, at the run's end (`pass_point`), which records and logs what
it became (docs/design/training.md, cadences)."""

EVAL_AT_CHECKPOINT = "checkpoint"
"""The validation cadence that scores at each checkpoint (`run.checkpoint_due`, row 18907)."""

_AT_END = "100%"
"""What `PASSES` resolves to where the data counts no pass: the run's end, a share of its planned length."""


@dataclasses.dataclass(frozen=True)
class Horizon:
    """How long a run trains, named once (row 5725): `steps`; `epochs`, passes over its data; `tokens`, the
    targets its loss scores across every microbatch, a resume's before it among them, counted without
    padding as committed updates trained on them (`train/committed_tokens`), the final microbatch crossing
    it; or `examples`, the data's first source examples, each read once with every row it makes, counted
    before they are packed and before an objective makes several rows of one (a decision layout's row a
    question). Unnamed, the run is as long as its data, or a schedule's last stage ends it at its tokens
    (`budget_tokens`), as it bounds a run of any length beside it. A token-only run needs a constant
    learning rate or a schedule with its own step horizon. `max_tokens` caps a run of steps, epochs or
    examples at tokens counted as `tokens` counts them, the first of the two reached ending it."""

    steps: int | None = None
    epochs: int | None = None
    tokens: int | None = None
    examples: int | None = None
    max_tokens: int | None = None

    def __post_init__(self):
        if len(self.named()) > 1:
            raise ValueError(f"{' and '.join(self.named())} each name the run length; set one")
        if self.tokens is not None and self.max_tokens is not None:
            raise ValueError("a run of tokens is capped at them; max_tokens caps a run of another length")
        if self.max_tokens is not None and not self.named():
            raise ValueError("max_tokens caps a run of steps, epochs or examples, which it names none of: "
                             "name one, or tokens for a run as long as its tokens")
        for name in (*self.named(), "max_tokens"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"a run's {name} is a count, not {value}")

    def named(self) -> tuple[str, ...]:
        """The length it names, its one field of steps, epochs, tokens and examples set, none where it
        names none."""
        return tuple(name for name in ("steps", "epochs", "tokens", "examples")
                     if getattr(self, name) is not None)

    @property
    def token_cap(self) -> int | None:
        """The tokens the run stops at: its length in tokens, or its cap beside another length."""
        return self.tokens if self.tokens is not None else self.max_tokens


def run_steps(loader: Loader, horizon: Horizon, accumulation: int, tokens: int | None) -> int | None:
    """The microsteps a run takes over `loader`, the one policy for a fit's and a config's run length:
    `horizon`'s steps, its epochs of it, whose ramp stages begin where updates do, as the stream cuts them,
    or the steps that read the examples it is bounded to (`Loader.example_steps`), a read with no record
    count bounded to its epochs' source examples among them, or None where `tokens` alone bounds it.
    Refuses a run with no length, and epochs of a stream with no count of either. `tokens` is the run's
    token budget (`budget_tokens`), which a schedule's data bounds beside a length named otherwise."""
    steps, epochs, examples = horizon.steps, horizon.epochs, horizon.examples
    if tokens is None and not horizon.named():
        raise ValueError("the run length is steps, epochs, examples or tokens; set one")
    if examples is not None:
        return loader.example_steps(examples, accumulation)
    if epochs is None:
        return steps
    if loader.records is None and loader.epochs is not None and loader.examples is not None:
        # A read with no record count, bounded to `examples`, its passes over its source examples (`fitted`).
        if loader.epochs != epochs:
            raise ValueError(f"this data was compiled for a run of {loader.epochs} epochs, bounded to its "
                             f"{loader.examples} examples, and the run asks for {epochs}: give the run the "
                             f"epochs its data was compiled for, or pass the chain itself")
        return loader.example_steps(loader.examples, accumulation)
    return loader.epoch_steps(epochs, accumulation)


def budget_tokens(loader: Loader, tokens: int | None) -> int | None:
    """The run's token budget: `tokens`, or where a schedule's last stage ends the data at its tokens
    (`dew.data.phases` on `Tokens`), the first reached; what a fit's and a config's run length read."""
    last = None if loader.token_ends is None else loader.token_ends[-1]
    return last if tokens is None else tokens if last is None else min(tokens, last)


def run_tokens(loader: Loader, tokens: int | None, *, counts_tokens: bool) -> int | None:
    """The run's token budget (`budget_tokens`), refused where the objective counts no tokens."""
    if (tokens is not None or loader.token_ends is not None) and not counts_tokens:
        raise ValueError("tokens= and a schedule's stages need an objective that counts real tokens")
    return budget_tokens(loader, tokens)


@dataclasses.dataclass(frozen=True)
class Plateau:
    """Stops training after `evals` eligible evaluations without an improvement larger than `min_delta`. A
    `Summary` is eligible at the evaluations that form it, those that scored every split it weighs. The
    metric is the object fit scores, or its recorded name, as `Best` takes one (`val/loss`)."""
    # A command line names the metric (`--trainer.stop.metric val/loss`).
    metric: Annotated[Metric | TrainingScalar | Summary | types.MethodType | str,
                      tyro.conf.arg(constructor=str)]
    evals: int = 5
    min_delta: float = 0.0
    mode: Literal['min', 'max'] | None = None
    split: str | None = None

    def __post_init__(self):
        if self.evals < 1 or self.min_delta < 0 or not math.isfinite(self.min_delta):
            raise ValueError("Plateau needs evals >= 1 and min_delta >= 0")


def reads_passes(cadences: Iterable[Cadence | str | datetime.timedelta | None]) -> bool:
    """Whether one of a run's `cadences`, its evaluations', its checkpoints' or a split's, falls at a pass of
    its data (`EPOCH`, `PASSES`), which a run bounded otherwise than in epochs or examples then counts
    (`dew.data.compile`'s `count_passes`); a run whose cadences read none compiles its data without them."""
    return any(isinstance(every, str) and every in (EPOCH, PASSES) for every in cadences)


def _pass_ends(loader: Loader, accumulation: int) -> int | PassEnds:
    """A pass of `loader`, which counts its records, in steps, whole updates of `accumulation` each: one
    count where every pass takes as many, else where each ends (`PassEnds`)."""
    length, records = loader.epoch_steps(window=accumulation), loader.records
    assert records is not None, "a read counting its passes in steps counts its records"
    if not loader.carries:
        # Each pass ends with its own last batch, whole or filled, so it holds whole batches.
        records = dataclasses.replace(loader, ramp=None).epoch_steps() * loader.batch
    if loader.phases or (loader.ramp is None and not records % loader.batch):
        return length
    stages = (Stage(loader.batch, 0),) if loader.ramp is None else loader.ramp.stages(loader.batch,
                                                                                     accumulation)
    return PassEnds(records, stages, loader.tail)


def pass_point[Every: Cadence | str | datetime.timedelta](value: Every, loader: Loader, accumulation: int, *,
                      name: str) -> Every | int | str | Counted | PassEnds:
    """`value`, a cadence, with a pass of `loader` as the run counts it: the steps of one, whole updates of
    `accumulation` each, or each pass's end where they take unlike steps (`PassEnds`), or the source examples
    one holds where its read has no record count and states them (`Loader.pass_examples`). Where the run
    counts none, `PASSES` is the run's end, which is logged, and `EPOCH` is refused by `name`. Any other
    cadence is as given."""
    if not reads_passes((value,)):
        return value
    if loader.steps_per_epoch is not None:
        return _pass_ends(loader, accumulation)
    if loader.pass_examples:
        return Counted(loader.pass_examples, "examples")
    if value == PASSES:
        _log.info("%s passes: the run counts none of its data's passes (its read has no record count "
                  "and states no pass of its source examples), so it runs at the run's end (%s)", name,
                  _AT_END)
        return _AT_END
    raise ValueError(f"{name} epoch needs a dataset with a record count; this one streams without one, so "
                     "give the interval in steps or None")


def every_step(value: Cadence | str, steps: int | None, tokens: int | None, accumulation: int, *,
               name: str, examples: int | None = None) -> Cadence:
    """`value`, a cadence of steps, an explicit list of them (`parse_step_list`) or a share of the run such
    as `5%`, resolved once against the run's planned length (`every_point`). A list's steps are the run's
    committed updates or its steps (`AtSteps`), a list stating neither refused by `name` (`AtSteps.counted`).
    """
    if isinstance(value, AtSteps):
        value.counted(name)
    if not isinstance(value, str):
        return value
    if (explicit := parse_step_list(value)) is not None:
        return explicit
    return every_point(value, steps, tokens, accumulation, name=name, examples=examples)


def every_point(value: int | Counted | str, steps: int | None, tokens: int | None, accumulation: int, *,
                name: str, examples: int | None = None) -> int | Counted:
    """`value`, one point of the run in steps or a share of it such as `5%` (`dew._records.share`), resolved
    once against the run's planned length: a share of `steps` microsteps, `accumulation` an update, the
    whole updates nearest it and at least one; of a token budget alone, that many committed tokens
    (`Counted`); of a run bounded to `examples` no pass counts steps ahead of, that many consumed examples.
    A share of a run with no planned length is refused by `name`."""
    if not isinstance(value, str):
        return value
    if not is_share(value):
        raise ValueError(f"{name}={value!r} is no cadence: give steps or a share of the run, such as 5%")
    fraction = share(value)
    if steps is not None:
        return max(1, round(fraction * (steps // accumulation))) * accumulation
    if tokens is not None:
        return Counted(max(1, math.ceil(fraction * tokens)), "tokens")
    if examples is not None:
        return Counted(max(1, math.ceil(fraction * examples)), "examples")
    raise ValueError(f"{name}={value!r} is a share of the run, which has no planned length: give it "
                     "steps=, epochs=, examples= or tokens=")


def recorded(cadence: Cadence | str | datetime.timedelta) -> JSON:
    """`cadence` as a run's plan records it: its steps, explicit step list on its clock (committed updates or
    steps, `AtSteps.clock`, row 19485), committed tokens, the records each pass holds or duration."""
    if isinstance(cadence, AtSteps):
        return {cadence.counted("a step list"): list(cadence.steps)}
    if isinstance(cadence, Counted):
        return {cadence.clock: cadence.every}
    if isinstance(cadence, PassEnds):
        return {"pass_records": cadence.records}
    if isinstance(cadence, datetime.timedelta):
        return recorded_duration(cadence)
    return cadence


@dataclasses.dataclass(frozen=True)
class Pause:
    """Ends the run once it has trained `fraction` of its budget, its state and data position
    written in full, so a run resumed from that checkpoint trains on as one that never paused: the
    budget still sizes the learning-rate schedule. A budget of steps, epochs or examples pauses at
    the whole update nearest the fraction, a token budget at the first update whose tokens reach
    it, and with both the first reached. Resume without it, or with a later fraction, to go on;
    with the same one the run is already where it pauses, so nothing trains. A run bounded in examples
    that counts no steps ahead pauses at the first step whose batch brings its consumed examples to the
    fraction. A fraction at the budget's end (1.0, or one that rounds to its last update) is the run's own
    end, where it completes as it would unpaused."""
    fraction: float

    def __post_init__(self):
        if not 0 < self.fraction <= 1:
            raise ValueError(f"Pause needs a fraction of the budget in (0, 1], got {self.fraction}")

    def at(self, steps: int | None, tokens: int | None, accumulation: int, examples: int | None = None
           ) -> tuple[int | None, int | None, int | None]:
        """The step, the real tokens and the consumed examples a run of `steps` microsteps,
        `accumulation` an update, of `tokens` and, where no pass counts its steps ahead, bounded to
        `examples`, pauses at, each None where that budget is not set or the fraction reaches its end,
        where the run ends anyway (all None: it completes unpaused). Refuses a pause before the first
        update."""
        if self.fraction == 1:
            return None, None, None
        updates = None if steps is None else steps // accumulation
        step = None if updates is None else round(self.fraction * updates) * accumulation
        if step == 0:
            raise ValueError(f"Pause({self.fraction}) of {steps} steps falls before the first update; "
                             "pause at a fraction that reaches one")
        real = None if tokens is None else math.ceil(self.fraction * tokens)
        consumed = None if examples is None or steps is not None else math.ceil(self.fraction * examples)
        end = None if updates is None else updates * accumulation
        return _short(step, end), _short(real, tokens), _short(consumed, examples)


def _short(at: int | None, end: int | None) -> int | None:
    """`at`, where it falls short of its budget's `end`; None where it reaches it or either is unset."""
    return None if at is None or end is None or at >= end else at


__all__ = [
    "Horizon",
    "Pause",
    "Plateau",
    "every_step",
    "recorded",
    "run_steps",
    "run_tokens",
]
