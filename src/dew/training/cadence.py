"""When something recurs in a run: a cadence of steps, or of a counted clock (`Counted`): the committed
tokens, as a share of a run resolves to on a token budget, or the consumed examples, as one resolves to on a
run bounded in examples that counts no steps ahead (`dew.training.budget.every_step`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Literal

type Clock = Literal["tokens", "examples"]
"""A run's counted clocks: its committed updates' real tokens, and the source examples its batches
consumed (`dew.state.TrainState.consumed`)."""


@dataclasses.dataclass(frozen=True)
class Counted:
    """A cadence on one of a run's counted clocks (`clock`): due at each step that brings the count past a
    multiple of `every`."""

    every: int
    clock: Clock = "tokens"

    def due(self, counts: Mapping[str, tuple[int, int]]) -> bool:
        """Whether the step that brought the clock's count from the second of its `counts` to the first
        passed a multiple."""
        now, before = counts[self.clock]
        return now // self.every > before // self.every

    def crossed(self, counts: Mapping[str, tuple[int, int]]) -> bool:
        """Whether the step crossed `every` itself, from before it to at or past it: a point once in the
        run, where a cooldown branches."""
        now, before = counts[self.clock]
        return before < self.every <= now


type StepClock = Literal["updates", "steps"]
"""What an explicit step list counts (`AtSteps.clock`): the run's committed updates (`TrainState.updates`),
or its steps, the batches its loop takes, as a list a Dew before row 19388 wrote (`steps:a,b`) counts them."""


@dataclasses.dataclass(frozen=True)
class AtSteps:
    """An explicit step list (`AtSteps((2, 4))`, `--trainer.eval-every updates:2,4`): due as the run's
    committed updates (`TrainState.updates`) reach each of its `steps`, however many batches an update adds
    up, never on a batch an update has not committed (row 19388); on the `"steps"` clock, as the run's
    steps reach them (`steps:2,4`, row 19461). A `clock` of None is a list an earlier Dew saved without one:
    its run counted its batches (before row 19388) or its committed updates (after it), which differ where a
    batch commits no update (one of no target tokens, a loss scale's rejected step) or an update adds up
    several, and its record says not which, so a run trains on it only once it is stated (`counted`, row
    19531)."""

    steps: tuple[int, ...]
    clock: StepClock | None = "updates"

    def __post_init__(self):
        normalized = tuple(sorted({int(step) for step in self.steps}))
        if not normalized or normalized[0] < 1:
            raise ValueError(f"AtSteps requires positive step numbers, got {self.steps!r}")
        object.__setattr__(self, "steps", normalized)

    def due(self, counts: Mapping[str, tuple[int, int]]) -> bool:
        """Whether the step that brought its clock's count from the second of `counts[clock]` to the first
        reached a listed one."""
        now, before = counts[self.counted("a step list")]
        return any(before < step <= now for step in self.steps)

    def counted(self, name: str) -> StepClock:
        """The clock it counts, `name` (`eval_every`) refused where it states none (an earlier Dew's record):
        never read on a clock its run may not have counted (row 19531)."""
        if self.clock is None:
            listed = ",".join(map(str, self.steps))
            raise ValueError(f"{name} lists steps {listed} without the clock they count, as an earlier Dew "
                             "saved it: its run counted its batches or its committed updates, which a batch "
                             "that commits none (no target tokens, a loss scale's rejected step) or an "
                             "update of several batches sets apart, and its record says not which; state it: "
                             f"updates:{listed} or steps:{listed}")
        return self.clock

    def before(self, limit: int | None) -> bool:
        """Whether a listed count falls before the run's last, `limit` (its planned count on the list's
        clock; none bounds them)."""
        return limit is None or self.steps[0] < limit

    @property
    def literal(self) -> str:
        """The list as a command line writes it, its clock named (`parse_step_list`); one an earlier Dew saved
        without its clock as `unstated:a,b`, which no command line reads."""
        return f"{self.clock or 'unstated'}:{','.join(map(str, self.steps))}"


def parse_step_list(value: str) -> AtSteps | None:
    """Parse `'updates:a,b,...'` into `AtSteps` of committed updates, and `'steps:a,b,...'`, as a Dew before
    row 19388 recorded it, into one of the run's steps (row 19461); returns None when `value` is neither."""
    clocks: tuple[StepClock, ...] = ("updates", "steps")
    for clock in clocks:
        if value.startswith(f"{clock}:"):
            break
    else:
        return None
    parts = [part.strip() for part in value[len(clock) + 1:].split(",") if part.strip()]
    if not parts or any(not part.isdecimal() or int(part) < 1 for part in parts):
        raise ValueError(f"step list cadence must be positive integers '{clock}:a,b,...', got {value!r}")
    return AtSteps(tuple(int(part) for part in parts), clock)


@dataclasses.dataclass(frozen=True)
class PassEnds:
    """The ends of a run's passes over its data where a batch ramp grows its first records' steps, which so
    take more steps a pass than the rest (`dew.training.budget.pass_point`): due at each of the run's steps
    `ends`, the passes the ramp grows in, then every `every` steps past the last of them."""

    ends: tuple[int, ...]
    every: int

    def due(self, step: int) -> bool:
        """Whether a pass ends at the run's step `step`, a resumed run's counted from its start as well."""
        past = step - self.ends[-1]
        return step in self.ends or (past > 0 and past % self.every == 0)


type Cadence = int | Counted | AtSteps | PassEnds | None
"""When something recurs in a run: every that many steps, on a counted clock, at explicit steps, at each
pass's end of a ramped read, or never."""
