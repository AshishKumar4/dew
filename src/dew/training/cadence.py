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


@dataclasses.dataclass(frozen=True)
class AtSteps:
    """Explicit step-list evaluation cadence firing on each positive step in `steps` (e.g. `AtSteps((2, 4))`
    or CLI `--trainer.eval-every steps:2,4`)."""

    steps: tuple[int, ...]

    def __post_init__(self):
        normalized = tuple(sorted({int(step) for step in self.steps}))
        if not normalized or normalized[0] < 1:
            raise ValueError(f"AtSteps requires positive step numbers, got {self.steps!r}")
        object.__setattr__(self, "steps", normalized)

    def due(self, step: int) -> bool:
        """Whether `step` is one of the scheduled evaluation steps."""
        return step in self.steps

    def before(self, limit: int | None) -> bool:
        """Whether at least one scheduled step falls strictly before `limit`."""
        return limit is None or self.steps[0] < limit


def parse_step_list(value: str) -> AtSteps | None:
    """Parse `'steps:a,b,...'` into `AtSteps`; returns None when `value` is not a step-list literal."""
    if not value.startswith("steps:"):
        return None
    parts = [part.strip() for part in value[6:].split(",") if part.strip()]
    if not parts or any(not part.isdecimal() or int(part) < 1 for part in parts):
        raise ValueError(f"step list cadence must be positive integers 'steps:a,b,...', got {value!r}")
    return AtSteps(tuple(int(part) for part in parts))


type Cadence = int | Counted | AtSteps | None
"""When something recurs in a run: every that many steps, on a counted clock, at explicit steps, or never."""
