"""The price of a form (docs/design/algebra.md §6.5): each term's work in the one cost vocabulary
(`dew._rime.facts.Work`), turned into seconds by a schedule over a GPU target's facts (`GpuTarget`,
their one owner): XLA's fusion for a program (`dew._rime.facts.Fused`), or a template's
tile walk for a form a template's algebra takes (`Walk`). E-graph node pricing and product work
execute natively in Rust (`rime_algebra::pricing`) over `rime-facts` with zero Python callbacks."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import Protocol

from dew._rime import algebra as _rime_algebra, facts as kernel_cost, op_work as operation_work, terms
from dew._rime.algebra import LeafPricePayload, ParamPricePayload
from dew._rime.facts import Fused, Work
from dew._rime.terms import Region
from dew.nn import programs
from dew.nn.kernels.targets import GpuTarget


def region_payload(
    region: Region, target: GpuTarget | None = None
) -> tuple[dict[int, LeafPricePayload], list[ParamPricePayload]]:
    """Serializes `region`'s leaf and parameter pricing tables once for Rust `rime-algebra`."""
    return _rime_algebra.build_region_price_payload(
        region,
        target,
        made_by=region.made_by,
        entrywise_fn=programs.entrywise,
        operation_work_fn=operation_work.operation_work,
        operations=terms.OPERATIONS,
    )


def region_contract(
    region: Region, roots: Sequence[_rime_algebra.Term] | None = None
) -> tuple[list[tuple[list[int], str]], list[tuple[list[int] | None, str | None]] | None]:
    """Freezes `region`'s literal and root `(shape, dtype)` contracts before saturation runs."""
    return _rime_algebra.build_region_contract(region, roots=roots)


def schedule_name(schedule: object) -> str:
    """Native Rust `PriceSchedule` name for `schedule` (`"walk"` or `"fused"`)."""
    if isinstance(schedule, Walk):
        return "walk"
    if isinstance(schedule, Fused):
        return "fused"
    raise TypeError(f"unsupported algebra pricing schedule {type(schedule).__name__}: {schedule!r}")


@dataclasses.dataclass(frozen=True, eq=False)
class Seconds:
    """A form's work priced by its schedule. Compare the time of the combined work plus any extra
    seconds, breaking ties by the schedule's secondary cost. Its `priced` seconds, where its pricer told
    them (Rime's fused pricing, `pricing.priced`), are its value, the schedule asked of the work only to
    break a tie."""

    work: Work
    schedule: Schedule = dataclasses.field(repr=False)
    extra: float = 0.0
    priced: float | None = dataclasses.field(default=None, repr=False)

    @functools.cached_property
    def value(self) -> float:
        return self.schedule(self.work) + self.extra if self.priced is None else self.priced

    @functools.cached_property
    def key(self) -> tuple[float, float]:
        return self.value, self.schedule.tiebreak(self.work)

    def __add__(self, other: Seconds) -> Seconds:
        return Seconds(self.work + other.work, self.schedule, self.extra + other.extra)

    def __eq__(self, other) -> bool:
        return isinstance(other, Seconds) and self.key == other.key

    def __lt__(self, other: Seconds) -> bool:
        return self.key < other.key

    def __le__(self, other: Seconds) -> bool:
        return self.key <= other.key

    def __gt__(self, other: Seconds) -> bool:
        return self.key > other.key

    def __ge__(self, other: Seconds) -> bool:
        return self.key >= other.key

    def __hash__(self) -> int:
        return hash(self.key)


class Schedule(Protocol):
    """A schedule: the seconds it gives a work, the larger of its `pieces` and its span's (`spanned`),
    each piece linear in the work; what tells two works of one time apart; and the work it gives no time."""

    @property
    def facts(self) -> kernel_cost.TargetLike: ...

    def pieces(self, done: Work) -> tuple[float, ...]: ...

    def spanned(self, done: Work) -> float: ...

    def __call__(self, done: Work) -> float: ...

    def tiebreak(self, done: Work) -> float: ...

    def unpriced(self, done: Work) -> tuple[float, ...]: ...


def cheaper(form: Seconds, than: Seconds) -> bool:
    """Whether `form` is cheaper than `than` on every device its schedule's facts describe."""
    return kernel_cost.cheaper_values(
        form.value, form.schedule.unpriced(form.work), than.value, than.schedule.unpriced(than.work)
    )


@dataclasses.dataclass(frozen=True)
class Walk:
    """Template tile-walk schedule backed directly by Rust `rime-facts` (`WalkSchedule`)."""

    facts: GpuTarget

    def pieces(self, done: Work) -> tuple[float, ...]:
        return kernel_cost.walk_pieces(done, self.facts)

    def spanned(self, done: Work) -> float:
        return kernel_cost.path(done, self.facts)

    def __call__(self, done: Work) -> float:
        return kernel_cost.walked(done, self.facts)

    def tiebreak(self, done: Work) -> float:
        return kernel_cost.walk_tiebreak(done, self.facts)

    def unpriced(self, done: Work) -> tuple[float, ...]:
        return kernel_cost.walk_unpriced(done, self.facts)
