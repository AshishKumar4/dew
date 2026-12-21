"""The price of a form (docs/design/algebra.md §6.5): each term's work in the one cost vocabulary
(`dew._rime.facts.Work`), turned into seconds by a schedule over a GPU target's facts (`GpuTarget`,
their one owner): XLA's fusion for the compile-time pass over a program (`fused`), or a template's
tile walk for a form a template's algebra takes (`walk`). E-graph node pricing and product work
execute natively in Rust (`rime_algebra::pricing`) over `rime-facts` with zero Python callbacks."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime

from dew._rime import (
    algebra as _rime_algebra,
    algebra_proofs as _rime_proofs,
    facts as kernel_cost,
    op_work as operation_work,
)
from dew._rime.algebra import LeafPricePayload, ParamPricePayload
from dew._rime.facts import Work
from dew.algebra import terms
from dew.algebra.extract import Level
from dew.algebra.terms import Region
from dew.nn import programs
from dew.nn.kernels.targets import GpuTarget


@functools.lru_cache
def pricing_key(facts: GpuTarget) -> GpuTarget:
    """A target's Algebra prices, not the allocation capacity used to fit a launch.

    Keep the rates, architecture and every other target field; only the memory budget is
    irrelevant to work, scheduling, and extraction. Do not change the assumed launch target.
    """
    return facts if facts.memory is None else facts.replace(memory=None)


VALUE = jnp.dtype(jnp.float32)
"""The dtype a term's value is priced at where the e-graph holds none (a leaf's and a product's are their
own): a vector lane's fp32, as `LANE_BYTES` keeps it."""

CUBLAS_PADDING: tuple[tuple[tuple[int, int], np.dtype, int], ...] = (
    ((7, 0), np.dtype(np.int8), 4), ((7, 0), np.dtype(np.float16), 8), ((8, 0), jnp.dtype(jnp.bfloat16), 8))
"""XLA's padding of a product cuBLAS runs (`CublasPadForGemms`'s `CublasPaddingRequirements`)."""

LANE_BYTES = 4
"""The bytes a reduction's result element takes in what XLA's fusion keeps on chip: a vector lane's,
32 bits, the width a TPU's vector unit reduces in."""


def kept(elements: float, itemsize: float = LANE_BYTES) -> float:
    """The bytes a kernel's result of `elements` of `itemsize` moves on chip (`Work.kept_bytes`): written
    once by the kernel and read once by its reader."""
    return 2.0 * elements * itemsize


def product_work(
    rows: int,
    depth: int,
    columns: int,
    *,
    count: int = 1,
    dtype=jnp.float32,
    precision: jax.lax.PrecisionLike = None,
    on: GpuTarget,
) -> Work:
    """`count` products of `[rows, depth] @ [depth, columns]` operands of `dtype` at `precision`
    (the default where unstated), computed natively in Rust (`rime_algebra::pricing::product_work`)."""
    dot_arith, dot_tpu_preset, prec_names, asks_default = operation_work._dot_mode_inputs(
        precision, dtype, dtype
    )
    dtype_name = _rime_proofs._dtype_name(dtype)
    return _rime.algebra_product_work(
        int(rows),
        int(depth),
        int(columns),
        int(count),
        dtype_name,
        prec_names,
        asks_default,
        dot_arith,
        on,
        dot_tpu_preset=dot_tpu_preset,
    )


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


def region_states(
    region: Region, reductions: Sequence[_rime_algebra.Term]
) -> list[tuple[list[int], str]]:
    """Freezes `region`'s walked-reduction `TermState(slot, side)` contracts before derivation."""
    return _rime_algebra.build_region_states(region, reductions)


def schedule_name(schedule: object) -> str:
    """Native Rust `PriceSchedule` name for `schedule` (`"walk"` or `"fused"`)."""
    if isinstance(schedule, Walk):
        return "walk"
    if isinstance(schedule, Fused):
        return "fused"
    raise TypeError(f"unsupported algebra pricing schedule {type(schedule).__name__}: {schedule!r}")


@dataclasses.dataclass(frozen=True, eq=False)
class Seconds:
    """A form's work and the seconds its schedule gives it, as extraction adds and compares it
    (`extract.Linear`): the work summed, compared by the seconds the schedule gives the sum and the `extra`
    seconds beside it, ties broken by the schedule's `tiebreak` (`Walk`'s: its units' seconds in series;
    `Fused`'s none)."""

    work: Work
    schedule: Schedule = dataclasses.field(repr=False)
    extra: float = 0.0

    @functools.cached_property
    def key(self) -> tuple[float, float]:
        return self.schedule(self.work) + self.extra, self.schedule.tiebreak(self.work)

    @property
    def value(self) -> float:
        return self.key[0]

    def __add__(self, other: Seconds) -> Seconds:
        return Seconds(self.work + other.work, self.schedule, self.extra + other.extra)

    def levels(self) -> tuple[Level, ...]:
        """Its seconds and its tie, as extraction composes them node by node (`extract.Linear`)."""
        return (Level(self.schedule.pieces(self.work), self.schedule.spanned(self.work), self.extra),
                Level((self.schedule.tiebreak(self.work),)))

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
    def facts(self) -> GpuTarget: ...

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
class Fused:
    """XLA's fusion schedule backed directly by Rust `rime-facts` (`FusedSchedule`)."""

    facts: GpuTarget

    def pieces(self, done: Work) -> tuple[float, ...]:
        return kernel_cost.fused_pieces(done, self.facts)

    def spanned(self, done: Work) -> float:
        return kernel_cost.spanned(done, kernel_cost.step_latency(self.facts, device=True))[0]

    def __call__(self, done: Work) -> float:
        return max(*self.pieces(done), self.spanned(done))

    def tiebreak(self, done: Work) -> float:
        del done
        return 0.0

    def unpriced(self, done: Work) -> tuple[float, ...]:
        return kernel_cost.fused_unpriced(done, self.facts)


def fused(facts: GpuTarget) -> Fused:
    """XLA's schedule over `facts` (`Fused`)."""
    return Fused(facts)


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


def walk(facts: GpuTarget) -> Walk:
    """The template's tile walk's schedule over `facts` (`Walk`)."""
    return Walk(facts)
