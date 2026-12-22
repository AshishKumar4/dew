"""A program's walk of its tile as a launch or a persistent tile runs it (`Walk`, `Transport.run`'s and
`Transport.persist`'s plan), and the sums a walk keeps in its issuer's own memory past it (`Kept`)."""

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax

from dew.nn.kernels.templates import persistent
from dew.nn.kernels.templates.rings import besides


@dataclasses.dataclass(frozen=True)
class Kept:
    """A walk's sums kept in its issuer's own memory past the walk (`Issuer.accumulated`: tcgen05's rows,
    whose sums stay in tensor memory, their 256 fp32 columns a row past a thread's registers): the
    accumulator `acc` (its issuer's) and, `scaled`, each block of columns as stored, `scale(block, column)`,
    a function of the block whose rows are the accumulator's and of its first column, which the family
    applies where it stores them a block of columns at a time (`Family.stored`)."""
    acc: Any
    scale: Callable[[jax.Array, int], jax.Array] | None = None
    layout: Any = None
    """The layout each block takes as stored, which its scale's sides read in."""
    staged: Callable[[Any], None] | None = None
    """Optional in-place transform on the staged SMEM tile after writing `acc` and before TMA store."""

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.acc.shape)

    def scaled(self, scale: Callable[[jax.Array, int], jax.Array]) -> "Kept":
        """The sums each block of columns taken by `scale` (of the block and its first column), as stored."""
        return dataclasses.replace(self, scale=scale)

    def with_staged(self, staged: Callable[[Any], None]) -> "Kept":
        """The sums transformed in place in their staged SMEM tile before TMA store."""
        return dataclasses.replace(self, staged=staged)


@dataclasses.dataclass(frozen=True)
class Walk:
    """A program's walk of its tile, its steps storing what it computes (no accumulator past them, and its
    `carry`, from its value here, only between them: a per-key memory's gradients across key blocks): the
    family's loads of its streams' `views` (`viewed`) and its consumer's walk of `step` over its `steps` steps
    (one by default), or of its `segments` `(step, lo, hi)` where given. Where a `prologue` is given, the
    consumer runs it before its walk waits on the streams' first tiles, and each step takes what it returns
    (`loaded`), its own loads in flight beside the streams'. A launch runs it on its roles (`Transport.run`),
    a persistent launch's tile the same plan through `persist`'s walk (`persisted`; row 14188)."""

    views: dict
    step: Callable
    steps: int = 1
    prologue: Callable | None = None
    segments: tuple = ()
    carry: object = ()
    sums: tuple = ()
    """The fp32 accumulators `(rows, columns)` its steps issue their products into (`Issuer.summed`'s `into`),
    held across the steps by the family (`Family.walk`'s `shapes`: tcgen05's tensor memory, wgmma's scoped
    accumulators, mma.sync's carried registers), zero as the walk starts, each step's `accumulators`."""
    read: Callable | None = None
    """Where given, run by the consumer after the last step with the walk's carry and its `sums` as the family
    hands them back (`Issuer.read` takes each one's value): a walk's sums read and stored once."""
    once: dict = dataclasses.field(default_factory=dict)
    """Views of blocks every step reads alike (a tile's operands its key blocks all take), by stream name:
    loaded once, one deep and outside the rings' rotation, awaited before the first step, each step reading
    it among its slots (`rings.Beside`), given back after the last (`Transport.run`'s `once`)."""

    def stepped(self, once: Callable[[], dict] | None = None) -> tuple:
        """Its segments, each step given its prologue's value, the prologue run here (in the consumer), and
        its slots beside the once streams' slots `once()` acquires where given (`rings.Beside`), after the
        prologue's loads start: they wait on none of the streams'."""
        loaded = None if self.prologue is None else self.prologue()
        held = None if once is None else once()
        return tuple((_besides(step if loaded is None else functools.partial(step, loaded=loaded), held),
                      lo, hi) for step, lo, hi in (self.segments or ((self.step, 0, self.steps),)))

    def persisted(self, walk: persistent.PersistentWalk) -> tuple:
        """Walked on a persistent tile (`Transport.persist`'s `walk`, a `persistent.PersistentWalk`), as `run`
        walks it on a launch's roles: its steps or segments, its prologue first, its once streams' slots the
        tile's (`PersistentWalk.once`, acquired after the prologue's loads start), its sums held across the
        steps and read (`read`) once after its last. Its carry and sums. A tile whose roles walk it apart
        (`PersistentWalk.whole`: tcgen05's products and their read) walks no prologue or read, which each role
        would run."""
        if not walk.whole and (self.prologue is not None or self.read is not None):
            raise NotImplementedError("a tile walked apart by two roles takes no prologue or read: each role "
                                      "would run it, one on a carry the other computed")
        carry, sums = walk(self.stepped(walk.once if self.once else None), self.carry, self.sums)
        if self.read is not None:
            self.read(carry, sums)
        return carry, sums


def _besides(step: Callable, once: dict | None) -> Callable:
    """`step` reading its slots beside the `once` streams' (`besides`), as it is where none."""
    if not once:
        return step
    return lambda index, slots, *rest, **given: step(index, besides(slots, once), *rest, **given)
