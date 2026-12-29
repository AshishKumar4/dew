"""The shared parts a scoring server keeps between its passes (`Decide.scoring`'s `kept_parts`).

A row over one state writes what precedes its questions once (`dew.decision.shared_state`), and nothing
there reads a question: a causal layer reads no later token, and a layer reading blocks whole reads the
part's blocks, each of which ends within it. So the backbone's decode cache after that part (every attention
layer's keys and values, a recurrent layer's state, and in a looped backbone each pass's own of both) is the
same whatever is asked. A server keeping parts computes a request's in a call of its own, holds the cache it
leaves on the weights' devices, and scores the questions as documents continuing it (`dew.layout.Forks`, a
cached call over forks, which leaves the cache as it was). The next request over that part runs its
questions alone.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import weakref
from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np

from dew._coordination import from_every_process
from dew.batch import Variables
from dew.decision.layout import Encoded, per_question
from dew.decision.passes import PassPlan
from dew.decision.shared_state import SharedPart, continuing, shared_part
from dew.nn.inputs import RowPlan, mesh_of, request_axes
from dew.nn.kernels.options import compiled_together
from dew.nn.kv_cache import row_axis, unpaged
from dew.nn.protocols import Decoding, Layered, Looped, Serving

if TYPE_CHECKING:
    from dew.decision.passes import PassShape, PassTokens, PlannedPass
    from dew.decision.task import Decide


type _Leaf = jax.Array | np.ndarray | bool | int | float | None
"""A weights leaf as `KeptParts` reads it back: an array, a scalar, or None for an array gone."""

_Weights = tuple[jax.tree_util.PyTreeDef, tuple[Callable[[], _Leaf], ...]]
"""The weights `KeptParts`' caches were computed under: their structure and each leaf held (`_held`)."""


def keeping_refusal(decide: Decide) -> str | None:
    """Why a server of `decide` keeps no shared part, or None: rows that share none, a backbone whose cached
    calls would not compute a row split after its part as they compute it whole
    (`Serving.split_prefill_refusal`), or one that reads beside the row's tokens what its cache keeps no part
    of (a context through cross-attention), chooses each token's pass from a call of its whole row (an exit
    threshold) or loops several blocks, whose passes keep no cache."""
    if not (per_question(decide.layout) and decide.layout.shares):
        return ("its rows ask no questions over one state: its layout, backbone and head share one "
                "where each question reads as its own row (SegmentLayout.shared_state)")
    backbone = decide.model.backbone
    if not (isinstance(backbone, Decoding) and isinstance(backbone, Serving)):
        return f"a {type(backbone).__name__} keeps no decode cache"
    if decide.model.context_length is not None:
        return "its rows read a context through cross-attention, which no kept part holds"
    loop = backbone.loop if isinstance(backbone, Looped) else None
    if loop is not None and loop.exit_threshold is not None:
        return "its loop's exit threshold chooses each token's pass from a call of its whole row"
    if loop is not None and loop.blocks is not None:
        return "a loop of several blocks (Loop.blocks) keeps no decode cache"
    return backbone.split_prefill_refusal()


class Fill(NamedTuple):
    """The call a pool's pass fills its parts in (`KeptParts.fill`): `part`, what this process computes in
    it, its own part where it misses it (`own`), else a padding part of no tokens; `shape`, the shortest
    pass holding every process's miss, None where no process misses its part and no call is made."""

    part: SharedPart
    shape: PassShape | None
    own: bool


class PooledPass(NamedTuple):
    """A pass as every process of a pool keeping parts takes it (`KeptParts.pooled`): the `fill` of its
    parts and their `continuation`, None where no process's rows continue a part, and the `whole` pass,
    None where every process's rows continue one."""

    fill: Fill | None
    continuation: PlannedPass[Encoded] | None
    whole: PlannedPass[Encoded] | None


type Continued = tuple[SharedPart | None, Fill, PlannedPass[Encoded]]
"""A continuation a warm-up compiles (`KeptParts.warmed`): the part its rows are over, the fill its pool
computes parts in, and its pass at the pool's shape."""


@dataclasses.dataclass
class KeptParts:
    """At most `most` shared parts' decode caches on the devices, by the part itself, the least lately read
    giving way, all under the weights that computed them: a pass of other weights (a server's reload) keeps
    none of them. The weights are held by weak references to their arrays alone (`weights`), so weights a
    reload let go are freed with it, not held until the next pass, and no other weights' arrays are taken
    for theirs. `decide` is the task over a cache as wide as its layout's window, one window a pass.

    Over weights a mesh spreads over several processes, each process keeps the parts of its own requests, a
    cache's rows on its devices its own part's (`rows_placed`, the shared row plan): the processes agree, by
    their `votes` (`from_every_process`; a server of one process's alone), whether a pass continues parts
    (`continues`) and, where any process's part is not held, fill together, each computing its own in the one
    call (`read`)."""

    decide: Decide
    most: int
    votes: Callable[[list[int]], Sequence[list[int]]] = dataclasses.field(
        default=lambda own: [own], repr=False)
    caches: collections.OrderedDict[SharedPart, Variables] = dataclasses.field(
        default_factory=collections.OrderedDict)
    weights: _Weights | None = None
    reads: int = 0
    computed: int = 0

    @classmethod
    def of(cls, decide: Decide, most: int, mesh: jax.sharding.Mesh | None) -> KeptParts:
        """The parts a server of `decide` keeps, none yet, its weights on `mesh`, voting with every process
        where that spans several (`votes`); refused where it can keep none (`keeping_refusal`)."""
        from dew.inference.tasks import cache_sized

        if most < 1:
            raise ValueError(f"a server keeps one shared part or more, not {most}")
        refusal = keeping_refusal(decide)
        if refusal is not None:
            raise ValueError(f"a server of this task keeps no shared parts (kept_parts): {refusal}")
        model = decide.model
        backbone = cache_sized(model.backbone, decide.layout.max_len)
        if isinstance(backbone, Layered):
            backbone = backbone.with_kv_cache(unpaged(backbone.kv_cache))
        kept = dataclasses.replace(decide, model=dataclasses.replace(model, backbone=backbone),
                                   budget=dataclasses.replace(decide.budget, rows=1))
        if mesh is not None and not jax.sharding.NamedSharding(
                mesh, jax.sharding.PartitionSpec()).is_fully_addressable:
            return cls(kept, most, votes=from_every_process)
        return cls(kept, most)

    def continues(self, shared: SharedPart | None, *, own: bool) -> tuple[bool, bool]:
        """Which passes a step runs, this process's first row, where it has a row of its `own`, over the part
        `shared` (None for one over none): the continuation of parts, where any process's pass continues
        one, and the whole pass, where any process's rows continue none (`votes`). Where they differ each
        process runs both, padding the one its rows are not in (`padding`), so a held part is read where any
        process's rows hold none (row 19897: one process over no part discarded every process's held one)."""
        continued, whole = zip(*self.votes([int(shared is not None), int(own and shared is None)]),
                               strict=True)
        return any(continued), any(whole)

    def weighed(self, variables: Variables) -> collections.OrderedDict[SharedPart, Variables]:
        """The parts held under `variables`: every one, where they computed them; none, held no longer, where
        other weights did (a server's reload), `variables` the weights held from here on."""
        if not self._under(variables):
            leaves, structure = jax.tree.flatten(variables)
            self.caches.clear()
            self.weights = (structure, tuple(map(_held, leaves)))
        return self.caches

    def accounted(self, variables: Variables) -> collections.OrderedDict[SharedPart, Variables | None]:
        """A warm-up's account of the parts held under `variables` (`hold`), the caches left as they are."""
        return collections.OrderedDict.fromkeys(self.caches if self._under(variables) else ())

    def _under(self, variables: Variables) -> bool:
        """Whether the parts held were computed under `variables`' own arrays (`weights`)."""
        leaves, structure = jax.tree.flatten(variables)
        return (self.weights is not None and self.weights[0] == structure
                and len(self.weights[1]) == len(leaves)
                and all(held() is leaf for held, leaf in zip(self.weights[1], leaves, strict=True)))

    def pooled(self, held: Collection[SharedPart], shared: SharedPart | None,
               over: PlannedPass[Encoded] | None, encoded: PlannedPass[Encoded] | None, decide: Decide, *,
               joins: bool) -> PooledPass:
        """The pass every process of the pool takes where this one's rows are `encoded` whole and `over`
        continuing `shared` (None for rows over no part, and each None for a pass it has no row of its own in,
        which it pads beside its peers'), the parts `held` (`votes`): whether a part is continued
        (`continues`), the fill (`fill`) and the continuation at the pool's shape (`agreed`), and the whole
        pass of `decide` at the pool's shape where any process's rows continue none. A live pass runs it and a
        warm-up compiles it (row 19939: a warm-up took its own fill lengths and widths, which the pool's live
        passes vote on), so every process makes the same votes."""
        continued, whole = self.continues(shared, own=encoded is not None)
        return PooledPass(
            self.fill(held, shared) if continued else None,
            self.agreed(over) if continued else None,
            self.agreed(None if shared is not None else encoded, decide, joins=joins) if whole else None)

    def fill(self, held: Collection[SharedPart], shared: SharedPart | None) -> Fill:
        """The call a pass fills its pool's parts in, this process's first row over `shared`, the parts
        `held`: at the shortest pass length holding every process's miss (`votes`, row 19896: each process
        took its own length into the one call), this process computing its own where it misses it, a padding
        part of no tokens where it holds its own or continues none; no call where no process misses one. A
        miss is a real part not held: a process over none misses nothing (row 19932: its vote filled every
        process's warm parts again), and the fill runs at the length its misses take, a held part padding it
        at none (row 19999: a long held part ran a short miss's fill at its own length)."""
        own = shared is not None and shared not in held
        length = 0 if not own or shared is None else self._shape(len(shared.tokens)).length
        blocks = shared is not None and shared.blocks is not None
        votes = self.votes([int(own), length, int(blocks)])
        padding = SharedPart((), () if any(blocks for _, _, blocks in votes) else None, None)
        part = shared if own and shared is not None else padding
        if not any(missed for missed, _, _ in votes):
            return Fill(part, None, own=False)
        return Fill(part, self._shape(max(length for _, length, _ in votes)), own=own)

    def read(self, variables: Variables, shared: SharedPart | None, fill: Fill, *,
             counted: PassTokens) -> Variables:
        """The cache after `shared` under `variables` (`weighed`), as the pool's `fill` leaves it: the one
        held, or computed now in the fill's call, `counted` as a pass, that cache held in its place; where
        this process continues no part, the padding fill's, held nowhere, or where no process fills, an empty
        cache of the part's shapes (`Decide._part_empty`), no call made."""
        if fill.shape is None:
            if shared is None:
                return self.decide._part_empty(variables, fill.part, self.decide.pass_shapes[0].length)
            cache = self.caches.pop(shared)
        else:
            filled = self.decide._part_cached(variables, fill.part, fill.shape.length)
            if shared is None:
                return filled
            if fill.own:
                counted.add(fill.shape, RowPlan.over(mesh_of(variables), 1).count, (shared,))
                cache = filled
                self.computed += 1
            else:
                cache = self.caches.pop(shared)
        self.reads += 1
        self.hold(self.caches, shared, cache)
        return cache

    def hold[Held](self, caches: collections.OrderedDict[SharedPart, Held], shared: SharedPart,
                   cache: Held) -> None:
        """Hold `cache`, `shared`'s, latest among `caches`, the least lately read giving way past `most`: the
        caches themselves, or a warm-up's account of the parts its passes leave held (`warmed`)."""
        caches.pop(shared, None)
        while len(caches) >= self.most:
            caches.popitem(last=False)
        caches[shared] = cache

    def agreed(self, planned: PlannedPass[Encoded] | None, decide: Decide | None = None, *,
               joins: bool = False) -> PlannedPass[Encoded]:
        """`planned`, a pass of `decide`'s (the kept task's, its rows continuing parts, by default), at the
        shape and widths every process's pass takes (`votes`, rows 19896, 19931): the first declared shape
        every process's rows fit, its options and questions the most any process's take, as it stands where
        that is its own; None, a process whose rows are not in this pass, pads it with the layout's shortest
        row (`Decide._probe`), which every shape holds, its answers none, constraining none."""
        decide = self.decide if decide is None else decide
        shapes = decide.pass_shapes
        if planned is None:
            fits, options, questions = [1] * len(shapes), 0, 0
        else:
            plan = PassPlan.holding(decide, planned.rows, joins=joins)
            fits = [int(shape.length in plan.alive and max(plan.placing[shape.length].windows) < shape.rows)
                    for shape in shapes]
            options, questions = planned.options, planned.questions or 0
        votes = self.votes([*fits, options, questions])
        common = [index for index in range(len(fits)) if all(vote[index] for vote in votes)]
        if not common:
            raise ValueError("a pool's passes hold rows no one declared pass shape holds on every process; "
                             "declare a longer or wider Budget")
        shape = shapes[common[0]]
        options, questions = max(vote[-2] for vote in votes), max(vote[-1] for vote in votes) or None
        if planned is not None and (planned.shape, planned.options, planned.questions) == (
                shape, options, questions):
            return planned
        if planned is None:
            rows, padding = decide._probe, True
            if decide is self.decide:
                rows = [dataclasses.replace(row, forked=(1,) * len(row.tokens),
                                            forked_parents=(0,) * len(row.tokens)) for row in rows]
        else:
            rows, padding = list(planned.rows), planned.padding
        placed = PassPlan.holding(decide, rows, joins=joins).at(rows, shape)
        return dataclasses.replace(placed, options=options, questions=questions, padding=padding)

    def _shape(self, tokens: int) -> PassShape:
        """The pass of the shortest length holding `tokens`."""
        return next(shape for shape in self.decide.pass_shapes if shape.length >= tokens)

    def compiled(self, variables: Variables) -> tuple[PassShape, ...]:
        """Compile the programs of every length a pass takes at the options the budget declares, a part's and
        its questions' over its cache (none where it declares none, `Decide._probes`), the same on every
        process; returns the questions' shapes."""
        decide = self.decide
        passes = [(shared, decide._planned([continuing(row)], shape, joins=False))
                  for row in decide._probe if decide.budget.options is not None
                  and (shared := shared_part(row)) is not None
                  for shape in decide.pass_shapes if shape.length >= len(row.tokens)]
        return self.warmed(variables, [(shared, Fill(shared, planned.shape, own=True), planned)
                                       for shared, planned in passes])

    def warmed(self, variables: Variables, passes: Sequence[Continued]) -> tuple[PassShape, ...]:
        """Compile the programs each continuation of `passes` runs (`pooled`), its fill's call over its part,
        or where none fills, over the cache it reads (`_cache_shapes`), and its questions' over that cache;
        returns the questions' shapes."""
        decide = self.decide
        mesh = mesh_of(variables)
        with contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh), compiled_together():
            for shared, fill, planned in passes:
                cache = (self._cache_shapes(variables, shared, fill) if fill.shape is None
                         else decide._part_cached(variables, fill.part, fill.shape.length))
                decide._forwarded(planned, variables, cache=cache)
        return tuple(dict.fromkeys(planned.program() for _, _, planned in passes))

    def _cache_shapes(self, variables: Variables, shared: SharedPart | None, fill: Fill) -> Variables:
        """The shapes and placement of the cache a pass reads where no process fills (`read`): its held
        part's, or where it continues none, the empty one of the padding part's."""
        decide = self.decide
        if shared is None:
            return decide._part_shapes(variables, fill.part, decide.pass_shapes[0].length)
        return decide._part_shapes(variables, shared, self._shape(len(shared.tokens)).length)

    def metrics(self) -> dict[str, float]:
        """How many passes read a part, and how many computed it, none before a pass."""
        if not self.reads:
            return {}
        return {"served/kept_parts/reads": float(self.reads),
                "served/kept_parts/computed": float(self.computed)}


def _held(leaf: _Leaf) -> Callable[[], _Leaf]:
    """A weights leaf as `KeptParts` holds it: an array weakly, another leaf (a scalar) as it is."""
    return weakref.ref(leaf) if isinstance(leaf, (jax.Array, np.ndarray)) else lambda: leaf


def rows_placed(cache: Variables, plan: RowPlan) -> Variables:
    """`cache` with each leaf's rows split over the devices `plan` splits a pass's windows over
    (`kv_cache.row_axis`), as the call that reads it was compiled for: a compiled part's own output layout is
    chosen only as it compiles. A shape a block compiling at once states (`compiled_together`) is typed so;
    off a mesh, as it is."""
    mesh = plan.mesh
    if mesh is None:
        return cache

    def placed(path: tuple[jax.tree_util.KeyEntry, ...], leaf):
        sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(*(None,) * row_axis(path), request_axes(mesh)))
        return (leaf.update(sharding=sharding) if isinstance(leaf, jax.ShapeDtypeStruct)
                else jax.device_put(leaf, sharding))

    return jax.tree_util.tree_map_with_path(placed, cache)
