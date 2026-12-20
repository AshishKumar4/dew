"""Shared Mosaic attention primitives: family bundles, tile configs (`Tiles`, `BackwardTiles`), hook
introspection, span/walk geometry (`_Program`, `walks`), and TPU/GPU layout helpers."""

import collections
import contextlib
import dataclasses
import functools
import math
import operator
import weakref
from collections.abc import Callable, Iterable, Sequence
from types import MappingProxyType
from typing import Any, NamedTuple

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.core import ShapedArray, Tracer
from jax.experimental import pallas as pl
from jax.experimental.xla_metadata import set_xla_metadata

from dew import _cache
from dew._rime import facts as cost, op_work as operation_work
from dew._rime.facts import SegmentSteps, Stated
from dew.nn import programs
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.selection import Refusal
from dew.nn.kernels.templates import (
    after_walk,
    attention_algebra as algebra,
    axes,
    band,
    bundles,
    handoffs,
    layout,
    mosaic,
    operands,
    outputs,
    placed,
    resources,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import (
    DKV_GRADS,
    DQ_GRADS,
    TILED,
    Draw,
    Dropout,
    Hooks,
    KeySpans,
    Kind,
    PaddedCall,
    accurate_form,
    band_origins_of,
    bits_block_map,
    bits_readers,
    bits_walk,
    bits_words,
    block_map,
    differentiable,
    drops_in_place,
    floating_params,
    head_width,
    kept_dtype,
    kept_value,
    key_bits,
    key_tiles,
    kind_of,
    padded_call,
    padded_side,
    shared_place,
    worded,
)
from dew.nn.kernels.templates.hooks import Side
from dew.nn.programs import branches, called, equations, is_inlined_call, live, on_tile
from dew.telemetry.instrumentation import UNSIZED


def few_rows(family: mosaic.Family, rows: int | None) -> bool:
    """Whether `rows` specializes `family` below `role_rows` (e.g. decode rows on mma.sync)."""
    if rows is None or rows >= family.role_rows:
        return False
    padded = axes.whole(rows, family.rows)
    return family.specialized(padded, family.role_rows) != family


@functools.cache
def fewer_rows(family: mosaic.Family) -> tuple[int, ...]:
    """Divisors of `role_rows` (in `family.rows` units, largest first) that specialize `family`."""
    return tuple(rows for rows in range(family.role_rows - family.rows, 0, -family.rows)
                 if family.role_rows % rows == 0 and _specialized_family(family, rows, rows) != family)


@functools.cache
def scopes_products(family: mosaic.Family) -> bool:
    """Whether `family`'s issuer allocates scoped product scratch (e.g. tcgen05 TMEM)."""
    if family.places_on_role:
        return True
    rows = family.rows
    return bool(family.product_scratch(1, (rows,), ((rows, jnp.bfloat16),), (rows,), (rows,)))


def qualified(family: mosaic.Family) -> bool:
    """Whether attention runs on `family` (consumer-issued or role-placed products)."""
    return family.issues_in_consumers or family.places_on_role


@functools.cache
def bundle(generation_name: str | None, dtype) -> mosaic.Family | None:
    """Default qualified attention bundle for `(generation_name, dtype)`, or None."""
    if generation_name is None:
        return None
    family = bundles.of(generation_name, jnp.dtype(dtype), scoped=True, tpu=True)
    return family if family is not None and qualified(family) else None


@functools.cache
def layouts(generation_name: str | None, dtype, rows: int | None = None) -> tuple[mosaic.Family, ...]:
    """Qualified forward bundles for `(generation_name, dtype, rows)`, role-placed families first."""
    if generation_name is None:
        return ()
    found = [family for family in bundles.layouts(generation_name, jnp.dtype(dtype), rows,
                                                  scoped=True, tpu=True) if qualified(family)]
    return tuple(sorted(found, key=lambda family: not family.places_on_role))


def runs_backward(family: mosaic.Family) -> bool:
    """Whether non-placed backward launches run on `family`."""
    return qualified(family) and not scopes_products(family)


def fuses(accurate: bool, parametrized: bool) -> bool:
    """Whether fused single-launch backward is legal (fast form without score-hook parameters)."""
    return not accurate and not parametrized


@functools.cache
def backward_layouts(generation_name: str | None, dtype) -> tuple[mosaic.Family, ...]:
    """Qualified non-placed backward bundles for `(generation_name, dtype)` in preference order."""
    if generation_name is None:
        return ()
    return tuple(filter(runs_backward, bundles.layouts(generation_name, jnp.dtype(dtype),
                                                       tpu=True, produced=True)))


def scheduled_roles(family: mosaic.Family, consumers: int, consumer: Callable[[int], tuple | None],
                    producer: Callable[[], None], issued: Callable[[placed.Tcgen05Walked], None], *,
                    reducer: Callable[[int], None] | None = None, reader: Callable[[], None] | None = None,
                    budget: tuple[float, int] | None = None):
    """Schedule backward roles (consumers, producer, and on role-placed families issuer/reducers, and a
    fused walk's dQ reader warpgroup, `reader`, at its `budget`: `dq_joined`'s weight, the lowered
    warpgroup's floor)."""
    if not family.places_on_role:
        return family.scheduled(consumers, consumer, producer)
    walked = placed.walked(family)

    def compute(role: int, index) -> None:
        del index
        consumer(role)

    weight, floor = (None, None) if budget is None else budget
    joined = (dq_joined(reader is not None, weight)
              + (() if reducer is None else ((handoffs.REDUCER, consumers),)))
    bodies = ({} if reducer is None else {handoffs.REDUCER.name: reducer}) | (
        {} if reader is None else {handoffs.DQ_READER.name: lambda index: reader()})
    return walked.scheduled(consumers, functools.partial(mosaic.per_role, roles=consumers, run=compute),
                            producer, issuer=lambda: issued(walked), joined=joined, bodies=bodies,
                            floor=floor)


def dq_joined(reads: bool, weight: float | None = None, registers: int | None = None) -> handoffs.Joined:
    """The raised warpgroup a fused placed walk's launch joins where its dQ is read apart from its compute
    warpgroups (`handoffs.DQ_READER`, `reads`), at `weight` and needing `registers` where its launch derives
    them (`attention_mosaic_dkv.dq_reader_budget`), or none: the one value its schedule (`scheduled_roles`)
    and its kernel's sizing (`_Backward.kernel`) read."""
    if not reads:
        return ()
    role = handoffs.DQ_READER
    if weight is not None:
        role = dataclasses.replace(role, weight=weight, registers=registers)
    return ((role, 1),)


def placed_scratch(family: mosaic.Family, walked: int, dtype, fused: tuple[int, ...], kept: tuple[int, ...]
                   ) -> dict:
    """Product scratch dict for role-placed backward launches, or empty dict elsewhere: `kept` each sum's
    columns its walk could keep (dK's and dV's keys first, dQ's queries first), those it keeps taken (a pass
    of a launch apart by output its one, `placed.by_output`)."""
    if not family.places_on_role:
        return {}
    names = (placed.DK, placed.DV) if placed.walked(family).holds_keys else (placed.DQ,)
    kept = tuple(columns for name, columns in zip(names, kept, strict=True)
                 if name in placed.walked(family).kept_sums)
    return {"products": (family.consumers, fused, ((walked, dtype),), (walked, walked), kept)}


@functools.cache
def walked_layouts(generation_name: str | None, dtype) -> tuple[mosaic.Family, ...]:
    """Role-placed backward bundles (`placed.KEYS`/`placed.QUERIES`) on `(generation_name, dtype)`."""
    if generation_name is None:
        return ()
    return tuple(family for family in bundles.layouts(generation_name, jnp.dtype(dtype), walked=True)
                 if family.places_on_role)


@functools.cache
def coop_layouts(generation_name: str | None, dtype) -> tuple[mosaic.Family, ...]:
    """Consumer-issued scoped-product bundles usable by shared-keys backward on `(generation_name, dtype)`."""
    if generation_name is None:
        return ()
    return tuple(family for family in bundles.layouts(generation_name, jnp.dtype(dtype),
                                                      scoped=True, tpu=True, produced=True)
                 if qualified(family) and scopes_products(family) and not family.places_on_role)


def backward_bundle(generation_name: str | None, dtype) -> mosaic.Family | None:
    return next(iter(backward_layouts(generation_name, dtype)), None)


@functools.cache
def named_layouts(generation_name: str | None, dtype, rows: int | None = None, *,
                  backward: bool = False) -> MappingProxyType[str, mosaic.Family]:
    """Cached map of legal attention bundle names to families on `generation_name` for `dtype`."""
    if generation_name is None:
        return MappingProxyType({})
    dt = jnp.dtype(dtype)
    all_layouts = ((*backward_layouts(generation_name, dt), *walked_layouts(generation_name, dt),
                    *coop_layouts(generation_name, dt))
                   if backward else layouts(generation_name, dt, rows))
    return MappingProxyType({family.name: family for family in all_layouts})


@functools.cache
def _bundle_map(generation_name: str, dtype: jnp.dtype) -> MappingProxyType[str, mosaic.Family]:
    return MappingProxyType({
        family.name: family
        for family in (*bundles.layouts(generation_name, dtype, 1, scoped=True, tpu=True, produced=True),
                       *walked_layouts(generation_name, dtype))})


@functools.cache
def _specialized_family(family: mosaic.Family, rows: int, columns: int) -> mosaic.Family:
    return family.specialized(rows, columns)


def loads_parts(family: mosaic.Family) -> bool:
    return family.copies_in_pieces and not family.feeds_itself


def query_rows(family: mosaic.Family, dtype, rows: int) -> int:
    if few_rows(family, rows):
        return axes.whole(rows, family.rows)
    return extents(family, dtype, rows)[-1]


def bundle_of(tiles: "Tiles | BackwardTiles", dtype, *,
              target: targets.GpuTarget | None = None) -> mosaic.Family:
    """Resolve and specialize the physical `Family` named by `tiles` on `target`."""
    name = generation.gpu_target().generation if target is None else target.generation
    found = _bundle_map(name, jnp.dtype(dtype))
    family = found.get(tiles.family)
    if family is None:
        raise ValueError(f"{tiles}: this device's attention bundles are {sorted(found)}")
    if isinstance(tiles, Tiles):
        return (_specialized_family(family, tiles.block_q, tiles.block_k)
                if tiles.block_q < family.role_rows else family)
    return backward_family(family, tiles)


def assembled_registers(family: mosaic.Family) -> bool:
    """Whether `family`'s forward registers are its assembler's to decide, no estimate proposing them
    (`MosaicForward.held`; its certification refusing a spill, `legal`), as the backward's are: a tcgen05
    family's, its products issued apart from its consumers, which raise their registers. Its estimate past
    its budget refused a B200's gated d256 forward its chunks of two consumers (242 past 240), which compiled
    spill-free and ran 3.39 ms against the 7.0 of the 32-column rows walk it took instead; a Hopper's holds
    (its d256 walk past its estimate spills)."""
    return family.budgets_registers and not family.issues_in_consumers


def backward_family(family: mosaic.Family, tiles: "BackwardTiles") -> mosaic.Family:
    """Specialize `family` for backward `tiles` when the smaller tile or shared-key slice is `< role_rows`, or
    where its step's register layout is its walked tile's (a walk staging its lefts,
    `placed.Tcgen05PairedKeys64`: its collective layout a step's queries')."""
    if isinstance(family, placed.Tcgen05Walked) and family.staged_lefts:
        return _specialized_family(family, tiles.block_k, tiles.block_q)
    rows = min(tiles.block_q, tiles.block_k)
    cols = min(rows, tiles.block_k // tiles.consumers) if tiles.shared_keys else rows
    if cols >= family.role_rows:
        return family
    if tiles.shared_keys and family.walks_scoped:
        return _specialized_family(family, cols, cols)
    return _specialized_family(family, rows if rows < family.role_rows else cols, cols)


def stages_after_walks(family: mosaic.Family) -> bool:
    return family.walks_scoped


def staged_after(after: Callable | None, stages, index, store: Callable) -> None:
    if after is None:
        store(stages.at[index])
    else:
        after(lambda scoped: store(scoped.at[index]))


def query_swizzle(family: mosaic.Family) -> int | None:
    """Use 32B swizzle on register-operand families so 8x16B fragment loads hit distinct SMEM banks."""
    return swizzling.NARROWEST_SWIZZLE_BYTES if family.operands_in_registers else None


def transposed_swizzles(tiles: "Tiles | BackwardTiles", *names: str) -> dict[str, int]:
    return dict.fromkeys(names, swizzling.NARROWEST_SWIZZLE_BYTES) if tiles.narrow else {}


@dataclasses.dataclass(frozen=True, order=True)
class Tiles:
    """Mosaic forward launch tile, staging, rewalk, and overlap configuration."""

    block_q: int
    block_k: int
    stages: int
    consumers: int
    family: str = dataclasses.field(kw_only=True)
    relaunch_k: int | None = None
    relaunch_consumers: int | None = None
    relaunch_columns: int | None = None
    relaunch_family: str | None = None
    relaunch_q: int | None = None
    mode: tuple[bool, bool] | None = dataclasses.field(default=None, kw_only=True)
    natural_form: bool = False
    columns: int | None = None
    narrow: bool = False
    shared: tuple[int, int] | None = None
    ahead: bool | None = None
    turns: bool | None = None
    persistent: bool | None = None

    def __post_init__(self):
        if self.stages < 1:
            raise ValueError(f"{self}: one stage or more")

    def split_value_rows(self, family: mosaic.Family, spec: algebra.Forward,
                         queries: int | None) -> int | None:
        """A single tile of a raw split walk can store only real rows through registers.
        The raw form has no masked rewalk reading back the full accumulator.
        """
        if (queries is not None and 0 < queries < self.block_q == self.query_multiple
                and spec.raw and spec.subtracted and family.stores_through_registers):
            return queries
        return None

    def scheduled(self) -> "Tiles":
        """Keep the common walk's physical padding but no sibling schedule or resolved mode."""
        shared = self.query_multiple, self.key_multiple
        if shared == (self.block_q * self.consumers, self.block_k):
            shared = None
        return dataclasses.replace(self.main_walk(), shared=shared, mode=None)

    def main_walk(self) -> "Tiles":
        """The same main walk with no rewalk requested."""
        if (self.relaunch_k is None and self.relaunch_q is None and self.relaunch_consumers is None
                and self.relaunch_family is None and self.relaunch_columns is None):
            return self
        return dataclasses.replace(self, relaunch_k=None, relaunch_q=None, relaunch_consumers=None,
                                   relaunch_family=None, relaunch_columns=None)

    @property
    def query_multiple(self) -> int:
        """Query rows of whole consumer groups of both walks (and of the parent's, `shared`)."""
        rewalk = (self.relaunch_q or self.block_q) * (self.relaunch_consumers or self.consumers)
        return math.lcm(self.block_q * self.consumers, rewalk, *(self.shared or (1,))[:1])

    @property
    def key_multiple(self) -> int:
        """Key rows of whole key tiles of both walks (and of the parent's, `shared`)."""
        return math.lcm(self.block_k, self.relaunch_k or self.block_k, *(self.shared or (1, 1))[1:])

    @property
    def relaunch(self) -> "Tiles":
        """The natural form's rewalk's tiles (`algebra.walked_launches`), its schedule its own."""
        return _tiles_relaunch(self)


def peaks_tiles(family: mosaic.Family, tiles: "Tiles") -> "Tiles":
    """The tiles a training walk's peaks launch (its rows' maxima and anchor keys) takes: its walk's own, or
    a role-placed family's relaunch's in the walk's form, whose issuer walks no row's peaks alone (a step's
    weights its consumer's hand-off, `placed.py`)."""
    return dataclasses.replace(tiles.relaunch, natural_form=False) if family.places_on_role else tiles


@functools.lru_cache(maxsize=4096)
def _tiles_relaunch(tiles: "Tiles") -> "Tiles":
    return dataclasses.replace(
        tiles.main_walk(), block_q=tiles.relaunch_q or tiles.block_q, natural_form=True, mode=None,
        consumers=tiles.relaunch_consumers or tiles.consumers, family=tiles.relaunch_family or tiles.family,
        block_k=tiles.relaunch_k or tiles.block_k, columns=tiles.relaunch_columns, ahead=None, turns=None,
        persistent=None, shared=(tiles.query_multiple, tiles.key_multiple))


def rescues(dtype, accurate: bool | None = None) -> bool:
    """Whether a forward of `dtype` operands rescues sums or folded logits past fp32's range
    (`MosaicForward.rescued`): in the accurate form, the call's `accurate` where it states one (an
    explicit flag `attention_route.run_forms` resolved), else the run's (`generation.numerics`), or of fp32
    operands."""
    return accurate_form(accurate) or jnp.dtype(dtype).itemsize > 2


@functools.lru_cache(maxsize=4096)
def _dkv_tiles(tiles: "BackwardTiles") -> "BackwardTiles":
    block_q, block_k = tiles.dkv_blocks or (tiles.block_q, tiles.block_k)
    return BackwardTiles(
        block_q, block_k, tiles.dkv_stages or tiles.stages, tiles.dkv_consumers or tiles.consumers,
        tiles.fused, family=tiles.dkv_family or tiles.family,
        columns=tiles.columns if tiles.dkv_columns is None else tiles.dkv_columns,
        staged_logits=tiles.staged_logits, shared_keys=tiles.shared_keys, narrow=tiles.narrow,
        reader=tiles.reader, lowered=tiles.lowered, outputs=tiles.outputs)


@dataclasses.dataclass(frozen=True, order=True)
class BackwardTiles:
    """Mosaic backward launch tile, fusion, column-split, and dK/dV override configuration."""

    block_q: int
    block_k: int
    stages: int
    consumers: int
    fused: bool = False
    family: str = dataclasses.field(kw_only=True)
    columns: int = 1
    dkv_family: str | None = None
    dkv_consumers: int | None = None
    staged_logits: bool = False
    shared_keys: bool = False
    narrow: bool = False
    dkv_blocks: tuple[int, int] | None = None
    dkv_stages: int | None = None
    dkv_columns: int | None = None
    reader: int | None = None
    """A fused placed dK/dV launch's dQ reader registers a thread (`attention_mosaic_dkv.dq_reader_budget`)
    where certification climbed to them (`MosaicBackward.rungs`); its derivation's own where None."""
    lowered: int | None = None
    """That launch's lowered warpgroup's registers a thread (its issuer's, loaders' and reducers' warps)
    where certification climbed to them; its derivation's own where None."""
    outputs: bool = False
    """Its dK/dV launch apart by output (`placed.by_output`): a pass of dK, its scores and
    their cotangents issued ahead, then one of dV, its scores alone, each its sum's whole width in tensor
    memory (a width-256 head's dK and dV together past it), in place of column launches each walking both."""

    @property
    def dq(self) -> "BackwardTiles":
        """A dQ kernel's static schedule is independent of dKV's layout overrides."""
        return dataclasses.replace(self, dkv_family=None, dkv_consumers=None, dkv_blocks=None,
                                   dkv_stages=None, dkv_columns=None, outputs=False)

    @property
    def dkv(self) -> "BackwardTiles":
        if (self.dkv_family is None and self.dkv_consumers is None
                and self.dkv_blocks is None and self.dkv_stages is None and self.dkv_columns is None):
            return self
        return _dkv_tiles(self)

    @property
    def dkv_apart(self) -> bool:
        return (bool(self.dkv_family and self.dkv_family != self.family)
                or bool(self.dkv_consumers and self.dkv_consumers != self.consumers)
                or bool(self.dkv_blocks and self.dkv_blocks != (self.block_q, self.block_k)))

    @property
    def queries_first(self) -> bool:
        return self.fused and not self.dkv_apart

    def __post_init__(self):
        if self.stages < 1:
            raise ValueError(f"{self}: one stage or more")
        # Pins enter the JAX trace context before admission. Canonicalize identical
        # ring and column choices here, keeping invalid overrides on fused pins.
        if not self.fused:
            if self.dkv_stages == self.stages:
                object.__setattr__(self, "dkv_stages", None)
            if self.dkv_columns == self.columns:
                object.__setattr__(self, "dkv_columns", None)


def _width(width: int, family: mosaic.Family, dtype) -> int:
    return axes.whole(head_width(width), family.column_unit(dtype))


def _products(family: mosaic.Family, dtype, *products: resources.Product, narrow: bool = False,
              lhs_swizzle: int | None = None) -> list:
    narrowest = swizzling.NARROWEST_SWIZZLE_BYTES if narrow else None
    return resources.product_phases(family, dtype, *products, lhs_swizzle=lhs_swizzle, rhs_swizzle=narrowest)


def stagings(family: mosaic.Family) -> tuple[bool, ...]:
    return (False, True) if family.operands_in_registers else (False,)


class _Issuing(NamedTuple):
    family: mosaic.Family
    interpret: bool
    grouped_terms: bool = False


def _summed_issued(family: mosaic.Family, acc, products: Iterable, interpret: bool, *,
                   shape: tuple[int, int] | None = None):
    issuer = operands.Issuer(_Issuing(family, interpret), {"part": 1}, restored=algebra.restored)
    return issuer.summed(products, shape) if acc is None else issuer.summed(products, into=acc)


def issued_into(family: mosaic.Family, acc, parts, rhs, interpret: bool, *,
                shape: tuple[int, int] | None = None):
    right = operands.Parts((rhs,), rhs.dtype)
    return _summed_issued(family, acc, (("part", part, right) for part in parts), interpret, shape=shape)


def issued_pairs(family: mosaic.Family, acc, pairs: Iterable, interpret: bool, *,
                 shape: tuple[int, int] | None = None):
    products = (("part", lhs, operands.Parts((rhs,), rhs.dtype)) for lhs, rhs in pairs)
    return _summed_issued(family, acc, products, interpret, shape=shape)


def _block(config: BackwardTiles) -> int:
    return math.lcm(config.consumers * config.block_q, config.consumers * config.block_k,
                    dkv_holders(config) * config.dkv.block_k, config.dkv.block_q)


def split_queries(family: mosaic.Family) -> bool:
    return family.feeds_itself


def holders(family: mosaic.Family, consumers: int) -> int:
    """The key blocks a program of the dK/dV launch holds: a pair's CTAs' each (`pairs_product`: its
    cluster, a block a CTA, its walk theirs together); one its consumers share (`split_queries`, a role's
    placed products); else one a consumer."""
    if family.pairs_product:
        return family.cluster
    return 1 if split_queries(family) or family.places_on_role else consumers


@functools.cache
def _dkv_holders(family_name: str, consumers: int) -> int:
    return holders(bundles.named(family_name, jnp.bfloat16, None), consumers)


def dkv_holders(config: BackwardTiles) -> int:
    """The key blocks a program of the dK/dV launch at `config` holds (`holders`), its layout's own."""
    return _dkv_holders(config.dkv_family or config.family, config.dkv_consumers or config.consumers)


def padding_for(family: mosaic.Family) -> Callable:
    if family.copies_tiled_rows:
        def pad_score(param: Side, queries: int, keys: int, value_width: int) -> jax.Array:
            # Keep full BF16 score tiles in HBM as stored; params_read casts to logical dtype.
            tile_bf16 = kind_of(param) == Kind.TILE and param.value.dtype == jnp.bfloat16
            return padded_side(param, queries, keys, value_width, widened=not tile_bf16)

        return functools.partial(padded_call, pad_score=pad_score)
    return padded_call


def _padded(queries: int, keys: int, config: Tiles | BackwardTiles) -> tuple[int, int]:
    """The physical query and key rows the forward or shared backward operands hold."""
    rows, columns = ((config.query_multiple, config.key_multiple) if isinstance(config, Tiles)
                     else (_block(config),) * 2)
    return axes.whole(max(queries, 1), rows), axes.whole(max(keys, 1), columns)


def launch_scope(family: mosaic.Family, allocations: tuple, reducing_warpgroups: int, *, reduces: bool = True,
                 products: tuple | None = None, over_rings: bool = False,
                 values: tuple[dict, tuple] | None = None, held_values: tuple = ()) -> resources.Scope:
    """Build `resources.Scope` from `(scoped, streams, *after_walks)`, product scratch, and TPU VMEM."""
    scoped, streams, *after = allocations
    after_walks = tuple(after[0]) if after else ()
    scratch = () if values is None else family.value_scratch(*values, held=held_values)
    if after_walk.uses_over_rings(family, after_walks, over_rings=over_rings):
        added, rest, _ = after_walk.over_rings_plan(streams, after_walks)
        held, walks = family.lifetimes(rest)
        tiles = ()
    else:
        added = ()
        held, walks = family.lifetimes(streams)
        tiles = tuple((tile.shape, tile.dtype) for tile in after_walks)
    return resources.Scope(program=(scoped, *family.product_held(products), *scratch, *added, *held),
                           walks=walks, after=tiles, reduces=reduces,
                           reducing_warpgroups=reducing_warpgroups,
                           addresses=family.product_addresses(products))


def extents(family: mosaic.Family, dtype, extent: int) -> tuple[int, ...]:
    """Legal tile multiples of `lcm(role_rows, column_unit)` up to `extent`, largest first."""
    return _multiples(family, math.lcm(family.role_rows, family.column_unit(dtype)), extent)


def steps_at_depth(family: mosaic.Family) -> bool:
    """Whether forward key tiles step by `Family.walked_depth` (shared-memory WGMMA)."""
    return not (family.places_on_role or scopes_products(family) or family.operands_in_registers)


def walked_unit(family: mosaic.Family, dtype, parts: int = 1, *, keys: bool = False) -> int:
    """Walked tile row granule on `family` for `dtype` (`parts > 1` uses 64B swizzle granule)."""
    if family.places_on_role:
        return family.walked_rows
    staged = jnp.bfloat16 if parts > 1 else dtype
    if parts > 1 and not scopes_products(family):
        return min(family.column_unit(staged), swizzling.swizzle_columns(staged, 64))
    if keys and steps_at_depth(family):
        return family.walked_depth(staged)
    return family.column_unit(staged)

def walked_extents(family: mosaic.Family, dtype, extent: int, *, parts: int = 1, keys: bool = False
                   ) -> tuple[int, ...]:
    """A walked tile's extents on `family`, largest first: whole multiples of `walked_unit` (a forward's key
    tile's where `keys`), within `extents`' bounds."""
    return _multiples(family, walked_unit(family, dtype, parts, keys=keys), extent)

def _multiples(family: mosaic.Family, unit: int, extent: int) -> tuple[int, ...]:
    """Whole multiples of `unit`, largest first, at most what one of `family`'s copies moves and the call's
    `extent` in whole multiples (`extents`); power-of-two multiples on VMEM-budgeted families (TPU)."""
    top = -(-max(extent, 1) // unit)
    if family.copy_extent is not None:
        # A tile's copy tiles its rows 8 a tile (`swizzling.TILE_ROWS`): its box's row dimension, the rows'
        # tiles, at most `copy_extent`.
        top = min(top, family.copy_extent * swizzling.TILE_ROWS // unit)
    if not family.budgets_registers:
        return tuple(unit << shift for shift in range(top.bit_length() - 1, -1, -1))
    return tuple(range(top * unit, 0, -unit))


def held_walked(family: mosaic.Family, tiles: "Tiles | BackwardTiles") -> tuple[int, int]:
    return (tiles.block_k, tiles.block_q) if family.holds_keys else (tiles.block_q, tiles.block_k)


def column_share(array: jax.Array, count: int) -> outputs.Dim:
    width = array.shape[-1]
    if width % count:
        raise ValueError(f"a share of {count} of {width} columns is not a whole one")
    columns = outputs.axis(array, -1)
    return columns if count == width else columns // (width // count)


def whole_tiles(family: mosaic.Family, tiles: "Tiles | BackwardTiles", *, parts: int = 1) -> bool:
    """Check `tiles` consumers and row/walked multiples against `family`: up to its every consumer
    (`Family.shared_consumers`), a backward's as a forward's (each share of a keys-first dK/dV launch's
    queries whole, `MosaicBackward.legal`)."""
    held, walked = held_walked(family, tiles)
    rows = held == family.rows if family.places_on_role else held % family.rows == 0
    if parts > 1:
        unit = min(family.walked_rows, walked_unit(family, jnp.float32, parts))
    elif isinstance(tiles, Tiles) and steps_at_depth(family):
        unit = family.walked_depth(jnp.bfloat16)
    elif isinstance(tiles, Tiles) and tiles.natural_form and scopes_products(family) and family.rewalks:
        # A scoped rewalk's keys are its score product's columns. Its M dimension
        # still holds a full consumer's query tile.
        unit = family.narrowest_columns(jnp.bfloat16)
    else:
        unit = family.walked_rows
    return (0 < tiles.consumers <= family.shared_consumers and tiles.block_q > 0 and tiles.block_k > 0
            and rows and walked % unit == 0)

ROUNDED = Refusal('rounds', "a quantized model's weights round at their row's maximum in the anchored "
                  "training walk's forward alone (`Hooks.rounds`), no dropping or resumed call's, and its "
                  "backward is its quantization's own (`attention_quantized`)")
"""Why the mainloops take a quantized call's forward alone, of neither a dropping nor a resumed call."""


def scaled_drop(dtype, drop, initial) -> bool:
    """Whether a dropping call's forward products leave in-place accumulation (`_accumulated`):
    weights past `dtype`'s largest binade (traced row-scaled `product.Scaled` parts, `drops_in_place`) or an
    initial state beside a walk of no headroom at a non-power-of-two multiplier (`sums_units`)."""
    if drop is None:
        return False
    return (not drops_in_place(dtype, drop.reach)
            or (initial is not None and not algebra.headroom(dtype) and drop.bound != drop.reach))


def mixed_operands(query: jax.Array, key: jax.Array, value: jax.Array, *, coded: bool = False
                   ) -> Refusal | None:
    """Why this mainloop takes no call whose operands' dtypes it does not stage as they are, or None: its
    rings hold the keys and values in the query's dtype (`_forward_allocations`), a quantized cache's
    (`coded`) in their codes' one dtype, read through their scales. A mixed call (a banded one's narrow
    queries over wide values) takes a mainloop that reads each operand in its own dtype."""
    staged = jnp.dtype(key.dtype) if coded else jnp.dtype(query.dtype)
    if jnp.dtype(key.dtype) == staged and jnp.dtype(value.dtype) == staged:
        return None
    return Refusal('dtype', f"the Mosaic mainloop stages its keys and values in one dtype, not "
                   f"{jnp.dtype(query.dtype)} queries over {jnp.dtype(key.dtype)} keys and "
                   f"{jnp.dtype(value.dtype)} values")


def refused(dtype, width: int, value_width: int, hooks: Hooks | None, *, backward: bool,
            family: mosaic.Family) -> Refusal | None:
    """Why this mainloop takes no call of `dtype` operands, head widths `width` and `value_width` and `hooks`
    (its forward, or with `backward` its backward) on `family`'s bundle, or None: its legality rule, which
    the ops' eligibility (`MosaicForward.eligible`, `MosaicBackward.eligible`), the route and the stability
    suite read."""
    hooks = Hooks() if hooks is None else hooks
    sixteen = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
    if hooks.rounds is not None and (backward or hooks.drop is not None or hooks.initial is not None):
        return ROUNDED
    if (backward and hooks.drop is not None and hooks.initial is not None and not algebra.headroom(dtype)
            and hooks.drop.bound != hooks.drop.reach):
        return Refusal('dropout_rate', f"the Mosaic dropping backward takes no initial state beside "
                       f"{jnp.dtype(dtype).name} values, whose walk has no headroom")
    if backward and hooks.drop is not None and not drops_in_place(dtype, hooks.drop.reach):
        return Refusal('dropout_rate', f"the Mosaic dropping backward takes {jnp.dtype(dtype).name} "
                       f"weights within its range, not a multiplier of {hooks.drop.bound:g} (a rate of "
                       f"{hooks.drop.rate:g})")
    if jnp.dtype(dtype) not in sixteen:
        return Refusal('dtype', f"the Mosaic mainloop takes 16-bit operands, not {jnp.dtype(dtype)}")
    if backward and not transposable(hooks):
        return Refusal('hook_layout', "the Mosaic backward holds its tiles keys first, and its score hook "
                       "takes an axis of them by an operation no layout rule takes (`layout.RULES`)")
    return None


def jaxprs_approximable(jaxprs: Sequence[jax_core.Jaxpr]) -> bool:
    """Whether none of `jaxprs` contains an `APPROXIMATED` transcendental (`approx_math=True`)."""
    return not any(eqn.primitive in operation_work.APPROXIMATED
                   for jaxpr in jaxprs for eqn in equations(jaxpr))


def forward_approximable(*, score_mod, score_params: tuple, tile: tuple[int, int],
                         query: jax_core.Jaxpr | None = None,
                         output: jax_core.Jaxpr | None = None) -> bool:
    """Whether a forward walk's finalized in-kernel score, query-prologue, and output hooks all permit
    `approx_math=True`, shared by register pricing (`ForwardRegisters`) and launch emission (`_launched`,
    row 17825)."""
    traced: list[jax_core.Jaxpr] = (
        list(_score_jaxprs(score_mod, score_params, tile, differentiated=False))
        if callable(score_mod) else [])
    if query is not None:
        traced.append(query)
    if output is not None:
        traced.append(output)
    return jaxprs_approximable(traced)


def approximate(hooks: Hooks, tile: tuple[int, int], value_width: int, *, differentiated: bool,
                query: jax_core.Jaxpr | None = None, output: jax_core.Jaxpr | None = None) -> bool:
    """Whether `hooks` contain no `APPROXIMATED` transcendentals, permitting `approx_math=True`."""
    return jaxprs_approximable(_hook_jaxprs(hooks, tile, value_width, differentiated=differentiated,
                                            query=query, output=output))


def reducing(family: mosaic.Family, consumers: int, hooked: bool, *, scaled: bool = False,
             magnitudes: bool = False, joined: tuple = ()) -> int:
    """Count of warpgroups reserving implicit reduction scratch (hook, scaled parts, or value magnitudes)."""
    if scaled or magnitudes or hooked:
        return family.warpgroups(consumers, joined=joined)
    return 0


def forward_reduces(family: mosaic.Family, reducing_warpgroups: int) -> bool:
    return not family.rows_whole or reducing_warpgroups > 0


_SCORE_FACTS: collections.OrderedDict = collections.OrderedDict()


def _score_fact(hooks: Hooks, analyze: Callable):
    fn, params = hooks.score.fn, param_types(hooks.score.sides)
    return held_hook(fn, (analyze, params), lambda: analyze(fn, params), store=_SCORE_FACTS)


def hook_reduces(hooks: Hooks | None) -> bool:
    """Whether `hooks.score` (or its pullback) accesses non-tile/non-scalar shapes requiring warp scratch."""
    if hooks is None or hooks.score.fn is None:
        return False
    if not callable(hooks.score.fn):
        return True
    return _score_fact(hooks, _hook_reduces)


def _hook_reduces(score_mod, params: tuple) -> bool:
    tile = (TILE_SIDES[0], TILE_SIDES[0])
    traced = _score_jaxprs(score_mod, params, tile, differentiated=True)
    return any(_off_tile(jaxpr, tile) for jaxpr in traced)


def _off_tile(jaxpr: jax_core.Jaxpr, tile: tuple[int, int]) -> bool:
    """Whether an equation of `jaxpr` forms or reads a value but a scalar or a `tile`, or nests a computation
    but a call's (a jitted helper's, a custom derivative's primal), whose own equations are read so."""
    for eqn in jaxpr.eqns:
        if any(getattr(var.aval, "shape", ()) not in ((), tile) for var in (*eqn.invars, *eqn.outvars)):
            return True
        nested = list(jax_core.jaxprs_in_params(eqn.params))
        on_tile = is_inlined_call(eqn.primitive) and len(nested) == 1 and not _off_tile(nested[0], tile)
        if nested and not on_tile:
            return True
    return False


def _hook_jaxprs(hooks: Hooks, tile: tuple[int, int], value_width: int, *,
                 differentiated: bool = False, query: jax_core.Jaxpr | None = None,
                 output: jax_core.Jaxpr | None = None) -> list[jax_core.Jaxpr]:
    """`hooks` traced as a launch runs them on `tile`, its outputs `value_width` wide: the score hook (and,
    `differentiated`, its pullback along the logits and its floating parameters), the output hook, and the
    staged query prologue (`staged_prologue_for`) where the launch takes one."""
    traced = []
    if query is not None:
        traced.append(query.jaxpr)
    # A keyed launch's hook is its fingerprint (`tuning.program`), whose lowering its live call established.
    if callable(hooks.score.fn):
        traced += _score_jaxprs(hooks.score.fn, param_types(hooks.score.sides), tile,
                                differentiated=differentiated)
    if output is not None:
        traced.append(output.jaxpr)
    elif callable(hooks.output.fn):
        traced.append(jax.make_jaxpr(hooks.output.fn)(
            jax.ShapeDtypeStruct((tile[0], value_width), jnp.float32),
            *(_entries(kind_of(param), param.value.dtype, (tile[0], value_width))
              for param in hooks.output.sides)).jaxpr)
    return traced


def _entries(kind: Kind, dtype, tile: tuple[int, int]) -> jax.ShapeDtypeStruct:
    """A hook parameter as `_param` gives it on `tile`: a head's scalar, else the tile's entries."""
    return jax.ShapeDtypeStruct(() if kind == Kind.HEAD else tile, kept_dtype(dtype))


def _score_inputs(params: tuple, tile: tuple[int, int]) -> tuple:
    positions = jax.ShapeDtypeStruct(tile, jnp.int32)
    return (jax.ShapeDtypeStruct(tile, jnp.float32), positions, positions,
            *(_entries(kind, dtype, tile) for kind, dtype in params))


def _score_jaxprs(score_mod, params: tuple, tile: tuple[int, int], *, differentiated: bool):
    """Share the primal trace across coordinate, reduction, slope and layout analysis within this call."""
    inputs = _score_inputs(params, tile)

    def pulled(s, q_pos, k_pos, *values):
        floating = floating_params(values)
        hooked = differentiable(score_mod, q_pos, k_pos, values, floating)
        out, pull = jax.vjp(hooked, s, *(values[index] for index in floating))
        return pull(jnp.ones_like(out))

    def trace(reverse):
        fn = pulled if reverse else score_mod
        return jax.make_jaxpr(lambda *xs: fn(*xs))(*inputs).jaxpr

    return [tuning.once_a_call(score_mod, (_score_jaxprs, params, tile, reverse),
                               functools.partial(trace, reverse))
            for reverse in ((False, True) if differentiated else (False,))]


TILE_SIDES = (32, 64, 128, 192, 256)
"""The sides a program's score tile may take, at every shape of which a hook's legality traces it
(`transposable`): a consumer's share of a slot's queries (32 of a 64-row slot, `split_queries`) among them."""


def score_places(hooks: Hooks | None) -> tuple[bool, bool]:
    """Whether the score hook reads its queries' places and its keys' (its `q_pos`, `k_pos`): traced, never
    run, on a tile."""
    if hooks is None or not callable(hooks.score.fn):
        return False, False
    return _score_fact(hooks, _score_places)


def _score_places(score_mod, params: tuple) -> tuple[bool, bool]:
    side = TILE_SIDES[0]
    jaxpr = _score_jaxprs(score_mod, params, (side, side), differentiated=False)[0]
    _, queries, keys, *_ = _live_inputs(jaxpr, [True] * len(jaxpr.outvars))
    return queries, keys


def _live_inputs(jaxpr: jax_core.Jaxpr, live_outputs: list[bool]) -> list[bool]:
    """Which of `jaxpr`'s inputs its `live_outputs` surely read: through each equation whose outputs are live,
    into a call's own jaxpr input by input (a jitted helper's, a custom derivative's primal); an equation of
    any other nested computation (a branch's, a loop's) surely reads none, a place it may read left a tile
    (`_coords`)."""
    live = {var for var, used in zip(jaxpr.outvars, live_outputs, strict=True)
            if used and not isinstance(var, jax_core.Literal)}
    for eqn in reversed(jaxpr.eqns):
        used = [var in live for var in eqn.outvars]
        if not any(used):
            continue
        nested = list(jax_core.jaxprs_in_params(eqn.params))
        # A call (a jitted helper's, a custom derivative's primal): its jaxpr's inputs its own, read where
        # every reader reads a call's program (`dew.nn.programs.called`).
        body = called(eqn)
        reads = [not nested] * len(eqn.invars) if body is None else _live_inputs(body, used)
        live.update(var for var, read in zip(eqn.invars, reads, strict=True)
                    if read and not isinstance(var, jax_core.Literal))
    return [var in live for var in jaxpr.invars]


def varying_slopes(hooks: Hooks) -> tuple[int, int]:
    """Number of varying score and slope tiles held by the query and key gradient walks."""
    if not callable(hooks.score.fn):
        return 0, 0
    return _score_fact(hooks, _varying_slopes)


def _varying_slopes(score_mod, params: tuple) -> tuple[int, int]:
    tile = (TILE_SIDES[0], TILE_SIDES[0])
    inputs = _score_inputs(params, tile)
    values = inputs[3:]

    def slope(place: int, s, q_pos, k_pos, *values):
        # The hook's derivative along its input `place` (0 the logits, else that parameter) alone.
        inputs = [s, *values]

        def along(x):
            taken = [*inputs[:place], x, *inputs[place + 1:]]
            return score_mod(taken[0], q_pos, k_pos, *taken[1:])
        return jax.jvp(along, (inputs[place],), (jnp.ones_like(inputs[place]),))[1]

    traced = _score_jaxprs(score_mod, params, tile, differentiated=False)[0]

    def varies(place: int) -> bool:
        # A custom VJP has no forward derivative. Budget the slope if an input reaches it.
        if _tangent_reach(traced, {traced.invars[0 if place == 0 else place + 2]})[0]:
            return True
        tangent = jax.make_jaxpr(functools.partial(slope, place))(*inputs).jaxpr
        return any(programs.reached(tangent, len(tangent.invars)))

    common = int(any(programs.reached(traced, len(traced.invars)))) + varies(0)
    kinds = [params[i][0] for i in floating_params(values)
             if params[i][0] in (*DQ_GRADS, *DKV_GRADS) and varies(i + 1)]
    return common + sum(k in DQ_GRADS for k in kinds), common + sum(k in DKV_GRADS for k in kinds)


def _tangent_reach(jaxpr: jax_core.Jaxpr, starts: set) -> tuple[bool, set]:
    """Whether `starts`, `jaxpr`'s inputs, reach a `jax.custom_vjp` call along their tangent, and the
    outputs they reach: no further than a `stop_gradient`, which passes no tangent; through a call whose one
    sub-program takes the call's operands and gives its outputs in order (a jit's, a custom JVP's), by the
    operands reached into that program and the outputs it reaches back out; through any other holding a
    sub-program, a branch or a loop body not followed operand by operand, wherever that program calls one
    (`_primitives`), else to every output."""
    reached = set(starts)
    for equation in jaxpr.eqns:
        hit = [index for index, var in enumerate(equation.invars)
               if not isinstance(var, jax_core.Literal) and var in reached]
        if not hit or equation.primitive is jax_core.primitives.stop_gradient_p:
            continue
        if equation.primitive is jax_core.primitives.custom_vjp_call_p:
            return True, set()
        inner = list(jax_core.jaxprs_in_params(equation.params))
        if (len(inner) == 1 and len(inner[0].invars) == len(equation.invars)
                and len(inner[0].outvars) == len(equation.outvars)):
            found, outputs = _tangent_reach(inner[0], {inner[0].invars[index] for index in hit})
            if found:
                return True, set()
            reached.update(out for out, inner_out in zip(equation.outvars, inner[0].outvars, strict=True)
                           if inner_out in outputs)
            continue
        if any(eqn.primitive is jax_core.primitives.custom_vjp_call_p
               for program in inner for eqn in equations(program)):
            return True, set()
        reached.update(equation.outvars)
    return False, {var for var in jaxpr.outvars if not isinstance(var, jax_core.Literal) and var in reached}


def transposable(hooks: Hooks) -> bool:
    """Can the keys-first walk transpose the hook and apply its slopes entrywise on every tile?"""
    return not callable(hooks.score.fn) or _score_fact(hooks, _transposable)


def _transposable(score_mod, params: tuple) -> bool:
    transposed = layout.transposed(score_mod)
    try:
        for rows in TILE_SIDES:
            for columns in TILE_SIDES:
                tile = rows, columns
                _score_jaxprs(transposed, params, tile, differentiated=True)
                canonical = _score_jaxprs(score_mod, params, tile, differentiated=False)[0]
                floating = floating_params(_score_inputs(params, tile)[3:])
                if not _entrywise(canonical, {0, *(3 + index for index in floating)}, tile):
                    return False
    except layout.Untransposable:
        return False
    return True


def _entrywise(jaxpr: jax_core.Jaxpr, inputs: set[int], tile: tuple[int, int]) -> bool:
    """Whether every operation of `jaxpr` that reads its `inputs` (by place) acts one entry at a time
    (`dew.nn.programs.entrywise`, a scalar's broadcast, a nested call's own operations so), each value it
    reads of them and each it gives a scalar or the `tile`."""
    tainted = {jaxpr.invars[index] for index in inputs}
    for eqn in jaxpr.eqns:
        read = [index for index, var in enumerate(eqn.invars)
                if not isinstance(var, jax_core.Literal) and var in tainted]
        if not read:
            continue
        # Its other operands (coordinates, integer parameters) any shape that broadcasts against the tile.
        shapes = [getattr(var.aval, "shape", ())
                  for var in (*(eqn.invars[index] for index in read), *eqn.outvars)]
        if any(shape not in ((), tile) for shape in shapes):
            return False
        nested = list(jax_core.jaxprs_in_params(eqn.params))
        if nested:
            # A call or a custom derivative's primal (whose rule `layout.transposed` checks).
            if not is_inlined_call(eqn.primitive) or not all(
                    _entrywise(inner, set(read), tile) for inner in nested):
                return False
        elif not (layout.entrywise(eqn) or layout.placed(eqn)):
            return False
        tainted.update(eqn.outvars)
    return True


def _columns(array: jax.Array, unit: int) -> jax.Array:
    """`array` with its last axis padded to whole rows of `unit` entries, as the family's swizzled tiles hold
    them (`Family.column_unit`)."""
    extra = -array.shape[-1] % unit
    return array if not extra else jnp.pad(array, ((0, 0),) * (array.ndim - 1) + ((0, extra),))


class _Hooked(NamedTuple):
    """Padded hook side operands, initial softmax state, dropout draws, scales, and magnitudes."""

    score: tuple[jax.Array, ...]
    output: tuple[jax.Array, ...]
    initial: tuple[jax.Array, jax.Array, jax.Array] | None
    drop: Dropout | None = None
    scales: tuple[jax.Array, jax.Array] | None = None
    magnitudes: jax.Array | None = None
    query: tuple[jax.Array, ...] = ()


def _hooked_of(hooks: Hooks, call: PaddedCall, unit: int) -> _Hooked:
    """`hooks` at the padded call's shapes (`padded_call`), the value widths of the output hook's parameters
    and the initial state's sums in whole rows of `unit` entries (`_columns`), as the launch's values are."""
    initial = call.initial(hooks.initial, -jnp.inf)
    if initial is not None:
        initial = (*initial[:2], _columns(initial[2], unit))
    output = tuple(_columns(value, unit) if param.axes == Kind.OUTPUT else value
                   for value, param in zip(call.output_params, hooks.output.sides, strict=True))
    return _Hooked(call.score_params, output, initial,
                   placed_draws(hooks.drop, call.query.shape[1], call.key_rows), query=call.query_params)


def placed_draws(drop: Dropout | None, queries: int, keys: int) -> Dropout | None:
    """`drop` with its global places (`DropPlaces`, a sequence exchange's slice) at a launch's padded
    `queries` and `keys`, both, a slice holding one whole its local places, so a program reads either's a
    tile at a time beside its spans (`_coords`), every launch of a call's, its forward's and its backward's;
    `drop` as it is where it draws at its local places."""
    if drop is None or (drop.queries is None and drop.keys is None):
        return drop

    def padded(places: jax.Array | None, count: int) -> jax.Array:
        places = jnp.arange(count, dtype=jnp.int32) if places is None else places.astype(jnp.int32)
        return jnp.pad(places, (0, count - places.shape[0]))

    return dataclasses.replace(drop, queries=padded(drop.queries, queries), keys=padded(drop.keys, keys))


def param_types(params: Iterable[Side]) -> tuple:
    """Score-hook parameters as a launch's kernels load them: each its `Kind` (`kind_of`, a plain tuple of
    axes named as the kind it is) and dtype (`kept_dtype`)."""
    return tuple((kind_of(param), kept_dtype(param.value.dtype)) for param in params)


def streams_operands(family: mosaic.Family) -> bool:
    """Whether a launch on `family` loads its score hook's operands on its streams (the spec's load contract,
    kernel-templates.md's hooks: a KEY's and a TILE's blocks ride the stream of keys): where a
    producer role loads the streams (`Family.roles`: sm90's and sm100's rings) and the consumer reading the
    operands takes their slots. A family whose consumer issues every load (mma.sync's pipeline, a TPU
    core's, consumer-fed rings) reads them where its step does, as does one placing its products on a role
    of their own (`places_on_role`), whose consumer takes no ring slot (`placed.PlacedSlots`): its issuer
    empties the keys' and values' alone, so a ring of the operands would fill until it hung."""
    return not family.places_on_role and any(role.name == "producer" for role in family.roles(1).roles)


def staged_parts(dtype) -> int:
    """The parts each of a fused step's left operands stages: fp16's two at a running scale
    (`algebra.running_parts`), another 16-bit dtype's one."""
    return 2 if jnp.dtype(dtype) == jnp.dtype(jnp.float16) else 1


def bounding_keys(form: str, keys: int) -> int | None:
    """A call's `keys` where they bound its steps by their count (`algebra.seen`: a full or causal call's),
    None for a spans call's, bounded by its intervals."""
    return None if form == "spans" else keys


def bounded_by_keys(config: "Tiles | BackwardTiles", keys: int | None) -> bool:
    """Whether a launch's steps at `config` are bounded by the call's `keys` (`algebra.seen`'s bound, a
    full or causal call's; None a spans call's, bounded by its intervals): a tile reaches past them, or its
    walk's keys padded to its programs' blocks do (`algebra.Forward.walked_keys`, `_padded`)."""
    return keys is not None and (keys % config.block_k != 0 or _padded(1, keys, config)[1] > keys)


def dq_shared(family: mosaic.Family, config: "BackwardTiles", width: int, dtype, *, head: int | None,
              keys: int | None = None) -> bool:
    """Whether Hopper WGMMA fused d64 and d128 consumers exchange dS to split dQ by columns: each adds its
    share of a query tile's dQ over every consumer's keys once, where each consumer apart adds a whole tile
    over its own keys, twice the stores and reductions a step."""
    consumers = config.consumers
    if head not in (64, 128) or family.name != "wgmma" or bounded_by_keys(config, keys):
        return False
    if (consumers < 2 or not config.queries_first or config.shared_keys
            or not (family.adds_through_shared and streams_operands(family))
            or staged_parts(dtype) > 1 or width % consumers):
        return False
    columns = swizzling.swizzle_columns(dtype, shared_swizzle(config, width, dtype))
    return (width // consumers) % columns == 0 and config.block_k % columns == 0


def shared_swizzle(config: "BackwardTiles", width: int, dtype) -> int:
    keys = transposed_swizzles(config, "keys").get("keys", swizzling.SWIZZLE_BYTES)
    return min(keys, swizzling.swizzle_for(dtype, width // config.consumers))


def score_stream(index: int) -> str:
    return f"score{index}"


def riding(family: mosaic.Family, kinds: Iterable[Kind], along: str) -> tuple[int, ...]:
    if not streams_operands(family):
        return ()
    return tuple(index for index, kind in enumerate(kinds)
                 if (along == "keys" if kind is Kind.BAND else along in kind))


def score_streams(family: mosaic.Family, params: tuple, along: str, held: int, step: int) -> dict:
    kinds = tuple(kind for kind, _ in params)
    return {score_stream(index): ((held if kinds[index] in TILED else 1, step), params[index][1])
            for index in riding(family, kinds, along)}


def score_views(family: mosaic.Family, refs: tuple, kinds: tuple, along: str, row, head, held,
                band: tuple[int, int] | None = None) -> dict:
    """Map riding score streams to `(ref, step_index_fn)` views."""
    views = {}
    paired = band_paired(refs, kinds)
    for index in riding(family, kinds, along):
        ref = refs[index]
        shared_row, shared_head = shared_place(ref.shape, row, head)
        if kinds[index] is Kind.BAND:
            assert band is not None and paired[index] is not None, "a band rides by its origins and steps"
            (rows, step), origins = band, paired[index]
            origin_row, _ = shared_place(origins.shape, row, 0)
            off = lax.div(family.scalar_of(origins.at[origin_row, 0, pl.ds(held * rows, 1)]), step)
            last = ref.shape[-1] // step - 1
            views[score_stream(index)] = (ref.at[shared_row, shared_head],
                                          lambda at, off=off, last=last: (held, jnp.clip(at - off, 0, last)))
        elif kinds[index] is Kind.TILE:
            views[score_stream(index)] = (ref.at[shared_row, shared_head], lambda step: (held, step))
        else:
            views[score_stream(index)] = (ref.at[shared_row], lambda step, at=shared_head: (at, step))
    return views


def held_params(family: mosaic.Family, refs: tuple, kinds: tuple, row, head, first, count: int, *,
                along: str = "keys") -> tuple:
    """A walk's score-hook parameters it holds across its steps, read once before it (the spec's load
    contract, kernel-templates.md's hooks: a query tile's once), each step taking them (`_param`'s `held`),
    by their `kinds`: a HEAD's scalar and the vector of the tile's held axis (a QUERY's, or where the walk
    is `along` the queries a KEY's) of its `count` entries from `first`, in the accumulator's row layout;
    None for a parameter along the walk's own axis, which each step reads at its own entries."""
    vector = Kind.QUERY if along == "keys" else Kind.KEY
    origins = set(band_origins_of(kinds).values())

    def held(ref, kind, index):
        if kind is Kind.HEAD:
            return ref[head]
        if kind is not vector or index in origins:
            # A band's origins its tiles read as a scalar (`_band_param`), no vector of them.
            return None
        shared_row, shared_head = shared_place(ref.shape, row, head)
        places = {"batch": shared_row, "heads": shared_head, kind[-1]: pl.ds(first, count)}
        return family.rows_of(ref.at[axes.placed(kind, places)])

    return tuple(held(ref, kind, index) for index, (ref, kind) in enumerate(zip(refs, kinds, strict=True)))


def keys_first_sides(family: mosaic.Family) -> tuple[Kind, ...]:
    """Score inputs physically reordered for the keys-first walk. TPU transposes dense tiles locally."""
    return (Kind.BAND,) if family.copies_tiled_rows else TILED


def _param(family: mosaic.Family, ref, kind: Kind, row, head, first, like, k_first=None, *,
           keys_first: bool = False, held=None, slot=None, at: tuple = (0, 0), origins=None,
           column: int | None = None, layout=None):
    """Read a hook side parameter as a scalar (`HEAD`) or full tile broadcast matching `like`, a tile's in
    `layout` (its rows' in its rows' reduction) where given, else in the family's."""
    queries, keys = like.shape[::-1] if keys_first else like.shape
    if kind is Kind.BAND:
        return _band_param(family, ref, origins, row, head, first, k_first, queries, keys,
                           keys_first=keys_first, slot=slot, at=at)
    if held is not None:
        return held if kind is Kind.HEAD else algebra.expand(held, like)
    if slot is not None:
        rows, columns = like.shape
        if kind is Kind.TILE:
            return family.tile_of(slot.at[pl.ds(at[0], rows), pl.ds(at[1], columns)])
        return algebra.across(family.columns_of(slot.at[0, pl.ds(at[1], columns)]), like)
    if kind is Kind.HEAD:
        return ref[head]
    if kind is not Kind.OUTPUT:
        row, head = shared_place(ref.shape, row, head)
    # A TPU reads the original dense side in query order. Reorient the tile in VMEM, not the full input.
    transposed = keys_first and kind is Kind.TILE
    local = transposed and kind not in keys_first_sides(family)
    laid = kind[:2] + kind[2:][::-1] if transposed and not local else kind
    places = {"batch": row, "heads": head, "queries": pl.ds(first, queries), "keys": pl.ds(k_first, keys)}
    if column is not None:
        places["width"] = pl.ds(
            pl.multiple_of(column, like.shape[-1]) if isinstance(column, jax.Array) else column,
            like.shape[-1])
    block = ref.at[axes.placed(laid, places)]
    if kind in (Kind.TILE, Kind.OUTPUT):
        value = family.tile_of(block, layout)
        return value.T if local else value
    # A query's or a key's along the tile's rows or its columns, as the tile lays its queries.
    along_rows = (kind is Kind.QUERY) != keys_first
    return (algebra.expand(family.rows_of(block, None if layout is None else layout.reduce(1)), like)
            if along_rows else algebra.across(family.columns_of(block), like))


def _band_param(family: mosaic.Family, ref, origins, row, head, first, k_first, queries: int, keys: int, *,
                keys_first: bool, slot=None, at: tuple = (0, 0)):
    """A band side's tile (`_param`'s): its query tile's origin read as a scalar, the tile at the keys'
    column within the band, from the walk's stream where it rides it (`slot`, `score_views`' block at the
    column, the tile's share from `at`) or from the band itself, zeros past it."""
    origin_row, _ = shared_place(origins.shape, row, 0)
    origin = family.scalar_of(origins.at[origin_row, 0, pl.ds(first, 1)])
    row, head = shared_place(ref.shape, row, head)
    column, inside = band.band_column(origin, k_first, keys, ref.shape[-2 if keys_first else -1])
    if slot is not None:
        tile = family.tile_of(slot.at[pl.ds(at[0], queries), pl.ds(at[1], keys)])
    else:
        places = {"batch": row, "heads": head, "queries": pl.ds(first, queries), "band": pl.ds(column, keys)}
        laid = Kind.BAND[:2] + Kind.BAND[2:][::-1] if keys_first else Kind.BAND
        tile = family.tile_of(ref.at[axes.placed(laid, places)])
    # Zeros past the band, selected (a splat predicate's, `mosaic.selected`), not scaled: a clamped column's
    # -inf bias times zero is NaN.
    return mosaic.selected(inside, tile, jnp.zeros(tile.shape, tile.dtype))


def band_paired(refs: tuple, kinds: tuple[Kind, ...]) -> tuple:
    """Each score side's origins where it is a band's (its QUERY side after it, `band_origins_of`), else
    None: what `_param` reads a band by."""
    pairs = band_origins_of(kinds)
    return tuple(refs[pairs[index]] if index in pairs else None for index in range(len(kinds)))


ORIGINS_READ = 0
"""What a band's origins side gives its hook (`Kind.BAND`'s, `template.Banded`, which takes and leaves it):
none of its values, its tiles reading them as a scalar a query tile (`_band_param`)."""


def params_read(refs: tuple, kinds: tuple[Kind, ...], read: Callable) -> tuple:
    """Each score side's tile, `read(index, ref, kind, origins)`'s (a `_param` of it), a band's read by its
    origins (`band_paired`), and its origins' side `ORIGINS_READ`, which its hook leaves."""
    origins = band_paired(refs, kinds)
    skipped = set(band_origins_of(kinds).values())
    return tuple(jnp.int32(ORIGINS_READ) if index in skipped else
                 kept_value(read(index, ref, kind, origins[index]))
                 for index, (ref, kind) in enumerate(zip(refs, kinds, strict=True)))


class _Spans(NamedTuple):
    """A spans call's arrays as its programs read them: each query's interval `start`, `end` `[B, Qp]` (a
    call's runs `[B, R, Qp]`, `_spans_of`), and its block map at the launch's tiles (`attention.block_map`):
    the key tiles each query block reads, `lo`, `hi`, and sees whole, `full_lo`, `full_hi` (`[B, Qp //
    block_q]`), and the query tiles reading each key block, `q_lo`, `q_hi` (`[B, Kp // block_k]`, a key
    block's walk's: None for a launch walking query blocks); with
    documents, the queries' and keys' ids (`[B, Qp]`, `[B, Kp]`) and the blocks' uniform ones (`query_doc`,
    `key_doc`); where a call's runs outgrow its walks' registers (`reads_bits`), its keys' bits, which the
    walks read in place of the runs (`[B, W, Qp]`, `attention.key_bits`; its bounds then None); and where
    a keys-first launch walks a program's readers indexed (`indexed_readers`), the query tiles each program
    reads in order, `reader_walk` (`[B, programs * Qp // block_q]`), and their count, `reader_count`
    (`[B, programs]`, `attention.bits_readers`): its walk steps those alone (`_Program.reader_walk`)."""

    start: jax.Array | None
    end: jax.Array | None
    lo: jax.Array | None
    hi: jax.Array | None
    full_lo: jax.Array | None
    full_hi: jax.Array | None
    q_lo: jax.Array | None
    q_hi: jax.Array | None
    query_ids: jax.Array | None = None
    key_ids: jax.Array | None = None
    query_doc: jax.Array | None = None
    key_doc: jax.Array | None = None
    walk_lo: jax.Array | None = None
    walk_offset: jax.Array | None = None
    walk_count: jax.Array | None = None
    bits: jax.Array | None = None
    reader_walk: jax.Array | None = None
    reader_count: jax.Array | None = None


def indexed_views(views: dict, tile: Callable | None) -> dict:
    """`views` (`rings.viewed`'s, each a ref and its step's block indices) of a walk whose step `j` reads key
    tile `tile(j)` (`_Program.tile_of`); the same views where the walk's steps are its tiles (None)."""
    if tile is None:
        return views
    found = tile
    return {name: (ref, lambda step, index=index: index(found(step))) for name, (ref, index) in views.items()}


def indexed_walk(spans: KeySpans, pair: int, block_k: int) -> tuple[jax.Array, ...]:
    """A call of runs' walks over the key tiles its query blocks of `pair` queries select (the indexed form,
    docs/design/kernel-templates.md §5): each block's ranges of tiles (`BlockMap.ranges`, merged, sorted),
    flattened `[B, Qp // pair * R]`, their first tiles (`walk_lo`) and each range's first step among the
    block's (`walk_offset`, its ranges' lengths before it), and each block's step count (`walk_count`,
    `[B, Qp // pair]`): its walk steps those alone, the tiles between its ranges none of its queries reads."""
    ranges = block_map(spans, pair, block_k).ranges
    assert ranges is not None, "a call's indexed walk reads its runs"
    lo, hi = ranges[..., 0], ranges[..., 1]
    lengths = hi - lo
    offsets = jnp.cumsum(lengths, axis=-1) - lengths
    rows = lo.shape[0]
    return lo.reshape(rows, -1), offsets.reshape(rows, -1), jnp.sum(lengths, axis=-1)


def reached(spec: algebra.Forward, queries: int) -> int | None:
    """The query and key pairs a call of `queries` queries (unpadded) reaches, by its form: every pair of a
    full call; a causal call's, each query's keys up to its own place (`algebra.seen`'s `k_pos <= q_pos`,
    the first key aligned to the first query); None for a spans call, whose pairs its arrays decide, which
    no launch states before it runs."""
    if spec.form == "full":
        return queries * spec.keys
    if spec.form == "causal":
        return sum(min(spec.keys, row + 1) for row in range(queries))
    return None


class TileWalk(NamedTuple):
    """Launch walk geometry counted by `walks` (`extents`, `blocks`, `holders`, `keyed`, `common`,
    `sharing`, `splits`)."""

    extents: tuple[int, int]
    blocks: tuple[int, int]
    holders: int = 1
    keyed: bool = False
    common: bool = False
    sharing: int = 1
    splits: int = 1


class Walked(NamedTuple):
    """Walk step counts (`steps`, `longest`, `whole`, per-program `streamed`)."""

    steps: int
    longest: int
    whole: int
    streamed: tuple[int, ...] = ()


def walks(spec: algebra.Forward, tile_walk: TileWalk, *, whole: bool = False) -> Walked | None:
    """Count total, longest-program, whole-tile, and per-program steps for `tile_walk`, or None for spans."""
    ranges = _tile_ranges(spec, tile_walk)
    if ranges is None:
        return None
    if whole and tile_walk.keyed:
        raise ValueError("a key block's walk sees its tiles whole by `whole_run`'s run, which `walks` "
                         "does not count")
    (block_q, block_k), (holders, splits) = tile_walk.blocks, (tile_walk.holders, tile_walk.splits)
    steps = longest = seen = 0
    streamed = []
    for first in range(0, len(ranges), holders):
        program = ranges[first:first + holders]
        counts = [seen_whole(spec.form, (first + at) * block_q, hi, block_q, block_k, spec.keys, spec.queries,
                             minimum=min, maximum=max, div=operator.floordiv, where=_chosen) if whole else 0
                  for at, (_, hi) in enumerate(program)]
        for split in range(splits):
            # Each holder's slice first, then the tiles any of them reads, as the kernel streams them
            # (`_Program.reach`, `_streamed`): a common walk's every holder walks them all.
            reaches = [slice_of(lo, hi, split, splits, operator.floordiv) for lo, hi in program]
            lo, hi = _streamed(reaches, min, max, _chosen, walked=tile_walk.common)
            walked = [(lo, hi)] * len(program) if tile_walk.common else reaches
            steps += sum(stop - start for start, stop in walked)
            seen += sum(max(0, min(count, stop) - start) for (start, stop), count in zip(walked, counts,
                                                                                         strict=True))
            longest = max(longest, hi - lo)
            streamed.append(hi - lo)
    return Walked(steps * tile_walk.sharing, longest, seen * tile_walk.sharing, tuple(streamed))


def seen_whole(form: str, first, walked, block_q: int, block_k: int, keys: int, queries: int | None, *,
               minimum: Callable = jnp.minimum, maximum: Callable = jnp.maximum, div: Callable = lax.div,
               where: Callable = jnp.where):
    """The key tiles from the first that every query of a block of `block_q` from `first` sees whole, of the
    `walked` it reads, by `minimum`, `maximum`, `div` and `where` (a traced walk's, `_Program.seen_whole`; a
    price's integers', `walks`): those wholly within the call's `keys` (a padded call's last tiles may all be
    past them), below its diagonal under the causal `form`; none where the block holds padding rows past the
    call's `queries` (its padding sees no key, `algebra.seen`; None, a call of whole blocks)."""
    whole = keys // block_k
    if form == "causal":
        whole = minimum(div(first, block_k), whole)
    whole = minimum(maximum(whole, 0), walked)
    return whole if queries is None else where(first + block_q > queries, 0, whole)


def _tile_ranges(spec: algebra.Forward, tile_walk: TileWalk) -> list[tuple[int, int]] | None:
    """Each holder's walk of `tile_walk` as the tiles `[lo, hi)` it reads, by its program's own rules (a query
    block's key tiles up to its diagonal, `attention.key_tiles`; a key block's query tiles from it,
    `first_reader`); None for a spans call."""
    if spec.form == "spans":
        return None
    (queries, keys), (block_q, block_k) = tile_walk.extents, tile_walk.blocks
    query_tiles, causal = queries // block_q, spec.form == "causal"
    if tile_walk.keyed:
        # A key block's readers, as its program finds the first (`first_reader`) and the last (`read_tiles`).
        steps = read_tiles(spec.queries, block_q, query_tiles)
        return [(first_reader(tile * block_k, block_q, steps, spec.keys, causal, minimum=min,
                              div=operator.floordiv, where=_chosen), steps)
                for tile in range(keys // block_k)]
    # A query block's key tiles, as its program walks them (`_Program.walked`).
    return [(0, min(key_tiles(spec.form, tile * block_q, block_q, block_k, spec.keys, minimum=min,
                              div=operator.floordiv)[1], keys // block_k))
            for tile in range(query_tiles)]


def read_tiles(queries: int | None, block_q: int, q_steps: int) -> int:
    """The query tiles of a call's `q_steps` (its padded queries') holding any of its `queries` (every one
    where None, `algebra.Forward.queries`): a key block's readers end there, a tile wholly padding seeing no
    key (`algebra.seen`'s rows), so none walks it (a 1,600-query backward padded to 1,664 for its 128-row
    programs walked its last 64 rows of padding, ptxas dropping their logits' and output cotangents'
    products as never read)."""
    return q_steps if queries is None else min(-(-queries // block_q), q_steps)


def first_reader(k_first, block_q: int, q_steps: int, keys: int, causal: bool, *,
                 minimum: Callable = jnp.minimum, div: Callable = lax.div, where: Callable = jnp.where):
    """The first query tile that sees the key block from `k_first` in a full or causal call of `keys` keys,
    by `minimum`, `div` and `where` (a traced walk's, `_Program._first_reader`; a price's integers', `walks`):
    every one, or those from its diagonal (a causal call of more keys than queries leaves its last keys
    unseen); a block wholly past the keys none, from the last."""
    lo = minimum(div(k_first, block_q), q_steps) if causal else 0
    return where(k_first >= keys, q_steps, lo)


def _chosen(condition: bool, chosen, otherwise):
    """`jnp.where`'s choice of host values (`first_reader`)."""
    return chosen if condition else otherwise


def alike_places(family: mosaic.Family, consumers: int, *, turning: bool = False,
                 asymmetric: bool = False) -> tuple[tuple[int, ...], ...] | None:
    """Symmetric warpgroup classes for `Stated.alike`: the consumers of a producer-fed warpgroup MMA launch,
    or of a forward whose products a role of their own issues (`placed.Tcgen05Placed`'s rows, its issuer's
    warp in a warpgroup past them), each walking its own steps, every other warpgroup its own class; a walk
    whose first consumer alone copies or stores is `asymmetric`."""
    from dew.nn.kernels.templates import mosaic_sm90

    symmetric = family.places_on_role or (isinstance(family, mosaic_sm90.Wgmma) and not family.feeds_itself)
    if consumers <= 1 or turning or asymmetric or not symmetric or family.pairs_product:
        return None
    total = (family.warpgroups(consumers) if family.places_on_role
             else sum(role.count for role in family.roles(consumers).roles if not role.warp))
    return (tuple(range(consumers)), *((index,) for index in range(consumers, total)))


def stated(spec: algebra.Forward, batch: int, heads: int, *, tile_walk: TileWalk,
           segmented: bool = False, programs: int | None = None,
           alike: tuple[tuple[int, ...], ...] | None = None, on_role: bool = False) -> Stated | None:
    """Launch cost statement (`cost.Stated`) over `tile_walk`, segmented or persistent when requested; a
    walk `on_role` (`Family.places_on_role`, whose issuer walks beside its consumers) states the steps its
    producers stream, each program's union of its holders' (`Walked.streamed`, a pair's CTAs' each)."""
    walked = walks(spec, tile_walk, whole=segmented)
    if walked is None:
        return None
    width = batch * heads
    steps = walked.steps * width
    whole = walked.whole * width
    segments = SegmentSteps((whole, steps - whole)) if segmented else None
    streamed = sum(walked.streamed) * width if on_role else None
    if programs is None:
        return Stated(steps, longest=walked.longest, segments=segments, alike=alike, streamed=streamed)
    order = walked.streamed[::-1] if spec.form == "causal" else walked.streamed
    visits = [0] * programs
    for index in range(len(order) * width):
        visits[index % programs] += order[index // width]
    return Stated(steps, longest=max(visits), tiles=len(order) * width, segments=segments, alike=alike,
                  streamed=streamed)


def dense_estimate(batch: int, heads: int, tile_walk: TileWalk, issued: int, operands: Sequence,
                   out_type) -> pl.CostEstimate:
    """A spans call's cost as XLA's cost analysis reads it (the custom call's `cost_estimate`, which
    `emission.built_with` passes through): every tile of its walk's padded extents taken whole, the `issued`
    product columns its launch computes a logit (recomputed products included) and one exponential, and its
    `operands` (a gradient's buffer among them, filled in place) and outputs (`out_type`) moved once. Never a
    statement (`cost.Stated`): a spans walk's tiles are its data's (`walks` None), so it registers no launch
    the derivation prices, and its launch's count is unsized (`estimated`)."""
    (queries, keys), (block_q, block_k) = tile_walk.extents, tile_walk.blocks
    logits = batch * heads * -(-queries // block_q) * block_q * -(-keys // block_k) * block_k
    return cost.estimate(2 * logits * issued, *operands, *jax.tree.leaves(outputs.structs(out_type)),
                         transcendentals=logits)


def estimated(launch: Callable) -> Callable:
    """`launch`, a spans call's (its cost XLA's `dense_estimate`), each call declared unsized to Dew's FLOP
    count (`instrumentation.UNSIZED`, as a launch stating its common walk alone is): the estimate counts
    every pair its tiles cover and every product it recomputes, never the call's work."""

    @functools.wraps(launch)
    def declared(*operands):
        with set_xla_metadata(**{UNSIZED: "1"}):
            return launch(*operands)

    return declared


def modelled(spec: algebra.Forward, batch: int, heads: int, queries: int, widths: int) -> int | None:
    """The model's share of a launch's work (its emission's, `stated`), which its launch declares to Dew's
    FLOP count (`Family.kernel`'s `model_flops`): `widths` product columns of the model's products it owns
    (the forward's `Q K^T` and `P V`, the backward's two transposes of each, as the library's fused attention
    counts them), a recomputed product or a cotangent's later parts the hardware's alone; None for a spans
    call."""
    pairs = reached(spec, queries)
    return None if pairs is None else 2 * batch * heads * pairs * widths


def _spans_of(spec: algebra.Forward, call: PaddedCall, block_q: int, block_k: int, family: mosaic.Family, *,
              readers: bool = False, pair: int | None = None) -> _Spans | None:
    """A spans call's `_Spans` at `block_q` by `block_k` tiles over its padded keys (None for a full or
    causal call, whose programs take their tiles from their places), with each key block's query readers
    where a launch walks key blocks (`readers`: the backward's; skipped by forwards to avoid unused
    reductions). A call's runs (`KeySpans`) lie run by
    run, `[B, R, Qp]`, so a program reads each run's bounds as a row (`_coords`), or, where they outgrow the
    registers of a walk on `family` (`reads_bits`), its tile's words of the keys' bits, a call of packed keys
    its own (`KeySpans.bits`); its blocks walk their runs' envelopes (`attention.block_map`), each tile
    masked by the union of its queries' runs (`algebra.seen`), or where a launch walks query blocks of `pair`
    queries the tiles their runs select alone (`indexed_walk`), a call read by its bits the tiles they hold
    a key of (`bits_block_map`, `bits_walk`)."""
    if spec.form != "spans":
        return None
    if call.per_span > 1:
        # Each interval a position's packed rows (`KeySpans.per_span`): its programs read them by position
        # and form their tiles' bounds themselves (`_Program.reach`, `_Program.bounds`), no block map in XLA.
        return _Spans(call.start, call.end, None, None, None, None, None, None)
    key_spans = KeySpans(call.start, call.end, call.query_ids, call.key_ids, call.key_rows)
    # The bits cover every key tile's words, the last tile's past the call's keys (none set) too; a call
    # reading them passes its walks no bounds.
    batch, queries, runs = call.start.shape if call.start.ndim == 3 else (*call.start.shape, 1)
    words = bits_words(-(-call.key_rows // block_k) * block_k)
    if call.bits is not None:
        bits = worded(call.bits, words)
    else:
        bits = key_bits(key_spans, words=words) if reads_bits(family, runs, words, batch * queries) else None
    pair = pair if call.start.ndim == 3 or call.bits is not None else None
    start = end = None
    if bits is not None and (block_k % 32 == 0 or call.bits is not None):
        # Its tiles and walks read off the bits it reads (`bits_block_map`).
        blocks = bits_block_map(bits, call.query_ids, call.key_ids, block_q=block_q, block_k=block_k,
                                keys=call.key_rows)
        # Its walk's tiles a table, its offsets none (`bits_walk`): the bits' own size over a tile's.
        walk_lo, walk_count = (None, None) if pair is None else bits_walk(bits, pair=pair, block_k=block_k,
                                                                          keys=call.key_rows)
        walk_offset = None
    else:
        blocks = block_map(key_spans, block_q, block_k)
        walk_lo, walk_offset, walk_count = ((None, None, None) if pair is None
                                            else indexed_walk(key_spans, pair, block_k))
    if bits is None:
        start, end = (jnp.moveaxis(bound, 2, 1) if bound.ndim == 3 else bound
                      for bound in (call.start, call.end))
    return _Spans(start, end, blocks.lo, blocks.hi, blocks.full_lo, blocks.full_hi,
                  blocks.q_lo if readers else None, blocks.q_hi if readers else None,
                  call.query_ids, call.key_ids, blocks.query_doc, blocks.key_doc, walk_lo, walk_offset,
                  walk_count, bits)


def indexed_readers(spans: _Spans | None, block_q: int, block_k: int, keys: int, walked: int
                    ) -> _Spans | None:
    """`spans` of a keys-first launch whose programs walk `walked` key blocks of `block_k` keys each, read by
    its keys' bits (`_Spans.bits`), with each program's reading query tiles of `block_q` queries laid in order
    (`_Spans.reader_walk`, `attention.bits_readers` over the call's `keys` key rows): its walk steps those
    alone (`_Program.reader_walk`), never a tile between them no query of which sees a key of its blocks;
    `spans` as they are where its walks read no bits (a call's runs' envelopes, `readers`)."""
    if spans is None or spans.bits is None:
        return spans
    walk, count = bits_readers(spans.bits, block_q=block_q, block_k=block_k, keys=keys, walked=walked)
    return spans._replace(reader_walk=walk, reader_count=count)


@dataclasses.dataclass(frozen=True)
class _Program[T: (Tiles, BackwardTiles)]:
    """Static program geometry, tile-walk bounds, segmentation, and persistent placement."""

    family: mosaic.Family
    tiles: T
    steps: int
    stages: int
    keys: int
    causal: bool
    queries: int | None = None
    splits: int = 1
    per_span: int = 1
    parts: int = 1
    products: tuple[mosaic.Product, ...] = ()
    value_columns: int | None = None
    training: bool = False
    deferred: bool = False
    block_plan: "BlockPlan | None" = None
    query_program: tuple | None = None
    place: tuple | None = None  # persistent tile's (row, head, query_tile)

    @property
    def ahead(self) -> bool:
        """Whether it issues its logits a step before its softmax reads them, on a family keeping its products
        in tensor memory (`attention_mosaic_forward.logits_ahead`)."""
        return bool(mosaic.ahead_streams(self.products))

    def parted(self, tile, rows: int):
        """`tile` as the parts its products take (`operands.Parts`, each `rows` rows of it, an fp32 tile's),
        or itself where the call's operands are 16-bit."""
        if self.parts == 1:
            return tile
        return operands.Parts(tuple(tile.at[pl.ds(part * rows, rows)] for part in range(self.parts)),
                              jnp.float32)

    def split(self, *, fresh: bool = False):
        """This program's slice of its query tile's keys (`splits`), 0 of one; its grid coordinate read where
        it is used where `fresh` (`Family.program_index`)."""
        if self.splits == 1:
            return jnp.int32(0)
        return lax.rem(self.family.program_index("q_tiles", fresh=fresh), self.splits)

    def padded(self, first) -> jax.Array | bool:
        """Whether the query tile from `first` holds padding rows past the call's queries, some or all of
        them (a call padded to whole programs)."""
        if self.queries is None:
            return False
        return first + self.tiles.block_q > self.queries

    def query_tile(self, count: int, *, fresh: bool = False):
        """This program's query tile of the grid's `count`: a causal call's longest first (its last query
        tiles see the most keys), so the grid's tail holds its shortest programs, as FlashAttention-3's
        scheduler orders them; a full call's in order. Its grid coordinate read where it is used where
        `fresh` (`Family.program_index`). A single-tile grid skips coordinate reads so split offsets stay
        folded, and power-of-two causal reversal uses XOR complement (`count - 1 - index`) so ptxas
        rematerializes it at use sites instead of holding it across the loop."""
        if self.place is not None or count == 1:
            return self.place[2] if self.place is not None else jnp.int32(0)
        index = self.family.program_index("q_tiles", fresh=fresh)
        if self.splits > 1:
            index = lax.div(index, self.splits)
        if not self.causal:
            return index
        return index ^ (count - 1) if count & (count - 1) == 0 else count - 1 - index

    def __post_init__(self):
        if not whole_tiles(self.family, self.tiles, parts=self.parts):
            raise ValueError(f"{self.tiles}: query and key tiles of whole {self.family.rows} and "
                             f"{self.family.walked_rows} rows and {self.family.shared_consumers} "
                             f"consumers at most ({self.family.name})")

    def walked(self, first):
        """The key tiles a query block from `first` reads: those holding the call's keys (none wholly past
        them, `algebra.seen`), up to its diagonal where causal (`attention.key_tiles`), and no more than the
        call's (`steps`)."""
        _, hi = key_tiles("causal" if self.causal else "full", first, self.tiles.block_q, self.tiles.block_k,
                          self.keys)
        return jnp.minimum(hi, self.steps).astype(jnp.int32)

    def seen_whole(self, first, walked):
        """The tiles from the first that every query of the block from `first` sees whole, of the `walked` it
        reads (`seen_whole`)."""
        return seen_whole("causal" if self.causal else "full", first, walked, self.tiles.block_q,
                          self.tiles.block_k, self.keys, self.queries)

    def reach(self, first, spans: _Spans | None, row, *, segments: bool = False):
        """Return this query block's step bounds, mask predicate, unmasked run and step-to-tile map. The run
        (`segmented`'s) a causal dense walk's and an inference decode's, or wherever its whole steps are one
        interval for a walk that `segments` them (a TPU core's: a step's branch on its mask would hold its
        tile's values in memory across the branch); else None, a step's mask chosen at run time (`whole`)."""
        if spans is None:
            walked = self.walked(first)
            count = self.seen_whole(first, walked)
            run = (None, count) if self.causal or segments else None
            return *self._sliced(jnp.int32(0), walked), lambda index: index < count, run, None
        if spans.lo is None:
            lo, hi, full_lo, full_hi = self._positions_bounds(first, spans, row)
            run = None if self.training and not segments else (full_lo, full_hi)
            return (*self._sliced(lo, hi), lambda i: (i >= full_lo) & (i < full_hi), run, None)
        block = lax.div(first, self.tiles.block_q)
        at = functools.partial(self._entry, row=row)
        full_lo, full_hi = at(spans.full_lo, block), at(spans.full_hi, block)

        def whole(index):
            inside = (index >= full_lo) & (index < full_hi)
            if spans.query_doc is None or spans.key_doc is None:
                return inside
            doc = at(spans.query_doc, block)
            return inside & (doc != 0) & (doc == at(spans.key_doc, index))

        tile = self.tile_of(first, spans, row)
        if tile is None:
            interval = segments and (spans.query_doc is None or spans.key_doc is None)
            run = (full_lo, full_hi) if interval else None
            return *self._sliced(at(spans.lo, block), at(spans.hi, block)), whole, run, None
        count = at(spans.walk_count, lax.div(first, self.tiles.consumers * self.tiles.block_q))
        return *self._sliced(jnp.int32(0), count), lambda i: whole(tile(i)), None, tile

    def tile_of(self, first, spans: _Spans | None, row) -> Callable | None:
        """The key tile a walk's step `index` reads for the query block from `first` (batch row `row`): None
        where it is the step's own index, but where the call's runs select its pair's tiles
        (`indexed_walk`), the step's tile among its pair's ranges, found by a search of their first steps
        (log2 R reads a step, R the ranges a pair holds; held across the walk, 2R scalars would hold 128
        registers at R 64), or where it reads its keys' bits, its entry of its pair's tiles laid in order
        (`attention.bits_walk`)."""
        if spans is None or spans.walk_count is None:
            return None
        walk_lo, walk_offset = spans.walk_lo, spans.walk_offset
        assert walk_lo is not None
        ranges = walk_lo.shape[1] // spans.walk_count.shape[1]
        base = lax.div(first, self.tiles.consumers * self.tiles.block_q) * ranges
        at = functools.partial(self._entry, row=row)
        if walk_offset is None:
            # Its pair's tiles laid in order, one a step (`attention.bits_walk`): the step's tile read.
            return lambda index: at(walk_lo, base + index)

        def tile(index):
            # The last range whose first step is at or before the step's (an empty range's first step its
            # successor's: the search lands on the latest of equal ones, which holds the step).
            low, span = jnp.int32(0), ranges
            while span > 1:
                half = span // 2
                low = jnp.where(at(walk_offset, base + low + half) <= index, low + half, low)
                span -= half
            return at(walk_lo, base + low) + index - at(walk_offset, base + low)

        return tile

    def _positions(self, first, spans: _Spans, row, step, carry):
        """`carry` through `step(carry, position, start, end, holds)` over the positions a query block from
        `first` holds rows of, in a call whose intervals each hold `per_span` queries (`KeySpans.per_span`):
        each one's index, its interval `[start, end)` (batch row `row`'s) and whether the block holds its
        rows; as many as the block can hold. Uses a loop so per-position bounds are not unrolled and held
        live in registers across the walk."""
        start, end = spans.start, spans.end
        assert start is not None and end is not None  # a call read by position holds its bounds, no bits
        positions = start.shape[1]
        held = min(positions, self.tiles.block_q // self.per_span + 1)
        at = lax.div(first, self.per_span)

        def body(offset, carry):
            position = at + offset
            # A position past the call's holds no row: read its last one's, unused.
            index = jnp.minimum(position, positions - 1)
            holds = (position < positions) & (position * self.per_span < first + self.tiles.block_q)
            # Its end within the call's keys: a call of key lengths gives them as given (`KeySpans.lengths`).
            ending = jnp.minimum(self._entry(end, index, row=row), self.keys)
            # A start of one row every row shares (`_forward_call`'s zeros) read at it.
            starting = self._entry(start, index, row=row if start.shape[0] > 1 else 0)
            return step(carry, position, starting, ending, holds)

        return lax.fori_loop(0, held, body, carry)

    def _positions_bounds(self, first, spans: _Spans, row):
        """`(lo, hi, full_lo, full_hi)` key-tile bounds for a per-position decode block (`_positions`):
        `[lo, hi)` covers every visible key, and `[full_lo, full_hi)` covers interior tiles seen whole by
        every real query row in the block. Padding rows (`first + block_q > queries`) only disable whole
        tiles during training/backward; inference decode masks padding rows out of status and decided
        verdicts instead so interior tiles skip per-element masking."""
        block_k, big = self.tiles.block_k, jnp.iinfo(jnp.int32).max

        def step(carry, _, start, end, holds):
            lo, hi, full_lo, full_hi = carry
            seen = holds & (end > start)
            return (jnp.where(seen, jnp.minimum(lo, lax.div(start, block_k)), lo),
                    jnp.where(seen, jnp.maximum(hi, pl.cdiv(end, block_k)), hi),
                    jnp.where(holds, jnp.maximum(full_lo, pl.cdiv(start, block_k)), full_lo),
                    jnp.where(holds, jnp.minimum(full_hi, lax.div(end, block_k)), full_hi))

        lo, hi, full_lo, full_hi = self._positions(
            first, spans, row, step, (jnp.int32(big), jnp.int32(0), jnp.int32(0), jnp.int32(big)))
        lo = jnp.minimum(lo, hi)
        if self.training and self.padded(first) is not False:
            full_hi = jnp.where(self.padded(first), full_lo, full_hi)
        return lo, hi, full_lo, full_hi

    def bounds(self, first, spans: _Spans, row) -> tuple[tuple, jax.Array | None]:
        """A query block's intervals and its ids as `_coords` reads them (`_query_bounds`), read once before
        its walk; a call whose intervals each hold `per_span` queries its rows' from their positions', a
        padding row's empty."""
        family, count = self.family, self.tiles.block_q
        if spans.lo is not None:
            return _query_bounds(family, spans, row, first, count)
        place = lax.div(first + family.iota((count,), 0), self.per_span)

        def step(carry, position, low, high, holds):
            start, end = carry
            mine = (place == position) & holds
            return jnp.where(mine, low, start), jnp.where(mine, high, end)

        start, end = self._positions(first, spans, row, step, (place * 0, place * 0))
        return ((family.as_row(start), family.as_row(end)),), None

    def _entry(self, ref, index, *, row):
        """Read the document table's indexed entry using the family's scalar-access layout."""
        return self.family.entry_of(ref.at[row], index)

    def _sliced(self, lo, hi) -> tuple[jax.Array, jax.Array]:
        """`[lo, hi)` key tiles, this program's slice of them (`split`, `slice_of`); all of one slice's."""
        return (lo, hi) if self.splits == 1 else slice_of(lo, hi, self.split(), self.splits)

    def readers(self, k_first, q_steps: int, spans: _Spans | None, row):
        """The query tiles reading a key block from `k_first`, `[lo, hi)` of the call's `q_steps`, and
        whether tile `index` sees it whole (`whole(index)`): a full or causal call's from its places, from
        its diagonal and none for a block wholly past the keys, to its last tile holding any of its queries
        (`read_tiles`); a spans call's from its block map, whole where the ids of both blocks agree too
        (`reach`)."""
        if spans is None:
            steps = read_tiles(self.queries, self.tiles.block_q, q_steps)
            start, end = self._whole_run(k_first, steps)
            return self._first_reader(k_first, steps), jnp.int32(steps), lambda index: (
                (index >= start) if end is None else (index >= start) & (index < end))
        block = lax.div(k_first, self.tiles.block_k)
        full_lo, full_hi = spans.full_lo, spans.full_hi
        assert full_lo is not None and full_hi is not None, "a key block's walk reads its block map"
        at = functools.partial(self._entry, row=row)

        def seen_whole(index):
            inside = (block >= at(full_lo, index)) & (block < at(full_hi, index))
            if spans.query_doc is None or spans.key_doc is None:
                return inside
            doc = at(spans.key_doc, block)
            return inside & (doc != 0) & (doc == at(spans.query_doc, index))

        assert spans.q_lo is not None and spans.q_hi is not None, "a key block's walk reads its readers"
        return at(spans.q_lo, block), at(spans.q_hi, block), seen_whole

    def reader_walk(self, program, spans: _Spans | None, row) -> tuple[jax.Array, Callable] | None:
        """An indexed keys-first walk's steps for its `program` (batch row `row`): their count and the query
        tile a step `index` reads, the program's reading tiles laid in order (`_Spans.reader_walk`,
        `attention.bits_readers`); None where its steps are its readers' tiles (`readers`)."""
        if spans is None or spans.reader_walk is None or spans.reader_count is None:
            return None
        tiles = spans.reader_walk.shape[1] // spans.reader_count.shape[1]
        count = self._entry(spans.reader_count, program, row=row)
        return count, lambda index: self._entry(spans.reader_walk, program * tiles + index, row=row)

    def segmented(self, step: Callable, run: tuple[jax.Array | None, jax.Array | None] | None, lo, hi
                  ) -> tuple:
        """Split off the unmasked interior so ptxas needn't join both branches' registers.
        None at either end extends the interior to that boundary.
        """
        if run is None:
            return ((step, lo, hi),)
        raw_start, raw_end = run
        if raw_start is None:
            end = jnp.clip(raw_end, lo, hi)
            return ((functools.partial(step, masked=False), lo, end),
                    (functools.partial(step, masked=True), end, hi))
        start = jnp.clip(raw_start, lo, hi)
        if raw_end is None:
            return ((functools.partial(step, masked=True), lo, start),
                    (functools.partial(step, masked=False), start, hi))
        end = jnp.clip(jnp.maximum(raw_end, raw_start), lo, hi)
        return ((functools.partial(step, masked=True), lo, start),
                (functools.partial(step, masked=False), start, end),
                (functools.partial(step, masked=True), end, hi))

    def whole_run(self, k_first, q_steps: int, spans: _Spans | None
                  ) -> tuple[jax.Array | None, jax.Array | None] | None:
        """Return a contiguous unmasked run only for dense and causal readers.
        Padding requires separate masked segments on single-warpgroup fused backwards.
        """
        if spans is not None or not (self.causal or self.padded_edges):
            return None
        start, end = self._whole_run(k_first, read_tiles(self.queries, self.tiles.block_q, q_steps))
        return (start, end) if self.causal else (None, end)

    @property
    def padded_edges(self) -> bool:
        """Whether the call's last key or query tile holds padding (its keys or queries no whole tiles')."""
        return self.keys % self.tiles.block_k != 0 or self.queries is not None

    def _first_reader(self, k_first, q_steps: int) -> jax.Array:
        """The first query tile that sees the key block from `k_first` (`first_reader`)."""
        return first_reader(k_first, self.tiles.block_q, q_steps, self.keys, self.causal)

    def _whole_run(self, k_first, q_steps: int) -> tuple[jax.Array, jax.Array | None]:
        """`whole_run`'s of a full or causal call of `q_steps` query tiles read (`read_tiles`): from past the
        block's diagonal (a full call's from 0) to the first query tile holding padding rows, which sees no
        block whole (`reach`); none if the block holds padding keys (`[q_steps, q_steps)` causal, `[0, 0)`
        full). A causal call's end None where no tile it reads holds padding rows: its run reaches its last
        reader."""
        block_q, block_k = self.tiles.block_q, self.tiles.block_k
        rows = q_steps if self.queries is None else min(self.queries // block_q, q_steps)
        padded = k_first + block_k > self.keys
        if not self.causal:
            return jnp.int32(0), jnp.where(padded, 0, jnp.int32(rows))
        lo = self._first_reader(k_first, q_steps)
        start = jnp.minimum(pl.cdiv(k_first + block_k - 1, block_q), q_steps)
        start = jnp.where(padded, q_steps, jnp.maximum(start, lo))
        return start, None if rows == q_steps else jnp.maximum(jnp.int32(rows), start)


def _per_span(spec: algebra.Forward, spans: _Spans | None) -> int:
    """The queries each of a launch's spans' intervals holds (`KeySpans.per_span`): its queries over its
    positions where its programs read them by position (`_spans_of`), else 1."""
    if spans is None or spans.lo is not None:
        return 1
    # A call read by position states its queries (`_prepared`) and holds its bounds.
    assert spec.queries is not None and spans.start is not None
    return spec.queries // spans.start.shape[1]


def _streamed(reaches: list, minimum: Callable = jnp.minimum, maximum: Callable = jnp.maximum,
              where: Callable = jnp.where, *, walked: bool = False) -> tuple:
    """The tiles a program streams: those any of its consumers' `reaches` (`[lo, hi)` each) reads, by
    `minimum`, `maximum` and `where` (a traced walk's; a price's integers' `min`, `max` and `_chosen`,
    `walks`). Where its consumers walk every one of them (`walked`: a common walk's, a shared dQ program's),
    an empty reach (a spans block map's `[0, 0)` for a block no query reads) takes no part, `(0, 0)` where
    every one is empty; elsewhere each consumer passes the tiles past its own reach (`Family.walk_own`), an
    empty reach's bounds among the program's."""
    if not walked:
        return (functools.reduce(minimum, [lo for lo, _ in reaches]),
                functools.reduce(maximum, [hi for _, hi in reaches]))
    seen = [lo < hi for lo, hi in reaches]
    paired = list(zip(seen, reaches, strict=True))
    last = functools.reduce(maximum, [where(read, hi, 0) for read, (_, hi) in paired])
    first = functools.reduce(minimum, [where(read, lo, last) for read, (lo, _) in paired])
    return first, last


def slice_of(lo, hi, split, splits: int, div: Callable = lax.div) -> tuple:
    """The `split`th of the `splits` contiguous slices of tiles `[lo, hi)` (`_Program._sliced`), as long as
    the others but for rounding, which partition them, by `div` (a traced walk's `lax.div`; a price's
    integers' `operator.floordiv`, `walks`), alike on a count of tiles, never negative."""
    count = hi - lo
    return lo + div(count * split, splits), lo + div(count * (split + 1), splits)


def _coords(family: mosaic.Family, spans: _Spans | None, row, first, k_first, shape: tuple[int, int],
            q_pos=None, columns=None, *, keys_first: bool = False, read: tuple[bool, bool] = (False, False),
            draw: Draw | None = None, tile_keys: int | None = None, held: tuple | None = None
            ) -> algebra.Coords:
    """Build tile `algebra.Coords` (1D broadcast coordinates where read, span bounds/ids, dropout draws)."""
    query_axis, key_axis = (1, 0) if keys_first else (0, 1)

    def places(start, axis: int) -> jax.Array:
        # Broadcast 1D coordinates along `axis` rather than using a 2D iota whose remainder chains LLVM
        # hoists across the loop, inflating register pressure.
        return lax.broadcast_in_dim(start + family.iota((shape[axis],), 0), shape, (axis,))

    # Broadcast 1D coordinates only where read (Mosaic GPU layout inference cannot place an unread vector
    # iota) and not for keys-first query vectors.
    queries_read, keys_read = read
    if q_pos is None:
        q_pos = (places(first, query_axis) if queries_read and not keys_first
                 else first + family.iota(shape, query_axis))
    key_start = key_offsets = None
    if columns is not None and not keys_first:
        k_pos = k_first + columns
    elif keys_read and not keys_first:
        # A row's keys as the start its lane decides and the offsets its registers do (`Coords.key_start`).
        base, key_offsets = family.column_offsets(shape)
        key_start = k_first + base
        k_pos = key_start + key_offsets
    elif not family.budgets_registers:
        # A TPU core's keys as the tile's start and its offsets (`Coords.key_start`), which a comparison
        # reads against a row's subtraction, not a tile's (`algebra.at_key`, `_keys_before`).
        key_start, key_offsets = k_first, family.iota(shape, key_axis)
        k_pos = key_start + key_offsets
    else:
        k_pos = places(k_first, key_axis) if keys_read else k_first + family.iota(shape, key_axis)
    keys = pl.ds(k_first, shape[key_axis])
    of_keys = family.rows_of if keys_first else family.columns_of
    drop_at = None
    if draw is not None and draw.queries is not None and draw.keys is not None:
        # A draw at a slice's global places (`_placed_draws`): its queries' and keys' a tile's vectors, which
        # the draw then reads in place of its tables (`algebra.drawn`).
        of_queries = family.columns_of if keys_first else family.rows_of
        drop_at = of_queries(draw.queries.at[pl.ds(first, shape[query_axis])]), of_keys(draw.keys.at[keys])
        draw = dataclasses.replace(draw, queries=None, keys=None)
    if spans is None:
        return algebra.Coords(q_pos, k_pos, drop=draw, keys_first=keys_first, tile_keys=tile_keys,
                              key_start=key_start, key_offsets=key_offsets, drop_at=drop_at)
    bounds, query_ids = held if held is not None else _query_bounds(family, spans, row, first,
                                                                    shape[query_axis], keys_first=keys_first)
    if isinstance(bounds, _BitsRead):
        # The keys' bits, the tile's own words a step (`reads_bits`).
        bounds = bounds.at(k_first, shape[key_axis])
    ids = None
    if query_ids is not None and spans.key_ids is not None:
        # Tie `k_first` to `first` via `lax.optimization_barrier` so resident-key walks read key ids inside
        # each step instead of hoisting them across the loop and increasing register pressure; a family that
        # budgets no registers (Mosaic TPU's, which fences no value) reads them where its compiler puts them.
        at = lax.optimization_barrier((k_first, first))[0] if family.budgets_registers else k_first
        ids = query_ids, of_keys(spans.key_ids.at[row, pl.ds(at, shape[key_axis])])
    return algebra.Coords(q_pos, k_pos, bounds, ids, draw, keys_first=keys_first, tile_keys=tile_keys,
                          drop_at=drop_at)


def streamed_runs(family: mosaic.Family, runs: int) -> bool:
    """Keep the resident interval vectors within a single score tile's column count."""
    return family.budgets_registers and 2 * runs > family.rows


def reads_bits(family: mosaic.Family, runs: int, words: int, queries: int) -> bool:
    """Whether a walk on `family` reads a call's `runs` intervals a query as its keys' bits (`_Spans.bits`,
    `words` a row of its `queries`, a tile's words a step, `_BitsRead`): where the runs outgrow its
    registers (`streamed_runs`), whose stream reads every run's two bounds each step where a tile's bits are
    at most 8 words (256 keys), as long as the device holds the bits (`generation.device_memory`, as a dense
    call's peak is held to it; any where it states none)."""
    memory = generation.device_memory()
    return streamed_runs(family, runs) and (memory is None or 4 * words * queries <= memory)


class _BitsRead(NamedTuple):
    """A query block's reader of its keys' bits (`_Spans.bits`): `word(w)` the block's query vector of word
    `w`, a tile's words read at its step (`at`)."""

    word: Callable[[jax.Array], jax.Array]

    def at(self, k_first, keys: int) -> algebra.TileBits:
        """The words of the `keys` keys from `k_first` (`algebra.tile_bits`)."""
        return algebra.tile_bits(self.word, k_first, keys)


def _query_bounds(family: mosaic.Family, spans: _Spans, row, first, count: int, *, keys_first: bool = False
                  ) -> tuple[tuple, jax.Array | None]:
    """A query block's intervals (one vector of bounds a call's run, `_spans_of`) and its ids, read from the
    spans' arrays: what `_coords` reads a step, which a walk reads once before its loop where its steps
    share its queries, avoiding repeated global loads inside the loop."""
    rows = pl.ds(first, count)
    of_queries = family.columns_of if keys_first else family.rows_of
    ids = None if spans.query_ids is None else of_queries(spans.query_ids.at[row, rows])
    if (bits := spans.bits) is not None:
        return _BitsRead(lambda word: of_queries(bits.at[row, word, rows])), ids
    start, end = spans.start, spans.end
    assert start is not None and end is not None  # a call reads its runs' bounds where it holds no bits

    def bounds_of(*run):
        return of_queries(start.at[(row, *run, rows)]), of_queries(end.at[(row, *run, rows)])

    if start.ndim == 2:
        return (bounds_of(),), ids
    runs = start.shape[1]
    if streamed_runs(family, runs):
        return algebra.RunStream(runs, bounds_of), ids
    return tuple(bounds_of(run) for run in range(runs)), ids


def _rows(family: mosaic.Family, ref, row, head, first, count: int):
    """A query block's per-row statistic `[count]` of a `[B, H, Q]` array, in a row's layout."""
    return family.rows_of(ref.at[row, head, pl.ds(first, count)])


def head_flat(family: mosaic.Family, dtype, width: int) -> bool:
    """Sub-32-bit TPU arrays whose width divides the TPU lane unit (`column_unit`, 128 lanes), bitcast
    to `[B, S, H * D]` with zero XLA transpose on both v5e and v6e."""
    return (family.copies_tiled_rows and jnp.dtype(dtype).itemsize < 4 and width > 0
            and width % family.column_unit(dtype) == 0)


def head_first(family: mosaic.Family, dtype, width: int | None = None) -> bool:
    """Sub-32-bit TPU arrays outside `head_flat` (`width % column_unit != 0`), transposed to
    `[B, H, S, D]` so axis 2 avoids `(2, 1)` bf16 subtile packing."""
    return (family.copies_tiled_rows and jnp.dtype(dtype).itemsize < 4
            and (width is None or not head_flat(family, dtype, width)))


def head_layout(family: mosaic.Family, array: jax.Array) -> jax.Array:
    """Pack `[B, S, H, D]` for `family`: bitcast (`head_flat`), swap (`head_first`), or leave in place."""
    width = array.shape[-1]
    if head_flat(family, array.dtype, width):
        return array.reshape(array.shape[0], array.shape[1], array.shape[2] * width)
    return jnp.swapaxes(array, 1, 2) if head_first(family, array.dtype, width) else array


def head_unlayout(family: mosaic.Family, array: jax.Array, heads: int) -> jax.Array:
    """Inverse of `head_layout`, restoring `[B, S, H, D]`."""
    if array.ndim == 3:
        return array.reshape(array.shape[0], array.shape[1], heads, array.shape[2] // heads)
    return jnp.swapaxes(array, 1, 2) if head_first(family, array.dtype, array.shape[-1]) else array


def head_slice(family: mosaic.Family, row, head, span, dtype, *, width: int | None = None) -> tuple:
    """Ref index for `head_flat` (`(row, span, pl.ds(head * width, width))`), `head_first`, or in-place."""
    if width is not None and head_flat(family, dtype, width):
        offset = pl.multiple_of(head * width, width) if isinstance(head, jax.Array) else head * width
        return (row, span, pl.ds(offset, width))
    return (row, head, span) if head_first(family, dtype, width) else (row, span, head)


def ref_width(ref, heads: int) -> int:
    """Per-head width of a 4D `[B, S, H, D]`/`[B, H, S, D]` or 3D `head_flat` `[B, S, H * D]` ref."""
    return ref.shape[-1] // heads if ref.ndim == 3 else ref.shape[-1]


def _views_of(family: mosaic.Family, refs: dict, row, head, *, heads: int | None = None) -> dict:
    """Stream views by name at `row` and `head` in `family`'s axis order (`head_slice`)."""
    return {name: (ref.at[head_slice(family, row, head, slice(None), ref.dtype,
                                     width=ref.shape[-1] if heads is None else ref_width(ref, heads))],
                   lambda j: (j, 0))
            for name, ref in refs.items()}

def powered_in_kernel(family: mosaic.Family, dtype, *, has_query_mod: bool = False,
                      parts: int = 1) -> bool:
    """Whether consumers apply `spec.prescale` in-kernel in their query stage."""
    return has_query_mod or (parts == 1 and jnp.dtype(dtype).itemsize == 2 and family.fixes_up
                             and not family.places_on_role)


class BlockPlan(NamedTuple):
    """A split writes fp32 blocks for an external hook. A held hook (`tile`) replays its
    program whole, or by columns when it acts on each entry independently.
    """
    out_dtype: Any
    split: bool = False
    tile: tuple[int, int] | None = None
    program: Any = None
    pointwise: bool = False

    @property
    def output_hook(self) -> bool:
        return self.tile is not None

    def replay(self, hook: Callable, shape: tuple[int, ...]) -> Callable:
        """Keep shape-dependent literals from the full tile when replaying a column block."""
        closed, tile = self.program, self.tile
        if closed is None or tile is None:
            return hook
        if shape == tile:
            return lambda *args: jax_core.jaxpr_as_fun(closed)(*args)[0]
        if not self.pointwise:
            return hook
        return lambda out, *params: on_tile(closed.jaxpr, closed.consts, tile, shape, out, *params)[0]

    def epilogue_chunk(self, family: mosaic.Family, value_width: int, dtype, *, rows: int,
                       training: bool = False, masked: bool = False, kept: bool | None = None) -> int:
        placed = family.places_on_role if kept is None else kept
        if (training or masked or placed or finishes_whole(family, rows, value_width)
                or not family.budgets_registers or (self.output_hook and not self.pointwise)):
            return 0
        ed = dtype if self.out_dtype is None else self.out_dtype
        swizzle = output_stage_swizzle(family, value_width, ed) or stores.STAGED_BYTES
        return stores.staged_columns(value_width, (ed,), swizzle=swizzle)


def finishes_whole(family: mosaic.Family, rows: int, value_width: int) -> bool:
    """Whether an epilogue finishes its sums whole: each tile within 64 registers a thread."""
    return value_width <= 128 if scopes_products(family) else rows * value_width <= 64 * 128


def output_stage_swizzle(family: mosaic.Family, value_width: int, out_dtype) -> int | None:
    """64B swizzle width for wide (>128) 16-bit register-operand or TMEM-scoped forwards; shared-memory
    warpgroup MMA (`Wgmma`) reuses its 128B-swizzled query stage at 64-column chunks instead."""
    swizzle = swizzling.SWIZZLE_BYTES // 2
    itemsize = jnp.dtype(out_dtype).itemsize
    if (value_width <= 128 or not family.budgets_registers or not family.adds_through_shared
            or family.places_on_role or itemsize != 2
            or (not family.operands_in_registers and not scopes_products(family))
            or stores.staged_columns(value_width, (out_dtype,), swizzle=swizzle) * itemsize != swizzle):
        return None
    return swizzle


def forward_block_plan(tile: tuple[int, int], columns: int | None, out_dtype, output: tuple | None, *,
                       training: bool = False) -> BlockPlan:
    """Price and emit the same epilogue at the full padded tile, before splitting value columns."""
    if output is None:
        return BlockPlan(out_dtype)
    hook, kinds, dtypes = output
    program, pointwise = output_program(hook, kinds, dtypes, tile)
    if not training and value_columns(tile[1], columns) < tile[1] and not pointwise:
        return BlockPlan(jnp.float32, split=True)
    return BlockPlan(out_dtype, tile=tile, program=program, pointwise=pointwise)


def tile_values(values, tile):
    rows, columns = tile
    return {v for v in values if not isinstance(v, jax_core.Literal)
            and isinstance(v.aval, ShapedArray) and v.aval.ndim == 2 and v.aval.shape[0] == rows
            and (columns is None or v.aval.shape[1] == columns)}


def tile_lifetimes(jaxpr: jax_core.Jaxpr, tile: tuple[int, int | None], late: Iterable = ()):
    """A live equation, its tile operands still needed before it runs, its unrelated tiles that survive it,
    and the tiles held as its result is made. Walk backwards so last uses need no separate index. An input
    in `late` (a prologue's parameter its consumer loads where the program first reads it) is held from
    that first read, not from the program's start."""
    eqns = live(jaxpr.eqns, jaxpr.outvars)
    late = set(late)
    first = {}
    for index, eqn in enumerate(eqns):
        for v in eqn.invars:
            if isinstance(v, jax_core.Var) and v in late:
                first.setdefault(v, index)
    needed = tile_values(jaxpr.outvars, tile)
    for index in reversed(range(len(eqns))):
        eqn = eqns[index]
        made = tile_values(eqn.outvars, tile)
        across = needed - made
        needed = across | tile_values(eqn.invars, tile)
        yield eqn, needed, across, needed | made
        needed = needed - {v for v, at in first.items() if at == index}


def output_program(hook, kinds: tuple[Kind, ...], dtypes: tuple[str, ...], tile: tuple[int, int]):
    """Trace the hook and establish whether its program can replay on smaller column blocks."""
    if not callable(hook):
        return None, False

    # Within `tuning.one_call`, key by hook source and trace inputs rather than the full `choice_context` so
    # a compile refusal between pricing and emission does not split one call's program into two.
    named = tuple(jnp.dtype(dtype).name for dtype in dtypes)

    def trace():
        params = [jax.ShapeDtypeStruct(() if kind is Kind.HEAD else tile, kept)
                  for kind, kept in zip(kinds, dtypes, strict=True)]
        closed = None
        with contextlib.suppress(TypeError, ValueError):
            # Fresh lambda keys JAX's tracing cache by identity rather than callable equality.
            closed = jax.make_jaxpr(lambda *values: hook(*values))(
                jax.ShapeDtypeStruct(tile, jnp.float32), *params)
        return closed, closed is not None and _acts_by_entry(closed.jaxpr, tile)

    return held_hook(hook, ("output_program", kinds, named, tile), trace, store=_ENTRYWISE,
                     extract=operator.itemgetter(0))


def held_hook(hook: Callable | None, key: tuple, make: Callable, *, store: collections.OrderedDict,
              cap: int | None = None, extract: Callable | None = None):
    """Hold immutable hook facts by weak identity and trace context. A stored program's
    `extract` supplies its closed jaxpr so array captures stay local to the current call.
    """
    from dew.algebra import fusion

    source = hook.source if isinstance(hook, tuning.Prepared) else hook
    limit = ENTRYWISE_HELD if cap is None else cap

    def resolve():
        if not tuning.holdable(hook):
            # A closure or callable may reach an array its caller's trace made: never held across calls.
            return make()
        try:
            if extract is None:
                # Immutable analysis results share across equivalent FieldHooks
                # and their Prepared wrappers. Guard each identity against reuse.
                leaves = []
                identity = tuning._held_key(source, leaves), tuple(map(_Identity, leaves))
            else:
                identity = None if hook is None else _Identity(hook)
        except TypeError:
            return make()

        def made():
            built = make()
            program = None if extract is None else extract(built)
            if program is not None and _captures_array(program.jaxpr, program.consts):
                raise _Captured(built)
            return built

        try:
            return _cache.holding(store, (identity, key, fusion.choice_context()), made, limit)
        except _Captured as captured:
            return captured.program

    return tuning.once_a_call(source, key, resolve)


class _Captured(Exception):
    """An output hook's program closing over an array of JAX's (`output_program`, `_captures_array`): run,
    never held."""

    def __init__(self, program):
        super().__init__("an output hook's program captured an array")
        self.program = program


def _captures_array(jaxpr: jax_core.Jaxpr, consts) -> bool:
    """Whether a program's constants, literals, or unmaterialized custom-derivative rules hold a JAX array or
    tracer, which a cached entry would otherwise keep alive past its trace."""
    def held(value) -> bool:
        return isinstance(value, jax.Array | Tracer)

    if any(held(const) for const in consts):
        return True
    for eqn in jaxpr.eqns:
        if any(isinstance(atom, jax_core.Literal) and held(atom.val) for atom in eqn.invars):
            return True
        if "custom" in eqn.primitive.name and any(callable(value) for value in eqn.params.values()):
            # Deferred custom-derivative rules (`custom_vjp`/`custom_jvp`) may close over arrays.
            return True
        for nested in jax_core.jaxprs_in_params(eqn.params):
            if _captures_array(nested, nested.consts):
                return True
    return any(isinstance(atom, jax_core.Literal) and held(atom.val) for atom in jaxpr.outvars)


class _Identity:
    """A hook as a cache's key by its identity, held weakly (`_cache.Same` holds its value alive): equal to
    another of the same live hook alone, never by value equality (two equal-field dataclasses may compute
    differently), and a dead hook's key compares equal to nothing."""

    __slots__ = ("_hash", "_hook")

    def __init__(self, hook: Callable):
        self._hook = weakref.ref(hook)
        self._hash = id(hook)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        return (isinstance(other, _Identity) and (hook := self._hook()) is not None
                and hook is other._hook())


_ENTRYWISE: collections.OrderedDict = collections.OrderedDict()
ENTRYWISE_HELD = 256
"""The output hooks' programs and sliceability `output_program` holds (`_cache.holding`), each by its hook's
identity (`_Identity`), the least recently read dropped first."""


def _acts_by_entry(jaxpr: jax_core.Jaxpr, tile: tuple[int, int]) -> bool:
    """Whether every equation of `jaxpr` reads and writes `tile`s and scalars alone, each entrywise
    (`layout.entrywise`: JAX's own statement of its operation, or a scalar's broadcast) or a call or a
    conditional over programs so (`called`, `branches`), and every constant and literal it or a program it
    nests reads, and every literal it returns, a scalar (an array's is read by place)."""
    if any(np.ndim(const) != 0 for const in jaxpr.consts):
        return False
    if any(isinstance(a, jax_core.Literal) and np.ndim(a.val) != 0 for a in jaxpr.outvars):
        return False
    for eqn in jaxpr.eqns:
        if any(isinstance(a, jax_core.Literal) and np.ndim(a.val) != 0 for a in eqn.invars):
            # A folded array literal is read whole rather than per column block.
            return False
        shapes = [tuple(getattr(var.aval, "shape", ())) for var in (*eqn.invars, *eqn.outvars)]
        if any(shape not in ((), tile) for shape in shapes):
            return False
        body = called(eqn)
        if body is not None:
            if not _acts_by_entry(body, tile):
                return False
        elif eqn.primitive is jax.lax.cond_p:
            if not all(_acts_by_entry(branch, tile) for branch in branches(eqn)):
                return False
        elif not layout.entrywise(eqn):
            return False
    return True


def value_columns(padded: int, columns: int | None) -> int:
    """The value columns a launch emits for padded width `padded` and optional block cap `columns`:
    capped at `padded` so slicing, resource planning and register sizing agree on oversized pins."""
    return min(columns, padded) if columns else padded


STATISTICS = MappingProxyType({"peak": jnp.float32, "total": jnp.float32, "anchor": jnp.float32,
                               "delta": jnp.float32, "chosen": jnp.int32})
"""The per-query statistics a dK/dV step reads (`attention_mosaic_scores._scores`' `peak`, `total`, `anchor`,
`delta` and `chosen`, the anchor key's index), in the order of their arrays, and their dtypes: the dK/dV
launch over a shared dQ streams each beside its queries, and the fused launch the first its block holds
(`attention_mosaic_fused.fit_streamed`); row vectors a fused launch's queries first holds
(`backward_registers`), column vectors keys first, one at a time."""
STATISTICS_STREAM_ORDER: tuple[str, ...] = tuple(dict.fromkeys(("peak", "total", "delta", *STATISTICS)))
"""Stream priority for per-query statistics (`STATISTICS`): `peak`, `total`, and `delta` first so
the fused backward launch streams the hottest rows before `anchor` and `chosen`."""


def streamed_statistics_order(count: int | None = None, *, anchored: bool = True,
                              folded: bool = False) -> tuple[str, ...]:
    """The first `count` (or all) per-query statistics streamed in priority order, excluding `chosen` when
    `not anchored`; a folded walk's (`_Backward.folded`) the two it reads, its normalizer in `peak`'s place
    and its centre in `anchor`'s."""
    order = ("peak", "anchor", "chosen") if folded else STATISTICS_STREAM_ORDER
    names = order if anchored else tuple(name for name in order if name != "chosen")
    return names if count is None else names[:count]


def walk_held[C](family: mosaic.Family, streams, segments, start: C, shapes: tuple, interpret: bool, *,
                 first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                 unrolled: bool = False, products: Sequence[mosaic.Product] = (),
                 deferred: Sequence[str] = (), drain: Callable | None = None,
                 held: tuple | None = None) -> tuple[C, tuple[jax.Array, ...]]:
    """Run `family.walk`, scoping fp32 accumulators in VMEM on `mosaic_tpu.VmemRings` when unprovided."""
    if not family.budgets_registers and shapes:
        from dew.nn.kernels.templates import mosaic_tpu

        if isinstance(family, mosaic_tpu.VmemRings):
            vmem = family

            def _vmem_walk(at_held: tuple) -> tuple[C, tuple[jax.Array, ...]]:
                return vmem.walk(streams, segments, start, shapes, interpret, first=first,
                                 in_flight=in_flight, initial=initial, unrolled=unrolled, products=products,
                                 deferred=deferred, drain=drain, held=at_held)

            if held is not None:
                return _vmem_walk(held)
            return swizzling.run_scoped(
                lambda *homes: _vmem_walk(homes),
                *(vmem.staged_memory(shape, jnp.float32) for shape in shapes))
    return family.walk(streams, segments, start, shapes, interpret, first=first, in_flight=in_flight,
                       initial=initial, unrolled=unrolled, products=products, deferred=deferred, drain=drain)
