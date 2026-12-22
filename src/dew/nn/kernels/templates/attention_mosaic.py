"""Mosaic GPU/TPU attention templates (`MosaicForward`, `MosaicBackward`): tile derivation, legality,
resource budgeting, and launch dispatch."""

import collections
import dataclasses
import functools
import math
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence, Set
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
import tokamax

from dew import _cache
from dew._devices import deterministic_ops_requested
from dew._facts import Held
from dew._rime import facts as cost
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.selection import Refusal
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_mosaic_dkv as dkv_launch,
    corrections,
    mosaic,
    mosaic_sm90,
    mosaic_sm100,
    placed,
    product,
    refusals,
    resources,
    swizzling,
)
from dew.nn.kernels.templates.attention import (
    ACCURATE,
    NATURAL,
    TILED,
    BackwardRows,
    Gradients,
    Hooks,
    Kept,
    KeySpans,
    Kind,
    OutputResiduals,
    Split,
    gradients,
    head_width,
    kept_dtype,
    key_prologue_taken,
    kinds_of,
    prescale,
    prologued,
    prologues_taken,
    query_gradient,
    walked_initial,
)
from dew.nn.kernels.templates.attention_launch import AttentionLaunch
from dew.nn.kernels.templates.attention_mosaic_backward import MIN_FUSED_PRESCALE, launch_gradients
from dew.nn.kernels.templates.attention_mosaic_coop import coop_products, coop_staging
from dew.nn.kernels.templates.attention_mosaic_derivation import (
    WARPGROUP_WARPS,
    ForwardLaunchWork,
    _band_held,
    _candidates,
    _column_blocks_of,
    _columns_legal,
    _computed,
    _fewer_hooked,
    _keys,
    _page,
    _pages_hold,
    _planned_stages,
    _priced,
    _query_walk,
    _role_rows,
    backward_price_work,
    cheapest,
    cheapest_category,
    forward_price_work,
    keys_first_launch,
    one_launch,
    producer_raised,
    ranks,
    scaled_calibrated_seconds,
    shared_candidates,
)
from dew.nn.kernels.templates.attention_mosaic_dq import DQ_KERNEL, _dq_allocations, lane_partials
from dew.nn.kernels.templates.attention_mosaic_forward import (
    NATURAL_NAME,
    SplitOutput,
    _codes_of,
    _forward_allocations,
    certified_walk,
    column_slices,
    folded_form,
    forward_products,
    forward_stream_blocks,
    forward_walk,
    logits_ahead,
    released_barriers,
    ring_stages,
    scaled_forward,
    scales_into,
    uniform_columns,
)
from dew.nn.kernels.templates.attention_mosaic_fused import (
    dq_summed,
    fused_reduces,
    fused_staging,
    staged_parts,
)
from dew.nn.kernels.templates.attention_mosaic_program import (
    ROUNDED,
    BackwardTiles,
    Tiles,
    _padded,
    _width,
    assembled_registers,
    backward_bundle,
    backward_family,
    backward_layouts,
    bounding_keys,
    bundle,
    bundle_of,
    extents,
    fewer_rows,
    forward_block_plan,
    forward_reduces,
    fuses,
    held_walked,
    holders,
    hook_reduces,
    launch_scope,
    layouts,
    loads_parts,
    mixed_operands,
    named_layouts,
    peaks_tiles,
    reducing,
    refused,
    rescues,
    scaled_drop,
    scopes_products,
    score_places,
    split_queries,
    streams_operands,
    value_columns,
    varying_slopes,
    walked_extents,
    walked_layouts,
    walked_unit,
    whole_tiles,
)
from dew.nn.kernels.templates.attention_mosaic_registers import (
    BackwardRegisters,
    ForwardRegisters,
    over_cap,
    prologue_columns,
    staged_prologue_for,
)
from dew.nn.kernels.templates.attention_mosaic_scores import (
    RotarySpec,
    folds,
    owns_rotary,
    rotary_spec,
    splits_scores,
    step_live_tiles,
    uses_anchor_key,
)
from dew.nn.kernels.templates.attention_mosaic_trig import holds_prologue, prologue_out_widths, prologue_rows
from dew.nn.kernels.templates.attention_program import forward_options, score_options
from dew.nn.kernels.templates.base import DERIVATIONS_HELD, Template, derivation_contexts
from dew.nn.kernels.templates.hooks import NO_HOOK, TRACED_TILE, Hook, Side
from dew.nn.precision_values import asks_default_precision

if TYPE_CHECKING:
    from dew.nn.kernels.templates.attention_mosaic_launch import Named


def _allows_single_stage(family: mosaic.Family) -> bool:
    """Whether `family` permits single-stage (non-double-buffered) rings."""
    return family.operands_in_registers and not family.in_flight and not family.places_on_role


def _ids(arguments: Mapping) -> bool:
    """Whether a bound call's spans hold documents (`KeySpans.query_ids` and `key_ids`), whose ids its walks
    read beside their logits (`attention_mosaic_registers._ids_registers`)."""
    return arguments.get("query_ids") is not None and arguments.get("key_ids") is not None


@dataclasses.dataclass(frozen=True)
class _Mainloop[Config: (Tiles, BackwardTiles)](AttentionLaunch, Template[Config]):
    """Shared Template base for `MosaicForward` and `MosaicBackward`."""

    name = "mosaic_gpu"
    score_mod: Callable | None = None
    form: str = "spans"
    keys: int = 0
    score_kinds: tuple[Kind, ...] = ()
    score_dtypes: tuple[str, ...] = ()
    score_reduces: bool = False
    scale: float = 1.0
    natural: bool = NATURAL
    subtracted: bool = False
    per_span: int = 1
    excluded: bool = True

    @property
    def score_types(self) -> tuple:
        return tuple(zip(self.score_kinds, self.score_dtypes, strict=True))

    def _score_hook(self, score_params) -> Hook:
        return Hook(self.score_mod, tuple(map(Side, score_params, self.score_kinds)))

    def _hookless(self, **extra):
        return dataclasses.replace(
            self, **dict.fromkeys(self.HOOKS), score_kinds=(), score_dtypes=(), score_reduces=False,
            **({"form": "full"} if self.form == "spans" else {}), **extra)

    def spans(self, start, end, query_ids, key_ids, bits=None) -> KeySpans:
        return KeySpans(start, end, query_ids, key_ids, self.keys, self.form, self.per_span, self.excluded,
                        bits)

    def packed_refusal(self, ba: tokamax.BoundArguments, family: mosaic.Family) -> Refusal | None:
        """A call of packed keys (`KeySpans.bits`) on a family whose walks read no bits: a TPU core's, whose
        walks read runs alone."""
        if ba.arguments.get("bits") is not None and not family.budgets_registers:
            return Refusal('spans', f"{family.name}'s walks read a call's runs, never its packed keys' bits "
                           "(`KeyBits`), which the GPU's walks and the plain-JAX mainloop read")
        return None

    UNBUNDLED: ClassVar[str] = "the Mosaic mainloop has no bundle for {name} yet"

    def _bundle(self, generation_name: str | None, dtype) -> mosaic.Family | None:
        return (backward_bundle if self.DIFFERENTIATED else bundle)(generation_name, dtype)

    def _named(self, generation_name: str | None, dtype,
               rows: int | None = None) -> Mapping[str, mosaic.Family]:
        return named_layouts(generation_name, dtype, None if self.DIFFERENTIATED else rows,
                             backward=self.DIFFERENTIATED)

    def padded(self, ba: tokamax.BoundArguments, config: Config) -> float | None:
        queries, keys = ba.arguments["query"].shape[1], _keys(ba)
        padded_queries, padded_keys = _padded(queries, keys, config)
        return 1 - queries * keys / (padded_queries * padded_keys)

    def registers(self, ba: tokamax.BoundArguments, config: Config, *,
                  target: targets.GpuTarget | None = None) -> int | None:
        del ba, config, target
        return None

    def register_budget(self, config: Config, target: targets.GpuTarget | None = None) -> int:
        # A consumer's budget is its family's, whatever the operands' dtype (`mosaic.Family.registers`).
        return bundle_of(config, jnp.bfloat16, target=target).registers(config.consumers)

    def eligible(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        return self.declined(ba, target) is None

    def declined(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> Refusal | None:
        """Return refusal reason for `ba` on `target`, or None if a legal config exists."""
        name = targets.family(target.generation)
        query = ba.arguments["query"]
        family = self._bundle(target.generation, query.dtype)
        if family is None:
            return Refusal('family', self.UNBUNDLED.format(name=name or target.generation))
        # Where no family it takes takes the call (`_family`), its bundle's reason.
        if self._family(ba, target) is None:
            return self.refusal(ba, family)
        if ba.arguments["interpret"] and jax.default_backend() != "cpu":
            return Refusal('interpret', "an interpreted Mosaic launch runs in a CPU process alone")
        if not self._has_config(ba, target):
            return Refusal('resources',
                           f"no config of the Mosaic mainloop fits {target.generation}'s block and registers")
        return None

    def _has_config(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Whether any config fits `ba` on `target` (`derived(ba, target) is not None`); `MosaicForward`
        overrides to check feasibility without tracing kernels through `price_config`."""
        return self.derived(ba, target) is not None

    def uncertified(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, *,
                    checked: bool = False) -> Refusal | None:
        """Why the launch fails GPU assembly certification (`holds`), or None (`checked` skips re-running
        `declined` when the caller already checked it)."""
        if not checked and not self._has_config(ba, target):
            return self.declined(ba, target)
        if not self.holds(ba):
            return Refusal('resources', f"every config of the Mosaic mainloop spills or serializes its "
                           f"products as {target.generation}'s assembler builds them")
        return None

    def legal(self, ba: tokamax.BoundArguments, config: Config, target: targets.GpuTarget) -> bool:
        """Check bundle availability, tile multiples, band limits, refusal, and resource bounds."""
        query = ba.arguments["query"]
        family = self._named(target.generation, query.dtype, query.shape[1]).get(config.family)
        # Forward and dQ launches stream through a producer (`Family.stream`); layouts whose consumers feed
        # their own rings (`split_queries`) only run backward dK/dV/fused launches or single-consumer forwards
        # (multi-consumer fed forwards deadlock on dropped turns).
        walks_whole = not isinstance(config, Tiles) and config.queries_first
        alone = family is not None and isinstance(config, Tiles) and config.consumers == 1
        return (family is not None and (walks_whole or alone or not split_queries(family))
                and whole_tiles(family, config, parts=self.parts if isinstance(self, MosaicForward) else 1)
                and _band_held(self.score_kinds, config)
                and self.refusal(ba, family) is None and super().legal(ba, config, target))

    def _family(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> mosaic.Family | None:
        """The family its launch takes `ba` on: its bundle, none where the bundle refuses the call."""
        query = ba.arguments["query"]
        family = self._bundle(target.generation, query.dtype)
        return None if family is None or self.refusal(ba, family) is not None else family

    WALKED: ClassVar[str] = "block_k"

    def _walked(self, family: mosaic.Family, dtype, extent: int) -> tuple[int, ...]:
        return extents(family, dtype, extent)

    def neighbours(self, ba: tokamax.BoundArguments, config: Config) -> Sequence[Config]:
        """Single-step tuning neighbours along `WALKED`, `stages`, and `consumers`."""
        query = ba.arguments["query"]
        family = bundle_of(config, query.dtype)
        walked = getattr(config, self.WALKED)
        reach = max(walked * 2, query.shape[1], _keys(ba))
        sizes = [size for size in self._walked(family, query.dtype, reach)
                 if size in (walked // 2, walked * 2)]
        changes = [*({self.WALKED: size} for size in sizes),
                   {"stages": config.stages - 1}, {"stages": config.stages + 1},
                   {"consumers": config.consumers - 1}, {"consumers": config.consumers + 1}]
        return tuple(dataclasses.replace(config, **change) for change in changes
                     if all(value > 0 for value in change.values())
                     and change.get("stages", 2) >= 2
                     and change.get("consumers", 1) <= family.shared_consumers)

    def remaining(self, ba: tokamax.BoundArguments) -> Config | None:
        # Its derived config, none where it derives none; a call it refuses refused (`refusal`).
        target = self.launch_target()
        family = self._bundle(target.generation, ba.arguments["query"].dtype)
        if family is not None and self._family(ba, target) is None:
            raise NotImplementedError(self.refusal(ba, family))
        return self.derived(ba, target)

    def refusal(self, ba: tokamax.BoundArguments, family: mosaic.Family) -> Refusal | None:
        """Why the launch takes no call of `ba` on `family`, or None (`refused`)."""
        raise NotImplementedError

    def tmem_columns(self, ba: tokamax.BoundArguments, config: Config, target: targets.GpuTarget) -> int:
        """The tensor-memory columns `config` allocates on `target` (0 where its family allocates none)."""
        del ba, config, target
        return 0

    def planned_roles(self, ba: tokamax.BoundArguments, config: Config,
                      target: targets.GpuTarget) -> tuple[tuple, int | None]:
        """The raised roles joined beside this launch's consumers and the registers its lowered warpgroup
        takes (None: its family's floor), as its kernel runs them (`MosaicForward`, `MosaicBackward`)."""
        del ba, config, target
        return (), None

    def _resident_resources(self, ba: tokamax.BoundArguments, config: Config,
                            target: targets.GpuTarget) -> tuple[int | None, int | None]:
        """Staged shared bytes and per-consumer registers for `config` on `target`."""
        staged = self.staged_bytes(ba, config, target) if target.shared_limit else None
        return staged, self.registers(ba, config, target=target)

    def resident_model(self, ba: tokamax.BoundArguments, config: Config,
                       target: targets.GpuTarget) -> resources.RegisterModel:
        """The register model `config`'s residency reads (`resident`), beside its roles (`planned_roles`)."""
        family = bundle_of(config, ba.arguments["query"].dtype, target=target)
        joined, lowered = self.planned_roles(ba, config, target)
        staged, regs = self._resident_resources(ba, config, target)
        return resources.register_model(family, config.consumers, regs, shared=staged, target=target,
                                        tmem=self.tmem_columns(ba, config, target), producer=lowered,
                                        joined=joined)

    def resident(self, ba: tokamax.BoundArguments, config: Config, target: targets.GpuTarget) -> int:
        """Concurrent programs per SM at `config` from registers, SMEM and rounded TMEM (`resident_model`)."""
        family = bundle_of(config, ba.arguments["query"].dtype, target=target)
        if not family.budgets_registers:
            return family.programs(config.consumers, joined=self.planned_roles(ba, config, target)[0])
        return max(1, self.resident_model(ba, config, target).most)

def launch_serial(named, *, consumers: int, ahead: bool, query_width: int, value_width: int) -> cost.Serial:
    """A priced launch's chain (`cost.Serial`): the share of its products its consumers may hide, its logits'
    (the query's width of the two products', at the launch's own value columns, `Named.columns`) where it is
    the call's walk issuing them ahead (`ahead`, `logits_ahead`, in whichever form the call walks); none for
    a peaks pass or a scaled walk (`attention_mosaic_launch.Named`), which issue none ahead, or a launch no
    name states. A price traces no rewalk (`_dispatched`'s pricing: the call's walk and its peaks alone)."""
    walks = ahead and named is not None and named.kind != "peaks" and not named.scaled
    columns = value_width if named is None or named.columns is None else named.columns
    return cost.Serial(consumers, query_width / (query_width + columns) if walks else 0.0)


@dataclasses.dataclass(frozen=True)
class MosaicForward(_Mainloop[Tiles]):
    """Mosaic forward attention template over dense, paged, row-indexed, or quantized operands."""

    HOOKS = ("score_mod", "output_mod", "query_mod")
    config_cls = Tiles
    revision: int = 2
    TILE_HOOK = "output_mod"
    output_mod: Callable | None = None
    output_kinds: tuple[Kind, ...] = ()
    output_dtypes: tuple[str, ...] = ()
    output_width: int = TRACED_TILE
    query_mod: Callable | None = None
    query_kinds: tuple[Kind, ...] = ()
    query_dtypes: tuple[str, ...] = ()
    query_widths: tuple[int, ...] = ()
    query_width: int = TRACED_TILE
    query_dtype: str = "float32"
    query_trig: tuple[tuple[int, int, tuple[int, ...]], ...] = ()
    out_dtype: str | None = None
    masked: bool = False
    splits: int = 1
    parts: int = 1
    rounds: float | None = None
    scaled: bool = False
    bounded: bool = False
    in_key: bool = False
    rescued: bool = True
    """Whether a walk whose sums or folded logits could pass fp32's range rewalks them (the scaled op over
    `algebra.may_scale`'s values, the natural rewalk past a fold's reach): the accurate forms' and fp32's
    (`rescues`); a fast form's 16-bit call takes none, FlashAttention's way, such values ±2^100 and past.
    Its rescale's accuracy the call's (`accurate`, the route's resolved flag; None the run's), no rescue's."""
    accurate: bool | None = None

    def _decides_and_registers(self, ba: tokamax.BoundArguments, config: Tiles,
                               target: targets.GpuTarget | None = None, *, peaks: bool = False,
                               columns: int | None = None, decides: bool | None = None,
                               priced: bool = True, masked: bool = False,
                               ) -> tuple[bool, ForwardRegisters, int | None]:
        """Resolve `decides`, `ForwardRegisters`, and (when `priced`) register count against `target`."""
        arguments = ba.arguments
        return self._decided_model(
            arguments["query"], arguments["value"], arguments["score_params"], arguments.get("residuals"),
            config, arguments.get("table"), arguments.get("sources"), arguments.get("scales"),
            arguments.get("initial"), arguments.get("drop"), arguments.get("start"), arguments.get("bits"),
            ids=_ids(arguments), peaks=peaks, columns=columns, decides=decides, priced=priced, masked=masked,
            target=target)

    def deciding(self, ba: tokamax.BoundArguments, config: Tiles,
                 target: targets.GpuTarget | None = None) -> bool:
        """`decided` of the call of `ba` at `config` on `target`."""
        return self._decides_and_registers(ba, config, target, priced=False)[0]

    def _resident_resources(self, ba: tokamax.BoundArguments, config: Tiles,
                            target: targets.GpuTarget) -> tuple[int | None, int | None]:
        decides, _, regs = self._decides_and_registers(ba, config, target)
        staged = self.staged_bytes(ba, config, target, decides=decides) if target.shared_limit else None
        return staged, regs

    def _decided_model(self, query, value, score_params, residuals: Kept | None, config: Tiles,
                       table=None, sources=None, scales=None, initial=None, drop=None, start=None,
                       bits=None, *, ids: bool = False,
                       peaks: bool = False, columns: int | None = None, decides: bool | None = None,
                       priced: bool = True, masked: bool = False, target: targets.GpuTarget | None = None,
                       ) -> tuple[bool, ForwardRegisters, int | None]:
        """Resolve whether `config` decides its scaled walk, its `ForwardRegisters`, and (when `priced`) its
        register count in one pass: builds register facts once and reuses the scaled price so planning,
        residency and emission agree without double-pricing prologues."""
        resolved = self.launch_target() if target is None else target
        family = bundle_of(config, query.dtype, target=resolved)
        base = self.registered(query, value, score_params, residuals, table, sources, scales, initial, drop,
                               start, bits, ids=ids)
        if decides is None and config.mode is not None:
            decides = config.mode[0]
        if decides is not None:
            model = dataclasses.replace(base, scaled=True) if decides else base
            count = model.at(family, config, peaks=peaks, columns=columns, masked=masked) if priced else None
            return decides, model, count
        computed = query.dtype if scales is not None else value.dtype
        # Only memory-bound walks (`streams`) and paged/quantized cache walks decide in-kernel; compute-bound
        # prefill/training forwards use `algebra.may_scale`'s single native-dtype max pass so the hot forward
        # inner loop pays no per-tile `keys_read`, cross-warp barrier, `_bounded` reduction, or extra regs.
        # A call that rescues none (`rescued`: a fast form's 16-bit one) decides none, as it guards none.
        if (self.rescued and not config.natural_form and residuals is not Kept.SPLIT and not self.scaled
                and self.rounds is None and algebra.headroom(computed)
                and family.budgets_registers and not family.places_on_role
                and (streams(query, resolved) or scales is not None or table is not None)):
            scaled_model = dataclasses.replace(base, scaled=True)
            scaled_price = scaled_model.at(family, config, masked=masked)
            if scaled_price is None or scaled_price <= self.register_budget(config, resolved):
                count = (None if not priced else scaled_price if not peaks and columns is None
                         else scaled_model.at(family, config, peaks=peaks, columns=columns, masked=masked))
                return True, scaled_model, count
        count = base.at(family, config, peaks=peaks, columns=columns, masked=masked) if priced else None
        return False, base, count

    def _hooks(self, score_params, output_params, initial, drop, query_params=()) -> Hooks:
        return Hooks(score=self._score_hook(score_params), initial=initial,
                     output=Hook(self.output_mod, tuple(map(Side, output_params, self.output_kinds))),
                     drop=drop, rounds=self.rounds,
                     query=Hook(self.query_mod, tuple(map(Side, query_params, self.query_kinds))))

    def _dispatched(self, query, key, value, start, end, query_ids, key_ids, score_params, output_params,
                    initial, drop=None, table=None, sources=None, scales=None, query_params=(), bits=None, *,
                    residuals: Kept, interpret: bool, config: Tiles, pricing: bool = False):
        """Prepare a single walk shared by certification, pricing and execution. Delay its arrays until the
        chosen branch traces. Pricing emits the main launch only. A scaled rewalk can take over the raw
        buffers before the call finishes them."""
        hooks = self._hooks(score_params, output_params, initial, drop, query_params)
        spans = self.spans(start, end, query_ids, key_ids, bits)
        target = self.launch_target()
        decides, registered, _ = self._decided_model(query, value, score_params, residuals, config, table,
                                                     sources, scales, initial, drop, start, bits,
                                                     ids=query_ids is not None and key_ids is not None,
                                                     priced=False, target=target)
        family = bundle_of(config, query.dtype, target=target)
        products = None
        if family.places_on_role and residuals is not Kept.SPLIT and self.parts == 1:
            ba = self.bind(query, key, value, start, end, query_ids, key_ids, score_params, output_params,
                           initial, drop, table, sources, scales, query_params, bits, residuals=residuals,
                           interpret=interpret)
            full_v = _width(value.shape[-1], family, query.dtype)
            widths = [width for _, width in column_slices(full_v, config.columns)]
            by_width = {w: self._products(ba, dataclasses.replace(config, columns=w), target)
                        for w in dict.fromkeys(widths)}
            products = tuple(by_width[w] for w in widths)
        form = {"scale": self.scale, "natural": self.natural, "rescued": self.rescued, "tiles": config,
                "interpret": interpret, "counts": True if pricing else not self.scaled,
                "registered": registered, "tmem_columns": target.tmem_columns, "accurate": self.accurate}
        scaled = self._scaled_walk(table, sources, scales) and not decides
        if not pricing and (reason := refused(query.dtype, query.shape[3], value.shape[3], hooks,
                                             backward=False, family=family)):
            raise NotImplementedError(reason)

        def dispatched(*, into=None, active=None, raw=False):
            spec, launch, finished, in_place, select = forward_walk(
                query, key, value, spans, hooks, residuals=residuals, out_dtype=self.out_dtype,
                masked=self.masked, splits=self.splits, table=table, sources=sources,
                subtracted=self.subtracted, scales=scales, parts=self.parts, scaled=scaled,
                decides=decides, in_key=self.reads_key_slot(family), products=products, **form,
                flagged=residuals is not Kept.SPLIT and self.rewalks_in_place(
                    family, config, query, value, target))
            if pricing:
                return launch(spec, None)
            outputs = algebra.walked_launches(spec, launch, in_place=in_place, into=into, active=active,
                                             select=select)
            return (outputs, finished) if raw else finished(outputs)

        return hooks, decides, family, scaled, dispatched

    def _scaled_in_place(self, residuals: Kept, table) -> bool:
        """Whether the call's scaled walk rewrites its common walk's outputs in place, launched under a device
        predicate (`scaled_forward`), else under a branch: a GPU's, whose inactive programs exit at once; not
        a TPU core's, whose launch pays each grid step its predicate skips, a branch launching none."""
        return (residuals is not Kept.SPLIT and self.splits == 1 and table is None and not self.in_key
                and not targets.tpu(self.launch_target()))

    def guards_scaled(self, value_dtype) -> bool:
        """Whether the call's common walk may be rescued by a scaled one it guards (`_fwd`): a rescued call
        (`rescues`, the accurate form's) of values with headroom, itself neither scaled, bounded nor walked
        in rounds. A launch that decides its scaling in-kernel (`deciding`) guards none either."""
        return (self.rescued and not (self.scaled or self.bounded or self.rounds is not None)
                and algebra.headroom(value_dtype))

    def certified_walk(self, ba: tokamax.BoundArguments, config
                       ) -> Callable[[tuple, dict], jax.Array | tuple[jax.Array, ...]] | None:
        """Common walk alone when the call also guards a nested `scaled_op`, so certifying the common launch
        never compiles or blames it for the nested scaled launch."""
        if (self.scales_in_kernel(ba) or not self.guards_scaled(ba.arguments["value"].dtype)
                or not isinstance(config, Tiles) or self.deciding(ba, config, target=self.launch_target())):
            return None

        def walk_only(args: tuple, kwargs: dict) -> tuple[jax.Array, ...]:
            walk_kwargs = {k: v for k, v in kwargs.items()
                           if k not in ("return_residuals", "into_raw", "active")}
            *_, dispatched = self._dispatched(*args, **walk_kwargs, config=config)
            out = dispatched(into=kwargs.get("into_raw"), active=kwargs.get("active"))
            return tuple(leaf for leaf in jax.tree.leaves(out) if isinstance(leaf, jax.Array))

        return walk_only

    def _fwd(self, query, key, value, start, end, query_ids, key_ids, score_params, output_params, initial,
             drop=None, table=None, sources=None, scales=None, query_params=(), bits=None, *, residuals: Kept,
             interpret: bool, config: Tiles, return_residuals: bool = False,
             into_raw: tuple[jax.Array, ...] | None = None, active: jax.Array | None = None):
        hooks, decides, family, scaled, dispatched = self._dispatched(
            query, key, value, start, end, query_ids, key_ids, score_params, output_params, initial, drop,
            table, sources, scales, query_params, bits, residuals=residuals, interpret=interpret,
            config=config)

        if scaled or decides or hooks.rounds is not None or not self.guards_scaled(value.dtype):
            return dispatched(into=into_raw, active=active), None
        may = algebra.may_scale(product.joined(value, self.parts), keys_axis=1,
                                initial=None if initial is None else initial.acc,
                                amplified=1.0 if drop is None else drop.reach)
        arguments = (query, key, value, start, end, query_ids, key_ids, score_params, output_params, initial,
                     drop, table, sources, scales, query_params, bits)
        eligible = self._scaled_in_place(residuals, table)
        eager_scaled = not eligible and self.query_mod is not None
        scaled_op = (dataclasses.replace(self, scaled=True, query_mod=None, query_kinds=(),
                                         query_dtypes=(), query_widths=(), query_trig=())
                     if eager_scaled else dataclasses.replace(self, scaled=True))
        scaled_args = (*arguments[:-2], (), bits) if eager_scaled else arguments
        scaled_ba = scaled_op.bind(*scaled_args, residuals=residuals, interpret=interpret)
        return scaled_forward(
            scaled_op, scaled_ba, scaled_args, residuals=residuals, interpret=interpret, may=may,
            dispatched=dispatched, family=family, hooks=hooks, in_place_eligible=eligible), None

    def pinnable(self, ba: tokamax.BoundArguments, config: Hashable) -> bool:
        """A scaled forward's pin must also fit its register model (`proposes`) so `pinned_where_taken` sets
        aside an enclosing common-op pin whose tile exceeds scaled registers."""
        if not super().pinnable(ba, config):
            return False
        assert self._typed(config)
        return not self.scaled or self.proposes(ba, config, self.launch_target())

    def completed(self, ba: tokamax.BoundArguments, config: Hashable) -> Hashable:
        """Bind the call's mode (`_with_mode`); keep an active pin's rewalk or derive it where unnamed. An
        unrewalked call's overrides have no launch to configure and contribute no operand padding."""
        if not isinstance(config, Tiles):
            return config
        target = self.launch_target()
        query = ba.arguments["query"]
        if config.family not in self._named(target.generation, query.dtype, query.shape[1]):
            return config  # Let pinnable diagnose an unavailable family.
        config = self._with_mode(ba, config, target)
        if config != config.main_walk():
            # A role-placed family's anchored training walk keeps the relaunch it names for its peaks
            # (`peaks_tiles`), which no rewalk of an unrewalked call needs.
            peaked = (ba.arguments.get("residuals") is Kept.SPLIT
                      and bundle_of(config, query.dtype, target=target).places_on_role)
            unneeded = config.natural_form or (self._unrewalked(ba) and not peaked)
            return config.main_walk() if unneeded else config
        if config.natural_form:
            return config
        return self._relaunched(ba, config, target) or config

    def tuning_config(self, config: Hashable) -> Hashable:
        return dataclasses.replace(config, mode=None) if isinstance(config, Tiles) and config.mode else config

    @property
    def _output(self) -> tuple | None:
        return None if self.output_mod is None else (self.output_mod, self.output_kinds, self.output_dtypes)

    def rewalks_in_place(self, family: mosaic.Family, config: Tiles, query, value,
                         target: targets.GpuTarget | None = None) -> bool:
        """A masked or scaled rewalk uses uniform blocks in place. For a common walk, keep its output buffers
        where copying them costs more than launching the rewalk."""
        if config.mode is not None:
            return config.mode[1]
        width = _width(value.shape[-1], family, query.dtype)
        if (not family.rewalks or self.reads_key_slot(family)
                or not all(uniform_columns(width, at.columns) for at in (config, config.relaunch))):
            return False
        if self.masked:
            return True
        if self.output_mod is not None and not forward_block_plan(
                (config.block_q, width), config.columns, self.out_dtype, self._output).pointwise:
            return False
        if self.scaled:
            return True
        gpu = generation.gpu_target() if target is None else target
        copied = 2 * math.prod(query.shape[:3]) * value.shape[-1] * jnp.dtype(query.dtype).itemsize
        return (gpu.memory_rate is not None and gpu.launch_seconds is not None
                and copied / gpu.memory_rate > 3 * gpu.launch_seconds)

    def _with_mode(self, ba, config: Tiles, target: targets.GpuTarget) -> Tiles:
        """Bind the program, not its prices. Another part can reuse its assembler verdict when it
        makes the same decisions. Recompute a stored offer's mode at the actual call's extents."""
        if config.mode is not None:
            config = dataclasses.replace(config, mode=None)
        args = ba.arguments
        family = bundle_of(config, args["query"].dtype, target=target)
        # A training walk defers its PV as an inference walk does (`_deferred_trained`), its mode none.
        config = self._deferring(ba, family, config, target)
        if args.get("residuals") is Kept.SPLIT:
            return config
        in_place = self.rewalks_in_place(family, config, args["query"], args["value"], target)
        return dataclasses.replace(config, mode=(self.deciding(ba, config, target=target), in_place))

    def _deferring(self, ba, family: mosaic.Family, config: Tiles, target: targets.GpuTarget) -> Tiles:
        """Enable deferred PV when the ring holds two slots and the carried weights fit, unless a compile
        serialized a deferred walk of the call's launch (`_serializes_deferred`)."""
        if (config.ahead is not None or config.natural_form or scopes_products(family)
                or ba.arguments.get("drop") is not None or self.reads_key_slot(family)
                or self._serializes_deferred(ba, target)):
            return config
        if ring_stages(family, config, self.keys) < 2:
            # A deferring walk holds two ring slots (the previous step's values beside the next step's keys):
            # a single-slot walk has no second stage to overlap.
            return config
        deferring = dataclasses.replace(config, ahead=True)
        ahead = self._ahead(ba, deferring, target)
        registers = self.registers(ba, deferring, target=target) if ahead else None
        fits = registers is not None and registers <= self.register_budget(config, target)
        return deferring if fits else config

    def _serializes_deferred(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Whether a compile refused a deferred walk (`Tiles.ahead`) of the call's launch for its warpgroup
        MMAs serialized alone, no kernel of it spilling (`refusals.Refused`'s `()` roles): what serializes
        them is what the walk runs between a step's products (a training walk's score hook), not its tile, so
        the launch's next tiles walk undeferred rather than each compiled deferred and refused in turn."""
        return any(isinstance(config, Tiles) and config.ahead and kernels
                   and all(roles == () for _, roles in kernels)
                   for config, kernels in refusals.refusals_at(self, ba, target))

    def _scales_into(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> bool:
        """Whether `config` can overwrite `ba`'s `into_raw` buffers in place (`scales_into`); True when
        `into_raw` is absent."""
        if (into_raw := ba.arguments.get("into_raw")) is None:
            return True
        args = ba.arguments
        hooks = self._hooks(args["score_params"], args["output_params"], args["initial"], args["drop"],
                            args.get("query_params", ()))
        spans = self.spans(args["start"], args["end"], args["query_ids"], args["key_ids"], args.get("bits"))
        return scales_into(self, config, args["query"], args["key"], args["value"], spans, hooks,
                           args.get("scales"), into_raw, rows=args.get("residuals") is Kept.OUTPUT,
                           target=target)

    def legal(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> bool:
        """Check main launch legality, natural rewalk compatibility, and in-place `into_raw` fit."""
        if not self._launch_legal(ba, config, target):
            return False
        # A training walk's peaks launch on its own tiles where they are not the walk's (`peaks_tiles`): a
        # family's that walks a row's peaks alone.
        dtype = ba.arguments["query"].dtype
        if (ba.arguments.get("residuals") is Kept.SPLIT
                and (peaks := peaks_tiles(bundle_of(config, dtype, target=target), config)) is not config
                and (not self._launch_legal(ba, peaks, target)
                     or bundle_of(peaks, dtype, target=target).places_on_role
                     or not self.within(self.registers(ba, peaks, peaks=True, target=target), peaks))):
            return False
        if not (config.natural_form or self._unrewalked(ba)):
            decides = self.deciding(ba, config, target=target)
            relaunch = config.relaunch
            if config.relaunch_family is not None:
                if not self._launch_legal(ba, relaunch, target, decides=decides):
                    return False
            elif not (config.block_k % relaunch.block_k == 0 and relaunch.consumers <= config.consumers
                      and self._launch_legal(ba, relaunch, target, decides=decides)):
                return False
        return self._scales_into(ba, config, target)

    def _launch_legal(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                      decides: bool | None = None) -> bool:
        """Check legality of one forward launch at `config`."""
        query = ba.arguments["query"]
        if self._named(target.generation, query.dtype, query.shape[1]).get(config.family) is None:
            return False
        family = bundle_of(config, query.dtype, target=target)
        if config.stages < 2 and not _allows_single_stage(family):
            return False
        # A family that places its products on a role issues its logits ahead (`_ahead`: tcgen05's rows,
        # whose issuer warp is a step ahead of its consumer), which past its tensor memory it does not: its
        # products' scratch then none it takes (`Issuer.product_scratch`). Checked before `super().legal`
        # because `staged_bytes` calls `_products` -> `product_scratch`, which requires `ahead=True`.
        if family.places_on_role and not self._ahead(ba, config, target):
            return False
        # Its sums leave tensor memory a block of columns at a time (`placed`'s `stored`), an output hook
        # taking each block as it leaves: one acting entry by entry.
        hooked_width = _width(ba.arguments["value"].shape[-1], family, query.dtype)
        if family.places_on_role and self.output_mod is not None and not forward_block_plan(
                (config.block_q, hooked_width), config.columns, self.out_dtype, self._output).pointwise:
            return False
        # A borrowed-key walk releases its key slot in the same step as its value read.
        if self.reads_key_slot(family) and self._ahead(ba, config, target):
            return False
        if not super().legal(ba, config, target):
            return False
        if decides and self.staged_bytes(ba, config, target, decides=True) > self.program_shared(config,
                                                                                                 target):
            return False
        codes = _codes_of(ba.arguments["key"], ba.arguments.get("scales"))
        if codes is not None and not mosaic.converts(codes):
            return False
        # Tiles narrower than `role_rows` distribute warps along `block_k` in 16-key warp tiles.
        if config.block_q < family.role_rows and config.block_k % (WARPGROUP_WARPS * 16):
            return False
        # Its products' accumulators within the multiprocessor's tensor memory, where its issuer keeps them
        # there (`Issuer.product_columns`: tcgen05's chunks, each consumer's sums across its walk beside its
        # logits).
        if family.product_columns(self._products(ba, config, target)) > (target.tmem_columns or 0):
            return False
        # Its products' right operands, the keys' tile in S = Q·Kᵀ (the heads' width deep, a key tile's
        # columns) and the values' in P·V (a key tile's rows of the launch's value columns, `Tiles.columns`),
        # ones its family's products take (`Issuer.takes_right`: tcgen05's 64-row products pad a narrow one
        # only at their own depth). Its natural rewalk's are judged as its launch's (`legal`).
        width = _width(query.shape[-1], family, query.dtype)
        val_columns = value_columns(_width(ba.arguments["value"].shape[-1], family, query.dtype),
                                    config.columns)
        if not (family.takes_right(width, config.block_k)
                and family.takes_right(config.block_k, val_columns)):
            return False
        # Staged query prologues (`attention_mosaic_forward._prologued`) lay out every tile in the family's
        # register home, requiring every tile width to be a multiple of its `sliced_columns`.
        if self.query_mod is not None:
            geom = (prologue_rows(family, self.parts * config.block_q), width,
                    prologue_out_widths(self.query_kinds, self.query_widths))
            columns = prologue_columns(geom[0], width, self.query_dtype, self.query_mod, self.query_kinds,
                                       self.query_dtypes, self.query_widths,
                                       rewrite_trig=geom in self.query_trig)
            if columns is None or any(col % family.prologue_home.sliced_columns for col in columns):
                return False
        # wgmma's P·V depth (`block_k`) must be a multiple of V's swizzle tile (`swizzle_for(val_columns)`):
        # 64 for >=64-column V blocks, 32 for 32-column V blocks.
        staged = jnp.bfloat16 if self.parts > 1 else query.dtype
        if (self.parts > 1 and not family.operands_in_registers
                and walked_unit(family, query.dtype, self.parts) < family.walked_rows
                and config.block_k % swizzling.swizzle_columns(
                    staged, swizzling.swizzle_for(staged, val_columns))):
            return False
        # A paged call's key tiles (the launch's, its natural rewalk's) whole in its pages or its pages whole
        # in them (`_pages_hold`).
        tiles = (config.block_k, config.relaunch_k or config.block_k)
        page = _page(ba)
        if config.consumers > 1 and family.walks_scoped:
            if config.narrow or (page is not None and page < config.block_k):
                return False
            blocks, _, hooked = forward_stream_blocks(
                family, config, width, val_columns, query.dtype, parts=self.parts, codes=codes,
                in_key=self.reads_key_slot(family), params=self.score_types)
            if any(len(shape) > 1 and shape[0] % (config.consumers * 32) != 0
                   for shape, _ in hooked.values()):
                return False
            if not family.shares(lambda: blocks, config.consumers):
                return False
        return page is None or all(_pages_hold(page, tile, family) for tile in tiles)

    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> Tiles | None:
        """Derive forward tiles from call and device facts. Pick the first family in `layouts`
        order (placed roles first, then ranked by row fill) whose config and natural rewalk (`_relaunched`)
        are both legal as launched (`_launchable`), so compile refusals step past the exact launch config."""
        return self._tiles(ba, target)

    def _has_config(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Cached feasibility check without pricing candidates or deepening stages."""
        key = (refusals.derivation_inputs(self, ba, target), derivation_contexts())
        return _cache.holding(_FORWARD_HAS_CONFIG, key,
                              lambda: self._tiles(ba, target, priced=False) is not None, DERIVATIONS_HELD)

    def _tiles(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, *,
               skip: mosaic.Family | None = None, refused: Set[Tiles] = frozenset(),
               priced: bool = True) -> Tiles | None:
        """`derived` over the device's families but `skip` (a family whose natural rewalk runs on another,
        `_relaunched`), past the configs as they launch in `refused` (a rewalk's tiles a compile refused).
        Prefer whole configs and column splits that relieve SMEM/TMEM/residency (`_columns_help`) before
        falling back to deferred same-residency splits so legal pins remain viable when whole fails. With
        `priced=False`, returns the first legal config without tracing `price_config` or deepening."""
        query = ba.arguments["query"]
        families = [family for family in layouts(target.generation, query.dtype, query.shape[1])
                    if family is not skip and self.refusal(ba, family) is None]
        # Each offer's launch completed once (`_launchable`: its legality and rewalk's derivation), for its
        # fit, its price and the winner alike.
        launchable = functools.cache(lambda config: self._launchable(ba, config, target, priced=priced))
        choose = (functools.partial(self._choose_consumers, ba, target=target, launch=launchable) if priced
                  else None)
        for prefer_helping in (True, False):
            offers = []
            for family in families:
                def fits(config: Tiles, *, helping=prefer_helping) -> bool:
                    return ((not helping or self._columns_help(ba, config, target))
                            and launchable(config) not in (None, *refused))

                config = self._searched(ba, family, fits, choose=choose)
                if config is not None:
                    launched = launchable(config)
                    if launched is None or choose is None:
                        return launched
                    offers.append(launched)
                    if launched.columns is None:
                        break
            if offers:
                # A family's whole walk is taken in `layouts`' order; its column split (one launch a column
                # block, each walking every score again: what a family offers once a compile refused its
                # whole walk) is weighed by price (`_choose_consumers`) against the next families' offers
                # up to the first whole one.
                taken = offers[0] if offers[0].columns is None or choose is None else choose(offers)
                return self._deepened(ba, taken, target, refused=refused)
        return None

    def _deepened(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                  refused: Set[Tiles] = frozenset(), want: int | None = None) -> Tiles:
        """Deepen a forward ring at its residency via `resources.plan`: compute-bound TMA and cp.async
        forwards up to `max(consumers, 2) + 1`, and streaming decode walks via `streaming` up to `want`."""
        query = ba.arguments["query"]
        family = bundle_of(config, query.dtype, target=target)
        if not family.budgets_registers or (want is None and streams(query, target)):
            return config
        cap = min(max(config.consumers, 2) + 1, -(-_keys(ba) // config.block_k)) if want is None else want
        if cap <= config.stages:
            return config
        base_resident = self.resident(ba, config, target)
        products = self._products(ba, config, target)
        decides, _, regs = self._decides_and_registers(ba, config, target)
        planned = _planned_stages(
            family, lambda s: self._scope_with_bytes(ba, dataclasses.replace(config, stages=s), target,
                                                     products=products, decides=decides)[0],
            target, consumers=config.consumers, registers=regs,
            floor=config.stages, most=cap, resident=base_resident)
        for stages in range(planned, config.stages, -1):
            candidate = self._launchable(ba, dataclasses.replace(config, stages=stages), target)
            if (candidate is not None and candidate not in refused
                    and self.resident(ba, candidate, target) == base_resident):
                return candidate
        return config

    def _price_inputs(self, ba: tokamax.BoundArguments):
        """Price the walk without hook code or hook operands, keeping the launch signature: the hookless op
        bound to its own arguments, so its launch's reads of them (`refusals.staged`) see its own hooks."""
        # A score modifier disables the raw split store. Removing its arithmetic for
        # pricing must leave the proxy's output pitch intact.
        op = self._hookless(output_kinds=(), output_dtypes=(), query_kinds=(), query_dtypes=(),
                            query_widths=(), query_trig=(), subtracted=self.subtracted and (
                                self.splits == 1 or self.score_mod is None))
        plain = tokamax.BoundArguments(op, {**ba.arguments, "score_params": (), "output_params": (),
                                            "query_params": ()})
        return op, plain, tuning.shapes(plain.args), ba.arguments["residuals"]

    def price_config(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                     issued: bool = False) -> float | None:
        """Price `config`'s main launch on `target` (`cost.launch_seconds` over `emission.work_of`),
        applying `scaled_calibrated_seconds` only when Layer 2 calibration is active for `(sku, attention)`
        (rows 18913, 18914)."""
        scheduled = self._scheduled_launches(ba, config, target, issued=issued)
        if scheduled is None:
            return None
        per_launch, found = scheduled
        return scaled_calibrated_seconds(
            target, self.resolved_calibration_family, sum(sec for _, sec in per_launch), found)

    def launch_prices(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                      issued: bool = False) -> tuple[tuple["Named | None", float], ...] | None:
        """Each launch `config` runs with its analytical price on `target` at its own tiles."""
        scheduled = self._scheduled_launches(ba, config, target, issued=issued)
        return None if scheduled is None else scheduled[0]

    def _scheduled_launches(
        self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *, issued: bool = False
    ) -> tuple[tuple[tuple["Named | None", float], ...], tuple[ForwardLaunchWork, ...]] | None:
        multiprocessor = target.architecture.multiprocessor
        if issued and (multiprocessor is None or multiprocessor.issue_interval is None):
            return None
        proxy = dataclasses.replace(config, mode=None) if config.mode is not None else config
        if not (found := forward_price_work(*self._price_inputs(ba), proxy, target)):
            return None
        query, value = ba.arguments["query"], ba.arguments["value"]
        named_families = self._named(target.generation, query.dtype, query.shape[1])
        main = named_families.get(config.family)
        peaks = proxy if main is None else peaks_tiles(main, proxy)
        per_launch: list[tuple[Named | None, float]] = []
        for metric in found:
            tiles = peaks if metric.named is not None and metric.named.kind == "peaks" else proxy
            family = main if tiles is proxy else named_families.get(tiles.family)
            serials = (isinstance(family, mosaic_sm90.WgmmaIssuer)
                       or (family is not None and not family.products_overlap))
            hides = (issued if tiles is proxy else multiprocessor is not None
                     and multiprocessor.issue_interval is not None and family is not None
                     and not family.products_overlap)
            planned = self.resident(ba, tiles, target)
            eff_res = planned if metric.held is None else max(1, min(planned, metric.held))
            serial_sched = (launch_serial(
                metric.named, consumers=tiles.consumers,
                ahead=serials and tiles is proxy and self._ahead(ba, proxy, target),
                query_width=query.shape[-1], value_width=value.shape[-1]) if serials else None)
            per_launch.append((metric.named, cost.launch_seconds(
                metric.emitted.work, metric.emitted.programs, target, resident=eff_res,
                warps=metric.emitted.warps if hides else 0.0, serial=serial_sched)))
        return tuple(per_launch), found

    def _choose_consumers(self, ba: tokamax.BoundArguments, candidates: list[Tiles], *,
                          target: targets.GpuTarget, launch: Callable[[Tiles], Tiles | None] | None = None
                          ) -> Tiles:
        """Pick the fastest of `candidates` priced by `price_config` as launched (`launch`), enabling warp
        issue-interval pricing on non-overlapping families whose target states `issue_interval` and breaking
        price ties in favor of holding at least two resident programs per multiprocessor (`min(resident, 2)`)
        so one program hides another's step latency without favoring overly small tiles."""
        if not ranks(candidates, target):
            return candidates[0]
        launch = launch or (lambda config: self._launchable(ba, config, target))
        facts = _priced(target)
        mp = facts.architecture.multiprocessor
        has_issue = mp is not None and mp.issue_interval is not None
        query = ba.arguments["query"]

        def priced(config: Tiles) -> tuple[float, int] | None:
            full = launch(config) or config
            family = bundle_of(full, query.dtype, target=facts)
            price = self.price_config(ba, full, facts, issued=has_issue and not family.products_overlap)
            return (None if price is None
                    else (price, -min(self.resident(ba, full, facts) * full.consumers, 2)))

        return cheapest(candidates, priced)

    def _columns_help(self, ba: tokamax.BoundArguments, config: Tiles,
                      target: targets.GpuTarget) -> bool:
        """Whether splitting value columns (`config.columns is not None`) relieves shared memory, tensor
        memory, or residency on a `places_on_role` family (`tcgen05.rows`): its consumer registers hold no
        value columns (sums live in tensor memory), so when `columns=None` already fits SMEM and TMEM at the
        same residency, splitting columns is deferred behind configs that help."""
        if config.columns is None:
            return True
        family = bundle_of(config, ba.arguments["query"].dtype, target=target)
        if not family.places_on_role:
            return True
        whole = dataclasses.replace(config, columns=None)
        if not self._ahead(ba, whole, target):
            return True
        if family.product_columns(self._products(ba, whole, target)) > (target.tmem_columns or 0):
            return True
        if self.staged_bytes(ba, whole, target) > self.program_shared(whole, target):
            return True
        return self.resident(ba, config, target) > self.resident(ba, whole, target)

    def offered(self, ba: tokamax.BoundArguments, family: mosaic.Family, target: targets.GpuTarget
                ) -> tuple[Tiles, ...]:
        """Every config of `family` its derivation searches for the call of `ba` (`_searched`) that is legal,
        as it launches (`_launchable`), preferred configs (`_columns_help`) before deferred same-residency
        splits so all legal pins remain visible; none where the family takes no such call (`refusal`)."""
        if self.refusal(ba, family) is not None:
            return ()
        preferred: dict[Tiles, None] = {}
        deferred: dict[Tiles, None] = {}

        def fits(config: Tiles) -> bool:
            if (launched := self._launchable(ba, config, target)) is not None:
                bucket = preferred if self._columns_help(ba, config, target) else deferred
                bucket[launched] = None
            return False

        self._searched(ba, family, fits)
        return tuple({**preferred, **deferred})

    def _walked(self, family: mosaic.Family, dtype, extent: int) -> tuple[int, ...]:
        return walked_extents(family, dtype, extent, parts=self.parts, keys=True)

    def _searched(self, ba: tokamax.BoundArguments, family: mosaic.Family, fits: Callable[[Tiles], bool], *,
                  choose: Callable[[list[Tiles]], Tiles] | None = None) -> Tiles | None:
        """Try the full value width first, then column splits. A shared walk can also use one stage when the
        same tile didn't fit at two."""
        query = ba.arguments["query"]
        search = functools.partial(
            _candidates, family, query.dtype, query.shape[1], _keys(ba), overlapped=True, walks=self._walked,
            least_walked=lambda rows: WARPGROUP_WARPS * 16 if rows < family.role_rows else 1,
            priced=choose is not None)
        for columns in _column_blocks_of(family, query.dtype, ba.arguments["value"].shape[3]):
            def tiles(rows: int, walked: int, consumers: int, narrow: bool, columns=columns,
                      stages: int = 2) -> Tiles:
                return Tiles(rows, walked, stages, consumers, family=family.name, columns=columns,
                             narrow=narrow)

            picked = search(tiles, fits)
            if family.walks_scoped and family.shared_consumers > 1 and (not picked or choose is not None):
                seen = {(c.block_q, c.block_k, c.consumers) for c in picked}
                picked.extend(search(functools.partial(tiles, stages=1),
                                     lambda c, seen=seen: c.consumers > 1 and (
                                         c.block_q, c.block_k, c.consumers) not in seen and fits(c)))
            if picked:
                return picked[0] if len(picked) == 1 or choose is None else choose(picked)
        return None

    def _launchable(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                    priced: bool = True) -> Tiles | None:
        """`config` as it launches, its natural rewalk's tiles named (`_relaunched`), where that is legal
        (`legal`: a compile's refusal of the launch among its rules, keyed by this config); None where it is
        not or no tile holds the rewalk."""
        config = self._with_mode(ba, config, target)
        if not (self._launch_legal(ba, config, target) and self.proposes(ba, config, target)):
            return None
        launched = self._relaunched(ba, config, target, priced=priced)
        return launched if launched is not None and self.takes(ba, launched, target) else None

    def streaming(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> Tiles:
        """`config` for a memory-bound walk (`streams`), picking the smallest dividing key tile whose resident
        programs' rings in flight (`resident * _staged_keys`) meet the multiprocessor's bytes-in-flight target
        (`_in_flight`), minimizing initial ring-fill latency without padding the cache; falls back to the
        largest dividing tile or `config` itself."""
        in_flight = self._in_flight(ba, target)
        if in_flight is None:
            return config
        # Restrict to key tiles dividing `self.keys` so the cache is not padded and copied on every step.
        dividing = self._dividing(ba, config, target)
        picked = config
        for candidate in dividing:
            held = self.resident(ba, candidate, target)
            if held * self._staged_keys(ba, candidate, target) >= in_flight:
                picked = candidate
                break
        else:
            # Prefer the largest dividing tile over a non-dividing `config` that would pad the cache.
            if self.keys % config.block_k and dividing:
                picked = dividing[-1]
        return self._streamed_ring(ba, picked, target)

    def streamings(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget
                   ) -> tuple[Tiles, ...]:
        """Each key tile a memory-bound walk of `config` may stream at (`streaming`'s offers: the launchable
        tiles dividing the call's keys, least first, else `config`), its ring deepened as `streaming`
        deepens it: a priced choice's candidates (`attention_decode._priced_slices`)."""
        return tuple(self._streamed_ring(ba, tile, target)
                     for tile in (self._dividing(ba, config, target) or [config]))

    def _dividing(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget
                  ) -> list[Tiles]:
        """`config`'s launchable key tiles dividing the call's keys (`_launchable`), least first."""
        family = bundle_of(config, ba.arguments["query"].dtype, target=target)
        return [launched for launched in (
            self._launchable(ba, dataclasses.replace(config, block_k=extent), target)
            for extent in reversed(self._walked(family, ba.arguments["query"].dtype, config.block_k))
            if self.keys % extent == 0)
                if launched is not None]

    def _streamed_ring(self, ba: tokamax.BoundArguments, tile: Tiles, target: targets.GpuTarget) -> Tiles:
        """`tile`'s ring as a streaming walk deepens it: up to three stages, half a slice's key tiles."""
        slice_tiles = math.ceil(math.ceil(_keys(ba) / self.splits) / tile.block_k)
        return self._deepened(ba, tile, target, want=min(3, slice_tiles // 2))

    def streamed(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> int:
        """The programs a multiprocessor runs at once to keep its share of the device's stream in flight at
        `config` (`_in_flight / _staged_keys`), capped at `resident`; extra split-KV slices past this cap add
        merge overhead without increasing memory bandwidth."""
        resident = self.resident(ba, config, target)
        in_flight = self._in_flight(ba, target)
        if in_flight is None:
            return resident
        return max(1, min(resident, math.ceil(in_flight / self._staged_keys(ba, config, target))))

    def _in_flight(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> float | None:
        """The bytes a multiprocessor keeps in flight to stream its share of the device's memory rate for a
        call its memory bounds (`streams`: `GpuTarget.memory_rate` over its multiprocessors, for the part's
        measured `Measured.fixed`); None where the call is not so bound or the part's stream is unmeasured."""
        rate, fixed = target.memory_rate, target.fixed_seconds
        if not (streams(ba.arguments["query"], target) and rate and fixed and target.multiprocessors):
            return None
        return rate / target.multiprocessors * fixed

    def _staged_keys(self, ba: tokamax.BoundArguments, config: Tiles,
                     target: targets.GpuTarget | None = None) -> int:
        """The bytes of keys and values a program's ring keeps in flight at `config`: its key tiles' rows of
        both at staged `_width` across the `stages - 1` loading slots (excluding the slot currently read)."""
        query, value = ba.arguments["query"], ba.arguments["value"]
        family = bundle_of(config, query.dtype, target=target)
        itemsize = jnp.dtype(query.dtype).itemsize
        per_key = sum(_width(array.shape[3], family, query.dtype) for array in (query, value)) * itemsize
        return max(1, config.stages - 1) * config.block_k * per_key

    def held(self, ba: tokamax.BoundArguments, config: Tiles, *, decides: bool | None = None,
             masked: bool = False) -> bool:
        # A tcgen05 family's assembler decides its registers (`assembled_registers`), a Hopper's estimate
        # proposing (its d256 walk past it spills).
        dtype = ba.arguments["query"].dtype
        if not (assembled_registers(bundle_of(config, dtype))
                or self.within(self.registers(ba, config, decides=decides, masked=masked), config)):
            return False
        if ba.arguments.get("residuals") is not Kept.SPLIT:
            return True
        # Its peaks launch's at that launch's tiles (`peaks_tiles`), once a role-placed walk names the
        # relaunch they run on (`_relaunched`; `legal` holds them there).
        peaks = peaks_tiles(bundle_of(config, dtype), config)
        if peaks is not config and bundle_of(peaks, dtype).places_on_role:
            return True
        return (assembled_registers(bundle_of(peaks, dtype))
                or self.within(self.registers(ba, peaks, peaks=True, decides=decides), peaks))

    def _rewalk_admitted(self, ba: tokamax.BoundArguments, launched: Tiles,
                         target: targets.GpuTarget) -> bool:
        return not any(NATURAL_NAME in kernel for kernel in refusals.refused_at(self, ba, launched, target))

    def _relaunched(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                    priced: bool = True) -> Tiles | None:
        """Attach the largest legal natural rewalk dividing `config` (or fallback family rewalk); a
        role-placed family's anchored training walk, which rewalks none, its fallback family's for its peaks
        launch (`peaks_tiles`), the one a completed config names kept."""
        query, value = ba.arguments["query"], ba.arguments["value"]
        family = bundle_of(config, query.dtype, target=target)
        peaked = family.places_on_role and ba.arguments.get("residuals") is Kept.SPLIT
        if peaked and config.relaunch_family is not None:
            return config
        config = config.main_walk()
        if self._unrewalked(ba):
            return self._rewalked_apart(ba, config, family, target, priced=priced) if peaked else config
        if not family.rewalks:
            return self._rewalked_apart(ba, config, family, target, priced=priced)
        decides = self.deciding(ba, config, target=target)
        col_blocks = _column_blocks_of(family, query.dtype, value.shape[-1])
        if config.columns is not None:
            col_blocks = [c for c in col_blocks if c is not None and c <= config.columns]
        blocks = self._walked(family, query.dtype, config.block_k)
        # A blocked output hook replays for every value slice. Try a smaller score
        # tile before splitting the values again, down to one half-lane pair.
        if self.output_mod is not None and self.parts == 1 and scopes_products(family):
            blocks = (*blocks, family.narrowest_columns(query.dtype))
        relaunches = (dataclasses.replace(config, block_k=block, consumers=consumers, natural_form=True,
                                          columns=columns, ahead=None, turns=None)
                      for columns in col_blocks
                      for consumers in range(config.consumers, 0, -1)
                      for block in blocks if config.block_k % block == 0)
        in_place = self.rewalks_in_place(family, config, query, value, target)
        for tiles in relaunches:
            if not (self._launch_legal(ba, tiles, target, decides=decides)
                    and self.proposes(ba, tiles, target, held=lambda tiles=tiles: self.held(
                        ba, tiles, decides=decides, masked=in_place))):
                continue
            launched = dataclasses.replace(config, relaunch_k=tiles.block_k,
                                           relaunch_consumers=tiles.consumers,
                                           relaunch_columns=tiles.columns)
            if self._scales_into(ba, launched, target) and self._rewalk_admitted(ba, launched, target):
                return launched
        return None

    def _rewalked_apart(self, ba: tokamax.BoundArguments, config: Tiles, family: mosaic.Family,
                        target: targets.GpuTarget, *, priced: bool = True) -> Tiles | None:
        """Derive a fallback-family natural rewalk for a primary `family` that cannot rewalk in place."""
        refused: set[Tiles] = set()
        while (fallback := self._tiles(ba, target, skip=family, refused=refused, priced=priced)) is not None:
            relaunch = fallback.relaunch if fallback.relaunch_k is not None else dataclasses.replace(
                fallback, natural_form=True, ahead=None, turns=None)
            if not (self._launch_legal(ba, relaunch, target) and self.proposes(ba, relaunch, target)):
                return None
            launched = dataclasses.replace(config, relaunch_family=relaunch.family,
                                           relaunch_q=relaunch.block_q, relaunch_k=relaunch.block_k,
                                           relaunch_consumers=relaunch.consumers,
                                           relaunch_columns=relaunch.columns)
            if self._rewalk_admitted(ba, launched, target):
                return launched
            refused.add(fallback)
        return None

    def neighbours(self, ba: tokamax.BoundArguments, config: Tiles) -> Sequence[Tiles]:
        """`_Mainloop.neighbours`', each with its own natural rewalk's tiles (`_relaunched`), not the
        derived config's, which need not divide it."""
        target = generation.gpu_target()
        found = (self._launchable(ba, neighbour, target) for neighbour in super().neighbours(ba, config))
        return tuple(neighbour for neighbour in found if neighbour is not None)

    def _unrewalked(self, ba: tokamax.BoundArguments) -> bool:
        """Whether the call walks no natural rewalk: its logits natural (`not spec.base2`), or a fold no
        logit's reach passes (`not spec.reaches`), at the scale its launch takes (`_folded`)."""
        spec, _ = self._folded(ba.arguments["query"], ba.arguments.get("residuals"))
        return not spec.base2 or not spec.reaches

    def _folded(self, query, residuals) -> tuple[algebra.Forward, float]:
        """The call's folded form and folded power (`folded_form`), shared by `_unrewalked`
        and `registered` with the same `subtracted` condition as `_launch`."""
        subtracted = self.subtracted and residuals is not Kept.SPLIT
        return folded_form(self.form, self.keys, ids=False, dtype=query.dtype, width=query.shape[-1],
                           scale=self.scale, natural=self.natural, score_mod=self.score_mod,
                           subtracted=subtracted, rescued=self.rescued, accurate=self.accurate)

    def staged_bytes(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                     decides: bool | None = None) -> int:
        """The program's shared memory (`_forward_allocations`, `resources.shared_bytes`), at the call's
        widths as the launch stages them (`_width`)."""
        return self._scope_with_bytes(ba, config, target, products=self._products(ba, config, target),
                                      decides=decides)[1]

    def _scope_with_bytes(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                          products: tuple, decides: bool | None = None) -> tuple[resources.Scope, int]:
        arguments = ba.arguments
        query, value = arguments["query"], arguments["value"]
        dtype = jnp.dtype(query.dtype)
        family = bundle_of(config, dtype, target=target)
        width, full_v = (_width(array.shape[-1], family, dtype) for array in (query, value))
        value_width = value_columns(full_v, config.columns)
        training = arguments.get("residuals") is Kept.SPLIT
        out_dtype = None if self.out_dtype is None else jnp.dtype(self.out_dtype)
        plan = forward_block_plan((config.block_q, full_v), config.columns, out_dtype, self._output,
                                  training=training)
        page, deciding = _page(ba), self.deciding(ba, config, target=target) if decides is None else decides
        stages = ring_stages(family, config, self.keys)
        codes = _codes_of(arguments["key"], arguments.get("scales"))
        in_key = self.reads_key_slot(family)
        released = released_barriers(family, config.consumers, prologue=self.query_mod is not None)
        cached = self.cached(arguments.get("table"), arguments.get("sources"), arguments.get("scales"))
        scaled = self.scales_in_kernel(ba)
        reduced = reducing(family, config.consumers, self.score_reduces or plan.output_hook,
                           magnitudes=(cached and scaled) or deciding)

        tpu_spec, span_runs = None, 1
        dropped = arguments.get("drop") is not None
        if not family.budgets_registers:
            fwd_spec, _ = self._folded(query, arguments.get("residuals"))
            geometry = config if fwd_spec.reaches else config.main_walk()
            padded_q, padded_k = _padded(query.shape[1], _keys(ba), geometry)
            tpu_spec = dataclasses.replace(
                fwd_spec, ids=arguments.get("query_ids") is not None,
                queries=query.shape[1] if padded_q > query.shape[1] or self.per_span > 1 else None,
                walked_keys=padded_k if padded_k > _keys(ba) else None)
            start = arguments["start"]
            span_runs = start.shape[-1] if start is not None and start.ndim == 3 else 1

        def build() -> tuple[resources.Scope, int]:
            allocations = _forward_allocations(family, config, width, value_width, dtype, training, stages,
                                               out_dtype=plan.out_dtype, page=page, codes=codes,
                                               parts=self.parts, params=self.score_types, in_key=in_key,
                                               decides=deciding, released=released)
            if tpu_spec is None:
                tpu_values, tpu_held = None, ()
            else:
                tpu_held = (((config.block_q, value_width), jnp.float32),)
                tpu_values = (
                    {"keys": ((config.block_k, width), dtype),
                     "values": ((config.block_k, value_width), dtype)},
                    step_live_tiles(config.block_q, config.block_k, natural_form=config.natural_form,
                                    scaled=scaled, dropped=dropped, dtype=dtype,
                                    score_mod=self.score_mod, score_types=self.score_types, spec=tpu_spec,
                                    runs=span_runs))
            scope = launch_scope(family, allocations, reduced, reduces=forward_reduces(family, reduced),
                                 products=products, over_rings=True, values=tpu_values, held_values=tpu_held)
            return scope, resources.shared_bytes(family, scope)

        if tpu_spec is not None and self.score_mod is not None:
            return build()
        tpu_key: Hashable = None if tpu_spec is None else (tpu_spec, span_runs, scaled, dropped)
        scope_key = (target.generation, target.shared_limit, config, dtype, width, value_width, training,
                     plan.out_dtype, plan.output_hook, page, codes, self.parts, self.score_types, in_key,
                     deciding, stages, reduced, products, tpu_key, released)
        return _cache.holding(_FORWARD_SCOPES, scope_key, build, DERIVATIONS_HELD)

    def _products(self, ba: tokamax.BoundArguments, config: Tiles,
                  target: targets.GpuTarget) -> tuple:
        """The launch's products at `config` as its program scopes them (`forward_products`): its logits a
        step ahead where it issues them so (`_ahead`), a scaled walk's small weights' accumulator beside its
        sums where its kernel walks scaled (`scales_in_kernel`), and its query in tensor memory where
        tensor memory holds it beside them without dropping rounded residency (`placed.QUERY`,
        `resources.register_model`)."""
        family = bundle_of(config, ba.arguments["query"].dtype, target=target)
        query, value = ba.arguments["query"], ba.arguments["value"]
        query_width = _width(query.shape[-1], family, query.dtype)
        value_width = value_columns(_width(value.shape[-1], family, query.dtype), config.columns)
        ahead = self._ahead(ba, config, target)
        scaled = self.scales_in_kernel(ba)
        training = ba.arguments.get("residuals") is Kept.SPLIT
        base = forward_products(family, config, value_width, query.dtype, parts=self.parts,
                                scaled=scaled, ahead=ahead, training=training,
                                tmem_columns=target.tmem_columns)
        if family.places_on_role and self.parts == 1 and not training:
            # A training walk's launches take the base products (`_trained_launches` passes none).
            with_query = forward_products(family, config, value_width, query.dtype, parts=self.parts,
                                          scaled=scaled, ahead=ahead, training=training,
                                          query_width=query_width, tmem_columns=target.tmem_columns)
            if with_query != base:
                decides, _, regs = self._decides_and_registers(ba, config, target)
                tmem_limit = target.tmem_columns or 0

                def most(products):
                    staged = (self._scope_with_bytes(ba, config, target, products=products,
                                                     decides=decides)[1]
                              if target.shared_limit else None)
                    tmem = family.product_columns(products)
                    joined = corrections.joined(family, config.consumers, tmem, tmem_limit)
                    return resources.register_model(family, config.consumers, regs, shared=staged,
                                                    target=target, tmem=tmem, joined=joined).most

                if most(with_query) >= most(base):
                    return with_query
        return base

    def planned_roles(self, ba: tokamax.BoundArguments, config: Tiles,
                      target: targets.GpuTarget) -> tuple[tuple, None]:
        family = bundle_of(config, ba.arguments["query"].dtype, target=target)
        return corrections.joined(family, config.consumers, self.tmem_columns(ba, config, target),
                                  target.tmem_columns or 0), None

    def tmem_columns(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> int:
        family = bundle_of(config, ba.arguments["query"].dtype, target=target)
        return family.product_columns(self._products(ba, config, target))

    def _ahead(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> bool:
        """Whether the launch at `config` issues its logits a step ahead of their read (`logits_ahead`)."""
        family = bundle_of(config, ba.arguments["query"].dtype, target=target)
        query, value = ba.arguments["query"], ba.arguments["value"]
        stages = ring_stages(family, config, self.keys)
        coded = _codes_of(ba.arguments["key"], ba.arguments.get("scales")) is not None
        value_width = value_columns(_width(value.shape[-1], family, query.dtype), config.columns)
        return config.ahead is not False and logits_ahead(family, config, value_width,
                            query.dtype, stages=stages, parts=self.parts, coded=coded,
                            scaled=self.scales_in_kernel(ba),
                            training=ba.arguments.get("residuals") is Kept.SPLIT,
                            tmem_columns=target.tmem_columns)

    def cached(self, table, sources, scales) -> bool:
        """Whether this forward walks a memory-bound cache (masked, split, paged, indexed, or quantized)."""
        return (self.masked or self.splits > 1 or table is not None or sources is not None
                or scales is not None)

    def scales_in_kernel(self, ba: tokamax.BoundArguments) -> bool:
        arguments = ba.arguments
        return self._scales(arguments.get("table"), arguments.get("sources"), arguments.get("scales"),
                            _computed(ba))

    def _scaled_walk(self, table, sources, scales) -> bool:
        """Whether the walk scales its sums: a scaled op's, or a memory-bound cache walk's (`cached`) that
        rescues them (`rescued`: the accurate form's and fp32's) and its caller bounds none (`bounded`); a
        fast form's 16-bit cache walk scales none, as it guards none."""
        return self.scaled or (self.rescued and self.cached(table, sources, scales) and not self.bounded)

    def _scales(self, table, sources, scales, computed) -> bool:
        return (self._scaled_walk(table, sources, scales) and self.rounds is None
                and algebra.headroom(computed))

    def registers(self, ba: tokamax.BoundArguments, config: Tiles, *, peaks: bool = False,
                  columns: int | None = None, decides: bool | None = None,
                  masked: bool = False, target: targets.GpuTarget | None = None) -> int | None:
        return self._decides_and_registers(ba, config, target, peaks=peaks, columns=columns,
                                           decides=decides, masked=masked)[2]

    def registered(self, query, value, score_params, residuals, table=None, sources=None,
                   scales=None, initial=None, drop=None, start=None, bits=None, *,
                   ids: bool = False) -> ForwardRegisters:
        """Build `ForwardRegisters` facts matching `_launched`'s finalized exponent mode (row 17825)."""
        params = tuple(zip(self.score_kinds, (kept_dtype(param.dtype) for param in score_params),
                           strict=True))
        computed = query.dtype if scales is not None else value.dtype
        spec, taken = self._folded(query, residuals)
        prologue = None if self.query_mod is None else (
            self.query_mod, self.query_kinds, self.query_dtypes, self.query_widths, self.query_trig)
        spans = self.form == "spans"
        positions = math.ceil(query.shape[1] / self.per_span) if spans and self.per_span > 1 else 0
        runs = (start.shape[-1] if start.ndim == 3 else 1) if spans and start is not None else 0
        return ForwardRegisters(
            query.dtype, query.shape[-1], value.shape[-1], residuals is Kept.SPLIT, not spec.base2, params,
            self.parts, self._scales(table, sources, scales, computed), codes=scales is not None,
            positions=positions, per_span=self.per_span, runs=runs, bits=bits is not None,
            merged=initial is not None and residuals is not Kept.SPLIT,
            started=initial is not None and residuals is Kept.SPLIT, dropped=drop is not None,
            weight_parts=2 if drop is not None and value.dtype == jnp.float16 else 1,
            scaled_products=scaled_drop(computed, drop, initial), prologue=prologue, accurate=spec.accurate,
            natural_units=spec.natural, score_mod=self.score_mod, prescaled=spec.prescale != 1.0,
            rewalk_prescaled=taken != 1.0, out_dtype=self.out_dtype, output=self._output, ids=ids)

    def refusal(self, ba: tokamax.BoundArguments, family: mosaic.Family) -> Refusal | None:
        query, value = ba.arguments["query"], ba.arguments["value"]
        hooks = self._hooks(ba.arguments["score_params"], ba.arguments["output_params"],
                            ba.arguments["initial"], ba.arguments["drop"])
        if (packed := self.packed_refusal(ba, family)) is not None:
            return packed
        if self.rounds is not None and (self.parts > 1 or ba.arguments["residuals"] is not Kept.SPLIT
                                        or ba.arguments["table"] is not None):
            # A quantized model's weights round at the row's maximum, which the anchored walk alone knows.
            return ROUNDED
        if self.parts > 1 and (ba.arguments["table"] is not None or ba.arguments["sources"] is not None
                               or ba.arguments["residuals"] is Kept.SPLIT or hooks.drop is not None):
            # Training natural rewalks of fp32 parts exceed register budget; route them to Pallas-Triton.
            return Refusal('dtype', "the Mosaic mainloop's fp32 parts walk an inference call over dense "
                           "operands, no dropout")
        if self.parts > 1 and not asks_default_precision(None, configured=True):
            # fp32 parts accumulate in tensor-core accumulators and do not match promoted HIGHEST precision.
            return Refusal('dtype', "the Mosaic mainloop's fp32 parts sum in the tensor cores' accumulator, "
                           "an fp32 product's sums above the default precision unpromoted")
        if self.parts > 1 and not loads_parts(family):
            return Refusal('dtype', f"the Mosaic mainloop's fp32 parts load in pieces, which {family.name}'s "
                           "pipeline does not")
        if family.places_on_role and (reason := self._placed_refusal(ba, hooks, family)) is not None:
            return reason
        # Values read from the key's slot are its columns, its dtype (`in_key`).
        if (reason := mixed_operands(query, ba.arguments["key"], value,
                                     coded=ba.arguments.get("scales") is not None)) is not None:
            return reason
        return refused(query.dtype, query.shape[3], value.shape[3], hooks, backward=False, family=family)

    def reads_key_slot(self, family: mosaic.Family) -> bool:
        return self.in_key and not family.places_on_role

    def _placed_refusal(self, ba: tokamax.BoundArguments, hooks: Hooks, family: mosaic.Family
                        ) -> Refusal | None:
        """Refusal reason for role-placed (`tcgen05.rows`) forwards: its consumer hands its issuer a step's
        weights alone, the values' tiles the issuer's, so no walk whose weights read a value tile (a dropping,
        scaled, bounded or rounded one) or splits its keys, and its sums start empty in tensor memory, so no
        initial state holding values (sinks' valueless one its walk starts from); a score hook, an output hook
        (entry by entry, its launch's legality), a query prologue (its consumer's, `_prologued`), kept output
        rows, an anchored training walk (its peaks another family's, `peaks_tiles`) and an fp32 output."""
        arguments = ba.arguments
        value, initial = arguments["value"], arguments.get("initial")
        given = (None if initial is None or initial.valueless else initial, hooks.drop,
                 arguments.get("table"), arguments.get("sources"), arguments.get("scales"))
        walked = (self.scaled or self.bounded or self.masked or self.subtracted or self.splits > 1
                  or self.rounds is not None)
        if any(each is not None for each in given) or walked or self.parts > 1:
            return Refusal('hooks', f"{family.name}'s consumer gives its issuer a step's weights alone, its "
                           "sums in tensor memory: no initial state holding values, dropout, cache, scaled, "
                           "bounded, rounded or key-split walk")
        if not family.keeps_sums(value.shape[3]):
            return Refusal('dtype', f"{family.name} keeps the sums whole in tensor memory")
        return None


def streams(query, target: targets.GpuTarget) -> bool:
    """Whether `query`'s arithmetic intensity is below `target`'s tensor-to-memory ridge point."""
    rated = cost.rates(target, device=True)
    tensor, memory = rated.tensor, rated.device
    if not (tensor and memory):
        return False
    return 2 * query.shape[1] / jnp.dtype(query.dtype).itemsize < tensor / memory


@overload
def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, natural: bool = NATURAL,
            residuals: Literal[Kept.NONE] = Kept.NONE, interpret: bool = False, out_dtype=None,
            masked: bool = False, splits: int = 1, table: jax.Array | None = None,
            sources: jax.Array | None = None, subtracted: bool = False,
            scales: tuple[jax.Array, jax.Array] | None = None, scaled: bool = False,
            bounded: bool = False, in_key: bool = False, accurate: bool | None = None) -> jax.Array:
    ...


@overload
def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, natural: bool = NATURAL,
            residuals: Literal[Kept.SPLIT, Kept.OUTPUT], interpret: bool = False,
            out_dtype=None, masked: bool = False, splits: int = 1, table: jax.Array | None = None,
            sources: jax.Array | None = None, subtracted: bool = False,
            scales: tuple[jax.Array, jax.Array] | None = None, scaled: bool = False, bounded: bool = False,
            in_key: bool = False, accurate: bool | None = None
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, Split] | SplitOutput:
    ...


@tuning.one_call
def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, natural: bool = NATURAL, residuals: Kept = Kept.NONE,
            interpret: bool = False, out_dtype=None, masked: bool = False, splits: int = 1,
            table: jax.Array | None = None, sources: jax.Array | None = None, subtracted: bool = False,
            scales: tuple[jax.Array, jax.Array] | None = None, scaled: bool = False, bounded: bool = False,
            in_key: bool = False, accurate: bool | None = None):
    """Run Mosaic forward attention over `spans` and `hooks` (dense, paged `table`, indexed `sources`,
    quantized `scales`, split-KV `splits`, or `in_key` values), returning outputs and optional residuals;
    `accurate` the call's form where it states one (`rescues`)."""
    op, ba = bind_forward(query, key, value, spans, hooks, scale=scale, natural=natural, residuals=residuals,
                          in_key=in_key, interpret=interpret, table=table, scales=scales, out_dtype=out_dtype,
                          masked=masked, splits=splits, sources=sources, subtracted=subtracted, scaled=scaled,
                          bounded=bounded, accurate=accurate)
    return op.run_bound(ba)


def bind_forward(query, key, value, spans, hooks, *, residuals, in_key, interpret=False, table=None,
                 scales=None, **form):
    """Prepare the operands once for the admission, certification and execution of one ordinary launch."""
    in_key = reads_in_key(in_key, key, value, hooks, residuals, table=table, scales=scales)
    key, hooks = key_prologue_taken(key, Hooks() if hooks is None else hooks)
    spans = spans.per_query() if residuals is Kept.SPLIT else spans
    op, args = _forward_call(query, key, value, spans, hooks, table=table, scales=scales, residuals=residuals,
                             in_key=in_key, **form)
    return op, op.bind(*args, residuals=residuals, interpret=interpret)


def forward_declined(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                     hooks: Hooks | None = None, *, scale: float | None = None, natural: bool = NATURAL,
                     residuals: Kept = Kept.NONE, in_key: bool = False,
                     certified: bool = False) -> Refusal | None:
    """Why the forward is refused on this device, or None, optionally inspecting its assembled config."""
    op, ba = bind_forward(query, key, value, spans, hooks, scale=scale, natural=natural, residuals=residuals,
                          in_key=in_key)
    return (op.uncertified if certified else op.declined)(ba, generation.gpu_target())


def reads_in_key(in_key: bool, key: jax.Array, value: jax.Array, hooks: Hooks | None,
                 residuals: Kept = Kept.NONE, *, table: jax.Array | None = None,
                 scales: tuple[jax.Array, jax.Array] | None = None) -> bool:
    """Whether an `in_key` forward can view values directly inside the staged key slot."""
    group = swizzling.swizzle_columns(key.dtype, swizzling.SWIZZLE_BYTES)
    return (in_key and residuals is not Kept.SPLIT and (hooks is None or hooks.key.fn is None)
            and value.shape[-1] <= key.shape[-1] and value.shape[-1] % group == 0
            and jnp.dtype(key.dtype).itemsize == 2 and table is None and scales is None)


def _forward_call(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None, *,
                  scale: float | None, natural: bool, out_dtype=None, masked: bool = False,
                  splits: int = 1, table: jax.Array | None = None, sources: jax.Array | None = None,
                  subtracted: bool = False, scales: tuple[jax.Array, jax.Array] | None = None,
                  scaled: bool = False, bounded: bool = False, residuals: Kept = Kept.NONE,
                  in_key: bool = False, accurate: bool | None = None) -> tuple[MosaicForward, tuple]:
    """Construct `(MosaicForward, args)`, lowering unsupported query prologues eagerly in XLA; `accurate`, the
    call's resolved form where it states one, decides its rescue (`rescues`)."""
    hooks = Hooks() if hooks is None else hooks
    walked_initial(hooks.initial)
    fp32 = all(jnp.dtype(x.dtype) == jnp.dtype(jnp.float32) for x in (query, key, value))
    parts = product.bf16_part_count(accurate=True) if fp32 else 1
    # Its operands' own dtype decides its rescue, an fp32 call's before its parts stack as bf16.
    rescued = rescues(query.dtype, accurate)
    if hooks.query.fn is not None and (parts > 1 or head_width(query.shape[3]) != query.shape[3]):
        # A query prologue its consumers cannot take where they load the query: an fp32 call's query enters as
        # program before the launch takes it.
        query = prologued(query, hooks.query.fn, hooks.query.sides)
        hooks = dataclasses.replace(hooks, query=NO_HOOK)
    if parts > 1:
        # Stack fp32 operands as bf16 parts along batch (`MosaicForward.parts`); use subtracted fold to avoid
        # natural rewalks whose parted registers overflow.
        query, key, value = (product.stacked(x, parts) for x in (query, key, value))
        out_dtype = jnp.float32 if out_dtype is None else out_dtype
        subtracted = True
    query_kinds = kinds_of(hooks.query.sides)
    query_dtypes = tuple(jnp.dtype(param.value.dtype).name for param in hooks.query.sides)
    query_widths = tuple(head_width(param.value.shape[-1]) if param.value.ndim else 0
                         for param in hooks.query.sides)
    op = MosaicForward(**forward_options(query, spans, hooks, scale, natural, out_dtype,
                                         head_width(value.shape[3])),
                       score_reduces=hook_reduces(hooks), masked=masked, splits=splits,
                       subtracted=subtracted, per_span=spans.per_span, parts=parts, rounds=hooks.rounds,
                       scaled=scaled, bounded=bounded, in_key=in_key, rescued=rescued, accurate=accurate,
                       query_mod=hooks.query.fn, query_kinds=query_kinds, query_dtypes=query_dtypes,
                       query_widths=query_widths, query_width=query.shape[3],
                       query_dtype=jnp.dtype(query.dtype).name)
    start, end = spans.start, spans.end
    if spans.lengths is not None and spans.per_span > 1:
        # A call read by position whose key lengths alone bound its keys (`KeySpans.lengths`): its starts
        # zero, one row every row shares (a constant XLA keeps, where a row apiece it forms as a broadcast),
        # its ends those lengths as given, which its programs clamp to the keys (`_Program._positions`), so
        # XLA forms neither.
        start = np.zeros((1, *start.shape[1:]), np.int32)
        end = jnp.broadcast_to(spans.lengths.reshape(-1, 1), end.shape)
    args = (query, key, value, start, end, spans.query_ids, spans.key_ids,
            tuple(param.value for param in hooks.score.sides),
            tuple(param.value for param in hooks.output.sides), hooks.initial, hooks.drop,
            table, sources, scales, tuple(param.value for param in hooks.query.sides), spans.bits)
    if op.query_mod is not None:
        proved = holds_prologue(op, args, residuals, max_position=query.shape[1] + 1023,
                                sides=hooks.query.sides, target=generation.gpu_target(),
                                stage=staged_prologue_for, check_scaled=op._scaled_in_place(residuals, table))
        if proved is None:
            taken = dataclasses.replace(hooks, query=NO_HOOK)
            return _forward_call(prologued(query, hooks.query.fn, hooks.query.sides), key, value, spans,
                                 taken, scale=scale, natural=natural, out_dtype=out_dtype, masked=masked,
                                 splits=splits, table=table, sources=sources, subtracted=subtracted,
                                 scales=scales, scaled=scaled, bounded=bounded, residuals=residuals,
                                 in_key=in_key, accurate=accurate)
        if proved:
            op = dataclasses.replace(op, query_trig=proved)
    return op, args


class _LaunchScope(NamedTuple):
    """One backward launch's role (`dq` vs `dkv`), layout, effective tiles, and shared-memory scope."""

    dq: bool
    layout: mosaic.Family
    tiles: BackwardTiles
    scope: resources.Scope
    shared: int
    streamed: int
    tmem: int = 0  # its walk's tensor memory where it places its products on a role (`launch_products`)


_FORWARD_HAS_CONFIG: collections.OrderedDict[Hashable, Held[bool]] = collections.OrderedDict()
"""Cached unpriced forward feasibility checks (`MosaicForward._has_config`)."""

_FORWARD_SCOPES: collections.OrderedDict[
    Hashable, Held[tuple[resources.Scope, int]]
] = collections.OrderedDict()
"""Cached forward launch scopes paired with precomputed shared bytes (`MosaicForward._scope_with_bytes`)."""

_BACKWARD_SCOPES: collections.OrderedDict[
    Hashable, Held[tuple[_LaunchScope, ...]]
] = collections.OrderedDict()
"""Cached GPU backward launch scopes paired with precomputed shared bytes (`_scopes_with_bytes`),
reused across legality, residency, staging, deepening, and pricing."""

_BACKWARD_OFFERED: collections.OrderedDict[
    Hashable, Held[tuple[BackwardTiles, ...]]
] = collections.OrderedDict()
"""Cached legal deepened backward candidates (`MosaicBackward._offered`), shared across `_has_config`,
`derived_category`, and `derived`."""


@dataclasses.dataclass(frozen=True)
class MosaicBackward(_Mainloop[BackwardTiles]):
    """Mosaic backward attention template (fused one-launch, cooperative shared-keys, or two-launch)."""

    HOOKS = ("score_mod",)
    DIFFERENTIATED = True
    config_cls = BackwardTiles
    WALKED = "block_q"
    accurate: bool = ACCURATE
    query_only: ClassVar[bool] = False
    rounded: bool = True
    score_slopes: tuple[int, int] = (0, 0)
    score_reads: tuple[bool, bool] = (False, False)
    query_rotary: tuple[int, int, float] | None = None
    key_rotary: tuple[int, int, float] | None = None

    @property
    def _q_rotary(self) -> RotarySpec | None:
        return None if self.query_rotary is None else RotarySpec(*self.query_rotary)

    @property
    def _k_rotary(self) -> RotarySpec | None:
        return None if self.key_rotary is None else RotarySpec(*self.key_rotary)

    def emitted(self, config: Hashable, kernel: str) -> Hashable:
        """Two separate walks carry their own schedule in the compiled kernel name."""
        if isinstance(config, BackwardTiles) and not config.fused:
            if kernel.startswith(DQ_KERNEL):
                return config.dq
            if kernel.startswith("attention_dkv"):
                return config.dkv
        return config

    def _fwd(self, query, key, value, dout, start, end, query_ids, key_ids, score_params, initial, residuals,
             drop=None, offset=None, bits=None, *, interpret: bool, config: BackwardTiles,
             query_rotary=None, key_rotary=None, return_residuals: bool = False):
        finish = query_gradient if self.query_only else functools.partial(gradients, accurate=self.accurate,
                                                                           rounded=self.rounded)
        cotangents = self._gradient_call(finish, query, key, value, dout, start, end, query_ids, key_ids,
                                         score_params, initial, residuals, drop, offset, bits,
                                         interpret=interpret, config=config,
                                         query_rotary=query_rotary, key_rotary=key_rotary)
        return cotangents, None

    def _gradient_call[Result](self, finish: Callable[..., Result], query, key, value, dout, start, end,
                               query_ids, key_ids, score_params, initial, residuals, drop=None, offset=None,
                               bits=None, *, interpret, config, certify=False,
                               query_rotary=None, key_rotary=None) -> Result:
        spans = self.spans(start, end, query_ids, key_ids, bits)
        hooks = Hooks(score=self._score_hook(score_params), initial=initial, drop=drop)
        spec = self._spec(start.shape[1], key.shape[1], ids=query_ids is not None,
                          initial=initial is not None, config=config)
        registered = self.registered(query, value, score_params, drop, config,
                                     ids=query_ids is not None and key_ids is not None)
        return launch_gradients(finish, query, key, value, dout, spans, hooks, residuals, interpret=interpret,
                                config=config, spec=spec, registered=registered, accurate=self.accurate,
                                rounded=self.rounded, query_only=self.query_only, certify=certify,
                                offset=offset, query_rotary=self._q_rotary, key_rotary=self._k_rotary,
                                query_pullback=query_rotary, key_pullback=key_rotary)

    def _spec(self, queries: int, keys: int, *, ids: bool, initial: bool,
              config: BackwardTiles) -> algebra.Forward:
        """Visibility and geometry spec shared by `_fwd` emission and `_scopes` VMEM planning."""
        padded_queries, padded_keys = _padded(queries, keys, config)
        return algebra.Forward(self.form, self.keys, ids=ids, scale=self.scale,
                               score_mod=self.score_mod, natural=self.natural, accurate=self.accurate,
                               initial=initial, queries=queries if padded_queries > queries else None,
                               walked_keys=padded_keys if padded_keys > self.keys else None)

    UNBUNDLED: ClassVar[str] = ("the Mosaic backward runs on no bundle of {name}'s: its launches scope no "
                                "issuer's product scratch, which tcgen05's chunks keep")

    def _walked_legal(self, ba: tokamax.BoundArguments, config: BackwardTiles, family: mosaic.Family,
                      tiles: BackwardTiles, target: targets.GpuTarget) -> bool:
        """Check legality and TMEM fit for a role-placed (`placed.Tcgen05Walked`) backward launch."""
        query = ba.arguments["query"]
        # Its operands bf16's one part, a fused walk's dQ products a 64- or 128-row tile (tcgen05's M), its
        # hook's parameters read a part at a time unfused (as `fuses`), a tile's or a band's on one CTA alone.
        held, walked = held_walked(family, tiles)
        paired = (family.pairs_product or placed.walked(family).staged_lefts) and any(
            k in TILED for k in self.score_kinds)
        if (jnp.dtype(query.dtype) != jnp.dtype(jnp.bfloat16) or self.accurate or self.per_span > 1
                or (self.score_kinds and config.outputs) or paired or ba.arguments["drop"] is not None
                or config.staged_logits or config.shared_keys
                or tiles.consumers != family.consumers or held != family.rows or (config.fused and (
                    self.score_kinds or not family.holds_keys or tiles.block_q not in (64, 128)))):
            return False
        # Its scratch as its launch allocates it (`placed_scratch`, the head widths as staged, `_width`).
        width, value_width = (_width(ba.arguments[name].shape[-1], family, query.dtype) // tiles.columns
                              for name in ("query", "value"))
        # A pair's products (`placed.Tcgen05PairedKeys`): none the interpreter runs (Pallas's interpreted
        # tcgen05 takes no collective product), each CTA's half of a product's columns tcgen05's 2-CTA unit
        # (16) apart (`_paired_blocks`: the step's queries' and its share of the head's columns), a fused dQ
        # collective too (one `.cta_group` a kernel), dQᵀ's rows the head's width, tcgen05's 2-CTA M=128.
        if family.pairs_product and (
                ba.arguments["interpret"]
                or any(columns % (family.cluster * mosaic_sm100.PAIRED_COLUMNS)
                       for columns in (walked, width, value_width))
                or (config.fused and width != placed.PAIRED_DQ_WIDTH)):
            return False
        halves = dkv_launch.dq_widths(family, width * tiles.columns, walked) if config.fused else ()
        return dkv_launch.walked_held(family, tiles, walked, query.dtype, halves, (width, value_width),
                                      target, fused=config.fused)

    def legal(self, ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget) -> bool:
        if (config.stages < 1 or config.columns < 1
                or (config.dkv_stages is not None and (config.fused or config.dkv_stages < 1))
                or (config.dkv_columns is not None and (config.fused or config.dkv_columns < 1))):
            return False  # A ring of at least one slot, the dK/dV launch's own apart from the one launch's.
        if self.query_only and (config.fused or config.dkv_family or config.dkv_consumers or config.dkv_blocks
                                or config.dkv_stages or config.dkv_columns is not None or config.columns != 1
                                or config.staged_logits):
            return False
        hooked, dropped = bool(self.score_kinds), ba.arguments["drop"] is not None
        dtype = jnp.dtype(ba.arguments["query"].dtype)
        keys_first = config.dkv_apart
        queries_first = config.fused and not keys_first
        if config.fused and (
                not fuses(self.accurate, hooked)
                or ba.arguments["query"].shape[-1] != ba.arguments["value"].shape[-1]
                or (dtype == jnp.dtype(jnp.float16) and not queries_first)
                or ((self.score_mod is not None or ba.arguments["initial"] is not None or dropped)
                    and not queries_first)
                or (dropped and config.shared_keys)
                or (config.staged_logits and not keys_first)
                or deterministic_ops_requested()):
            return False
        found = self._named(target.generation, dtype)
        dkv = config.dkv
        dq_family = found.get(config.family)
        dkv_family = found.get(dkv.family)
        if dq_family is None or dkv_family is None or not whole_tiles(dkv_family, dkv):
            return False
        if any(s < 2 and not _allows_single_stage(f) for s, f in ((config.stages, dq_family),
                                                                  (dkv.stages, dkv_family))):
            return False
        walked_dkv = placed.walked_launch(dkv_family) == "dkv" if dkv_family.places_on_role else None
        if walked_dkv is False or (config.outputs and not walked_dkv) or (
                walked_dkv and not self._walked_legal(ba, config, dkv_family, dkv, target)):
            return False
        if dq_family.places_on_role and (config.fused or placed.walked_launch(dq_family) != "dq"):
            return False
        if (not config.fused and streams_operands(dkv_family) and Kind.TILE in self.score_kinds
                and holders(dkv_family, dkv.consumers) > 1):
            return False
        if not dkv_family.places_on_role:
            if (config.fused and min(config.block_q, config.block_k) < dkv_family.role_rows
                    and min(config.block_q, config.block_k) not in fewer_rows(dkv_family)):
                return False
            row_unit = backward_family(dkv_family, dkv).transposed_rows
            key_rows = (config.block_k // config.consumers
                        if config.shared_keys and dkv_family.walks_scoped else config.block_k)
            if config.block_q % row_unit or key_rows % row_unit:
                return False
        if not queries_first and split_queries(dq_family):
            return False
        # A keys-first dK/dV launch's consumers split each slot's queries (`split_queries`), each share a
        # whole number of its products' depth steps (`Family.walked_depth`): three consumers split a 64-query
        # slot 21 queries a share, an accurate form's error 30 to 290 times the reference's (row 1299). A
        # queries-first launch's consumers each hold its slot's every query.
        if (not queries_first and split_queries(dkv_family)
                and dkv.block_q % (dkv.consumers * dkv_family.walked_depth(jnp.bfloat16))):
            return False
        if not config.fused and dq_family.places_on_role and not self._walked_legal(
                ba, config, dq_family, config, target):
            return False
        if (config.fused and keys_first and not dkv_family.places_on_role
                and not (split_queries(dkv_family)
                         and (config.block_q // dkv.consumers) % dkv_family.rows == 0)):
            return False
        family = backward_family(dq_family, config)
        if (config.consumers > family.consumers
                and not (queries_first
                         and (dq_summed(family, config.consumers)
                              or (config.shared_keys and config.consumers <= family.shared_consumers)))):
            return False
        if (not family.places_on_role and min(config.block_q, config.block_k) < family.role_rows
                and not _fewer_hooked(self.score_mod, family)):
            return False
        if not (_columns_legal(ba, config, family, dtype)
                and (self.query_only or _columns_legal(ba, dkv, backward_family(dkv_family, dkv), dtype))
                and whole_tiles(dq_family, config)
                and _band_held(self.score_kinds, config) and self.refusal(ba, dq_family) is None):
            return False
        dq_scoped = scopes_products(dq_family) and not dq_family.places_on_role
        dkv_scoped = scopes_products(dkv_family) and not dkv_family.places_on_role
        if dq_scoped or dkv_scoped:
            q_head = ba.arguments["query"].shape[-1]
            width = _width(q_head, dq_family, dtype)
            products = coop_products(dq_family, config, width)
            if (not (dq_scoped and dkv_scoped and config.shared_keys and queries_first
                     and not self.query_only and config.columns == 1 and dtype == jnp.dtype(jnp.bfloat16)
                     and config.block_q == dq_family.rows and config.block_k == dq_family.rows)
                    or not (MIN_FUSED_PRESCALE <= prescale(dtype, q_head, self.scale)[0] <= 1.0)
                    or dq_family.product_columns(products) > (target.tmem_columns or 0)):
                return False
        if self.query_rotary is not None or self.key_rotary is not None:
            owns_q, owns_k = self.rotary_ownership(ba, config, target, self._q_rotary, self._k_rotary)
            if (self.query_rotary is not None and not owns_q) or (self.key_rotary is not None and not owns_k):
                return False
        return Template.legal(self, ba, config, target)

    def walked(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> tuple[BackwardTiles, ...]:
        """The configs tcgen05's walked placements take for the call (`walked_layouts`), a CTA's and a pair's
        where one fits, which `derived` prices: the fused keys-first launch at the widest fitting query step,
        else two at the widest walks their registers hold (`over_cap`; else the narrowest), fewest shares."""
        query, key = ba.arguments["query"], ba.arguments["key"]
        found = {family.name: family for family in walked_layouts(target.generation, query.dtype)}
        keys, queries = found.get(placed.KEYS.name), found.get(placed.QUERIES.name)
        base = next((layout for layout in backward_layouts(target.generation, query.dtype)
                     if not split_queries(layout)), None)
        if keys is None:
            return ()
        steps = walked_extents(keys, query.dtype, query.shape[1])

        def keys_first(step: int, dkv: mosaic.Family = keys, **tiles) -> BackwardTiles:
            return BackwardTiles(**tiles, dkv_family=dkv.name, dkv_consumers=dkv.consumers,
                                 dkv_blocks=(step, dkv.rows))

        launches = (keys, found.get(placed.PAIRED_KEYS.name), found.get(placed.PAIRED_KEYS_64.name))
        if base is not None:
            climbed = functools.partial(dkv_launch.dq_reader_climbed, self, ba, target=target)
            fused = (next((config for step in steps for config in (climbed(keys_first(
                step, dkv, block_q=step, block_k=step, stages=2, consumers=1, fused=True, family=base.name)),)
                if self.takes(ba, config, target)), None) for dkv in launches if dkv is not None)
            if taken := tuple(config for config in fused if config is not None):
                return taken
        if queries is None:
            return ()
        extents = walked_extents(queries, query.dtype, key.shape[1])
        column_pairs = sorted(((dq_cols, dkv_cols) for dq_cols in (1, 2, 4) for dkv_cols in (1, 2, 4)),
                              key=lambda pair: (sum(pair), pair))

        def two(dkv: mosaic.Family) -> BackwardTiles | None:
            # Apart by output (`outputs`) before columns: dV's walk of its scores alone, dK's of both.
            configs = (keys_first(step, dkv, block_q=queries.rows, block_k=walked, stages=2,
                                  consumers=queries.consumers, family=queries.name, columns=dq_cols,
                                  dkv_columns=None if dkv_cols == dq_cols else dkv_cols, outputs=apart)
                       for dq_cols, dkv_cols in column_pairs
                       for apart in ((False, True) if dkv_cols == 1 and placed.passes(dkv) else (False,))
                       for walked in extents for step in steps)
            first = next((config for config in configs if self.takes(ba, config, target)), None)
            taken = [c for c in dkv_launch.narrower(first, extents, steps) if self.takes(ba, c, target)]
            return next((c for c in taken if not over_cap(self._launch_models(ba, c, target))),
                        taken[-1] if taken else first)

        return tuple(config for config in (two(dkv) for dkv in launches if dkv is not None)
                     if config is not None)

    def ladder(self, ba: tokamax.BoundArguments, config: Hashable) -> tuple[Hashable, ...]:
        # The query blocks its derivation walks below `config`'s for its consumer's rows (`_query_walk`) on
        # the layout its derivation walks (`_named`'s, its warps not yet arranged for the consumer's rows as
        # `bundle_of`'s are, mma.sync's at 32 rows two warps of 16, of which no fewer rows are), `config`'s
        # other fields kept, within its register cap and residency, largest first.
        if not self._typed(config):
            return ()
        target = generation.gpu_target()
        query = ba.arguments["query"]
        layout = self._named(target.generation, query.dtype, query.shape[1]).get(config.family)
        if layout is None:
            return ()
        walk = _query_walk(config.block_k if config.block_k in fewer_rows(layout) else None)

        def regime_of(cfg: BackwardTiles) -> tuple:
            models = [m for _, _, m in self._launch_models(ba, cfg, target)]
            return (*((m.cap(1), m.moves) for m in models), self.resident(ba, cfg, target))

        regime = regime_of(config)
        smaller = (dataclasses.replace(config, block_q=block)
                   for block in walk(layout, query.dtype, query.shape[1]) if block < config.block_q)
        return tuple(rung for rung in smaller
                     if self.takes(ba, rung, target) and regime_of(rung) == regime)

    @tuning.one_call
    def _offered(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> tuple[BackwardTiles, ...]:
        """The legal deepened backward schedules `derived` chooses among for `ba` on `target`, cached across
        `_has_config`, `derived_category`, and `derived`."""
        key = (type(self), refusals.derivation_inputs(self, ba, target), derivation_contexts())

        def build() -> tuple[BackwardTiles, ...]:
            if self._family(ba, target) is None:
                return ()
            if not self.query_only and (walked := self.walked(ba, target)):
                return tuple(self._deepened(ba, config, target) for config in walked)
            return tuple(self.candidates(ba, target))

        return _cache.holding(_BACKWARD_OFFERED, key, build, DERIVATIONS_HELD)

    def _has_config(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Feasibility check without pricing candidates through `price_config`."""
        return bool(self._offered(ba, target))

    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> BackwardTiles | None:
        """Choose among the admitted backward schedules. A fast full pullback can prefer the one-launch
        atomic dQ vs the two fixed-order launches. A deterministic or accurate pullback needs the latter. A
        query-only pullback searches its own dQ tiles and ring depth alone."""
        return self.derived_category(ba, target, lambda config: config)

    def derived_category[K: Hashable](self, ba: tokamax.BoundArguments, target: targets.GpuTarget,
                                      category: Callable[[BackwardTiles], K]) -> K | None:
        """The category of the legal schedule `price_config` prices least (a priced whole candidate before
        any unpriced one, and that before any past its register cap, then the faster, order breaking ties;
        the first where one alone is legal or `target` holds no rates; `None` when none is legal), without
        pricing candidates that cannot change the winning category (`cheapest_category`)."""
        candidates = self._offered(ba, target)
        if not candidates or not ranks(candidates, target):
            return category(candidates[0]) if candidates else None
        facts = _priced(target)
        return cheapest_category(candidates, lambda config: self.price_config(ba, config, facts), category)

    def _fits_cache(self, ba: tokamax.BoundArguments,
                    target: targets.GpuTarget) -> Callable[[BackwardTiles], bool]:
        """Memoized feasibility predicate shared across backward candidate searches for `(ba, target)`."""
        seen: dict[BackwardTiles, bool] = {}

        def fits(config: BackwardTiles) -> bool:
            if (hit := seen.get(config)) is None:
                hit = self.takes(ba, config, target) and self._staged_helps(ba, config, target)
                seen[config] = hit
            return hit

        return fits

    def candidates(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> list[BackwardTiles]:
        """The legal one-launch and two-launch backward candidates deepened via `_deepened`, trying two ring
        stages first and falling back to one stage (no double buffering) when two stages exceed the block's
        shared memory (as at width 256 on 99 KB blocks). Empty on a target of no family."""
        family = self._family(ba, target)
        if family is None:
            return []
        fits = self._fits_cache(ba, target)
        if self.query_only:
            for stages in (2, 1):
                if config := self._two_launches(ba, target, family, {}, stages=stages, fits=fits):
                    return [self._deepened(ba, config, target)]
            return []
        query = ba.arguments["query"]
        # The dK/dV launch on the layout whose consumers feed their rings where one is, its consumers
        # splitting each slot's queries (`split_queries`), each count from two (one alone hides none of its
        # loads under another's products) to its every consumer, whole shares each (`legal`), priced
        # against each other; else on the dQ launch's.
        fed = [layout for layout in backward_layouts(target.generation, query.dtype) if split_queries(layout)]
        dkvs = ([{"dkv_family": fed[0].name, "dkv_consumers": count}
                 for count in range(2, fed[0].shared_consumers + 1)] if fed else [{}])
        key = ba.arguments["key"]
        can_fuse = (family.atomic_adds
                    and fuses(self.accurate, bool(self.score_kinds))
                    and query.shape[-1] == ba.arguments["value"].shape[-1]
                    and not deterministic_ops_requested())
        for stages in (2, 1):
            shared = (shared_candidates(family, query.dtype, key.shape[1], query.shape[1], stages, fits)
                      if can_fuse else [])
            configs: dict[BackwardTiles, None] = {}
            for at, dkv in enumerate(dkvs):
                fused = keyed = None
                if can_fuse:
                    fused = one_launch(family, query.dtype, key.shape[1], query.shape[1], fed, dkv,
                                       stages=stages, raised=producer_raised(family, target), fits=fits)
                    # Its keys-first form (`keys_first_launch`) beside a queries-first one, priced against it.
                    keyed = (keys_first_launch(family, query.dtype, key.shape[1], query.shape[1], dkv,
                                               stages=stages, fits=fits)
                             if fused is not None and fused.queries_first else None)
                two = self._two_launches(ba, target, family, dkv, stages=stages, fits=fits)
                configs.update(dict.fromkeys(config for config in (fused, keyed, *(() if at else shared), two)
                                             if config is not None))
            found = [self._deepened(ba, config, target) for config in configs]
            if found:
                return found + [held for held in (self._shallower(ba, c, target) for c in found) if held]
        return []

    def _shallower(self, ba: tokamax.BoundArguments, config: BackwardTiles,
                   target: targets.GpuTarget) -> BackwardTiles | None:
        """The two launches at `config`, the dQ ring shallower where it holds more programs (`dkv_stages`)."""
        if (config.fused or config.dkv_stages or not bundle_of(config, ba.arguments["query"].dtype,
                                                                target=target).budgets_registers
                or not (models := self._launch_models(ba, config, target))):
            return None
        for stages in range(config.stages - 1, 0, -1):
            candidate = dataclasses.replace(config, stages=stages, dkv_stages=config.stages)
            if (self.takes(ba, candidate, target)
                    and self._launch_models(ba, candidate, target)[0][2].most > models[0][2].most):
                return candidate
        return None

    def price_config(self, ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget
                     ) -> tuple[int, float] | None:
        """Its launches' price (`launches_priced`) and XLA's sum past a dK/dV launch's copies a query head."""
        if (priced := self.launches_priced(ba, config, target)) is None or self.query_only:
            return priced
        with generation.assumed(target):
            return priced[0], priced[1] + dkv_launch.summed_heads_seconds(config, self.score_kinds,
                                                                           ba.arguments, target)

    def launches_priced(self, ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget
                        ) -> tuple[int, float] | None:
        """Price `config`'s backward launches on `target` as `(rank, seconds)`, or None if uncountable: rank 0
        priced, 1 holding work `target` prices none of, 2 a launch past its register cap (`over_cap`)."""
        operands = tuning.shapes(ba.args)
        hookless = self._hookless(score_slopes=(0, 0), score_reads=(False, False),
                                  query_rotary=None, key_rotary=None)
        with generation.assumed(target):
            if ba.arguments["score_params"] or not (
                    found := backward_price_work(hookless, ba, operands, config, target, DQ_KERNEL)):
                return None
            budgeted = bundle_of(config, ba.arguments["query"].dtype, target=target).budgets_registers
            launches = self._launch_models(ba, config, target) if budgeted else ()
            residency = ({dq: max(1, launches[0 if dq else -1][2].most) for dq in (True, False)}
                         if launches else dict.fromkeys((True, False), self.resident(ba, config, target)))
            rates = [cost.rates(target, device=device) for device in (False, True)]
            serial = {dq: None if bundle_of(config if dq else config.dkv, ba.arguments["query"].dtype,
                                            target=target).products_overlap else cost.Serial()
                      for dq in (True, False)}
            latency = cost.step_latency(target, device=False)
            unpriced = any(any(any(cost.units(entry.emitted.work, at)[1]) for at in rates)
                           or cost.spanned(entry.emitted.work, latency)[1] for entry in found)
            sched_total = sum(
                cost.launch_seconds(entry.emitted.work, entry.emitted.programs, target,
                                    warps=entry.emitted.warps, serial=serial[entry.is_dq],
                                    resident=(residency[entry.is_dq] if entry.held is None
                                              else max(1, min(residency[entry.is_dq], entry.held))))
                for entry in found)
            total = scaled_calibrated_seconds(target, self.resolved_calibration_family, sched_total, found)
        return 2 if over_cap(launches) else int(unpriced), total

    def planned_roles(self, ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget):
        return dkv_launch.dq_reader_planned(config, ba.arguments["query"], target)

    def rungs(self, ba: tokamax.BoundArguments, config: Hashable) -> Iterator[Hashable]:
        """A fused placed walk's refused config's dQ reader budgets, then none (`dq_reader_rungs`)."""
        if not isinstance(config, BackwardTiles):
            return iter(())
        return dkv_launch.dq_reader_rungs(config, ba.arguments["query"], self.launch_target())

    def tmem_columns(self, ba: tokamax.BoundArguments, config: BackwardTiles,
                     target: targets.GpuTarget) -> int:
        if not config.shared_keys:
            return 0
        dtype = ba.arguments["query"].dtype
        family = bundle_of(config, dtype, target=target)
        width = _width(ba.arguments["query"].shape[-1], family, dtype)
        return family.product_columns(coop_products(family, config, width))

    def _launch_models(self, ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget
                       ) -> tuple[tuple[BackwardTiles, int, resources.RegisterModel], ...]:
        """Each launch `config` runs, the dQ launch's first (none where `fused`), then the dK/dV launch's at
        its own tiles (`BackwardTiles.dkv`, the fused launch's too, whose layout may be its own, `dkv_apart`):
        its tiles, the registers a consumer holds (`_launch_registers`), and its register model at them and
        its own shared memory (`resources.register_model`, each term `target`'s whatever GPU is in effect)."""
        joined, floor = self.planned_roles(ba, config, target)
        return tuple(
            (entry.tiles, regs, resources.register_model(
                entry.layout, entry.tiles.consumers, regs, target=target,
                shared=entry.shared if target.shared_limit else None,
                tmem=entry.tmem or (0 if entry.dq else self.tmem_columns(ba, config, target)),
                **({} if entry.dq else {"joined": joined, "producer": floor})))
            for entry, regs in self._launch_registers(ba, config, target))

    def _deepened(self, ba: tokamax.BoundArguments, config: BackwardTiles,
                  target: targets.GpuTarget) -> BackwardTiles:
        """Deepen a backward launch's ring up to `max(consumers, 2) + 1` stages at its residency via
        `resources.plan`, preserving streamed `peak`/`total`/`delta` statistics on fused launches."""
        query = ba.arguments["query"]
        family = bundle_of(config, query.dtype, target=target)
        if not family.budgets_registers:
            return config
        q_block = config.dkv_blocks[0] if config.dkv_blocks is not None else config.block_q
        q_steps = -(-query.shape[1] // q_block)
        steps = q_steps if config.fused else min(q_steps, -(-ba.arguments["key"].shape[1] // config.block_k))
        cap = 3 if config.dkv_blocks is not None else max(config.consumers, 2) + 1
        want = min(cap, steps)
        if want <= config.stages:
            return config
        base_resident = self.resident(ba, config, target)

        def scopes(stages: int):
            return self._scopes_with_bytes(ba, dataclasses.replace(config, stages=stages), target)

        # A deeper fused ring must keep the hot peak, total and delta rows it already streams.
        base = self._scopes_with_bytes(ba, config, target)
        keep = min(3, base[0].streamed)
        while keep and want > config.stages and scopes(want)[0].streamed < keep:
            want -= 1
        planned = min(
            _planned_stages(entry.layout, lambda s, i=index: scopes(s)[i].scope, target,
                            consumers=entry.tiles.consumers, registers=regs, floor=config.stages, most=want,
                            resident=base_resident)
            for index, (entry, regs) in enumerate(self._launch_registers(ba, config, target)))
        for stages in range(planned, config.stages, -1):
            candidate = dataclasses.replace(config, stages=stages)
            if self.takes(ba, candidate, target) and self.resident(ba, candidate, target) == base_resident:
                return candidate
        return config

    def _staged_helps(self, ba: tokamax.BoundArguments, config: BackwardTiles,
                      target: targets.GpuTarget) -> bool:
        """Whether `config.staged_logits` relieves shared memory (makes an over-budget tile fit or raises
        residency): when the un-staged config already fit shared memory at the same residency and was
        refused for register spills, staging logits in shared memory cannot reduce registers."""
        if not config.staged_logits:
            return True
        unstaged = dataclasses.replace(config, staged_logits=False)
        return (self.staged_bytes(ba, unstaged, target) > self.program_shared(unstaged, target)
                or self.resident(ba, config, target) > self.resident(ba, unstaged, target))

    def _two_launches(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, family: mosaic.Family,
                      dkv: dict, *, stages: int,
                      fits: Callable[[BackwardTiles], bool] | None = None) -> BackwardTiles | None:
        """`derived`'s two launches at `stages`, the dQ launch then the keys-first dK/dV one; None where none
        holds."""
        query, key = ba.arguments["query"], ba.arguments["key"]
        fits = self._fits_cache(ba, target) if fits is None else fits

        # Search column splits (`BackwardTiles.columns`), `fewer_rows` (whole columns before column splits so
        # scores are not recomputed per share, gated by `_fewer_hooked`), and `staged_logits`, preferring >=2
        # resident programs on non-overlapping register families (`not products_overlap`). The dQ launch
        # requires a producer-streamed layout (`not split_queries`).
        dq = next((layout for layout in (family, *backward_layouts(target.generation, query.dtype))
                   if not split_queries(layout)), None)
        if dq is None:
            return None
        want_residing = not dq.products_overlap and (dq.budgets_registers or dq.programs(1) >= 2)
        # The accurate form's dQ launch carries its keyed sums beside dQ's, the ranking's widest tiles past
        # its cap by kilobytes of spill each compile refuses (an H100's width 128 at 128 x 64: 11456 B, then
        # 3376 B a column share), so it walks to the first config its launches' models hold (`over_cap`),
        # its first legal one where none does; the fast form ranks alone (`ranks_alone`).
        want_held = self.accurate and dq.budgets_registers
        first_fit: BackwardTiles | None = None

        def wanted(config: BackwardTiles) -> bool:
            nonlocal first_fit
            if not fits(config):
                return False
            if ((not want_residing or self.resident(ba, config, target) >= 2)
                    and not (want_held and over_cap(self._launch_models(ba, config, target)))):
                return True
            if first_fit is None:
                first_fit = config
            return False

        facts = _priced(target)

        def choose_cheapest(candidates: list[BackwardTiles]) -> BackwardTiles:
            return cheapest(candidates, lambda cfg: self.price_config(ba, cfg, facts))

        choose = (None if dq.budgets_registers or ba.arguments["score_params"] or not ranks((0, 1), facts)
                  else choose_cheapest)
        fewer = fewer_rows(dq) if _fewer_hooked(self.score_mod, dq) else ()
        for columns in ((1,) if self.query_only else (1, 2, 4)):
            for rows in (None, *fewer):
                walks = _query_walk(rows)
                for staged in ((False,) if self.query_only else (False, True)):
                    def tiles(rows: int, walked: int, consumers: int, narrow: bool, columns=columns,
                              staged=staged) -> BackwardTiles:
                        return BackwardTiles(walked, rows, stages, consumers, family=dq.name,
                                             columns=columns, staged_logits=staged, narrow=narrow, **dkv)

                    picked = _candidates(dq, query.dtype, key.shape[1], query.shape[1], tiles, wanted,
                                         overlapped=False, walks=walks, rows=rows, least_held=_role_rows,
                                         priced=choose is not None)
                    if picked:
                        return picked[0] if len(picked) == 1 or choose is None else choose(picked)
        return first_fit

    def _scopes_with_bytes(self, ba: tokamax.BoundArguments, config: BackwardTiles,
                           target: targets.GpuTarget) -> tuple[_LaunchScope, ...]:
        query, key, value = (ba.arguments[name] for name in ("query", "key", "value"))
        dtype = jnp.dtype(query.dtype)
        family = bundle_of(config, dtype, target=target)
        dkv = config.dkv
        dkv_family = bundle_of(dkv, dtype, target=target)
        padded_q, padded_k = _padded(query.shape[1], key.shape[1], config)
        q_stages = min(config.stages, padded_q // config.block_q)
        dkv_stages = min(dkv.stages, padded_q // dkv.block_q)
        dq_stages = min(config.stages, padded_k // config.block_k)
        queries_first = config.queries_first
        dropped = ba.arguments["drop"] is not None
        grouped = query.shape[2] != key.shape[2]
        gpu = family.budgets_registers and dkv_family.budgets_registers
        # The fused launch's lending and form as its walk takes them (`_fused_launch`): the folded form's
        # where it folds (`folds`), which streams two statistics of the four.
        hooked = bool(self.score_kinds) or self.score_mod is not None
        lends = splits_scores(family, accurate=self.accurate, dropped=dropped, hooked=bool(self.score_kinds))
        folded = folds(family, dtype, accurate=self.accurate, dropped=dropped, hooked=hooked)
        # A fused launch keys first in the folded form reads its logits from its queries (no stream of them
        # by the power: `_Backward.streams_logits`) and streams its two rows as one (`streamed_statistics`).
        dkv_folded = config.fused and folds(dkv_family, dtype, accurate=self.accurate, dropped=dropped,
                                            hooked=hooked)

        spec = None if gpu else self._spec(
            query.shape[1], key.shape[1], ids=ba.arguments.get("query_ids") is not None,
            initial=ba.arguments.get("initial") is not None, config=config)
        start = None if gpu else ba.arguments["start"]
        runs = 1 if start is None or start.ndim != 3 else start.shape[-1]

        pair = holders(dkv_family, dkv.consumers) * dkv.block_k
        dkv_by_key = dkv_launch.key_head_walks(
            dkv_family, self.score_kinds, query.shape[2] // key.shape[2],
            query.shape[0] * key.shape[2] * (padded_k // pair), fused=config.fused)[2]
        dkv_out_dtypes = dkv_launch.dkv_output_dtype(
            dkv_family, key.dtype, value.dtype, sole_writer=dkv_by_key or query.shape[2] == key.shape[2],
            rounded=self.rounded, accurate=self.accurate)

        def build() -> tuple[_LaunchScope, ...]:
            width, value_width = (_width(array.shape[-1], family, dtype) for array in (query, value))
            streamed = 0
            products = None
            reduces = True
            if queries_first:
                reduced = reducing(family, config.consumers, self.score_reduces,
                                   scaled=staged_parts(dtype) > 1)
                if config.shared_keys:
                    products = coop_products(family, config, width)
                    streamed, _, allocs = coop_staging(family, config, width, dtype, q_stages,
                                                       reduced=reduced, products=products, target=target)
                else:
                    plan = fused_staging(
                        family, config, width, dtype, q_stages, head=query.shape[-1], reduced=reduced,
                        grouped=grouped, rounded=self.rounded,
                        anchored=uses_anchor_key(family, dropped), target=target,
                        keys=bounding_keys(self.form, self.keys), lends=lends, folded=folded)
                    streamed, allocs = plan.streamed, plan.allocations
                reduces = fused_reduces(family, config, reduced)
                launches = [(False, family, config, allocs, ())]
            elif self.query_only:
                launches = []
            else:
                launches = dkv_launch.dkv_launches(
                    dkv_family, dkv, width, value_width, dtype, stages=dkv_stages, params=self.score_types,
                    key_grads=sum(kind == Kind.KEY for kind in self.score_kinds), logits=not dkv_folded,
                    folded=dkv_folded, limit=targets.shared_budget(target), reduces=self.score_reduces,
                    tiled=any(kind in TILED for kind in self.score_kinds), out_dtypes=dkv_out_dtypes,
                    key_rotary=self._k_rotary)
            if not config.fused:
                dq = _dq_allocations(family, config, width, value_width, dtype, dq_stages,
                                     params=self.score_types, query_rotary=self._q_rotary)
                launches.insert(0, (True, family, config, dq, ()))
            scaled = config.fused and staged_parts(dtype) > 1
            entries = []
            for is_dq, layout, tiles, allocations, siblings in launches:
                if layout.budgets_registers:
                    values, held_values = None, ()
                else:
                    assert spec is not None
                    share_w, share_v = width // tiles.columns, value_width // tiles.columns
                    live = step_live_tiles(tiles.block_q, tiles.block_k, backward=True,
                                           accurate=self.accurate, dropped=dropped, dtype=dtype,
                                           score_mod=self.score_mod, score_types=self.score_types,
                                           spec=spec, keys_first=not (is_dq or queries_first),
                                           fused=config.fused, runs=runs)
                    if is_dq:
                        blocks = {"keys": ((tiles.block_k, width), dtype),
                                  "values": ((tiles.block_k, value_width), dtype)}
                        # Its dQ accumulators and the row sums its walk carries in lane partials.
                        lanes = lane_partials(layout)
                        summed = () if lanes is None else (((tiles.block_q, lanes), jnp.float32),) * 2
                        held_values = (((tiles.block_q, share_w), jnp.float32),) * (2 if self.accurate else 1)
                        held_values += summed
                        outputs = live
                    else:
                        blocks = {"queries": ((tiles.block_q, width), dtype),
                                  "douts": ((tiles.block_q, value_width), dtype)}
                        held_values = (((tiles.block_k, share_w), jnp.float32),
                                       ((tiles.block_k, share_v), jnp.float32))
                        outputs = ((((tiles.block_q, width), jnp.float32),) if config.fused else ()) + live
                    values = (blocks, outputs)
                walked = dkv_launch.launch_products(layout, tiles, (width, value_width), dtype,
                                                    fused=config.fused and not is_dq)
                scope = launch_scope(
                    layout, allocations, reducing(layout, tiles.consumers, self.score_reduces, scaled=scaled),
                    reduces=reduces, values=values, held_values=held_values, products=walked or products)
                if siblings:
                    scope = dataclasses.replace(scope, program=(),
                                                walks=((scope.program, *scope.walks), *siblings))
                shared, tmem = resources.shared_bytes(layout, scope), layout.product_columns(walked)
                entries.append(_LaunchScope(is_dq, layout, tiles, scope, shared, streamed, tmem))
            return tuple(entries)

        if not gpu and self.score_mod is not None:
            return build()
        tpu_key = None if gpu else (spec, self.accurate, dropped, runs)
        if queries_first:
            mode_key = (("coop", q_stages) if config.shared_keys else (
                "fused", q_stages, grouped, self.rounded, dropped, bounding_keys(self.form, self.keys),
                lends, folded))
        else:
            mode_key = ("split", 0 if self.query_only else dkv_stages, 0 if config.fused else dq_stages,
                        () if self.query_only else self.score_kinds,
                        () if (self.query_only and config.fused) else self.score_types, dkv_folded,
                        dkv_out_dtypes, self.query_rotary, self.key_rotary)
        scope_key = (target.generation, target.shared_limit, config, dtype, query.shape[-1], value.shape[-1],
                     self.query_only, self.score_reduces, mode_key, tpu_key)
        return _cache.holding(_BACKWARD_SCOPES, scope_key, build, DERIVATIONS_HELD)

    def staged_bytes(self, ba: tokamax.BoundArguments, config: BackwardTiles,
                     target: targets.GpuTarget) -> int:
        """The larger of its launches' programs' shared memory (`_dq_allocations`, `_dkv_allocations`,
        `resources.shared_bytes`); a fused backward's dK/dV program's alone."""
        return max(entry.shared for entry in self._scopes_with_bytes(ba, config, target))

    def registers(self, ba: tokamax.BoundArguments, config: BackwardTiles, *,
                  target: targets.GpuTarget | None = None) -> int | None:
        # The most any launch's consumer holds (`BackwardRegisters.at`), None where its family budgets none.
        if not bundle_of(config, ba.arguments["query"].dtype, target=target).budgets_registers:
            return None
        registered = self._registered(ba, config)
        dkv = 0 if self.query_only else registered.at(config.dkv, dq=False, target=target)
        return dkv if config.fused else max(registered.at(config, dq=True, target=target), dkv)

    def _launch_registers(self, ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget
                          ) -> tuple[tuple[_LaunchScope, int], ...]:
        """Each launch's scope (`_scopes_with_bytes`) and the registers a consumer of it holds, priced on its
        own layout (`BackwardRegisters.at`): a pass of a launch apart by output's on its pass's family."""
        registered = self._registered(ba, config)
        return tuple((entry, registered.at(entry.tiles, dq=entry.dq, target=target, family=entry.layout))
                     for entry in self._scopes_with_bytes(ba, config, target))

    def _registered(self, ba: tokamax.BoundArguments, config: BackwardTiles) -> BackwardRegisters:
        arguments = ba.arguments
        return self.registered(arguments["query"], arguments["value"], arguments["score_params"],
                               arguments["drop"], config, ids=_ids(arguments))

    def registered(self, query, value, score_params, drop, config: BackwardTiles, *,
                   ids: bool = False) -> BackwardRegisters:
        """The call's facts its launches' registers read at `config` (`BackwardRegisters`), a call of
        documents' (`ids`) its tiles' ids."""
        params = tuple(zip(self.score_kinds, (kept_dtype(param.dtype) for param in score_params),
                           strict=True))
        return BackwardRegisters(query.dtype, query.shape[-1], value.shape[-1], self.accurate, params,
                                 self.score_slopes, drop is not None, config.queries_first,
                                 self.score_reads, bounding_keys(self.form, self.keys), ids)

    def ranks_alone(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        # Backward takes its ranking's first legal config, the assembler refusing spills or serialized MMAs
        # (`assembled.Binary.refused`); the accurate form's launches walk to its models' (`_two_launches`).
        del ba, target
        return True

    def _family(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> mosaic.Family | None:
        """The family its dQ launch takes: the device's first backward layout whose form takes the call
        (`refusal`), a B200's producer-fed mma.sync where the accurate form or a hook refuses its fed one,
        whose dQ launch streams through no producer."""
        query = ba.arguments["query"]
        return next((family for family in backward_layouts(target.generation, query.dtype)
                     if self.refusal(ba, family) is None), None)

    def rotary_ownership(
        self, ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget,
        q_spec: RotarySpec | None, k_spec: RotarySpec | None,
    ) -> tuple[bool, bool]:
        """Whether this backward schedule's stores legally own `dQ` (`q_spec`) and `dK` (`k_spec`)
        inverse-RoPE + scale pullbacks without cross-share splitting."""
        if self.accurate:
            return False, False
        query, key, value = (ba.arguments[name] for name in ("query", "key", "value"))
        dtype = jnp.dtype(query.dtype)
        family = bundle_of(config, dtype, target=target)
        width = _width(query.shape[-1], family, dtype)
        owns_q = False
        if not config.fused and q_spec is not None:
            share_w = width // config.columns
            owns_q = all(owns_rotary(q_spec, family, (c * share_w, share_w), smem_dtype=jnp.float32)
                         for c in range(config.columns))
        owns_k = False
        if not self.query_only and k_spec is not None:
            if config.queries_first:
                if config.shared_keys:
                    cols = width // config.consumers
                    owns_k = all(owns_rotary(k_spec, family, (i * cols, cols))
                                 for i in range(config.consumers))
                else:
                    owns_k = owns_rotary(k_spec, family, (0, width))
            else:
                dkv = config.dkv
                dkv_family = bundle_of(dkv, dtype, target=target)
                dkv_width = _width(query.shape[-1], dkv_family, dtype)
                _, padded_k = _padded(query.shape[1], key.shape[1], config)
                pair = holders(dkv_family, dkv.consumers) * dkv.block_k
                by_key = dkv_launch.key_head_walks(
                    dkv_family, self.score_kinds, query.shape[2] // key.shape[2],
                    query.shape[0] * key.shape[2] * (padded_k // pair), fused=config.fused)[2]
                dk_dtype = dkv_launch.dkv_output_dtype(
                    dkv_family, key.dtype, value.dtype, sole_writer=by_key or query.shape[2] == key.shape[2],
                    rounded=self.rounded, accurate=self.accurate)[0]
                share_w = dkv_width // dkv.columns
                owns_k = all(owns_rotary(k_spec, dkv_family, (c * share_w, share_w), smem_dtype=dk_dtype)
                             for c in range(dkv.columns))
        return owns_q, owns_k

    def refusal(self, ba: tokamax.BoundArguments, family: mosaic.Family) -> Refusal | None:
        query, value = ba.arguments["query"], ba.arguments["value"]
        hooks = Hooks(score=self._score_hook(ba.arguments["score_params"]),
                      initial=ba.arguments["initial"], drop=ba.arguments["drop"])
        if (packed := self.packed_refusal(ba, family)) is not None:
            return packed
        if split_queries(family) and not fuses(self.accurate, bool(self.score_kinds)):
            # A device whose backward bundle's consumers feed their own rings (a B200's, consumer
            # Blackwell's) runs the one launch alone, which this form does not take (`fuses`).
            form = "accurate form" if self.accurate else "hook"
            return Refusal('family', f"the backward's {form} takes two launches, whose dQ launch streams "
                           f"through a producer {family.name} has not")
        if (reason := mixed_operands(query, ba.arguments["key"], value)) is not None:
            return reason
        return refused(query.dtype, query.shape[3], value.shape[3], hooks, backward=True, family=family)


@tuning.one_call
def backward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None,
             dout: jax.Array, *,
             residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | OutputResiduals,
             scale: float | None = None, natural: bool = NATURAL, accurate: bool = ACCURATE,
             interpret: bool = False, rounded: bool = True) -> Gradients:
    """Run Mosaic backward attention from forward `residuals` (split or `OutputResiduals`)."""
    op, ba = bind_backward(query, key, value, spans, hooks, dout, residuals=residuals, scale=scale,
                           natural=natural, accurate=accurate, rounded=rounded, interpret=interpret)
    return op.run_bound(ba)


def backward_declined(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                      hooks: Hooks | None, dout: jax.Array, *,
                      residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | OutputResiduals,
                      scale: float | None = None, natural: bool = NATURAL, accurate: bool = ACCURATE,
                      rounded: bool = True, certified: bool = False) -> Refusal | None:
    """Why the backward is refused on this device, or None, optionally inspecting its assembled config."""
    op, ba = bind_backward(query, key, value, spans, hooks, dout, residuals=residuals, scale=scale,
                           natural=natural, accurate=accurate, rounded=rounded)
    return (op.uncertified if certified else op.declined)(ba, generation.gpu_target())


def with_rotary_pullback(op: MosaicBackward, ba: tokamax.BoundArguments,
                         query_rotary=None, key_rotary=None
                         ) -> tuple[MosaicBackward, tokamax.BoundArguments]:
    """Attach `query_rotary`/`key_rotary` store pullbacks to `(op, ba)` when the derived schedule owns them
    and certifies cleanly (preserving the plain schedule on any refusal)."""
    if (query_rotary is None and key_rotary is None) or op.accurate:
        return op, ba
    target = generation.gpu_target()
    config = op.pinned(ba) or op.derived(ba, target)
    if config is None:
        return op, ba
    q_spec = rotary_spec(query_rotary, ba.arguments["query"].shape[-1])
    k_spec = rotary_spec(key_rotary, ba.arguments["key"].shape[-1])
    owns_q, owns_k = op.rotary_ownership(ba, config, target, q_spec, k_spec)
    if not (owns_q or owns_k):
        return op, ba
    interpret = bool(ba.arguments.get("interpret", False))
    rot_op = dataclasses.replace(
        op,
        query_rotary=(q_spec.start, q_spec.count, q_spec.scale) if owns_q and q_spec is not None else None,
        key_rotary=(k_spec.start, k_spec.count, k_spec.scale) if owns_k and k_spec is not None else None)
    rot_args = dict(ba.arguments)
    rot_args["query_rotary"] = ((query_rotary.cos, query_rotary.sin)
                                if owns_q and query_rotary is not None else None)
    rot_args["key_rotary"] = ((key_rotary.cos, key_rotary.sin)
                              if owns_k and key_rotary is not None else None)
    rot_ba = tokamax.BoundArguments(rot_op, rot_args)
    if rot_op.declined(rot_ba, target) is not None:
        return op, ba
    if not interpret and rot_op.uncertified(rot_ba, target, checked=True) is not None:
        return op, ba
    return rot_op, rot_ba


def bind_backward(query, key, value, spans, hooks, dout, *, residuals, interpret=False,
                  query_rotary=None, key_rotary=None, **form):
    query, key, hooks = prologues_taken(query, key, hooks)
    op, args = _backward_call(query, key, value, spans, hooks, dout, residuals, **form)
    ba = op.bind(*args, interpret=interpret)
    return with_rotary_pullback(op, ba, query_rotary=query_rotary, key_rotary=key_rotary)


def query_backward(full, bound):
    """The dQ walk on the already prologued and bound operands of a full pullback."""
    op = MosaicQueryBackward(**{f.name: getattr(full, f.name) for f in dataclasses.fields(full) if f.init})
    return op, tokamax.BoundArguments(op, bound.arguments)


class MosaicQueryBackward(MosaicBackward):
    """The existing dQ walk alone; this class owns its certification, timings and reclamation of dKV."""
    query_only = True


class CertifiedBackward(MosaicBackward):
    """`MosaicBackward` as its certify form launches it (`backward_certified`), returning the rows of D its
    launches took too (`launch_gradients`'s `certify`), keyed apart from `MosaicBackward`'s
    (`refusals._identity`): its derivations, refusals and timings warm no production call."""


def _backward_call(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None,
                   dout: jax.Array, residuals: tuple, *, scale: float | None, natural: bool,
                   accurate: bool, rounded: bool = True, certify: bool = False, offset=None
                   ) -> tuple[MosaicBackward, tuple]:
    """`backward`'s op and its arguments, a dropping call's draw among them (`_forward_call`), its spans an
    interval a query (`KeySpans.per_query`); its certify form's (`CertifiedBackward`) where `certify`."""
    hooks, spans = Hooks() if hooks is None else hooks, spans.per_query()
    walked_initial(hooks.initial)
    op = (CertifiedBackward if certify else MosaicBackward)(
        **score_options(query, spans, hooks, scale, natural), score_reduces=hook_reduces(hooks),
        accurate=accurate, rounded=rounded, score_reads=score_places(hooks),
        score_slopes=varying_slopes(hooks))
    return op, (query, key, value, dout, spans.start, spans.end, spans.query_ids, spans.key_ids,
                tuple(param.value for param in hooks.score.sides), hooks.initial, residuals, hooks.drop,
                offset, spans.bits)


def certified(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
              *, scale: float | None = None, natural: bool = NATURAL, interpret: bool = False):
    """Test-only forward witness returning `(config, certified_walk_output_and_states)` at derived tiles."""
    key, hooks = key_prologue_taken(key, Hooks() if hooks is None else hooks)
    op, args = _forward_call(query, key, value, spans, hooks, scale=scale, natural=natural)
    ba = op.bind(*args, residuals=Kept.NONE, interpret=interpret)
    target = generation.gpu_target()
    config = op.derived(ba, target)
    if config is None:
        raise ValueError(f"the Mosaic forward declines the call: {op.declined(ba, target)}")
    family = bundle_of(config, query.dtype, target=target)
    if family.places_on_role:
        # Its walk a register family's (each key tile's state stored, `certified_walk`); one whose products a
        # role issues keeps its sums in that role's memory between the products it is given.
        raise ValueError(f"the Mosaic forward's certify form stores each key tile's state from registers; "
                         f"the call derives {family.name}, whose sums its issuer keeps in tensor memory")
    arguments = ba.arguments
    registered = op.registered(arguments["query"], arguments["value"], arguments["score_params"], Kept.NONE,
                               drop=arguments.get("drop"), start=arguments.get("start"),
                               bits=arguments.get("bits"), ids=_ids(arguments))
    if hooks.query.fn is not None and op.query_mod is None:
        # A query prologue the launch does not take where it loads the query (`_forward_call`), taken here.
        query = prologued(query, hooks.query.fn, hooks.query.sides)
        hooks = dataclasses.replace(hooks, query=NO_HOOK)
    return config, certified_walk(query, key, value, spans, hooks, scale=op.scale, natural=op.natural,
                                  tiles=config, interpret=interpret, scaled=op.scaled, registered=registered,
                                  tmem_columns=target.tmem_columns)


def backward_certified(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                       hooks: Hooks | None, dout: jax.Array, *,
                       residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | OutputResiduals,
                       scale: float | None = None,
                       natural: bool = NATURAL, accurate: bool = True, interpret: bool = False
                       ) -> tuple[Gradients, BackwardRows, BackwardTiles]:
    """Test-only backward witness returning `(gradients, BackwardRows, config)` at derived tiles."""
    from dew.nn.kernels.templates import launch_names
    op, ba = bind_backward(query, key, value, spans, hooks, dout, residuals=residuals, interpret=interpret,
                           scale=scale, natural=natural, accurate=accurate, certify=True)
    target = generation.gpu_target()
    config = op.derived(ba, target)
    if config is None:
        raise ValueError(f"the Mosaic backward declines the call: {op.declined(ba, target)}")
    kwargs = {name: value for name, value in ba.kwargs.items() if name != "return_residuals"}
    # Its kernels named and refused as its own launch's (`launch_names.launching`), as a call's are.
    with launch_names.launching(op, ba, config):
        def finish(launch, *args, **params) -> tuple[Gradients, BackwardRows]:
            return gradients(launch, *args, rounded=op.rounded, certify=True, accurate=op.accurate, **params)
        found, rows = op._gradient_call(finish, *ba.args, config=config, certify=True, **kwargs)
        return found, rows, config
