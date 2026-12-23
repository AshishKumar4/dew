"""Register-pressure models for the attention template's Mosaic GPU launches (`attention_mosaic`):
forward, peak, prologue, and backward consumer register counts (`forward_registers`, `peaks_registers`,
`prologue_registers`, `backward_registers`, `ForwardRegisters`, `BackwardRegisters`) priced against
`resources.live_registers`."""

import collections
import dataclasses
import functools
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.interpreters import partial_eval
from jax.core import ShapedArray

from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import attention_algebra, mosaic, placed, resources, swizzling
from dew.nn.kernels.templates.attention import TILED, Kind, key_words
from dew.nn.kernels.templates.attention_mosaic_program import (
    STATISTICS,
    BackwardTiles,
    BlockPlan,
    Tiles,
    _products,
    _width,
    bundle_of,
    dq_shared,
    finishes_whole,
    forward_approximable,
    forward_block_plan,
    held_hook,
    powered_in_kernel,
    query_swizzle,
    scopes_products,
    split_queries,
    streamed_runs,
    tile_lifetimes,
    tile_values,
    value_columns,
)
from dew.nn.kernels.templates.attention_mosaic_trig import (
    has_rewritable_trig,
    has_trig,
    prologue_out_widths,
    prologue_rows,
    rewrite_trig as rewrite_trig_program,
)
from dew.nn.programs import branches, called, equations, flattened


def dq_strip_width(family: mosaic.Family, width: int, dtype) -> int:
    """Column strip width for dQ on element-wise global-add register families (`CpAsync`): one swizzle
    tile of resident keys when narrower than `width`, so each strip computes, sums across consumers, and
    adds without holding a whole-width dQ accumulator live beside dK and dV."""
    if family.adds_through_shared or not family.operands_in_registers:
        return width
    tile = swizzling.swizzle_columns(dtype, swizzling.swizzle_for(dtype, width))
    return tile if tile < width and width % tile == 0 else width


class CoopGeometry(NamedTuple):
    """A shared-keys program's (`_coop_launch`) channel plan (`coop_geometry`): each consumer's `columns`
    share of the head, whose dK and dV it adds whole, and the `dq_chunk` strip of that share each of its dQ
    adds takes whole (`dq_strip_width`)."""

    columns: int
    dq_chunk: int


def coop_geometry(family: mosaic.Family, consumers: int, width: int, dtype) -> CoopGeometry:
    """The one channel plan of a shared-keys program that its launch's adds, scratch and staging
    (`attention_mosaic_coop._coop_launch`, `coop_products`, `coop_staging`), its rotary admission
    (`coop_dq_spans`, `attention_mosaic_scores.backward_rotary_ownership`), its legality
    (`attention_mosaic_derivation._columns_legal`) and its registers (`backward_registers`) read."""
    columns = width // consumers
    return CoopGeometry(columns, dq_strip_width(family, columns, dtype))


def _hook_live(family: mosaic.Family, block_q: int, block_k: int, params: tuple, *, grads: str | None = None,
               keys_first: bool = False, held: bool = False) -> tuple[list, int]:
    """Step tiles and vector registers for score-hook `params` (and optional backward `grads`)."""
    keys, queries = ((family.row_registers, family.column_registers) if keys_first
                     else (family.column_registers, family.row_registers))
    step, vectors = [], 0
    for kind, dtype in params:
        if kind in TILED:
            # A band's tile beside its query tile's origin, a scalar (`attention_mosaic_program._param`).
            step.append((block_q, block_k, dtype))
        elif kind is Kind.KEY:
            vectors += keys(block_k, dtype) + (keys(block_k, jnp.float32) if grads == "keys" else 0)
        elif kind is Kind.QUERY and not held:
            vectors += queries(block_q, dtype) + (queries(block_q, jnp.float32) if grads == "queries" else 0)
    return step, vectors


def _held_registers(family: mosaic.Family, block_q: int, params: tuple, *, residuals: bool = False,
                    natural: bool = False, ids: bool = False) -> int:
    """Row-layout registers held across forward walk steps (softmax state, held query params and a packed
    call's query ids, `_ids_registers`)."""
    count = TRAINING_ROWS if residuals else 0 if natural or family.scalars_whole else INFERENCE_ROWS
    rows = count * family.row_registers(block_q, jnp.float32)
    if residuals and not natural:
        rows += family.row_registers(block_q, jnp.int32)
    if ids:
        rows += family.row_registers(block_q, jnp.int32)
    return rows + sum(family.row_registers(block_q, dtype) for kind, dtype in params if kind is Kind.QUERY)


def _ids_registers(family: mosaic.Family, columns: int, ids: bool) -> int:
    """The registers a step of a packed call (`KeySpans.key_ids`) holds beside its logits for the ids of its
    tile's `columns` (its keys', a keys-first walk's queries'), a vector in the tile's column layout
    (`attention_mosaic_program._coords`' `of_keys`): a role-placed walk's thread holds a row's every column's
    (an sm103 gated packed width-256 forward counted 129 without them and spilled 124 bytes at the 168 a
    thread launches with; its causal call, no ids, held 132 unmoved)."""
    return family.column_registers(columns, jnp.int32) if ids else 0


READ_BACK_COLUMNS = 32
"""Columns of a tensor-memory product added back at once into register-carried sums (`forward_registers`)."""


def _mask_places(family: mosaic.Family, block_q: int, block_k: int) -> list:
    """Unfolded int32 mask index tiles when `family.folds_indices(block_k)` is False."""
    return [] if family.folds_indices(block_k) else [(block_q, block_k, jnp.int32)] * 3


def _runs_bounds(family: mosaic.Family, block_q: int, block_k: int, runs: int, bits: bool = False) -> int:
    """Streamed lists keep only the current interval's two vectors live, or a tile's words of the keys' bits
    (`attention_mosaic_program.reads_bits`, a call's packed keys', `bits`), one vector to 32 keys."""
    held = max(2, key_words(block_k)) if bits or streamed_runs(family, runs) else 2 * runs
    return held * family.row_registers(block_q, jnp.int32)


def _epilogue_registers(family: mosaic.Family, carried: list, block_q: int, value_width: int, dtype, *,
                        residuals: bool, plan: BlockPlan | None = None, masked: bool = False) -> int:
    """Wide inference epilogue live registers past `finishes_whole` (chunked settle, pointwise, or masked)."""
    if (residuals or not family.budgets_registers or family.places_on_role
            or finishes_whole(family, block_q, value_width)):
        return 0
    block = plan or BlockPlan(None)
    ed = dtype if block.out_dtype is None else block.out_dtype
    w = block.epilogue_chunk(family, value_width, dtype, rows=block_q, training=residuals,
                             masked=masked) or value_width
    r, live = family.row_registers(block_q, jnp.float32), resources.live_registers
    hooked = (peak_hook_tiles(block.program.jaxpr, block.tile or (block_q, value_width), chunk=w)
              if block.pointwise else ())
    settles = jnp.dtype(ed).itemsize == 2 and not block.output_hook
    hook_dtype = block.program.out_avals[0].dtype if block.pointwise else jnp.float32
    finished = [(block_q, w, hook_dtype)] * (2 if settles else 1)
    if not block.pointwise or ed != hook_dtype:
        finished.append((block_q, w, ed))
    fin = live(family, carried, finished, hooked) + 2 * r
    return max(fin, live(family, [], [(block_q, value_width, ed)] * 2) + r) if masked else fin


def _placed_registers(family: mosaic.Family, tiles: Tiles, value_width: int, dtype, residuals: bool, *,
                      natural: bool, params: tuple, runs: int, started: bool, block_plan: BlockPlan | None,
                      span_mask: list, bits: bool = False, ids: bool = False, reduced: bool = True) -> int:
    """`forward_registers`' proposal for a role-placed family's consumer (`tcgen05.rows`): its step's logits
    and weights beside a score hook's tiles and a packed call's key ids (`_ids_registers`), and its store's
    blocks as they leave tensor memory beside an output hook's tiles at each."""
    block_q, block_k = tiles.block_q, tiles.block_k
    logits, weights = (block_q, block_k, jnp.float32), (block_q, block_k, dtype)
    ed = dtype if block_plan is None or block_plan.out_dtype is None else block_plan.out_dtype
    read = min(value_width, swizzling.swizzle_columns(ed, swizzling.swizzle_for(ed, value_width)))
    hooked, vectors = _hook_live(family, block_q, block_k, params, held=True)
    stored = [(block_q, read, jnp.float32)] * 2 + [(block_q, read, ed)]
    if block_plan is not None and block_plan.output_hook and block_plan.program is not None:
        # An output hook takes each block its sums leave tensor memory in (`Kept.scale`), its sides beside it:
        # its program's peak tiles at that block.
        stored += list(peak_hook_tiles(block_plan.program.jaxpr, block_plan.tile or (block_q, value_width),
                                       chunk=read))
    phases = [stored]
    if natural and reduced:
        # The exponent's reduction (`natural_exp`): its conversion's two parts and the exponent's integer.
        phases.append([logits] * 2 + [(block_q, block_k, jnp.int32)])
    held = (_held_registers(family, block_q, params, residuals=residuals, natural=natural, ids=ids)
            + (2 * family.row_registers(block_q, jnp.float32) if started else 0)
            + _runs_bounds(family, block_q, block_k, runs, bits))
    carried = [(block_q, 1, jnp.float32)] * 2
    stepped = (resources.live_registers(family, carried, [logits, weights, *hooked, *span_mask])
               + _ids_registers(family, block_k, ids))
    return max(stepped, resources.live_registers(family, carried, *phases)) + held + vectors


def forward_registers(family: mosaic.Family, tiles: Tiles, value_width: int, dtype, residuals: bool, *,
                      natural: bool = False, params: tuple = (), width: int | None = None, parts: int = 1,
                      scaled: bool = False, codes: bool = False, positions: int = 0, per_span: int = 1,
                      runs: int = 0, merged: bool = False, started: bool = False, dropped: bool = False,
                      weight_parts: int = 1, scaled_products: bool = False,
                      block_plan: BlockPlan | None = None, masked: bool = False, ahead: bool = False,
                      bits: bool = False, ids: bool = False, reduced: bool = True) -> int:
    """Structural register proposal for forward tile selection, residency, and register-move planning
    (`resources.Counted` records emission's count at launch; ptxas certifies); `bits`, a call of packed
    keys (`KeySpans.bits`), whose union a tile reads as a streamed one's; `ids`, a call of documents
    (`KeySpans.key_ids`), whose step reads its tile's key ids beside its logits (`_ids_registers`)."""
    block_q, block_k = tiles.block_q, tiles.block_k
    logits, weights = (block_q, block_k, jnp.float32), (block_q, block_k, dtype)
    indices = (block_q, block_k, jnp.int32)
    # The unrolled union counts predicates. A streamed union carries just its boolean mask.
    predicate = (block_q, block_k, jnp.int8)
    span_mask = [predicate] if runs else []
    if runs > 1 or bits:
        span_mask.append(predicate if bits or streamed_runs(family, runs) else indices)
    if family.places_on_role:
        # A role-placed walk starts from an initial state's rows (`_started`), a merged one's too.
        walked = _placed_registers(family, tiles, value_width, dtype, residuals, natural=natural,
                                   params=params, runs=runs, started=started or merged, block_plan=block_plan,
                                   span_mask=span_mask, bits=bits, ids=ids, reduced=reduced)
    else:
        hooked, vectors = _hook_live(family, block_q, block_k, params, held=True)
        drop_tiles = ([indices, logits] if weight_parts > 1 else [indices]) if dropped else []
        masks = _mask_places(family, block_q, block_k) + span_mask
        # Register-operand inference narrows weights one fragment depth at a time beside the logits.
        sliced = (family.operands_in_registers and not (residuals or scaled or dropped)
                  and parts == weight_parts == 1)
        held = (block_q, family.fragment_depth(block_k) * family.lhs_copies, dtype) if sliced else weights
        step = ([logits] * (3 if parts > 1 else 1)
                + [held] * ((2 if residuals else 1) + weight_parts - 1) + drop_tiles + masks)
        if residuals:
            step.append((block_q // 2, block_k, jnp.int32))
            if family.operands_in_registers:
                step.append((block_k, value_width * family.rhs_copies, dtype))
        core = (list(step) if residuals else [logits, weights, *masks]) if parts == 1 else [logits]
        sums = (block_q, value_width, jnp.float32)
        scoped = scopes_products(family)
        shared_operands = not (scoped or family.operands_in_registers)
        scaled_terms = []
        if scaled:
            scaled_terms = [logits] if parts > 1 and scoped else [logits, logits]
            step += [*scaled_terms, sums]
            if parts == 1:
                step += [weights] * (3 if jnp.dtype(dtype).itemsize == 2 else 1)
                if family.operands_in_registers and not residuals:
                    step.append((block_k, value_width * family.rhs_copies, dtype))
            elif parts > 1 and scoped:
                step += [sums] * 3
        phases = [step + ([sums] if scaled_products and not scaled else [])]
        if scaled and shared_operands:
            # `algebra.scaled_parts` emits 3 small-parts accumulators in registers alongside carried `sums`.
            phases.append([sums] * 3 + [logits])
        if family.operands_in_registers:
            phases.append([logits, held if sliced else (block_q, block_k * family.lhs_copies, dtype)])
        if natural:
            if reduced:
                # The exponent's reduction (`natural_exp`) beside the step's tiles.
                nat_logits = 2 if family.operands_in_registers else 3
                phases.append([logits] * nat_logits + [indices] + ([*core, *scaled_terms] if scaled else []))
            if residuals:
                phases.append([logits, weights, weights, indices, indices, *drop_tiles])
        kept = residuals and family.keeps_sums(value_width)
        if scoped:
            phases = _scoped_phases(
                phases, logits, weights, sums, kept=kept, rescaled=scaled, parted=parts > 1 and not scaled,
                added=scaled or scaled_products or jnp.dtype(dtype) == jnp.dtype(jnp.float16), merged=merged)
        depth = value_width if width is None else width
        products = _products(
            family, dtype,
            resources.Product(block_q, depth, block_k, beside=[logits], transposed=True),
            resources.Product(block_q, block_k, value_width, beside=[weights], held=True,
                              alone=parts == weight_parts == 1 and not (scaled or scaled_products)),
            narrow=tiles.narrow, lhs_swizzle=query_swizzle(family))
        carried = [] if kept else [sums]
        # A raw fp32 store uses the accumulator layout directly. Its TMEM
        # conversion is already in _scoped_phases. Narrowing or applying an
        # output hook can keep an additional column chunk live beside the sums.
        raw = (block_plan is not None and not block_plan.output_hook and not masked and not scaled
               and block_plan.out_dtype is not None and jnp.dtype(block_plan.out_dtype) == jnp.float32)
        if scoped and not residuals and not raw:
            chunk = (block_q, min(block_k, READ_BACK_COLUMNS), jnp.float32)
            phases.append([logits, logits, weights, chunk])
            if natural and reduced:
                phases.append([*_natural_tiles(block_q, block_k), chunk])
        if ahead:
            carried.append((block_q, block_k, dtype))
        scored = (resources.live_registers(family, carried, [logits, *hooked]) + vectors
                  + _ids_registers(family, block_k, ids))
        if codes:
            limit = swizzling.swizzle_columns(jnp.int8, swizzling.SWIZZLE_BYTES)
            phases += [[(block_k, chunk, jnp.int32), (block_k, chunk, jnp.float32)]
                       for chunk in dict.fromkeys(min(w, limit) for w in (depth, value_width))]
        epilogue = _epilogue_registers(family, carried, block_q, value_width, dtype, residuals=residuals,
                                       plan=block_plan, masked=masked)
        held_regs = (_held_registers(family, block_q, params, residuals=residuals,
                                     natural=natural and (residuals or not scoped or raw), ids=ids)
                     + (2 * family.row_registers(block_q, jnp.float32) if started else 0)
                     + _runs_bounds(family, block_q, block_k, runs, bits))
        walked = max(max(resources.live_registers(family, carried, *phases, *products), scored) + held_regs,
                     epilogue)
    if not positions:
        return walked
    return max(walked, family.scalar_registers() + 4 * min(positions, block_q // per_span + 1))


@functools.cache
def _natural_tiles(rows: int, columns: int) -> tuple:
    tile = (rows, columns)
    program = jax.make_jaxpr(attention_algebra.natural_exp)(jax.ShapeDtypeStruct(tile, jnp.float32))
    # A pointwise instruction can overwrite a dying input. Count the live tiles at
    # instruction boundaries, without charging that register again for its result.
    return peak_hook_tiles(program.jaxpr, tile, in_place=True)


def _scoped_phases(phases: list[list[tuple]], logits: tuple, weights: tuple, sums: tuple, *, kept: bool,
                   rescaled: bool, parted: bool, added: bool, merged: bool) -> list[list[tuple]]:
    """TMEM-scoped forward phases (`scopes_products`): read-back conversion, rescaling, and initial merge."""
    phases = [[*phases[0], logits], *phases[1:]]
    if kept:
        if rescaled:
            phases.append([sums, weights])
        if added:
            phases.append([sums] * 2)
    elif parted:
        phases[0] += [sums] * 2
    chunk = (sums[0], min(sums[1], READ_BACK_COLUMNS), sums[2])
    phases.append([sums, chunk] if kept or added else [chunk])
    return [*phases, [sums] * 2] if merged else phases


def peaks_registers(family: mosaic.Family, tiles: Tiles, dtype, *, params: tuple, width: int,
                    ids: bool = False) -> int:
    """Structural register proposal for a peak-finding walk (a call of documents', `_ids_registers`)."""
    block_q, block_k = tiles.block_q, tiles.block_k
    hooked, vectors = _hook_live(family, block_q, block_k, params, held=True)
    logits = (block_q, block_k, jnp.float32)
    # Include in-flight logits and TMEM read-back + layout-conversion copies when `scopes_products`.
    held = 1 + family.in_flight + 2 * scopes_products(family)
    step = [logits] * held + _mask_places(family, block_q, block_k)
    products = _products(
        family, dtype,
        resources.Product(block_q, width, block_k, beside=[logits], transposed=True),
        narrow=tiles.narrow, lhs_swizzle=query_swizzle(family))
    carried = [(block_q, 1, jnp.float32)]
    scored = (resources.live_registers(family, carried, [logits, *hooked]) + vectors
              + _ids_registers(family, block_k, ids))
    return (max(resources.live_registers(family, carried, step, *products), scored)
            + _held_registers(family, block_q, params, ids=ids))


@functools.lru_cache(maxsize=4096)
def _forward_registers_cached(spec: "ForwardRegisters", family: mosaic.Family, tiles: Tiles, peaks: bool,
                              columns: int | None, masked: bool) -> int:
    return spec._at(family, tiles, peaks=peaks, columns=columns, masked=masked)


@dataclasses.dataclass(frozen=True)
class ForwardRegisters:
    """Static call facts for forward register proposals (`forward_registers`, `peaks_registers`)."""
    dtype: Any
    width: int
    value_width: int
    residuals: bool
    natural: bool
    params: tuple
    parts: int
    scaled: bool
    codes: bool = False
    positions: int = 0
    per_span: int = 1
    runs: int = 0
    bits: bool = False
    merged: bool = False
    started: bool = False
    dropped: bool = False
    weight_parts: int = 1
    scaled_products: bool = False
    prologue: tuple | None = None
    prescaled: bool = False
    rewalk_prescaled: bool = False
    out_dtype: Any = None
    output: tuple | None = None
    ids: bool = False
    accurate: bool = False
    natural_units: bool = False
    score_mod: Any = None

    def __post_init__(self):
        object.__setattr__(self, "dtype", jnp.dtype(self.dtype))

    def at(self, family: mosaic.Family, tiles: Tiles, *, peaks: bool = False,
           columns: int | None = None, masked: bool = False) -> int | None:
        if not family.budgets_registers:
            return None
        if self.score_mod is None and self.prologue is None and self.output is None:
            return _forward_registers_cached(self, family, tiles, peaks, columns, masked)
        return self._at(family, tiles, peaks=peaks, columns=columns, masked=masked)

    def _at(self, family: mosaic.Family, tiles: Tiles, *, peaks: bool,
            columns: int | None, masked: bool) -> int:
        width = _width(self.width, family, self.dtype)
        in_kernel_prescale = self.prescaled or (tiles.natural_form and self.rewalk_prescaled)
        query_jaxpr: jax_core.Jaxpr | None = None
        if self.prologue is not None:
            hook, kinds, dtypes, widths, query_trig = self.prologue
            rows = prologue_rows(family, tiles.block_q)
            rewrite = (rows, width, prologue_out_widths(kinds, widths)) in query_trig
            query_closed, _ = staged_prologue_for(rows, width, self.dtype, hook, kinds, dtypes, widths,
                                                  rewrite_trig=rewrite)
            query_body = query_closed.jaxpr
            query_jaxpr = query_body
            before = _prologue_registers_of(family, rows, kinds, query_body)
        elif (in_kernel_prescale and powered_in_kernel(family, self.dtype, parts=self.parts)
              and query_swizzle(family) is None):
            before = resources.live_registers(family, [], [(tiles.block_q, width, self.dtype)])
        else:
            before = 0
        if peaks:
            return max(before, peaks_registers(family, tiles, self.dtype, params=self.params, width=width,
                                               ids=self.ids))
        padded_v = _width(self.value_width, family, self.dtype)
        value_width = value_columns(padded_v, columns or tiles.columns)
        plan = forward_block_plan((tiles.block_q, padded_v), columns or tiles.columns, self.out_dtype,
                                  self.output, training=self.residuals)
        from dew.nn.kernels.templates.attention_mosaic_forward import logits_ahead

        ahead = tiles.ahead is not False and not scopes_products(family) and logits_ahead(
            family, tiles, value_width, self.dtype, stages=tiles.stages, parts=self.parts, coded=self.codes,
            scaled=self.scaled, training=self.residuals)
        if tiles.natural_form:
            reduced = self.accurate
        else:
            approx = forward_approximable(
                score_mod=self.score_mod, score_params=self.params, tile=(tiles.block_q, tiles.block_k),
                query=query_jaxpr, output=None if plan.program is None else plan.program.jaxpr)
            reduced = attention_algebra.reduces_exponent_for(
                base2=not self.natural, natural=self.natural_units, accurate=self.accurate,
                approximate=approx)
        return max(before, forward_registers(
            family, tiles, value_width, self.dtype, self.residuals, ahead=ahead,
            natural=tiles.natural_form or self.natural, params=self.params, width=width, parts=self.parts,
            reduced=reduced,
            scaled=self.scaled, codes=self.codes, positions=self.positions, per_span=self.per_span,
            runs=self.runs, bits=self.bits, merged=self.merged, started=self.started, dropped=self.dropped,
            weight_parts=self.weight_parts, scaled_products=self.scaled_products, block_plan=plan,
            masked=masked, ids=self.ids))


def peak_hook_tiles(jaxpr: jax_core.Jaxpr, tile: tuple[int, int | None], *, chunk: int | None = None,
                    late: tuple[int, ...] = (), in_place: bool = False):
    """The heaviest simultaneous two-dimensional values: output-hook tiles at their replayed chunk
    width, or query prologue tiles of the candidate's rows and each value's own width; the inputs at the
    positions `late` held from where the program first reads them (`tile_lifetimes`)."""
    best = ()
    peak_bits = 0

    def take(values):
        nonlocal best, peak_bits
        tiles = tuple((tile[0], chunk or v.aval.shape[1], v.aval.dtype) for v in values)
        bits = sum(rows * width * jax.dtypes.itemsize_bits(dtype) for rows, width, dtype in tiles)
        if bits > peak_bits:
            best, peak_bits = tiles, bits

    def opened(eq):
        if eq.primitive is lax.cond_p and isinstance(eq.invars[0], jax_core.Literal):
            # on_tile runs the selected branch of a literal index, not the more expensive alternative.
            branch = branches(eq)[int(np.asarray(eq.invars[0].val))]
            return branch, tuple(branch.consts), eq.invars[1:], None
        body = called(eq)
        return None if body is None else (body, tuple(body.consts), eq.invars, None)

    def visit(body, held, aliases, loaded=()):
        def together(values):
            return held | {outer for v in values if isinstance(outer := aliases.get(v, v), jax_core.Var)}
        body, _, _ = flattened(body, opened)
        # A conditional may return several values of which its caller reads just one. Let JAX prune
        # the unused branch results and their producers before pricing the surviving program.
        body, _ = partial_eval.dce_jaxpr(body, used_outputs=True, instantiate=True)
        take(together(tile_values(body.outvars, tile)))
        for eq, before, across, during in tile_lifetimes(body, tile, [body.invars[i] for i in loaded]):
            if eq.primitive is lax.cond_p:
                take(together(before))
                for branch in branches(eq):
                    mapped = {v: aliases.get(arg, arg) if isinstance(arg, jax_core.Var) else arg
                              for v, arg in zip(branch.invars, eq.invars[1:], strict=True)}
                    visit(branch, together(across), mapped)
            else:
                take(together(before if in_place else during))

    visit(jaxpr, set(), {}, late)
    return best


def staged_prologue(hook: Callable, tile: jax.ShapeDtypeStruct, params: Sequence[jax.ShapeDtypeStruct], *,
                    rewrite_trig: bool = False):
    """Trace and DCE a query prologue at `(tile, params)` with optional trig lowering -> `(jaxpr, read)`."""
    with jax.disable_jit():
        closed = jax.make_jaxpr(hook)(tile, jax.ShapeDtypeStruct((tile.shape[0], 1), jnp.int32), *params)
    body, _ = partial_eval.dce_jaxpr(closed.jaxpr, used_outputs=True, instantiate=True)
    staged = closed.replace(jaxpr=body)
    if rewrite_trig and has_rewritable_trig(body):
        staged = rewrite_trig_program(staged)
        body, _ = partial_eval.dce_jaxpr(staged.jaxpr, used_outputs=True, instantiate=True)
        staged = staged.replace(jaxpr=body)
    _, read = partial_eval.dce_jaxpr(staged.jaxpr, used_outputs=True)
    return staged, tuple(read)


_STAGED_PROLOGUES: collections.OrderedDict = collections.OrderedDict()
_STAGED_PROLOGUES_HELD = 64


def staged_prologue_for(block_q: int, width: int, dtype, hook: Callable, kinds: tuple[Kind, ...],
                        dtypes: tuple[str, ...], widths: tuple[int, ...], *, rewrite_trig: bool = False):
    """Cached `staged_prologue` shared across register pricing, column legality, `approximate`, and
    `_prologued` emission (`held_hook`, never retaining captured arrays or tracers)."""
    out_widths = prologue_out_widths(kinds, widths)
    dtype_name = jnp.dtype(dtype).name

    def make():
        tile = jax.ShapeDtypeStruct((block_q, width), jnp.dtype(dtype))
        params = [jax.ShapeDtypeStruct(
            () if kind is Kind.HEAD else (block_q, cols if kind is Kind.OUTPUT else width), kept)
            for kind, kept, cols in zip(kinds, dtypes, out_widths, strict=True)]
        return staged_prologue(hook, tile, params, rewrite_trig=rewrite_trig)

    return held_hook(
        hook, ("staged_prologue", block_q, width, dtype_name, kinds, dtypes, out_widths, rewrite_trig),
        make, store=_STAGED_PROLOGUES, cap=_STAGED_PROLOGUES_HELD, extract=lambda staged: staged[0])


def _prologue_registers_of(family: mosaic.Family, block_q: int, kinds: tuple[Kind, ...],
                           body: jax_core.Jaxpr) -> int:
    """Peak registers held by an already-staged query prologue `body`."""
    late = tuple(range(2, 2 + len(kinds)))
    return resources.live_registers(family, [], peak_hook_tiles(body, (block_q, None), late=late))


def prologue_registers(family: mosaic.Family, block_q: int, width: int, dtype, hook: Callable,
                       kinds: tuple[Kind, ...], dtypes: tuple[str, ...], widths: tuple[int, ...], *,
                       rewrite_trig: bool = False) -> int:
    """Peak registers held by a query prologue before the walk (`peak_hook_tiles` with late-loaded params)."""
    closed, _ = staged_prologue_for(block_q, width, dtype, hook, kinds, dtypes, widths,
                                    rewrite_trig=rewrite_trig)
    return _prologue_registers_of(family, block_q, kinds, closed.jaxpr)


def prologue_columns(block_q: int, width: int, dtype, hook: Callable, kinds: tuple[Kind, ...],
                     dtypes: tuple[str, ...], widths: tuple[int, ...], *,
                     rewrite_trig: bool = False) -> frozenset[int] | None:
    """Column widths formed by a query prologue, or None if an unrewritten trig primitive survives."""
    closed, read = staged_prologue_for(block_q, width, dtype, hook, kinds, dtypes, widths,
                                       rewrite_trig=rewrite_trig)
    if has_trig(closed.jaxpr):
        return None
    body = closed.jaxpr
    formed = [*(var for var, taken in zip(body.invars[2:], read[2:], strict=True) if taken),
              *(var for equation in equations(body) for var in equation.outvars)]
    return frozenset({width} | {aval.shape[1] for value in tile_values(formed, (block_q, None))
                                if isinstance(aval := value.aval, ShapedArray) and aval.shape[1] > 1})


DQ_ROWS = 7
KEYED_ROWS = 2
"""The rows an accurate dQ walk carries beside `DQ_ROWS`: its keyed sums' mass and shift
(`attention_gradient.DqSums.keyed_mass`, `keyed_shift`)."""
TRAINING_ROWS = 5
INFERENCE_ROWS = 5


def _dq_registers(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype,
                  products: list, held: list, vectors: int, *, accurate: bool, slopes: int) -> int:
    """Structural dQ consumer register proposal: carried dQ (and accurate keyed) sums, step products and
    cotangents, hook parameters/slopes, hardware product fragments, per-query rows, and the walk's control
    where its products read shared memory into its registers (`_dq_control`)."""
    block_q, block_k = config.block_q, config.block_k
    logits = (block_q, block_k, jnp.float32)
    # An accurate step's keyed parts (`attention_gradient.keyed_terms`), formed from its weights while its
    # cotangents' logits are live and held until their products issue past dQ's.
    keyed = [(block_q, block_k, dtype)] if accurate else []
    products = products[:2] + keyed
    pullback = products[1:] + [logits] * slopes + held
    carried = [(block_q, width // config.columns, jnp.float32)] * (2 if accurate else 1)
    cotangents = [logits, (block_q, block_k, dtype)]
    rows = (DQ_ROWS + (KEYED_ROWS if accurate else 0)) * family.row_registers(block_q, jnp.float32)
    fragments = _products(
        family, dtype,
        resources.Product(block_q, width, block_k, beside=[logits], transposed=True, source="keys"),
        resources.Product(block_q, value_width, block_k,
                          beside=[logits] * 2, transposed=True, source="values"),
        resources.Product(block_q, block_k, width // config.columns,
                          beside=cotangents[1:] + keyed, held=True, source="keys"),
        narrow=config.narrow)
    hooked = [logits] * slopes + held
    if accurate and family.operands_in_registers:
        right = resources.operand_fragments(family, block_q, block_k, width // config.columns,
                                            resources.OperandRead(dtype, parts=0),
                                            resources.OperandRead(dtype, retained=True))
        fragments.append([cotangents[0], logits, cotangents[1], *keyed, *right, *hooked])
    if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
        fragments.append([cotangents[0], cotangents[1], cotangents[1],
                          (block_q, width // config.columns, jnp.float32)])
    if accurate and hooked:
        fragments.append([cotangents[0], logits, *keyed, *hooked])
    return (resources.live_registers(family, carried, products, pullback, cotangents + keyed, *fragments)
            + rows + vectors + _dq_control(family))


def _dq_control(family: mosaic.Family) -> int:
    """The registers a dQ consumer holds beside its tiles for its walk's control and its step's operand
    descriptors where its products read shared memory into accumulators it holds (warpgroup MMA's): a plain
    mainloop's (`resources.CONTROL_REGISTERS` twice, its step's descriptors too). An H100's dQ consumer at
    64 x 64 held 50 registers past its tiles' count in its fast form, 71 in its accurate one (192 and 255
    with 88 bytes spilled at width 128, 162 and an unspilled 248 at width 64); none where its products read
    registers (mma.sync's, whose fragments its phases count) or scope their sums apart (tcgen05's)."""
    if family.operands_in_registers or scopes_products(family):
        return 0
    return 2 * resources.CONTROL_REGISTERS


def over_cap(launches: Iterable[tuple[BackwardTiles, int, resources.RegisterModel]]) -> bool:
    """Whether a launch of `launches` (`MosaicBackward._launch_models`) holds more than its model's cap."""
    return any(registers > model.cap(1) for _, registers, model in launches)


def backward_registers(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype, *,
                        accurate: bool, dq: bool, split: bool = False, params: tuple = (),
                        slopes: int = 0, dropped: bool = False,
                        hooked: tuple[bool, bool] = (False, False), keys: int | None = None,
                        head: int | None = None, ids: bool = False) -> int:
    """Structural register proposal for backward tile selection, residency, and register-move planning
    (`resources.Counted` records emission's count at launch; ptxas certifies); `ids`, a call of documents,
    whose steps read their tiles' ids (`_ids_registers`) beside the ids their walk holds."""
    block_q, block_k = config.block_q, config.block_k
    if family.places_on_role:
        # A part's slice of the walked tile a step (`placed.PART` of a dQ walk's keys, `step_part` of a dK/dV
        # walk's queries), a call of documents' ids its columns' beside the resident rows' (`_ids_registers`);
        # a walk staging its lefts reads its turn whole (`attention_mosaic_dkv._placed_step`), its step's
        # scores, their cotangents, weights and pulled cotangents at once, no part's statistics carried apart:
        # a width-128 softcapped call's 128-query step spilled 3 KB at 168 registers, which a part's count put
        # at 56, a width-256 call's 64-query step held 158 unspilled.
        walked = placed.walked(family)
        staged = walked.staged_lefts and not dq
        part, held = (placed.PART, block_q) if dq else (walked.step_part(block_q), block_k)
        carried = [(held, 1, jnp.float32)] * 8 if dq else [] if staged else [(held, part, jnp.float32)] * 2
        if config.fused and family.pairs_product and not dq:
            # A fused pair's score cotangents read for its exchange, each CTA's half of the step's queries
            # held at once until they leave (`attention_mosaic_dkv._placed_step`, `exchanged`), in the 16-bit
            # dtype its turn holds them in (`narrowed`): an sm103 width-128 pair over a sliding window walked
            # unspilled within its 152 registers, which their fp32 count put at 168.
            carried += [(held, block_q // family.cluster, dtype)] * family.cluster
        ided = _ids_registers(family, part, ids) + (family.row_registers(held, jnp.int32) if ids else 0)
        # Its hook's parameters a part's (`attention_mosaic_dkv._placed_step`, `attention_mosaic_dq`'s): a
        # key's and a query's vectors along its rows or its part's columns, a key's slopes summed in its rows.
        hook_tiles, vectors = (_hook_live(family, held, part, params, grads="queries") if dq else
                               _hook_live(family, part, held, params, grads="keys", keys_first=True))
        # A dQ step under a hook's parameters holds its parts' scores, cotangents and slope products to its
        # end, the walked tile's every column (ptxas's schedule of its unrolled parts; nvdisasm's live
        # ranges: a width-128 ALiBi walk held 138 registers at 32 keys a step, 248 and 40 bytes spilled at
        # 96, where its parts' count put both near 80); a dK/dV step its key slopes' products likewise (a
        # width-64 key bias's 96-query step spilled 128 bytes at 168 registers, its count 85).
        keyed = any(kind is Kind.KEY for kind, _ in params)
        hook_tiles += ([(held, block_k, jnp.float32)] * 3 if dq and params else
                       [(held, block_q, jnp.float32)] * 2 if not dq and keyed else [])
        # A dK/dV step's tile's or band's gradient, a part's, formed beside its parameter's and stored
        # (`attention_mosaic_dkv._placed_step`'s `store_tiles`).
        hook_tiles += [] if dq else [(part, held, jnp.float32) for kind, _ in params if kind in TILED]
        return (resources.live_registers(family, carried, [(held, part, jnp.float32)] * 4 + hook_tiles)
                + ided + vectors)
    logits = (block_q, block_k, jnp.float32)
    held, vectors = _hook_live(family, block_q, block_k, params, grads="queries" if dq else "keys")
    ided = _ids_registers(family, block_k, ids) + (family.row_registers(block_q, jnp.int32) if ids else 0)
    products = [logits] * 2 + [(block_q, block_k, jnp.int8)] + held
    pullback = products[1:] + [logits] * slopes
    if dq:
        return _dq_registers(family, config, width, value_width, dtype, products, held, vectors + ided,
                             accurate=accurate, slopes=slopes)
    statistics = len(STATISTICS) * family.row_registers(block_q, jnp.float32)
    if config.shared_keys:
        share = config.consumers
        planned = coop_geometry(family, share, width, dtype)
        kept = scopes_products(family) and family.keeps_sums(planned.columns)
        carried = ([] if kept else
                   [(block_k, planned.columns, jnp.float32), (block_k, value_width // share, jnp.float32)])
        products = [(block_q, block_k // share, jnp.float32)] * 2 + [(block_q, block_k // share, jnp.int8)]
        if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
            products += [(block_q, block_k // share, jnp.float32), *[(block_q, block_k // share, dtype)] * 2]
        slope_tiles = [(block_q, block_k // share, jnp.float32)] * slopes
        dq_width = planned.dq_chunk
        # Each consumer's share of the keys a step, a call of documents' ids at that share (`_ids_registers`).
        shared_ids = (_ids_registers(family, block_k // share, ids)
                      + (family.row_registers(block_q, jnp.int32) if ids else 0))
        return resources.live_registers(family, carried, products + slope_tiles,
                                        [(block_q, dq_width, jnp.float32)]) + statistics + shared_ids
    carried = [(block_k, width // config.columns, jnp.float32),
               (block_k, value_width // config.columns, jnp.float32)]
    if config.fused and not split:
        sharers = config.consumers if dq_shared(family, config, width, dtype, head=head, keys=keys) else 1
        dq_width = width // sharers if sharers > 1 else dq_strip_width(family, width, dtype)
        dq_tile = [(block_q, dq_width, jnp.float32)]
        fragments = _products(
            family, dtype,
            resources.Product(block_q, width, block_k, beside=[logits], transposed=True),
            resources.Product(block_q, value_width, block_k, beside=[logits] * 2, transposed=True),
            resources.Product(block_k, block_q, value_width, beside=[logits]),
            resources.Product(block_k, block_q, width, beside=[logits]),
            resources.Product(block_q, sharers * block_k, dq_width, beside=dq_tile),
            narrow=config.narrow)
        if not family.operands_in_registers:
            fragments.append([*pullback, (block_q, block_k, dtype)])
        fused_extra = (([logits] if dropped else [])
                       + ([logits] * 3 if jnp.dtype(dtype) == jnp.dtype(jnp.float16) else []))
        return resources.live_registers(family, carried, products + fused_extra, pullback + fused_extra,
                                        dq_tile, *fragments) + statistics + ided
    return _keys_first_registers(family, config, width, value_width, dtype, carried,
                                 block_q // config.consumers if split else block_q, accurate=accurate,
                                 params=params, slopes=slopes, hooked=hooked, ids=ids)


def _keys_first_registers(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype,
                          carried: list, queries: int, *, accurate: bool, params: tuple, slopes: int,
                          hooked: tuple[bool, bool], ids: bool = False) -> int:
    """Structural keys-first dK/dV consumer register proposal."""
    block_k = config.block_k
    held, vectors = _hook_live(family, queries, block_k, params, grads="keys", keys_first=True)
    vectors += (family.column_registers(queries, jnp.int32) if hooked[0] else 0)
    vectors += (family.row_registers(block_k, jnp.int32) if hooked[1] else 0)
    vectors += _ids_registers(family, queries, ids) + (family.row_registers(block_k, jnp.int32) if ids else 0)
    ahead = 0 if config.fused else family.in_flight
    step = [(queries, block_k, jnp.float32)] * (2 * (1 + ahead)) + held
    pullback = step[1:] + [(queries, block_k, jnp.float32)] * slopes
    statistics = family.column_registers(queries, jnp.float32)
    added = [[step[0], (queries, width, jnp.float32)]] if config.fused else []
    weights = (block_k, queries, dtype)
    columns = config.columns
    dq_product = (resources.Product(queries, block_k, width,
                                    beside=[step[0], (queries, width, jnp.float32)]),) if config.fused else ()
    fragments = _products(
        family, dtype,
        resources.Product(block_k, width, queries, beside=step[:1], transposed=True),
        resources.Product(block_k, value_width, queries, beside=step, transposed=True),
        resources.Product(block_k, queries, value_width // columns, beside=[weights], held=True),
        resources.Product(block_k, queries, width // columns, beside=[weights], held=True),
        *dq_product,
        narrow=config.narrow)
    if accurate and family.operands_in_registers:
        right = (queries, width // columns * family.rhs_copies, dtype)
        fragments.append([step[0], weights, weights, right, *held])
    if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
        restore = (block_k, max(width, value_width) // columns, jnp.float32)
        fragments.append([step[0], weights, weights, restore])
    return (resources.live_registers(family, carried, step, pullback, *added, *fragments)
            + statistics + vectors)


def _backward_registers_for(spec: "BackwardRegisters", tiles: BackwardTiles, dq: bool,
                            target: targets.GpuTarget | None, family: mosaic.Family | None = None) -> int:
    if family is None:
        family = bundle_of(tiles, spec.dtype, target=target)
        if tiles.outputs and not dq:
            # A launch apart by output, its passes' most (`placed.launch_walks`).
            return max(_backward_registers_for(spec, tiles, dq, target, each)
                       for each in placed.launch_walks(family, apart=True))
    width, value_width = (_width(each, family, spec.dtype) for each in (spec.width, spec.value_width))
    return backward_registers(family, tiles, width, value_width, spec.dtype, accurate=spec.accurate,
                              dq=dq, split=split_queries(family) and not spec.queries_first,
                              params=spec.params, slopes=spec.slopes[0 if dq else 1],
                              dropped=spec.dropped, hooked=spec.hooked, keys=spec.keys, head=spec.width,
                              ids=spec.ids)


@functools.lru_cache(maxsize=4096)
def _backward_registers_cached(spec: "BackwardRegisters", tiles: BackwardTiles, dq: bool,
                               generation_name: str, family: mosaic.Family | None = None) -> int:
    return _backward_registers_for(spec, tiles, dq, targets.TARGETS[generation_name], family)


@dataclasses.dataclass(frozen=True)
class BackwardRegisters:
    """Static call facts for backward structural register proposals (`backward_registers`)."""
    dtype: Any
    width: int
    value_width: int
    accurate: bool
    params: tuple
    slopes: tuple[int, int]
    dropped: bool
    queries_first: bool
    hooked: tuple[bool, bool]
    keys: int | None
    ids: bool = False

    def __post_init__(self):
        object.__setattr__(self, "dtype", jnp.dtype(self.dtype))

    def at(self, tiles: BackwardTiles, *, dq: bool, target: targets.GpuTarget | None = None,
           family: mosaic.Family | None = None) -> int:
        """A consumer's registers at `tiles`, on `family` where given (a pass of a launch apart by output's,
        `placed.by_output`, which its tiles' family names not), else the family `tiles` names."""
        gen = generation.gpu_target().generation if target is None else target.generation
        if gen in targets.TARGETS:
            return _backward_registers_cached(self, tiles, dq, gen, family)
        return _backward_registers_for(self, tiles, dq, target, family)

