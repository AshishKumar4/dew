"""Register-pressure models for the attention template's Mosaic GPU launches (`attention_mosaic`):
forward, peak, prologue, and backward consumer register counts (`forward_registers`, `peaks_registers`,
`prologue_registers`, `backward_registers`, `ForwardRegisters`, `BackwardRegisters`) priced against
`resources.live_registers`."""

import collections
import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.interpreters import partial_eval
from jax.core import ShapedArray

from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import mosaic, resources, swizzling
from dew.nn.kernels.templates.attention import TILED, Kind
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
    forward_block_plan,
    held_hook_program,
    powered_in_kernel,
    query_swizzle,
    scopes_products,
    split_queries,
    tile_lifetimes,
    tile_values,
    value_columns,
)
from dew.nn.kernels.templates.attention_mosaic_trig import (
    has_rewritable_trig,
    has_trig,
    prologue_out_widths,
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


def _hook_live(family: mosaic.Family, block_q: int, block_k: int, params: tuple, *, grads: str | None = None,
               keys_first: bool = False, held: bool = False) -> tuple[list, int]:
    """A step's score-hook parameters (`params`, each its `Kind` and dtype), live beside its logits: a
    TILE's `[bq, bk]` tile, a KEY's vector in the accumulator's column layout and a QUERY's in its row
    layout (`Family.column_registers`, `row_registers`); a HEAD's scalar no tile; each in the dtype its kernel
    loads it (`kept_dtype`). With `grads`, a backward launch's gradients of them too, fp32, where it carries
    them: a KEY's across its walk in the dK/dV launch (`grads="keys"`), a QUERY's in the dQ launch
    (`grads="queries"`, `DQ_GRADS`); a TILE's gradient is formed in place of the score cotangents and stored,
    no tile beside them. A `keys_first` step's tile lays its keys along its rows, so a KEY's vector is in the
    row layout and a QUERY's in the column. A walk that holds a QUERY's vector across its steps (`held`,
    `held_params`) prices it apart (`_held_registers`). Returns the step's tiles and vector registers."""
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
                    natural: bool = False) -> int:
    """The registers a forward walk holds across its steps in the accumulator's row layout: its query tile's
    score-hook parameters (`held_params`, a QUERY's vector in the dtype its kernel loads it) and its per-query
    rows, a training walk's (`residuals`, `TRAINING_ROWS`, and a folded one's anchor keys' int32 row, the
    anchored step's known argmax, which emission counts beside them: a natural walk's row state its
    exponential temporaries' as an inference walk's is) or an inference fold walk's (`INFERENCE_ROWS`)."""
    count = TRAINING_ROWS if residuals else 0 if natural or family.scalars_whole else INFERENCE_ROWS
    rows = count * family.row_registers(block_q, jnp.float32)
    if residuals and not natural:
        rows += family.row_registers(block_q, jnp.int32)
    return rows + sum(family.row_registers(block_q, dtype) for kind, dtype in params if kind is Kind.QUERY)


PREDICATE_REGISTERS = 7
"""The predicate registers a GPU thread holds (P0 to P6): a step's predicates past them ptxas saves to
general registers (P2R) until the selects that read them (`_dq_registers`)."""

READ_BACK_COLUMNS = 32
"""The columns of a tensor-memory product a walk carrying its sums in registers holds at once as it adds the
product in (`_scoped_phases`): its loads land a block of columns at a time, each added as it lands."""


def _mask_places(family: mosaic.Family, block_q: int, block_k: int) -> list:
    """The int32 tiles a step's masks hold where its key tile's indices do not fold (`Family.folds_indices`):
    the queries' and the keys' places and their difference; none where they fold."""
    return [] if family.folds_indices(block_k) else [(block_q, block_k, jnp.int32)] * 3


def _runs_bounds(family: mosaic.Family, block_q: int, runs: int) -> int:
    """The registers a walk of a spans call of `runs` key runs a query (`ForwardRegisters.runs`, 0 when
    unspanned) holds across its key loop: each run's start and end rows (`Family.row_registers`), loaded once
    and kept (`_query_bounds`), its compares formed and counted per tile (`attention_algebra.seen`: one
    select an entry, no logits tile more a run)."""
    return 2 * runs * family.row_registers(block_q, jnp.int32)


def _epilogue_registers(family: mosaic.Family, carried: list, block_q: int, value_width: int, dtype, *,
                        residuals: bool, plan: BlockPlan | None = None, masked: bool = False) -> int:
    """A wide inference epilogue's live registers, past `finishes_whole` (chunked, or whole-width finish and
    masked preserve): beside the sums carried, a chunk's quotient fp32 and, where its 16-bit output settles
    its overflow midpoint in registers unhooked (`algebra.settled_store`, `midpoint_settled`), the settle's
    compared operand, its select written over the quotient; its store narrowed to the output dtype; or the
    peak live tiles during a pointwise hook, including its quotient and sides, not in addition to them."""
    if (residuals or not family.budgets_registers or family.places_on_role
            or finishes_whole(family, block_q, value_width)):
        return 0
    block = plan or BlockPlan(split=False, out_dtype=None, output_hook=False)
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


def _trained_value_copies(family: mosaic.Family) -> int:
    """The copies of a training step's values a register-operand family holds beside its anchored step
    (`forward_registers`): half its row warps' (`Family.rhs_copies`), at least one, as ptxas assigns them
    (JAX 0.12.2.post17, training forwards of 4,096 causal tokens): an A100's 64 x 64 at width 64 held 184
    registers a thread where every copy priced it at 228, 64 x 128 at width 64 234 against 292; an RTX PRO
    6000's consumer-fed 64 x 128 246 against 312. Half still bounds every config that spilled: an A100's
    128 x 64 at width 128 (12 bytes) and an RTX PRO 6000's (32) price past their 255."""
    return max(family.rhs_copies // 2, 1)


def forward_registers(family: mosaic.Family, tiles: Tiles, value_width: int, dtype, residuals: bool, *,
                      natural: bool = False, params: tuple = (), width: int | None = None, parts: int = 1,
                      scaled: bool = False, codes: bool = False, positions: int = 0, per_span: int = 1,
                      runs: int = 0,
                      merged: bool = False, started: bool = False, dropped: bool = False,
                      weight_parts: int = 1, scaled_products: bool = False,
                      block_plan: BlockPlan | None = None, masked: bool = False, ahead: bool = False) -> int:
    """The registers a forward consumer holds at `tiles` (`resources.live_registers`): its weighted values'
    sums `[bq, Dv]` fp32 carried, and a step's logits fp32 beside its weights in the operands' dtype. A
    training forward (`_trained`, at its anchor known) also holds the non-anchor weights and half-height
    int32 key indices for the anchor compare. The `natural` form's exponential (`algebra.natural_exp`) holds
    the rounded product and residual (`two_product`) beside the int32 bit split (and two int32 tiles for a
    training walk's integral power). Score-hook key and tile parameters are priced in their own phase
    (`_hook_live`), while query vectors are held across every phase (`_held_registers`). Register-operand
    families add product fragments (`_products`), unfolded mask places (`_mask_places`), and per-warp left
    copies; fp32 `parts` walks hold weights and remainder fp32 beside the narrowed part; `scaled` walks hold
    scaled weights, raised small weights, their parts, and a part-product accumulator; register families
    deferring weighted values (`ahead`) carry the previous step's 16-bit weights."""
    block_q, block_k = tiles.block_q, tiles.block_k
    logits, weights = (block_q, block_k, jnp.float32), (block_q, block_k, dtype)
    bits = (block_q, block_k, jnp.int32)
    if family.places_on_role:
        # Placed consumer runs its step beside `placed.stored`'s epilogue (reading one swizzle tile of
        # columns from TMEM, scaling under `algebra.quotient`, and narrowing to `ed`), plus held row state.
        ed = dtype if block_plan is None or block_plan.out_dtype is None else block_plan.out_dtype
        read = min(value_width, swizzling.swizzle_columns(ed, swizzling.swizzle_for(ed, value_width)))
        role_step = [logits, weights] + ([(block_q, block_k, jnp.int8)] if runs >= 1 else [])
        if runs == 2:
            role_step.append(logits)
        role_phases = [role_step, [(block_q, read, jnp.float32)] * 2 + [(block_q, read, ed)]]
        if natural:
            role_phases.append([logits] * 2 + [bits])
        held_regs = (_held_registers(family, block_q, params, residuals=residuals, natural=natural)
                     + _runs_bounds(family, block_q, runs))
        walked = resources.live_registers(family, [(block_q, 1, jnp.float32)] * 2, *role_phases) + held_regs
        if not positions:
            return walked
        return max(walked, family.scalar_registers() + 4 * min(positions, block_q // per_span + 1))
    hooked, vectors = _hook_live(family, block_q, block_k, params, held=True)
    drop_tiles = ([bits, logits] if weight_parts > 1 else [bits]) if dropped else []
    masks = _mask_places(family, block_q, block_k)
    # Register-operand inference narrows weights one fragment depth at a time beside the logits.
    sliced = (family.operands_in_registers and not (residuals or scaled or dropped)
              and parts == weight_parts == 1)
    held = (block_q, family.fragment_depth(block_k) * family.lhs_copies, dtype) if sliced else weights
    step = ([logits] * (3 if parts > 1 else 1)
            + [held] * ((2 if residuals else 1) + weight_parts - 1) + drop_tiles + masks)
    if residuals:
        step.append((block_q // 2, block_k, jnp.int32))
        if family.operands_in_registers:
            step.append((block_k, value_width * _trained_value_copies(family), dtype))
    if runs >= 1:
        step.append((block_q, block_k, jnp.int8))
    if runs == 2:
        step.append(logits)
    core = (list(step) if residuals else [logits, weights, *masks]) if parts == 1 else [logits]
    sums = (block_q, value_width, jnp.float32)
    scaled_terms = []
    if scaled:
        scaled_terms = [logits] if parts > 1 and scopes_products(family) else [logits, logits]
        step += [*scaled_terms, sums]
        if parts == 1:
            step += [weights] * (3 if jnp.dtype(dtype).itemsize == 2 else 1)
            if family.operands_in_registers and not residuals:
                step.append((block_k, value_width * family.rhs_copies, dtype))
        elif parts > 1 and scopes_products(family):
            step += [sums] * 3
    phases = [step + ([sums] if scaled_products and not scaled else [])]
    if family.operands_in_registers:
        phases.append([logits, held if sliced else (block_q, block_k * family.lhs_copies, dtype)])
    if natural:
        # TMEM-scoped families (`scopes_products`) read logits back and convert layout into `natural_exp`;
        # `scaled` already carries `core`'s logits beside the exponential tiles. A family whose products read
        # shared operands into accumulator registers (wgmma's) holds a third score tile through the
        # exponential's index arithmetic, scaled or not: an H100's natural forward at 64 x 128 on two
        # consumers needs about 245 registers a thread where two priced it at 224, its scaled walk about
        # 289 against 240 (ptxas's spills on JAX 0.12.2.post17, row 15735's pin).
        shared_operands = not (scopes_products(family) or family.operands_in_registers)
        nat_logits = 3 if shared_operands or (scopes_products(family) and not scaled) else 2
        phases.append([logits] * nat_logits + [bits] + ([*core, *scaled_terms] if scaled else []))
        if residuals:
            phases.append([logits, weights, weights, bits, bits, *drop_tiles])
    kept = residuals and family.keeps_sums(value_width)
    if scopes_products(family):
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
    if ahead:
        carried.append((block_q, block_k, dtype))
    scored = resources.live_registers(family, carried, [logits, *hooked]) + vectors
    if codes:
        limit = swizzling.swizzle_columns(jnp.int8, swizzling.SWIZZLE_BYTES)
        phases += [[(block_k, chunk, jnp.int32), (block_k, chunk, jnp.float32)]
                   for chunk in dict.fromkeys(min(w, limit) for w in (depth, value_width))]
    epilogue = _epilogue_registers(family, carried, block_q, value_width, dtype, residuals=residuals,
                                   plan=block_plan, masked=masked)
    held_regs = (_held_registers(family, block_q, params, residuals=residuals, natural=natural)
                 + (2 * family.row_registers(block_q, jnp.float32) if started else 0)
                 + _runs_bounds(family, block_q, runs))
    walked = max(max(resources.live_registers(family, carried, *phases, *products), scored) + held_regs,
                 epilogue)
    if not positions:
        return walked
    # Packed-spans reach loads two 64-bit bound addresses per position held in the query tile.
    return max(walked, family.scalar_registers() + 4 * min(positions, block_q // per_span + 1))


def _scoped_phases(phases: list[list[tuple]], logits: tuple, weights: tuple, sums: tuple, *, kept: bool,
                   rescaled: bool, parted: bool, added: bool, merged: bool) -> list[list[tuple]]:
    """A forward's `phases` on a family that scopes its products in tensor memory (`scopes_products`): logits
    read back from TMEM and converted (`Tcgen05ChunksIssuer.taken`, `summed`), both live in the first phase
    while later phases hold the converted tile alone; sums kept in TMEM (`kept`: `Issuer.keeps_sums`) enter
    registers only on finish, rescaling (`rescaled_products`), or part accumulation (`added_into`);
    register-carried fp32 `parted` walks hold fresh part accumulators beside the step; an initial-state
    `merged` phase holds both sums during `algebra.merge`."""
    phases = [[*phases[0], logits], *phases[1:]]
    if kept:
        if rescaled:
            phases.append([sums, weights])
        if added:
            phases.append([sums] * 2)
    elif parted:
        phases[0] += [sums] * 2
    # Carried in registers (`not kept`), `Tcgen05ChunksIssuer._summed` writes the carry into TMEM and
    # accumulates onto it (`onto=True`), so plain read-back never holds two full tiles (`READ_BACK_COLUMNS`,
    # row 15423); fresh `added` products (`scaled`, `scaled_products`, fp16) read a whole transient beside
    # the live carry.
    # Read back whole (`kept` or `added`), the sums convert out of the load's layout a chunk at a time
    # (`mosaic_sm100._read`'s `layout_cast`) beside the read: a B200's 256-wide training rewalk at 64 x 64 on
    # three consumers spilled 72 bytes at its 160 registers where the read alone priced it at 146 (JAX
    # 0.12.2.post17's ptxas).
    chunk = (sums[0], min(sums[1], READ_BACK_COLUMNS), sums[2])
    phases.append([sums, chunk] if kept or added else [chunk])
    return [*phases, [sums] * 2] if merged else phases


def peaks_registers(family: mosaic.Family, tiles: Tiles, dtype, *, params: tuple, width: int) -> int:
    """The registers a peak walk's consumer holds (`attention_mosaic_launch._launch`'s `peaks`, a training
    call's first walk): it reads keys alone for each row's largest logit, carrying only the row maximum and
    holding step logits, score-hook parameters (`_hook_live`), unfolded mask places, and register product
    fragments. Pipelined families (`Family.in_flight`) overlap the next step's logits; TMEM-scoped families
    hold the read-back and converted logits together."""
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
    scored = resources.live_registers(family, carried, [logits, *hooked]) + vectors
    return (max(resources.live_registers(family, carried, step, *products), scored)
            + _held_registers(family, block_q, params))


@functools.lru_cache(maxsize=4096)
def _forward_registers_cached(spec: "ForwardRegisters", family: mosaic.Family, tiles: Tiles, peaks: bool,
                              columns: int | None, masked: bool) -> int:
    return spec._at(family, tiles, peaks=peaks, columns=columns, masked=masked)


@dataclasses.dataclass(frozen=True)
class ForwardRegisters:
    """A forward call's facts its launches' consumer registers read (`forward_registers`, `peaks_registers`):
    operand dtype, query/value widths, training split sums (`residuals`), natural logits, score hook
    parameters, fp32 parts, in-kernel scaling, quantized codes, packed positions, initial-state merge/start,
    dropout/weight parts, query prologue, prescale flags, output dtype, output-hook presence and its pointwise
    tiles."""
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
    """The key runs a query's visible keys are the union of (`MosaicForward.registered`'s `start`, 0 when
    unspanned): a spanned walk holds each run's start and end bounds across its key loop (`_runs_bounds`)
    and a mask predicate tile in its step."""
    merged: bool = False
    started: bool = False
    dropped: bool = False
    weight_parts: int = 1
    scaled_products: bool = False
    prologue: tuple | None = None
    """The query prologue its consumers take on their query tiles (`MosaicForward.query_mod`), with its
    parameters' kinds, dtypes, widths, and proved trig geometries `(hook, kinds, dtypes, widths, query_trig)`;
    None where it has none."""
    prescaled: bool = False
    rewalk_prescaled: bool = False
    out_dtype: Any = None
    has_output_mod: bool = False
    output: tuple | None = None
    """The output hook its consumers apply as they finish, `(hook, kinds, dtypes)`: each candidate prices
    its own output program on the chunk its epilogue replays (`BlockPlan.sliced`)."""

    def __post_init__(self):
        object.__setattr__(self, "dtype", jnp.dtype(self.dtype))

    def at(self, family: mosaic.Family, tiles: Tiles, *, peaks: bool = False,
           columns: int | None = None, masked: bool = False) -> int | None:
        """A consumer's registers at `tiles` on `family`: its walk's over the values' columns its launch
        walks (`columns`, a block of them; the tiles' own by default), or its peak walk's (`peaks`), and its
        query prologue's before either walks (`prologue_registers`); None on a family that budgets none
        (`Family.budgets_registers`)."""
        if not family.budgets_registers:
            return None
        if self.prologue is None and self.output is None:
            return _forward_registers_cached(self, family, tiles, peaks, columns, masked)
        return self._at(family, tiles, peaks=peaks, columns=columns, masked=masked)

    def _at(self, family: mosaic.Family, tiles: Tiles, *, peaks: bool,
            columns: int | None, masked: bool) -> int:
        width = _width(self.width, family, self.dtype)
        in_kernel_prescale = self.prescaled or (tiles.natural_form and self.rewalk_prescaled)
        if self.prologue is not None:
            hook, kinds, dtypes, widths, query_trig = self.prologue
            rewrite = (tiles.block_q, width, prologue_out_widths(kinds, widths)) in query_trig
            before = prologue_registers(family, tiles.block_q, width, self.dtype, hook, kinds, dtypes,
                                        widths, rewrite_trig=rewrite)
        elif (in_kernel_prescale and powered_in_kernel(family, self.dtype, parts=self.parts)
              and query_swizzle(family) is None):
            before = resources.live_registers(family, [], [(tiles.block_q, width, self.dtype)])
        else:
            before = 0
        if peaks:
            return max(before, peaks_registers(family, tiles, self.dtype, params=self.params, width=width))
        padded_v = _width(self.value_width, family, self.dtype)
        value_width = value_columns(padded_v, columns or tiles.columns)
        # The forward's one plan (`forward_block_plan`): a hook its launch keeps traced at this candidate's
        # own output tile alone, as its walk takes it (`BlockPlan.sliced`).
        plan = forward_block_plan(padded_v, columns or tiles.columns, self.out_dtype,
                                  has_output_mod=self.has_output_mod, training=self.residuals,
                                  output=self.output, rows=tiles.block_q)
        # A register family deferring its weighted values carries the step's weights (`logits_ahead`), at
        # the stages its config names (a shorter call's ring may hold fewer).
        from dew.nn.kernels.templates.attention_mosaic_forward import logits_ahead

        ahead = tiles.ahead is not False and not scopes_products(family) and logits_ahead(
            family, tiles, value_width, self.dtype, stages=tiles.stages, parts=self.parts, coded=self.codes,
            scaled=self.scaled, training=self.residuals)
        return max(before, forward_registers(
            family, tiles, value_width, self.dtype, self.residuals, ahead=ahead,
            natural=tiles.natural_form or self.natural, params=self.params, width=width, parts=self.parts,
            scaled=self.scaled, codes=self.codes,
            positions=self.positions, per_span=self.per_span, runs=self.runs, merged=self.merged,
            started=self.started,
            dropped=self.dropped, weight_parts=self.weight_parts,
            scaled_products=self.scaled_products, block_plan=plan, masked=masked))


def peak_hook_tiles(jaxpr: jax_core.Jaxpr, tile: tuple[int, int | None], *, chunk: int | None = None,
                    late: tuple[int, ...] = ()):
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
                take(together(during))

    visit(jaxpr, set(), {}, late)
    return best


def staged_prologue(hook: Callable, tile: jax.ShapeDtypeStruct, params: Sequence[jax.ShapeDtypeStruct], *,
                    rewrite_trig: bool = False):
    """A query prologue `hook`'s program as a consumer runs it (`attention_mosaic_forward._prologued`) on a
    query tile of `tile`'s shape and dtype, its rows' positions and `params`: flat (a load where
    `peak_hook_tiles` prices it), with real 16/32-bit trigonometric ops lowered in registers when
    `rewrite_trig` holds (proved within `TRIG_DOMAIN` at this launch geometry), dead equations dropped
    (`dce_jaxpr`), every operand kept in its place, and which of its operands it reads (its query, its
    positions, each parameter)."""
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
    `_prologued` emission (`held_hook_program`, never retaining captured arrays or tracers)."""
    out_widths = prologue_out_widths(kinds, widths)
    dtype_name = jnp.dtype(dtype).name

    def make():
        tile = jax.ShapeDtypeStruct((block_q, width), jnp.dtype(dtype))
        params = [jax.ShapeDtypeStruct(
            () if kind is Kind.HEAD else (block_q, cols if kind is Kind.OUTPUT else width), kept)
            for kind, kept, cols in zip(kinds, dtypes, out_widths, strict=True)]
        return staged_prologue(hook, tile, params, rewrite_trig=rewrite_trig)

    return held_hook_program(
        hook, ("staged_prologue", block_q, width, dtype_name, kinds, dtypes, out_widths, rewrite_trig),
        make, store=_STAGED_PROLOGUES, cap=_STAGED_PROLOGUES_HELD, extract=lambda staged: staged[0])


def prologue_registers(family: mosaic.Family, block_q: int, width: int, dtype, hook: Callable,
                       kinds: tuple[Kind, ...], dtypes: tuple[str, ...], widths: tuple[int, ...], *,
                       rewrite_trig: bool = False) -> int:
    """The registers a consumer's query prologue holds before its walk
    (`attention_mosaic_forward._prologued`): the peak overlapping tiles of `block_q` rows, each at the
    width and dtype of its own value, including the positions and the prologue's parameters, each a tile of
    its own columns (a width's the query's) held from where the prologue first reads it, where the consumer
    loads it (`peak_hook_tiles`' `late`)."""
    closed, _ = staged_prologue_for(block_q, width, dtype, hook, kinds, dtypes, widths,
                                    rewrite_trig=rewrite_trig)
    late = tuple(range(2, 2 + len(kinds)))
    return resources.live_registers(family, [], peak_hook_tiles(closed.jaxpr, (block_q, None), late=late))


def prologue_columns(block_q: int, width: int, dtype, hook: Callable, kinds: tuple[Kind, ...],
                     dtypes: tuple[str, ...], widths: tuple[int, ...], *,
                     rewrite_trig: bool = False) -> frozenset[int] | None:
    """The columns of every tile a consumer forms of a query prologue at a query tile of `block_q` rows, its
    program as the consumer runs it (`staged_prologue`, its dead values dropped): its query's, each parameter
    it reads and each value its program makes on the way (a rotation's halves), which the consumer lays out
    in its family's accumulator layout (`attention_mosaic_forward._prologued`, `Family.tile_of`); None when
    an unrewritten trigonometric primitive survives."""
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
"""The per-query rows a dQ step holds across its walk (`backward_registers`)."""


TRAINING_ROWS = 5
"""The per-query rows a training forward's walk holds at its peak (`forward_registers`): the maximum,
denominator, and anchor carried, plus the anchor reduction's shuffled and loaded rows."""


INFERENCE_ROWS = 5
"""The per-query rows an inference fold walk holds at its peak (`forward_registers`), its denominator's
reduction (`attention_algebra.plain_step`'s `weighed`): denominator, new maximum, rescale factor, and the
reduction's partial and shuffled rows. Not added for natural walks (covered by exponential temporaries) or
families whose scalars are a measured whole (`Family.scalars_whole`)."""


def _dq_registers(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype,
                  products: list, held: list, vectors: int, *, accurate: bool, slopes: int) -> int:
    """`backward_registers`' dQ consumer's: its dQ sums (and the accurate form's keyed sums) carried, its
    per-query rows, a step's two products, then its score cotangents, one part of them at a time, its
    hook's parameters beside its pullback (`held`) and its products' fragments where they read registers."""
    block_q, block_k = config.block_q, config.block_k
    logits = (block_q, block_k, jnp.float32)
    # dQ's anchor select packed as predicates and saved general registers past `PREDICATE_REGISTERS`,
    # within the family's held scalars where they are a measured whole (`Family.scalars_whole`).
    if family.scalars_whole:
        anchor = 0
    else:
        entries = block_q * block_k // resources.THREADS
        pending = max(0, family.role_rows * block_k // resources.THREADS - PREDICATE_REGISTERS)
        places = family.column_registers(block_k, jnp.int32) + family.row_registers(block_q, jnp.int32)
        anchor = -(-entries // 32) + pending + places
    products = products[:2]
    pullback = products[1:] + [(block_q, block_k, jnp.float32)] * slopes + held
    carried = [(block_q, width // config.columns, jnp.float32)] * (2 if accurate else 1)
    cotangents = [(block_q, block_k, jnp.float32), (block_q, block_k, dtype)]
    # Its per-query rows in the accumulator's row layout (`Family.row_registers`), live across the walk:
    # the maximum, the prior total, the anchor, D, the anchor key and the residual and mass sums.
    rows = DQ_ROWS * family.row_registers(block_q, jnp.float32)
    # Its products' fragments where they read registers (`_products`): the logits', the output
    # cotangents' beside them, and dQ's of the score cotangents in registers. The keys are read by the
    # logits and dQ, so stay live while the intervening product reads the values.
    fragments = _products(
        family, dtype,
        resources.Product(block_q, width, block_k, beside=[logits], transposed=True, source="keys"),
        resources.Product(block_q, value_width, block_k,
                          beside=[logits] * 2, transposed=True, source="values"),
        resources.Product(block_q, block_k, width // config.columns,
                          beside=cotangents[1:], held=True, source="keys"),
        narrow=config.narrow)
    # A score hook's slopes and parameters live until its pullback takes them (`gradient.pulled`).
    hooked = [logits] * slopes + held
    if accurate and family.operands_in_registers:
        # Accurate parts (`algebra.formed_parts`) retain key fragments across parts beside cotangents,
        # keyed-sum weights, the active part, and any hook pullback.
        right = resources.operand_fragments(family, block_q, block_k, width // config.columns,
                                            resources.OperandRead(dtype, parts=0),
                                            resources.OperandRead(dtype, retained=True))
        fragments.append([cotangents[0], (block_q, block_k, jnp.float32), cotangents[1], *right, *hooked])
    if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
        # fp16's parts scaled (`product.Scaled`): each part's product its own accumulator, restored and
        # added into dQ's (`operands.Issuer.summed`), beside the cotangents and both parts, formed first.
        fragments.append([cotangents[0], cotangents[1], cotangents[1],
                          (block_q, width // config.columns, jnp.float32)])
    if accurate and hooked:
        # Accurate cotangents fp32 live beside keyed-sum weights fp32 (`softmax_cotangents`) and hook slopes.
        fragments.append([cotangents[0], logits, *hooked])
    phases = resources.live_registers(family, carried, products, pullback, cotangents, *fragments)
    return phases + anchor + rows + vectors


def backward_registers(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype, *,
                        accurate: bool, dq: bool, split: bool = False, params: tuple = (),
                        slopes: int = 0, dropped: bool = False,
                        hooked: tuple[bool, bool] = (False, False), keys: int | None = None,
                        head: int | None = None) -> int:
    """The registers a backward launch's consumer holds at `config` (`resources.live_registers`): a dQ
    consumer's dQ sums `[bq, D]` fp32 carried (and the accurate form's keyed sums) and its per-query rows,
    beside a step's logits and output cotangents' products fp32, then its score cotangents fp32 and one part
    of them in the operands' dtype at a time (`algebra.formed_parts`); a dK/dV consumer's dK and dV sums
    `[bk, D]`, `[bk, Dv]` fp32 carried, beside a step's two products (a fused launch's queries first, its dQ
    tile `[bq, D]` fp32 too) and its per-query statistics, each of a consumer's share of a slot's queries
    where its consumers `split` them (`split_queries`), else of the slot's; every sum its share of the
    `columns`. A queries-first step's masked tile holds its predicates beside its products (`algebra.seen`,
    `_coords`, a byte an entry); a keys-first step's places are vectors broadcast at each use. A score hook's
    parameters and their gradients are live beside its products (`_hook_live`), the places it reads as values
    (`hooked`, `score_places`) in a keys-first launch, and its pullback's `slopes` fp32 (`varying_slopes`)
    beside output cotangents once logits are spent. A fused launch's dQ tile takes its column share where
    `dq_shared` admits sharing."""
    block_q, block_k = config.block_q, config.block_k
    if family.places_on_role:
        # A compute warpgroup of a walk whose products a role issues (`placed.Tcgen05Walked`): its resident
        # side's row a thread (keys first a key, queries first a query), a part of a step's walked tile at
        # once (`attention_mosaic_scores.PART`), its scores and their cotangents
        # read from tensor memory fp32 beside their statistics (keys first every thread the part's whole, a
        # column's layout; queries first its row's, carried with its rows' sums) and its weights and score
        # cotangents formed fp32 (its kept sums in tensor memory, not its registers).
        part, held = 16, (block_q if dq else block_k)
        carried = [(held, 1, jnp.float32)] * 8 if dq else [(held, part, jnp.float32)] * 2
        return resources.live_registers(family, carried, [(held, part, jnp.float32)] * 4)
    logits = (block_q, block_k, jnp.float32)
    held, vectors = _hook_live(family, block_q, block_k, params, grads="queries" if dq else "keys")
    products = [logits] * 2 + [(block_q, block_k, jnp.int8)] + held
    pullback = products[1:] + [logits] * slopes
    if dq:
        return _dq_registers(family, config, width, value_width, dtype, products, held, vectors,
                             accurate=accurate, slopes=slopes)
    if config.shared_keys:
        # Shared keys (`attention_mosaic_coop`): a consumer's share of the head's columns of dK and dV
        # carried, beside a step's two products over its share of the keys and its share of the dQ tile,
        # its statistics row vectors.
        share = config.consumers
        carried = [(block_k, width // share, jnp.float32), (block_k, value_width // share, jnp.float32)]
        products = [(block_q, block_k // share, jnp.float32)] * 2 + [(block_q, block_k // share, jnp.int8)]
        if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
            # fp16's operands as two parts at the running scale (`attention_mosaic_coop._sixteen_step`): an
            # operand's scaled tile and both its parts beside the products.
            products += [(block_q, block_k // share, jnp.float32), *[(block_q, block_k // share, dtype)] * 2]
        statistics = len(STATISTICS) * family.row_registers(block_q, jnp.float32)
        # A score hook's slopes held beside both products to its pullback (as the fused launch's below).
        slope_tiles = [(block_q, block_k // share, jnp.float32)] * slopes
        dq_width = dq_strip_width(family, width // share, dtype)
        return resources.live_registers(family, carried, products + slope_tiles,
                                        [(block_q, dq_width, jnp.float32)]) + statistics
    carried = [(block_k, width // config.columns, jnp.float32), (block_k, value_width // config.columns,
                                                                 jnp.float32)]
    if config.fused and not split:
        # Queries first (`attention_mosaic_fused._fused_launch`), on either layout: its statistics row
        # vectors.
        statistics = len(STATISTICS) * family.row_registers(block_q, jnp.float32)
        # Its dQ tile: its share of the columns over every consumer's keys where its program's consumers
        # share it (`dq_shared`), or one column strip (`dq_strip_width`) on element-wise global-add register
        # families where `_fused_step` computes and adds dQ strip by strip.
        sharers = config.consumers if dq_shared(family, config, width, dtype, head=head, keys=keys) else 1
        dq_width = width // sharers if sharers > 1 else dq_strip_width(family, width, dtype)
        dq_tile = [(block_q, dq_width, jnp.float32)]
        # Its products' fragments where they read registers (`_products`): the logits' and the output
        # cotangents', then dV's, dK's and dQ's of the weights and score cotangents it stages.
        fragments = _products(
            family, dtype,
            resources.Product(block_q, width, block_k, beside=[logits], transposed=True),
            resources.Product(block_q, value_width, block_k, beside=[logits] * 2, transposed=True),
            resources.Product(block_k, block_q, value_width, beside=[logits]),
            resources.Product(block_k, block_q, width, beside=[logits]),
            resources.Product(block_q, sharers * block_k, dq_width, beside=dq_tile),
            narrow=config.narrow)
        if not family.operands_in_registers:
            # Shared-memory operand families keep narrowed weights live beside the pullback until staged.
            fragments.append([*pullback, (block_q, block_k, dtype)])
        # Fused steps additionally hold dropout multipliers and fp16 running-scale part temporaries.
        fused_extra = (([logits] if dropped else [])
                       + ([logits] * 3 if jnp.dtype(dtype) == jnp.dtype(jnp.float16) else []))
        return resources.live_registers(family, carried, products + fused_extra, pullback + fused_extra,
                                        dq_tile, *fragments) + statistics
    return _keys_first_registers(family, config, width, value_width, dtype, carried,
                                 block_q // config.consumers if split else block_q, accurate=accurate,
                                 params=params, slopes=slopes, hooked=hooked)


def _keys_first_registers(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype,
                          carried: list, queries: int, *, accurate: bool, params: tuple, slopes: int,
                          hooked: tuple[bool, bool]) -> int:
    """`backward_registers`' keys-first dK/dV consumer at `config`, its `queries` a slot's or its share's:
    its `carried` sums beside a step's two products and its hook's live values and places, its statistics in
    its tiles' column layout, and its products' fragments."""
    block_k = config.block_k
    held, vectors = _hook_live(family, queries, block_k, params, grads="keys", keys_first=True)
    # Places a score hook reads as values (`score_places`), held as vectors beside products until read.
    vectors += (family.column_registers(queries, jnp.int32) if hooked[0] else 0)
    vectors += (family.row_registers(block_k, jnp.int32) if hooked[1] else 0)
    # Pipelined families (`Family.in_flight`) overlap the next step's products in standalone dK/dV launches;
    # fused launches wait on dQ adds between steps.
    ahead = 0 if config.fused else family.in_flight
    step = [(queries, block_k, jnp.float32)] * (2 * (1 + ahead)) + held
    pullback = step[1:] + [(queries, block_k, jnp.float32)] * slopes
    # Keys-first statistics are loaded from global memory as used, keeping one column vector live at a time.
    statistics = family.column_registers(queries, jnp.float32)
    added = [[step[0], (queries, width, jnp.float32)]] if config.fused else []
    # Its products' fragments where they read registers (`_products`), keys first: the logits' and the
    # output cotangents' of the keys against the queries over the whole head, which every column share
    # recomputes (`attention_mosaic_dkv`'s products read the slots whole), then dV's and dK's of the weights
    # and the score cotangents in registers, its share of their columns.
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
        # Accurate dK parts hold query fragments across parts beside cotangents, dV weights, the active part,
        # and score-hook key gradients.
        right = (queries, width // columns * family.rhs_copies, dtype)
        fragments.append([step[0], weights, weights, right, *held])
    if jnp.dtype(dtype) == jnp.dtype(jnp.float16):
        # fp16's dV and dK parts scaled (`product.Scaled`): each product its own accumulator, restored and
        # added into dV's or dK's (`operands.Issuer.summed`), beside the cotangents and both parts, formed
        # first.
        restore = (block_k, max(width, value_width) // columns, jnp.float32)
        fragments.append([step[0], weights, weights, restore])
    phases = resources.live_registers(family, carried, step, pullback, *added, *fragments)
    return phases + statistics + vectors


def _backward_registers_for(spec: "BackwardRegisters", tiles: BackwardTiles, dq: bool,
                            target: targets.GpuTarget | None) -> int:
    family = bundle_of(tiles, spec.dtype, target=target)
    width, value_width = (_width(each, family, spec.dtype) for each in (spec.width, spec.value_width))
    return backward_registers(family, tiles, width, value_width, spec.dtype, accurate=spec.accurate,
                              dq=dq, split=split_queries(family) and not spec.queries_first,
                              params=spec.params, slopes=spec.slopes[0 if dq else 1],
                              dropped=spec.dropped, hooked=spec.hooked, keys=spec.keys, head=spec.width)


@functools.lru_cache(maxsize=4096)
def _backward_registers_cached(spec: "BackwardRegisters", tiles: BackwardTiles, dq: bool,
                               generation_name: str) -> int:
    return _backward_registers_for(spec, tiles, dq, targets.TARGETS[generation_name])


@dataclasses.dataclass(frozen=True)
class BackwardRegisters:
    """A backward call's facts its launches' consumer registers read (`backward_registers`), the one
    computation its derivation plans with (`MosaicBackward._launch_registers`) and each launch states its
    kernel's register model by as it lowers (`Family.kernel`'s `registers`): its operands' dtype, its query
    and value heads' widths, its form (`accurate`), its score hook's parameters' kinds and kept dtypes and
    the tiles its pullback varies in the dQ launch and the dK/dV launch (`slopes`), whether it drops
    entries, whether its config walks queries first (`BackwardTiles.queries_first`), and the places its
    score hook reads, its queries' and its keys' (`hooked`, `score_places`); and the call's keys where they
    bound its steps (a full or causal call's: `dq_shared`'s admission), None for a spans call's."""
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

    def __post_init__(self):
        object.__setattr__(self, "dtype", jnp.dtype(self.dtype))

    def at(self, tiles: BackwardTiles, *, dq: bool,
           target: targets.GpuTarget | None = None) -> int:
        """A consumer's registers in the dQ launch (`dq`) or the dK/dV launch at `tiles`, on the bundle they
        run on (`bundle_of`)."""
        gen = generation.gpu_target().generation if target is None else target.generation
        if gen in targets.TARGETS:
            return _backward_registers_cached(self, tiles, dq, gen)
        return _backward_registers_for(self, tiles, dq, target)

