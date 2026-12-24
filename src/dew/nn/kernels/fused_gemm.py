"""The grouped GEMM template under `jax.experimental.pallas.fuser`: a call site's consumers of the
product become the template's epilogue, and its left operand's producer the template's prologue.

Inside a function `fuser.fuse` transforms, `product(lhs, rhs, group_sizes, out_dtype=jnp.float32)` is
`gemm.gemm`'s fp32 product, and whatever the function computes from it elementwise or by broadcasting (a
bias, a scale, a residual, an activation, the final cast) runs in the kernel's epilogue on each
accumulator tile, the arrays it reads loaded beside the tile:

    @fuser.fuse
    def layer(x, w, group_sizes, bias):
        return (fused_gemm.product(x, w, group_sizes, out_dtype=jnp.float32) + bias).astype(jnp.bfloat16)

The fuser hands the consumer over as one function of the product and the arrays it captured
(`fuser.get_fusion_values`); `pull_block_spec` names the launch axes each captured array follows and
evaluates the consumer on tiles, so the epilogue is a plain JAX function that tiles itself at whatever
block the kernel traces it with (`acc.shape`), and runs whole where XLA does. A consumer the kernels
cannot take tile by tile (one that reads the tile's position, a captured array that follows no launch
axis, scalar prefetch) runs in XLA after the template's product, the value the same, and the call reports
it (`generation.route`'s 'gemm_epilogue', XLA's with the refusal's reason), so a model that loses its
fusion shows where it does.

The left operand's producer, where it is one (an RMS or layer norm of the residual stream), is split in
two: what it computes of each whole row or each depth position alone (a row's mean square and its inverse
root, a norm's weight) runs in XLA before the product, a row or a depth vector each; what it computes of
each element of the operand (the scaling of the loaded tile by them) runs in the kernel's prologue on each
loaded tile, so the normalized operand never reaches global memory. A producer the kernels cannot take tile
by tile, or whose operand changes its base's dtype, runs in XLA before the product, reported as the
epilogue's is ('gemm_prologue').

Each stage is its selector's (`EPILOGUE`, `PROLOGUE`, `dew.nn.kernels.selection`), whose one fused kernel
requires the analysis to take the stage tile by tile: `generation.chosen(gemm_epilogue=...,
gemm_prologue=...)` names either stage's route: 'xla' runs it in XLA beside the product whatever the
kernels take, the reference a fused route is checked against, and 'fused' raises where the kernels cannot
take it rather than run XLA (`selection.KernelRefused`).
"""

import contextlib
import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike
from jax._src import config as jax_config
from jax._src.core import pvary_p, reduced_vary_cast_p
from jax.experimental import pallas as pl
from jax.experimental.pallas import fuser
from jax.extend import core as jax_core
from jax.extend.core import primitives

from dew import _cache, algebra
from dew._rime import facts as cost
from dew.algebra import bits, cost as algebra_cost, program as algebra_program
from dew.nn import programs
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import (
    gemm,
    gemm_route,
    generation,
    grouped_matmul,
    launches,
    targets,
    tuning,
    xla_products,
)
from dew.nn.kernels.gemm_xla import as_tuple
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.selection import Kernel, KernelRefused, Op, Refusal, analysed, decided
from dew.nn.kernels.templates import bodies, emission, swizzling
from dew.nn.kernels.templates.gemm import (
    gather_rows,
    locality,
    pricing,
    quantized,
    rows_permuted,
    sides as hook_sides,
)
from dew.nn.kernels.templates.gemm.hooks import (
    ColumnLocal,
    StatedEpilogue,
    StatedPrologue,
    consumer_form,
    hook_forms,
    prologue_form,
    stated_forms,
)
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side
from dew.nn.precision import at_least_fp32
from dew.nn.precision_values import dtype_lossless_in
from dew.nn.residuals import offered_p
from dew.nn.sharding import computed_from

FUSION_ROW = 'ledger 1295'
"""The fusion analysis's limits."""

_MANUAL_CASTS = frozenset({pvary_p, reduced_vary_cast_p})
"""Casts of a value's type along manual mesh axes, which change no value (`_evaluated`)."""


AXES = ('rows', 'columns')
"""The epilogue's launch axes, in a tile's order."""


def product(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array | None = None, *,
            transpose_rhs: bool = False, precision: PrecisionLike = None, out_dtype=None,
            gather: jax.Array | None = None, scatter: jax.Array | None = None,
            interpret_on_cpu: bool = False) -> jax.Array:
    """The fusible product of each group's rows of `lhs` and its matrix of `rhs` (one matrix where
    `group_sizes` is None, a dense dot), declared as the dot it stands for declares itself: its `precision`
    (`gemm.gemm`'s) and its result dtype (`out_dtype`, `lhs`'s where None; a `preferred_element_type`'s).
    Its products sum in fp32 at least and round once to `out_dtype`, the dot's own rounding, so its
    consumers, fused into the template's epilogue under `fuser.fuse`, read the product exactly as the
    program they came from does: the accumulator tile rounded to `out_dtype`, their first operation.
    Grouped calls may also pass `gather` (a table or a `templates.gemm.Gather`) and `scatter` index tables
    (`gemm.gemm`'s, rows 1376, 5391)."""
    if (gather is not None or scatter is not None) and group_sizes is None:
        raise ValueError("gathered or scattered rows are a grouped call's")
    declared = (precision, jnp.dtype(lhs.dtype if out_dtype is None else out_dtype))
    floating = all(jnp.issubdtype(operand.dtype, jnp.inexact) for operand in (lhs, rhs))
    made = _FUSIBLES.get()
    if floating and made is not None:
        made.append(declared)
    if not floating or made is not None:
        # An integer product (a quantized dot's) is XLA's own, nothing fused: the template sums floating
        # products alone, so a region of one has no stage to analyse or price (`analysis`). While `fused`
        # looks for a region's fusible products (`_FUSIBLES`), a product is its dot as written: the look
        # reads their declarations and shapes alone, and builds no launch to drop.
        if group_sizes is None:
            return jax.lax.dot_general(lhs, rhs, (((1,), (1 if transpose_rhs else 0,)), ((), ())),
                                       precision=precision, preferred_element_type=declared[1])
        matrices = jnp.swapaxes(rhs, 1, 2) if transpose_rhs else rhs
        values = lhs if gather is None else lhs[gather_rows(gather)]
        out = xla_products.placed_ragged_dot(values, matrices, group_sizes, precision=precision,
                                             preferred_element_type=declared[1])
        return gemm.scattered(out, scatter)
    settled_rhs = bodies.is_settled(rhs)
    fusible = fuser.fusible(output_fusion_prefix=True)(
        functools.partial(_product, transpose_rhs, interpret_on_cpu, group_sizes is None,
                          gather is not None, scatter is not None, declared, settled_rhs))
    args = (lhs, rhs, *(() if group_sizes is None else (group_sizes,)),
            *(() if gather is None else (gather,)), *(() if scatter is None else (scatter,)))
    with gemm.unbuilt() if _FUSING.get() else contextlib.nullcontext():
        return fusible(*args)


def fused(region, *inputs):
    """`region(*inputs)`, a program's neighbourhood of one product written with `product` in place of its
    dot, its producer and consumers fused into the template's prologue and epilogue where the kernels take
    them tile by tile (`fuser.fuse`): the one entry a call site or a pass fuses a region through, so each
    stage is its selector's decision and report (`EPILOGUE`, `PROLOGUE`). A region whose products are all
    XLA's own (integer ones) has nothing to fuse and runs as written."""
    made, _ = _discover(region, inputs)
    return _fuse(region, inputs) if made else region(*inputs)


def _discover(region, inputs):
    """Discover declarations without emitting a discarded GEMM or reporting one to the caller. A
    direct region's routes are its analysis; a fusible declaration is just a dot in this trace."""
    made: list = []
    token = _FUSIBLES.set(made)
    try:
        with gemm.unbuilt(), generation.probing() as routes:
            jax.eval_shape(region, *inputs)
    finally:
        _FUSIBLES.reset(token)
    return made, routes


def _fuse(region, inputs):
    fusing = _FUSING.set(True)
    try:
        return fuser.fuse(bodies.settled_through(region, inputs))(*inputs)
    finally:
        _FUSING.reset(fusing)


_FUSIBLES: contextvars.ContextVar[list | None] = _cache.collecting(_cache.outside_pricing(
    contextvars.ContextVar('fused_gemm_fusibles', default=None)))
"""The fusible products a region makes while `fused` traces it (`_cache.collecting`)."""

_FUSING: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar('fused_gemm_fusing', default=False))
"""Whether `fused` fuses the region traced here (`fuser.fuse`): its trace of the region reads the fusible's
output types alone, and the fuser calls the fusible's function afresh with the fusions it finds
(`fuse_jaxpr`), so the product traced within the region is unbuilt (`gemm.unbuilt`), its launch built by
that call alone."""


@dataclasses.dataclass(frozen=True)
class Analysis:
    """What `fused` makes of a region (`analysis`): each stage's route as its selector reported it
    (`generation.Route`: the kernel it takes, its refusal's reason where the kernels cannot take it
    tile by tile), and the product's launch's; and the region's seconds both ways on the target
    (`priced`): fused, its consumers in the launch's epilogue, and unfused, the product's launch then
    XLA's fusion of its consumers. None where the region has no consumer, or the target states no rate."""

    epilogue: generation.Route | None
    prologue: generation.Route | None
    launch: generation.Route | None
    fused_seconds: float | None = None
    unfused_seconds: float | None = None
    cheaper: bool = False
    """Whether fused is the cheaper (`priced`): fewer seconds, and no more work no rule prices."""
    refused: str | None = None
    """Why a kernel the call names (`generation.chosen`) refuses the region, as `fused` would raise
    (`selection.KernelRefused`); None where nothing named refuses."""
    resident: bool = True
    """Whether the region's launch keeps, with its hooks, the residency the product's own launch takes
    (`Region.resident`): a pass fuses a neighbour only where it does."""
    widened: bool = False
    """Whether its launch took its rows' producer as their base widened (`Widened`, `_prologue`): the base
    read at its own dtype, the product computing in the wider one, no prologue stage of its own."""
    denied: tuple[str, str, tuple[Refusal, ...]] | None = None
    """A forced stage refused during discovery. Keep the causes without caching the trace or exception."""

    @classmethod
    def rejected(cls, error: KernelRefused) -> "Analysis":
        stage = error.choice in (Choice.GEMM_PROLOGUE, Choice.GEMM_EPILOGUE)
        denied = (error.choice, error.kernel, tuple(error.refusals)) if stage else None
        return cls(None, None, None, refused=str(error), denied=denied)

    def raise_refusal(self) -> None:
        if self.denied is not None:
            choice, kernel, (first, *rest) = self.denied
            raise KernelRefused(choice, kernel, first, iter(rest))

    @property
    def template(self) -> bool:
        """Whether the product has an accepted native launch for this region."""
        return self.launch is not None and self.launch.refusal is None and self.launch.kernel != "xla"


def analysis(region, *inputs) -> Analysis:
    """`fused(region, *inputs)` traced for its shapes alone, nothing run: what its selectors decide, and
    its two prices (`priced`), so a pass fuses where the fused one is the less and no stage refused."""
    priced_calls: list = []
    token = _PRICED.set(priced_calls)
    try:
        # Discovery already observed the actual unbuilt direct calls. Only a region with a declared
        # fusible product needs the fuser's own stage, launch and price decisions.
        made, found = _discover(region, inputs)
        if made:
            with generation.probing() as found, gemm.unbuilt():
                jax.eval_shape(functools.partial(_fuse, region), inputs)
    except KernelRefused as refusal:
        return Analysis.rejected(refusal)
    finally:
        _PRICED.reset(token)

    def last(choice):
        return next((route for route in reversed(found) if route.choice == choice), None)
    seconds = (priced(priced_calls[-1], generation.gpu_target()) if priced_calls and priced_calls[-1].staged
               else (None, None, False))
    return Analysis(last(EPILOGUE.choice), last(PROLOGUE.choice), last('grouped_matmul'), *seconds,
                    resident=priced_calls[-1].resident if priced_calls else True,
                    widened=bool(priced_calls) and priced_calls[-1].widened)


@dataclasses.dataclass(frozen=True)
class Region:
    """A traced region's product and consumers as `priced` reads them: the product's extents (rows, depth,
    width), its operands' and its result's dtypes, the precision it declares (`product`'s, which its passes
    are priced at: a float32 product at HIGHEST takes TF32's three), its operands' bytes as stored (a grouped
    product's every bank of its matrix), the consumers' program on the whole product, and the bytes of the
    arrays they capture and of their outputs."""

    rows: int
    depth: int
    width: int
    operands: jnp.dtype
    result: jnp.dtype
    precision: jax.lax.PrecisionLike
    operand_bytes: float
    consumers: jax_core.Jaxpr | None
    """The consumers' program on the whole product (its epilogue's); None where none follows, its outputs the
    product's."""
    captured_bytes: float
    output_bytes: float
    formed: "Formed | None" = None
    """Its left operand's producer as the kernel's prologue takes it (`Formed`); None where XLA forms the
    operand before the launch either way."""
    widened: bool = False
    """Whether its launch reads its rows as their base widened (`Widened`, `_prologue`'s): no stage of
    theirs, the product computing in the wider dtype; a bare product's region records it too."""

    @property
    def staged(self) -> bool:
        """Whether it states a stage its launch runs, which `priced` prices (a prologue's, its consumers'):
        none where its rows are only their base widened (`widened`)."""
        return self.formed is not None or self.consumers is not None
    forms: Mapping | None = None
    """The special functions' forms its launch compiles its hooks' in (`special_forms`), its
    consumers' and its prologue's as `priced` counts them fused."""
    resident: bool = True
    """Whether its launch with its hooks keeps the residency of the product's launch as its unfused path
    makes it, no hook and its declared result (`resident`)."""
    permuted_bytes: float = 0.0
    """The device bytes a scattered product's fused arm moves permuting its consumers' row-indexed captured
    arrays to its rows' order before its launch (`_indexed_rows`): an XLA gather reading and writing each
    once and reading the scatter table once for each, which its unfused arm, reading them where they lie
    after the scatter, does not run."""
    finish: jax_core.Jaxpr | None = None
    """The reduction and final cast of a summing consumer's stored partials."""
    after_finish: tuple[jax_core.Jaxpr, ...] = ()
    """Kernels consuming a finished statistic, including the application to the original rows."""

    launches: tuple[float | None, float | None] = (None, None)
    """Its fused and its unfused arm's launch seconds at the tile each derives (`launch_seconds`), each arm's
    launch priced no faster than its walk there; None for an arm whose walk is unpriced."""
    extra_passes: tuple[float, ...] = ()
    """Additional XLA device-memory copy passes (each in bytes) the fused arm runs outside its launch, such
    as alignment pad and slice copies around a padded kernel-gradient walk."""
    separate: jax_core.Jaxpr | None = None
    """The consumer of the materialized product where it differs from the epilogue."""
    following: tuple[jax_core.Jaxpr, ...] = ()
    """Further standalone launches on the separate path, each with its own inputs and stores."""
    native_rows: jax_core.Jaxpr | None = None
    """The separate arm's native row kernel, a forward norm or a prologue's pullback."""
    in_gradient: jax_core.Jaxpr | None = None
    """Where the separate arm forms its weighted rows inside the matrix gradient,
    the prologue that replaces the direct read of the fused arm's weighted rows."""


@dataclasses.dataclass(frozen=True)
class Formed:
    """A prologue's priced parts (`priced`): its element stage's program on the whole operand, which the
    kernel's prologue does tile by tile (`stage`, counted as its launch's body is, `priced`); the program XLA
    runs whole for the row or depth values beside it (`sides`, a norm's statistics, its outputs those values,
    `side_bytes` their bytes; None where the stage reads its inputs alone); and the producer's whole program
    (`whole`), XLA's where the operand is formed
    before the launch. Each program XLA runs is priced by the algebra's one path (`algebra.program.priced`:
    a reduction of an exponential an exponential an element, of a sum none), never by a kernel body's
    counter, which prices only what a kernel runs (row 7260)."""

    stage: jax_core.Jaxpr
    sides: jax_core.Jaxpr | None
    whole: jax_core.Jaxpr
    side_bytes: float


_PRICED: contextvars.ContextVar[list | None] = _cache.collecting(_cache.outside_pricing(
    contextvars.ContextVar('fused_gemm_priced', default=None)))
"""The regions `_product` traces while `analysis` collects them (`_cache.collecting`)."""


def priced(region: Region, target: targets.GpuTarget) -> tuple[float | None, float | None, bool]:
    """`region`'s seconds on `target`, fused and unfused, from one model (`templates.cost`): the launch's
    seconds as a step's launch is priced (`cost.seconds`: its units overlapped at the whole device's rates,
    its products in their tensor mode, its operands, captured arrays and outputs in device memory, or its
    in-kernel span where longer, and its fixed launch, `GpuTarget.launch_seconds`; no faster than its walk at
    the tile it derives where the region states it, `Region.launches`), with its
    producer's element stage and its consumers' work in it, beside XLA's program of the producer's row or
    depth values where it has a prologue (a norm's statistics); and unfused, XLA's program forming the
    operand whole and writing it, the plain launch writing the product at its result dtype, then XLA's
    fusion of the consumers reading it (`algebra.cost.fused`), each XLA program as the algebra prices it
    (`algebra.program.priced`). Beside them, whether fused is the cheaper: fewer seconds, and no more work no
    rule prices (`cost.Work.unpriced_operations`: a special function a launch compiles in a form no count
    prices, an accurate sine, is no free work). Work at a rate the target leaves unread is the arms' alike
    but for a form's own (an accurate exp's integer operations on a GPU whose integer rate is unread, a
    B200's), which bars no fusion. None where the target states no tensor rate."""
    if cost.rates(target, device=True).tensor is None:
        return None, None, False
    product = algebra_cost.product_work(region.rows, region.depth, region.width, dtype=region.operands,
                                        precision=region.precision, on=target)
    operands = region.operand_bytes
    written = region.rows * region.width * jnp.dtype(region.result).itemsize
    xla = algebra_cost.fused(target)

    def materialized(work: cost.Work) -> float:
        # A pass reading a materialized array depends on at least one device
        # load. Its bandwidth alone can quote less than the latency of one copy
        # on a short grid. The fixed launch in XLA's price already covers it
        # where longer, so use the same lower bound for each arm.
        return max(xla(work), 0.0 if target.copy_latency is None else target.copy_latency[0])

    def counted(body: jax_core.Jaxpr | None, forms: Mapping | None = None) -> cost.Work:
        # A program's work counted as a kernel's body is (`emission.emitted`): each operation of the CUDA
        # cores, of the special-function units (in `forms` where given, else one MUFU an element) and each
        # conversion an element of its result, each reduction an element of its input.
        return cost.Work() if body is None else emission.emitted(body, 1, None, forms=forms).fixed

    # The operand's base, the rows a prologue forms the operand from (its bytes the operand's).
    formed, base = region.formed, region.rows * region.depth * jnp.dtype(region.operands).itemsize
    prologue, forming, sides = cost.Work(), 0.0, 0.0
    # Each arm's whole work, XLA's programs' with the launch's, whose amounts at no rate it compares.
    fused_work = unfused_work = cost.Work()
    if formed is not None:
        prologue = counted(formed.stage, region.forms) + cost.Work(device_bytes=formed.side_bytes)
        # XLA's programs as the algebra prices them, beside the arrays they write: the operand formed whole,
        # or its sides alone.
        whole = algebra_program.priced(formed.whole, target)
        forming, unfused_work = _written(whole, base, xla), whole.work
        if formed.sides is not None:
            side = algebra_program.priced(formed.sides, target)
            sides, fused_work = _written(side, formed.side_bytes, xla), side.work
    # Fused, the consumers' special functions in the forms the launch compiles; in XLA's fusion, one MUFU an
    # element.
    # Each arm's launch is the product's kernel (`product_work`'s), its epilogue and prologue within it.
    launch_fused = product + counted(region.consumers, region.forms) + prologue + cost.Work(
        device_bytes=operands + region.captured_bytes + region.output_bytes)
    launch_unfused = product + cost.Work(device_bytes=operands + written)
    walked_fused, walked_unfused = region.launches
    fused_seconds = sides + max(cost.seconds(launch_fused, target), walked_fused or 0.0)

    def pass_work(stage):
        moved = cost.stored(*(v.aval for v in (*stage.invars, *stage.outvars)))
        return counted(stage) + cost.Work(device_bytes=moved, kernels=1.0)

    for stage in filter(None, (region.finish, *region.after_finish)):
        work = pass_work(stage)
        fused_seconds += materialized(work)
        fused_work += work
    for apart in (region.permuted_bytes, *region.extra_passes):
        if apart:
            passed = cost.Work(device_bytes=apart, kernels=1.0)
            fused_seconds += materialized(passed)
            fused_work = fused_work + passed
    unfused_seconds = forming + max(cost.seconds(launch_unfused, target), walked_unfused or 0.0)
    fused_work, unfused_work = fused_work + launch_fused, unfused_work + launch_unfused
    if region.separate is not None or region.native_rows is not None:
        for stage in filter(None, (region.separate, *region.following)):
            chain = pass_work(stage)
            unfused_seconds += materialized(chain)
            unfused_work += chain
        if region.native_rows is not None:
            row_work = pass_work(region.native_rows)
            unfused_seconds += cost.seconds(row_work, target)
            unfused_work += row_work
        if (stage := region.in_gradient) is not None:
            # The first input replaces the other arm's weighted rows. Only the
            # other operands and the work forming them are additional, no store.
            extra = cost.stored(*(v.aval for v in stage.invars[1:]))
            work = counted(stage, region.forms) + cost.Work(device_bytes=extra)
            unfused_seconds += cost.seconds(work, target)
            unfused_work += work
    elif region.consumers is not None:
        chain = counted(region.consumers) + cost.Work(
            device_bytes=written + region.captured_bytes + region.output_bytes, kernels=1.0)
        unfused_seconds += materialized(chain)
        unfused_work += chain
    no_more = fused_work.unpriced_operations <= unfused_work.unpriced_operations
    return fused_seconds, unfused_seconds, fused_seconds < unfused_seconds and no_more


def _sum_finish(rows: int, width: int, block: int, dtype):
    """A single fp32 block per row needs only a view, but a narrower result still converts."""
    if width == block and dtype == jnp.float32:
        return None
    partials = jax.ShapeDtypeStruct((width // block, rows), jnp.float32)
    return jax.make_jaxpr(lambda x: x.sum(axis=0).astype(dtype))(partials).jaxpr


def _rms_passes(source, target, norm):
    """Compare the row kernel with the bound consumer of the projection's total.
    The inverse feeds the weighted row directly, with no global inverse array."""
    from dew.nn.kernels.norm_swiglu import projected_rms
    from dew.nn.kernels.templates import rows
    from dew.nn.precision import rms_statistics

    arithmetic = norm.norm

    def projected(x, total, weight):
        return projected_rms(x, total, weight, arithmetic.epsilon, arithmetic)

    def ordinary(x, weight, *replayed):
        read = replayed[0] if replayed else x
        mean, inverse = rms_statistics(read, arithmetic.epsilon)
        return arithmetic(x, weight, inverse=inverse), (mean + arithmetic.epsilon).reshape(-1)

    scale = norm.scale
    extra = (source,) if rows.rereads_row(target, source, weighted=scale is not None) else ()
    total = jax.ShapeDtypeStruct((source.shape[0], 1), jnp.float32)
    return (jax.make_jaxpr(ordinary)(source, scale, *extra).jaxpr,
            jax.make_jaxpr(projected)(source, total, scale).jaxpr)


def consumer_region(hooked, h_tile, plain, p_tile, consumer: gemm_route.ConsumerPlan) -> Region:
    """A product with its prior add, row statistic or route pullback, versus a separate
    wide product materialized before the consumer, at their selected tiles.
    The slot-weight derivative reduces per-column contributions, stored as block sums on
    the fused arm. Trace the whole consumer at abstract shapes, including its row mask."""
    from dew.nn.kernels import combined

    rows, depth, width = hooked.extents
    target = hooked.call.target
    launch, bound = hooked.call.bound["mosaic"]
    p_launch, p_bound = plain.call.bound["mosaic"]
    bare = p_launch._priced(p_bound, p_tile, target)
    fused = launch._priced(bound, h_tile, target)
    args, options = hooked.stated
    hook = options["hooks"]
    sides = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in args[4])
    summed = jnp.dtype(p_bound.arguments["out_dtype"])
    acc = jax.ShapeDtypeStruct((rows, width), at_least_fp32(summed))
    after = hook.after()
    dtypes = hook.out_dtypes or (bound.arguments["out_dtype"],)

    def partial(*args):
        return quantized.stored_all(as_tuple(after(*args)), hook.out_forms, dtypes=dtypes)

    program = jax.make_jaxpr(partial)(acc, *sides).jaxpr
    # The launch already reads its prologue sides and the original
    # projection's bias on either arm. Only additional captures belong
    # to the consumer. Each walk accounts for its own hook arithmetic.
    shared = cost.stored(*plain.stated[0][4])
    region = Region(rows, depth, width, hooked.product.compute, summed, hooked.product.precision,
                    cost.stored(*args[:2], *args[3]) + shared, program, cost.stored(*sides) - shared,
                    rows * width * quantized.output_bytes(dtypes, hook.out_forms),
                    forms=hook_forms(launch.launch_family(bound, h_tile, target)),
                    launches=(None if fused is None else fused.seconds(h_tile.splits),
                              None if bare is None else bare.seconds(p_tile.splits)))
    if consumer is gemm_route.Consumer.PRIOR_ADD:
        return region
    finish = _sum_finish(rows, width, hook.out_forms[-1].divisor, jnp.float32)
    if isinstance(consumer, gemm_route.RmsRead):
        baseline, apply = _rms_passes(acc.update(dtype=summed), target, consumer)
        return dataclasses.replace(region, finish=finish, after_finish=(apply,), native_rows=baseline)
    reverse, generic, weights_dtype, retained, matrix_live, in_kernel = consumer()
    grouped = not options['dense']
    *tiles, scales = sides[:-1] if grouped else sides
    dtype = jnp.dtype(hooked.product.compute)
    pull = reverse.function
    inputs = tiles if retained is None else [jax.ShapeDtypeStruct(retained.shape, retained.dtype)]

    def slots(product, scale, *values):
        operand = pull._formed(*values) if retained is None else values[0]
        grad, weights = combined.slot_gradients(product, operand, scale, weights_dtype)
        return grad.astype(dtype), weights

    separate = jax.make_jaxpr(slots)(acc, scales, *inputs).jaxpr
    row_program = reverse.whole[1]
    following = [row_program] if generic else []
    inside = None
    if matrix_live:
        weigh = combined.Weighed(pull.meaning if retained is None else None)
        weighted = jax.make_jaxpr(weigh)(*inputs, scales).jaxpr
        if in_kernel:
            inside = weighted
        else:
            following.append(weighted)
    return dataclasses.replace(region, finish=finish, separate=separate, following=tuple(following),
                               native_rows=None if generic else row_program, in_gradient=inside)


@tuning.one_call
def launch_seconds(rows: int, depth: int, width: int, dtype, precision: jax.lax.PrecisionLike, *,
                   paired: bool, epilogue: Hook | Callable | None, out_dtypes: tuple,
                   target: targets.GpuTarget, groups: int | None = None, gathered: int | None = None,
                   prologue: Hook | None = None) -> float | None:
    """The seconds the template's launch of a product takes on `target` at the tile it derives there
    (`grouped_mosaic._Mosaic.derived_seconds`, its priced walk): `rows` of `dtype` by a `[depth, width]`
    matrix, by a second one beside it where `paired`, through `epilogue` into `out_dtypes`, as `gemm` would
    call it (a hook whose side operands' shapes and dtypes it reads alone, as a prologue's: a narrowed read's
    streams, `wide.Narrowed`; a bare function a side-free one's); with `groups`, a grouped call's (one group
    too: an expert shard's one local expert), its rows those groups', each its own matrix, their sizes known
    as the call runs (a mixture of experts' routed rows, priced as its walk prices an even routing); with
    `gathered`, its rows read where
    they lie among that many tokens (`gemm`'s `gather`); a dense product's where neither; through
    `prologue` where given (its side operands' shapes and dtypes read alone: a mixture's scaling of the rows
    it reads, `moe._streamed`'s), its registers and reads the derived tile's as its launch's. None where the
    template derives no tile of it or `target` states no rate. A region's arm priced at its launch's own
    tile (`Region.launches`): a fused pair whose epilogue's registers hold narrower columns than the plain
    pair's walks more column tiles, each reading its rows again. Its hooks' work counted once a call, as a
    launch's making counts it (`tuning.one_call`), its tiles' prices each reading it."""
    dense = groups is None and gathered is None
    lhs = jax.ShapeDtypeStruct((rows if gathered is None else gathered, depth), dtype)
    matrix = jax.ShapeDtypeStruct((groups or 1, depth, width), dtype)
    sizes = jax.ShapeDtypeStruct((groups or 1,), jnp.int32)  # abstract, as `gemm_route.DENSE_SIZES`
    table = None if gathered is None else jax.ShapeDtypeStruct((rows,), jnp.int32)
    dtypes = tuple(jnp.dtype(each) for each in out_dtypes)
    # Several where an epilogue states its outputs' forms, one of them too (`wide.Gated`'s narrowed product):
    # `gemm` stores a formed output as one of several, its stores and staging the form's.
    after = epilogue if epilogue is None or isinstance(epilogue, Hook) else Hook(epilogue)
    several = len(dtypes) > 1 or stated_forms(None if after is None else after.fn) is not None

    def sided(hook: Hook | None, site: str) -> tuple:
        # A hook's function and its sides as the launch takes them, each side read by its type alone.
        if hook is None:
            return None, (), ()
        stood = tuple(Side(jax.ShapeDtypeStruct(side.value.shape, side.value.dtype), side.axes)
                      for side in hook.sides)
        return (hook.fn, *hook_sides.split(stood, site, sizes))

    before, before_arrays, before_axes = sided(prologue, 'prologue')
    hooked, hooked_arrays, hooked_axes = sided(after, 'epilogue')
    with generation.as_target(target):
        (launched, arguments, options), _ = gemm._gemm_call(
            lhs, matrix, sizes, before, before_arrays, before_axes, hooked, hooked_arrays, hooked_axes,
            dtypes, several=several, transpose_rhs=False,
            interpret=False, precision=precision, dense=dense, paired=matrix if paired else None, first=None,
            gather=table, scatter=None, summed_as=())
        mosaic = next(each for each in launched if isinstance(each, grouped_matmul.MosaicGmm))
        return mosaic.derived_seconds(mosaic.bind(*arguments, **options), target)


def _written(program: algebra_cost.Seconds, written: float, xla: algebra_cost.Fused) -> float:
    """An XLA program's seconds as the algebra prices it (`algebra.program.priced`) with the `written` bytes
    of the arrays it stores beside its reads, its unreadable terms' seconds (`Seconds.extra`) kept."""
    return xla(program.work + cost.Work(device_bytes=written)) + program.extra


def _indexed_rows(sides: tuple[Side, ...], table: jax.Array) -> tuple[Side, ...]:
    """Each side operand's rows along its `'rows'` axis at `table`'s order (`scatter`), placed as it was
    (`templates.gemm.rows_permuted`)."""
    return tuple(Side(rows_permuted(side.value, table, side.axes.index('rows')), side.axes)
                 if 'rows' in side.axes else side for side in sides)


def _settled_gemm(settled: bool, lhs, rhs, *args, **kwargs):
    with bodies.settled(rhs) if settled else contextlib.nullcontext():
        return gemm.gemm(lhs, rhs, *args, **kwargs)


def _product(transpose_rhs: bool, interpret_on_cpu: bool, dense: bool, has_gather: bool, has_scatter: bool,
             declared: tuple, settled_rhs: bool, *fusions):
    """The fusible product: its operands from their fusions, its consumers (`fusions`' last) as the
    template's epilogue where the kernels take them tile by tile, after its product in XLA otherwise,
    reading it as `declared` (its precision and result dtype, `product`)."""
    (precision, out_dtype), (*operand_fusions, out_fusion) = declared, fusions
    lhs_fusion, *rest_fusions = operand_fusions
    lhs, prologue, formed, compute = _prologue(lhs_fusion, gathered=has_gather)
    stages = (Choice.GEMM_PROLOGUE,) if formed is not None or compute is not None else ()
    # The dtype its product multiplies in: a widened base's widened one (`Widened`), else its rows'.
    operands = jnp.dtype(lhs.dtype if compute is None else compute)
    # A pytree operand's fusions read as its leaves' values (a `Gather`'s table's); the matrix (`_matrix`).
    rhs, *rest = (jax.tree.map(_matrix if not at else lambda fusion: fusion(), each, is_leaf=callable)
                  for at, each in enumerate(rest_fusions))
    it = iter(rest)
    group_sizes = None if dense else next(it)
    gather = next(it) if has_gather else None
    scatter = next(it) if has_scatter else None
    rows_count = lhs.shape[0] if gather is None else gather.shape[0]
    width = rhs.shape[-2] if transpose_rhs else rhs.shape[-1]
    # Typed as the launch's result is (`dew.nn.sharding.computed_from`, row 9808): a consumer reading it
    # beside a value each device holds its own of (a routing table's too) is traced as the program wrote it.
    acc = computed_from(jax.ShapeDtypeStruct((rows_count, width), out_dtype), lhs, rhs, group_sizes, gather,
                        scatter, [side.value for side in prologue.get('prologue', NO_HOOK).sides])
    operand_bytes = float(rows_count * lhs.shape[-1] * lhs.dtype.itemsize + rhs.size * rhs.dtype.itemsize)
    collected = _PRICED.get()

    def bare(**hooks):
        # The product as its unfused path launches it, at its declared result, with `hooks`.
        return _settled_gemm(
            settled_rhs, lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, out_dtype=out_dtype,
            precision=precision, gather=gather, scatter=scatter, compute=compute,
            interpret_on_cpu=interpret_on_cpu,
            stages=stages if hooks or compute is not None else (), **hooks)

    def weighed(call):
        # `call()`'s value, whether its launch keeps the residency of the same launch of the bare product
        # (`hooked_resident`) and the forms it compiles its hooks' special functions in
        # (`special_forms`), where `analysis` collects the region.
        with grouped_matmul.weighed_facts() as hooked:
            value = call()
        # The binding knows the actual bank, orientation, padding and side copies. Rebuilding a dense
        # launch from the extents alone loses those, as well as any split and the prologue's repeated work.
        plain = unhooked_facts(bare) if _mosaic_launch(hooked) is not None else ()
        walks = (hooked[-1].seconds if hooked else None, plain[-1].seconds if plain else None)
        return value, hooked_resident(hooked, plain), special_forms(hooked), walks

    def plain():
        # The product with no consumer the launch takes: its prologue alone priced; its rows' widened base
        # recorded, no hook to weigh or stage to price (`Region.staged`), the product traced once.
        if collected is None or (formed is None and compute is None):
            return bare(**prologue)
        value, resident, forms, walks = (weighed(functools.partial(bare, **prologue)) if formed is not None
                                         else (bare(), True, None, (None, None)))
        collected.append(Region(rows_count, lhs.shape[-1], width, operands,
                                jnp.dtype(out_dtype), precision, operand_bytes, None, 0.0,
                                float(math.prod(acc.shape) * acc.dtype.itemsize), formed, forms=forms,
                                resident=resident, widened=compute is not None, launches=walks))
        return value

    if out_fusion is None:
        return plain()
    consumer, given, prefetch = fuser.get_fusion_values(out_fusion, acc)
    # A consumer ending in a stated block-scaled quantize (`_quantizing`) or a row sum (`_summing`): the
    # epilogue its program before that stage, which the launch's stores take, over the values it reads.
    traced = jax.make_jaxpr(consumer, return_shape=True)(given, acc)
    whole = dense and gather is None and scatter is None
    last = None if prefetch else _quantizing(*traced, acc, dense=whole)
    last = _summing(*traced, acc, dense=whole) if last is None and not prefetch else last
    separate = traced[0].jaxpr if isinstance(last, Summing) else None
    staged, values, traced = ((last.head, last.read(given), None)
                              if isinstance(last, LastStage) else (consumer, given, traced))
    # The program's names lifted first (`_named`): the algebra's rewriting reads a name as an identity.
    staged, names = _named(staged, values, acc, traced)
    staged, values = _scalars_lifted(staged, values, acc)
    rewritten = _rewritten_consumer(staged, values, acc)
    axes = _stage(EPILOGUE, Refusal('scalar_prefetch', "the consumer reads scalar prefetch") if prefetch
                  else last if isinstance(last, Refusal) else _axes(rewritten.inlined, values, acc))
    if axes is None:
        # A consumer the launch takes not runs after the plain product, XLA's, unpriced, the program's
        # names where it wrote them.
        return _rewritten_consumer(consumer, given, acc).written(given, plain())
    epilogue, sides, dtypes, out_forms, outputs, scale, program, out_treedef = _launched_epilogue(
        rewritten, values, axes, names, acc, last, given)
    several = any((out_forms is not None, len(dtypes) > 1))
    if scatter is not None:
        # Epilogue runs before scatter: align post-scatter `'rows'` sides to pre-scatter row order.
        sides = _indexed_rows(sides, scatter)

    def hooked():
        # A last stage's stores (its codes, its partials) no product's: the launch sums as the product does.
        return _settled_gemm(
            settled_rhs, lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, epilogue=Hook(epilogue, sides),
            out_dtype=dtypes[0], summed_as=(out_dtype,) if isinstance(last, LastStage) else (),
            out_dtypes=dtypes if several else None, precision=precision, compute=compute,
            gather=gather, scatter=scatter, interpret_on_cpu=interpret_on_cpu,
            named=(None,) * outputs + names, stages=(Choice.GEMM_EPILOGUE, *stages), **prologue)

    if collected is None:
        consumed = hooked()
    else:
        # A consumer the launch takes as its epilogue is priced (`priced`), its work counted as the launch's
        # body counts it, and its launch's residency weighed against the bare product's.
        consumed, resident, forms, walks = weighed(hooked)
        collected.append(Region(
            rows_count, lhs.shape[-1], width, operands, jnp.dtype(out_dtype), precision,
            operand_bytes, program, float(sum(side.value.size * side.value.dtype.itemsize for side in sides)),
            float(math.prod(acc.shape) * quantized.stored_bytes(dtypes, out_forms)), formed, forms=forms,
            resident=resident, widened=compute is not None, launches=walks, separate=separate,
            permuted_bytes=0.0 if scatter is None else float(sum(
                2 * side.value.size * side.value.dtype.itemsize + scatter.size * scatter.dtype.itemsize
                for side in sides if 'rows' in side.axes)),
            finish=_sum_finish(rows_count, width, SUMMED.divisor, last.dtype)
            if isinstance(last, Summing) else None))
    consumed = tuple(consumed) if isinstance(consumed, tuple) else (consumed,)
    if isinstance(last, LastStage):
        return last.assembled(consumed[:outputs], *scale)
    return jax.tree.unflatten(out_treedef, consumed)[0]


def _launched_epilogue(rewritten: "_Rewritten", values, axes: tuple, names: tuple, acc, last, given):
    """The consumer as the launch's epilogue (`_product`'s): its hook, side operands, outputs' dtypes and
    forms, the count of its outputs before the named values, the tensor scale it reads (NVFP4's quantizing
    stage; none else), the program its launch prices and states, and its outputs' tree. Its stage and
    declared derivative from the consumer's program the algebra pass rewrote (`_rewritten_consumer`), the
    launch takes as they are (`tuning.prepared_as`), stating what it computes (`hooks.consumer_form`), which a
    receipt keys the product's cell by; a quantizing one's (`Quantizing`) with the stage's codec after it
    (`QuantizeStage.rows`), its outputs stored in the stage's forms; a summing one's (`Summing`) its summed
    value stored summed (`SUMMED`), fp32. Outputs in forms are a call's several, as every route stores a
    form only so (`gemm_xla`'s `stored_all`)."""
    staged, program = rewritten.inlined, rewritten.flat
    leaves, treedef = jax.tree.flatten(values)
    out_leaves, out_treedef = jax.tree.flatten(jax.eval_shape(staged, values, acc))
    value_types = tuple(jax.typeof(leaf) for leaf in leaves)
    # A dimension of one a captured array broadcasts its side drops, its tiles given it back (`_expanded`).
    kept = tuple(tuple(dim for dim, axis in enumerate(leaf_axes) if axis is not None) for leaf_axes in axes)
    sides = tuple(Side(leaf.reshape(tuple(leaf.shape[dim] for dim in dims)),
                       tuple(axis for axis in leaf_axes if axis is not None))
                  for leaf, leaf_axes, dims in zip(leaves, axes, kept, strict=True))
    dtypes = tuple(leaf.dtype for leaf in out_leaves)
    # Each value the program names (`checkpoint_name`) an output of the launch's, a residual of its
    # derivative under that name (`gemm`'s `named`), the consumer's outputs then the named values (`_named`).
    outputs = len(out_leaves) - len(names)
    declared = _Epilogue(rewritten, treedef, value_types, kept, out_treedef, acc)
    out_forms, scale = None, ()
    if isinstance(last, LastStage):
        dtypes = last.stored(dtypes)
        out_forms = last.forms(len(dtypes))
    if isinstance(last, Summing):
        def stored(*args):
            return quantized.stored_all(_head_outputs(staged, treedef, *args), out_forms, dtypes=dtypes)

        program = jax.make_jaxpr(stored)(*leaves, acc).jaxpr
    if isinstance(last, Quantizing):
        # The quantize's values, the consumer's outputs' last, its codes and block scales in its forms;
        # NVFP4's supplied tensor scale a side one a row (`quantized.QuantizedRows`').
        stage, held = last.stage, last.held
        outputs += 1
        if last.scale is not None:
            scale = (bits.nvfp4_given_scale(last.scale(given)),)
            sides = (*sides, Side(jnp.broadcast_to(scale[0], (acc.shape[0],)), ('rows',)))
        program = _quantized_program(stage.rows(functools.partial(_head_outputs, staged, treedef), held,
                                                acc.dtype), leaves, scale, acc)
        # The consumer tiles itself at any block its analysis took (`_axes`: every captured array follows the
        # tile, nothing reads its position), so it is column-local, rows too, and the launch reads its
        # codec's blocks a chunk at a time (`hooks.ColumnLocal`, `QuantizedRows.fragment`).
        declared = stage.rows(ColumnLocal(functools.partial(_last_first, declared), rows_local=True), held,
                              acc.dtype)
    epilogue = tuning.prepared_as(StatedEpilogue(declared, consumer_form(program, len(sides)), out_forms))
    return epilogue, sides, dtypes, out_forms, outputs, scale, program, out_treedef


@dataclasses.dataclass(frozen=True)
class LastStage:
    """A consumer split before a last stage the launch's stores take (`_split_before`): `head`, the
    consumer's program before it over the captured values it reads (`read`), its outputs the consumer's others
    (`held` of them) then the stage's operand; `places`, each of the consumer's outputs' place among the
    head's, or `-1 - k` for the stage's `k`th; `structure`, the consumer's outputs' tree."""

    head: Callable
    reads: tuple[int, ...]
    places: tuple[int, ...]
    structure: Any

    @property
    def held(self) -> int:
        """The head's outputs before the stage's operand: the consumer's others."""
        return sum(place >= 0 for place in self.places)

    def read(self, values) -> tuple:
        """The captured values the head reads, of the consumer's (`fuser.get_fusion_values`')."""
        leaves = jax.tree.leaves(values)
        return tuple(leaves[at] for at in self.reads)

    def stored(self, dtypes: tuple) -> tuple:
        """The launch's outputs' dtypes from the head's."""
        raise NotImplementedError

    @property
    def own(self) -> tuple:
        """The forms the launch stores the stage's values in (`hooks.Formed`), in the stage's place."""
        raise NotImplementedError

    def forms(self, count: int) -> tuple:
        """The launch's `count` outputs' forms (`stored`'s): the stage's own in its place, tiles elsewhere."""
        return (None,) * self.held + self.own + (None,) * (count - self.held - len(self.own))

    def assembled(self, stored: Sequence[jax.Array], *scale: jax.Array):
        """The consumer's outputs from the launch's (`stored`)."""
        raise NotImplementedError


SUMMED = quantized.Form(swizzling.swizzle_columns(jnp.float32, swizzling.SWIZZLE_BYTES),
                        transposed=True, summed=True)
"""A summing consumer's row sums (`Summing`), one per fp32 swizzle. Both a
narrow WGMMA tile and each tcgen05 read-out hold complete blocks."""


@dataclasses.dataclass(frozen=True)
class Summing(LastStage):
    """A consumer whose last stage sums a value it computes from the product over the product's columns (a
    row reduction, `_summing`), which the launch's epilogue takes whole: its value stored summed (`SUMMED`),
    the partials' sum over the blocks after the launch the row's own, in the sum's `dtype`; so no `[rows,
    columns]` value is stored for it (`LastStage`'s head the value's program)."""

    dtype: jnp.dtype

    @property
    def own(self) -> tuple:
        return (SUMMED,)

    def stored(self, dtypes: tuple) -> tuple:
        """The launch's outputs' dtypes from the head's: the summed value's fp32 partials in its place."""
        return (*dtypes[:self.held], jnp.dtype(jnp.float32), *dtypes[self.held + 1:])

    def assembled(self, stored: Sequence[jax.Array], *scale: jax.Array):
        """The consumer's outputs from the launch's: the partials (`stored`'s last) summed over the blocks."""
        del scale  # a sum reads no tensor scale
        rows = stored[-1].sum(axis=0).astype(self.dtype)
        return jax.tree.unflatten(self.structure, [stored[place] if place >= 0 else rows
                                                   for place in self.places])


@dataclasses.dataclass(frozen=True)
class Quantizing(LastStage):
    """A consumer whose last stage is a stated block-scaled quantize of a value it computes from the product
    (`quantized.quantize_stage`: `formats.MxFp8.quantized`'s, `NvFp4Block.quantized`'s at a supplied tensor
    scale), which the launch's epilogue takes whole (`_quantizing`; `LastStage`'s head and places, the
    quantize's values its stage's): the stage's codec after the head in the launch
    (`QuantizeStage.rows`), its codes and block scales stored in the stage's forms and read back as the
    quantize's own outputs (`QuantizeStage.outputs`); `scale`, its tensor scale of the captured values
    (NVFP4's; None for none)."""

    stage: quantized.QuantizeStage
    scale: Callable | None

    @property
    def own(self) -> tuple:
        return self.stage.forms

    def stored(self, dtypes: tuple) -> tuple:
        """The launch's outputs' dtypes from the head's (`dtypes`, the names' values past them, `_named`):
        the quantize's value's place its codes' and its block scales' bytes."""
        return (*dtypes[:self.held], jnp.dtype(jnp.uint8), jnp.dtype(jnp.uint8), *dtypes[self.held + 1:])

    def assembled(self, stored: Sequence[jax.Array], *scale: jax.Array):
        """The consumer's outputs from the launch's (`stored`: the head's others, then the codes and block
        scales as its forms store them) at the supplied tensor `scale` where it reads one."""
        span = self.stage.outputs(stored[-2], stored[-1], *scale)
        return jax.tree.unflatten(self.structure, [stored[place] if place >= 0 else span[-1 - place]
                                                   for place in self.places])


def _quantizing(closed, shapes, acc, *, dense: bool) -> Quantizing | Refusal | None:
    """A consumer (`closed`, its program over its captured values then the product, `shapes` its outputs')
    as a quantizing epilogue (`Quantizing`) where its program's last stage is a
    stated block-scaled quantize of a value it computes from the product; the refusal where the launch takes
    no such stage (a product or a quantized value wider than fp32, which the codec reads; a grouped
    product's, whose scales no transposed store takes; a tensor scale reading the product, a reduction over
    its whole first; the quantize's outputs read again, or a second quantize); None where it has none, its
    program the epilogue as written."""
    jaxpr = closed.jaxpr
    product = jaxpr.invars[-1]
    found = [(place, stage) for place, equation in enumerate(jaxpr.eqns)
             if (stage := quantized.quantize_stage(equation, acc.shape)) is not None
             and product in programs.read_by(jaxpr, equation.invars[:1])]
    if not found:
        return None
    if len(found) > 1:
        return Refusal('quantized_twice', "the consumer quantizes the product more than once")
    [(place, stage)] = found
    quantize = jaxpr.eqns[place]
    if max(jnp.dtype(acc.dtype).itemsize, jnp.dtype(programs.dtype_of(quantize.invars[0])).itemsize) > 4:
        return Refusal('quantized_width', "the codec reads fp32 at most, not the product or the value it "
                                          "quantizes")
    if not dense:
        return Refusal('quantized_grouped', "a quantizing epilogue stores its block scales transposed, as a "
                                            "dense product's launch alone does")
    if product in programs.read_by(jaxpr, quantize.invars[1:]):
        return Refusal('quantized_scale',
                       "the quantize's tensor scale reads the product, whole before a tile")
    if _read_past(jaxpr, place):
        return Refusal('quantized_read', "the consumer reads the quantize's outputs past it")
    scale = None
    if stage.scaled:
        given = quantize.invars[1]
        debug = jax_core.DebugInfo("gemm_epilogue", "a quantizing consumer's stage", None, None)
        scaled = jax_core.Jaxpr(jaxpr.constvars, jaxpr.invars[:-1], [given], [], debug_info=debug)
        scale = functools.partial(_scaled, jax_core.Jaxpr(
            programs.with_equations(scaled, programs.live(jaxpr.eqns[:place], [given])), closed.consts))
    return Quantizing(*_split_before(closed, place), jax.tree.structure(shapes), stage=stage, scale=scale)


def _summing(closed, shapes, acc, *, dense: bool) -> Summing | Refusal | None:
    """A consumer (`closed`, its program over its captured values then the product, `shapes` its outputs')
    as a summing epilogue (`Summing`) where its program's last stage is one sum over the product's columns
    (a `reduce_sum` over its last axis) of a value it computes from the product, returned and read no
    further; the refusal where the launch takes no such stage (a grouped product's, whose partials no
    transposed store takes; columns of no whole `SUMMED` blocks; a value wider than fp32; the sum read past
    it, or a second; an integer sum, exact past fp32's significand); None where it has none."""
    jaxpr = closed.jaxpr
    product = jaxpr.invars[-1]
    found = [place for place, equation in enumerate(jaxpr.eqns)
             if equation.primitive is jax.lax.reduce_sum_p
             and tuple(equation.params['axes']) == (len(acc.shape) - 1,)
             and programs.shape_of(equation.invars[0]) == tuple(acc.shape)
             and product in programs.read_by(jaxpr, equation.invars[:1])]
    if not found:
        return None
    if len(found) > 1:
        return Refusal('summed_twice', "the consumer sums the product's columns more than once")
    [place] = found
    if not dense:
        return Refusal('summed_grouped', "a summed output's partials store transposed, as a dense product's "
                                         "launch alone does")
    if acc.shape[-1] % SUMMED.divisor:
        return Refusal('summed_width', f"the product's {acc.shape[-1]} columns hold no whole "
                                       f"{SUMMED.divisor}-column blocks")
    summed = jnp.dtype(programs.dtype_of(jaxpr.eqns[place].invars[0]))
    if not jnp.issubdtype(summed, jnp.floating):
        return Refusal('summed_integer', "an integer sum is exact past fp32's significand, which fp32 "
                                         "partials round: the consumer's own, after the product")
    if summed.itemsize > 4:
        return Refusal('summed_width', "the launch sums fp32 at most")
    if _read_past(jaxpr, place):
        return Refusal('summed_read', "the consumer reads its sum past it")
    return Summing(*_split_before(closed, place), jax.tree.structure(shapes),
                   dtype=jnp.dtype(programs.dtype_of(jaxpr.eqns[place].outvars[0])))


def _read_past(jaxpr, place: int) -> bool:
    """Whether `jaxpr` reads its equation `place`'s outputs past it."""
    made = set(jaxpr.eqns[place].outvars)
    return any(var in made for equation in jaxpr.eqns[place + 1:] for var in equation.invars
               if programs.computed(var))


def _split_before(closed, place: int) -> tuple[Callable, tuple[int, ...], tuple[int, ...]]:
    """A consumer's program (`closed`) split before its equation `place` (`LastStage`'s): the head over the
    captured values it reads (their places among the consumer's), its outputs the consumer's others then the
    equation's operand; each consumer output's place among them, or `-1 - k` for the equation's `k`th."""
    jaxpr = closed.jaxpr
    stage = jaxpr.eqns[place]
    made = set(stage.outvars)
    returned = [var for var in jaxpr.outvars if not (programs.computed(var) and var in made)]
    outvars = [*returned, stage.invars[0]]
    rest = programs.live([equation for at, equation in enumerate(jaxpr.eqns) if at != place], outvars)
    needed = programs.read_by(jaxpr.replace(eqns=rest), outvars)
    reads = tuple(at for at, var in enumerate(jaxpr.invars[:-1]) if var in needed)
    debug = jax_core.DebugInfo("gemm_epilogue", "a consumer's stage before its last", None, None)
    head = jax_core.Jaxpr(programs.with_equations(jax_core.Jaxpr(
        jaxpr.constvars, [*(jaxpr.invars[at] for at in reads), jaxpr.invars[-1]], outvars, [],
        debug_info=debug), rest), closed.consts)
    places, at = [], 0
    for var in jaxpr.outvars:
        if programs.computed(var) and var in made:
            places.append(-1 - stage.outvars.index(var))
        else:
            places.append(at)
            at += 1
    return functools.partial(_head, head), reads, tuple(places)


def _head(closed, values: tuple, acc):
    """A quantizing consumer's program before its quantize (`Quantizing.head`) over the captured values it
    reads and the product: its other outputs, then the quantize's values."""
    return tuple(jax_core.jaxpr_as_fun(closed)(*values, acc))


def _scaled(closed, values):
    """A quantizing consumer's tensor scale (`Quantizing.scale`) of its captured values."""
    return jax_core.jaxpr_as_fun(closed)(*jax.tree.leaves(values))[0]


def _last_first(function, *args):
    """`function` of its last argument first, then the others: an epilogue of the product then its side tiles
    (`_declared`'s) as a quantizing stage calls its consumer, its sides then the product
    (`quantized.QuantizedRows`)."""
    return function(args[-1], *args[:-1])


def _head_outputs(staged, treedef, *args) -> tuple:
    """A quantizing consumer's program before its quantize (`staged`, its calls opened) over its captured
    values and the product last, its outputs as a tuple: what its launch prices (`_quantized_program`)."""
    *values, product = args
    return tuple(jax.tree.leaves(staged(jax.tree.unflatten(treedef, values), product)))


def _quantized_program(epilogue: quantized.QuantizedRows, leaves: list, scale: tuple, acc) -> jax_core.Jaxpr:
    """A quantizing epilogue's program on whole arrays (its captured arrays, its tensor scale one a row where
    it reads one, then the product), the consumer's before the quantize then the codec's: the work its launch
    prices (`Region.consumers`) and the consumers it states (`hooks.consumer_form`)."""
    scales = tuple(jax.ShapeDtypeStruct((acc.shape[0],), jnp.float32) for _ in scale)
    return jax.make_jaxpr(lambda *arrays: epilogue(arrays[-1], *arrays[:-1]))(*leaves, *scales, acc).jaxpr


@dataclasses.dataclass(frozen=True)
class Tiling:
    """A stage as its selector reads it (`EPILOGUE`, `PROLOGUE`): what its analysis `found` (`_axes`,
    `_split`), a refusal where the kernels cannot take the stage tile by tile."""

    found: tuple | Refusal

    @property
    def refusal(self) -> Refusal | None:
        return self.found if isinstance(self.found, Refusal) else None


def stage_route(op: Op[Tiling], found: tuple | Refusal) -> generation.Route:
    """Resolve a producer or consumer without reporting a speculative route.
    Preserve the diagnostic of an automatically rejected stage on a portable product.
    """
    choice = grouped_matmul.stage_choice(op.choice)
    if isinstance(found, Refusal) and generation.kernel_named(op.choice) is None:
        choice = None
    return decided(op, Tiling(found), named=choice)


def unavailable_store() -> Analysis:
    """A consumer outside the gradient's entrywise update."""
    reason = Refusal('gradient_store', "the consumer cannot be evaluated on a weight gradient tile")
    try:
        route = stage_route(EPILOGUE, reason)
    except KernelRefused as error:
        return Analysis.rejected(error)
    return Analysis(route, None, None, refused=reason.detail)


def _stage[S: tuple](op: Op[Tiling], found: S | Refusal) -> S | None:
    """The stage its analysis `found`, where `op`'s selector runs it in the kernel; None where it runs in
    XLA's program. The selector decides and reports either way: a refusal is a requirement the fused kernel
    fails, so it selects XLA, or raises where the call names the fused kernel."""
    stage = generation.published(stage_route(op, found))
    return found if not isinstance(found, Refusal) and stage.kernel == 'fused' else None


EPILOGUE: Op[Tiling] = Op(Choice.GEMM_EPILOGUE, (
    Kernel('fused', (analysed('tiled', lambda case: case.refusal, FUSION_ROW),)),
    Kernel('xla', (), generic=True, portable=True)))
"""The epilogue's selector: the consumers in the kernel's epilogue where the analysis takes them tile by
tile (`_axes`), else after the product in XLA."""

PROLOGUE: Op[Tiling] = Op(Choice.GEMM_PROLOGUE, (
    Kernel('fused', (analysed('tiled', lambda case: case.refusal, FUSION_ROW),)),
    Kernel('xla', (), generic=True, portable=True)))
"""The prologue's selector: the producer's element stage in the kernel's prologue where the analysis
takes it tile by tile (`_split`), else before the product in XLA."""


PROLOGUE_AXES = ('rows', 'depth')
"""The prologue's launch axes, in a tile's order."""


def _prologue(fusion, gathered: bool = False) -> tuple[jax.Array, dict, Formed | None, jnp.dtype | None]:
    """The left operand's base array, the template's prologue arguments that give the operand from it (the
    module's docstring), its producer as priced (`Formed`) and the dtype the product computes in where it
    widens its base (`Widened`: the base, no prologue), or the operand itself, none and None where the
    kernels cannot take its producer, each reported ('gemm_prologue'). A `gathered` product's producer runs
    in XLA, in its tokens' order: its derivative then sums each token's routes' cotangents before the
    producer's, as the program it came from does, where the gathered rows' prologue would pull each route
    back through the producer apart (cotangents of 2**126 and -2**126 at a producer's 4, inf - inf)."""
    producer, values, prefetch = fuser.get_fusion_values(fusion)
    split = (Refusal('scalar_prefetch', "the producer reads scalar prefetch") if prefetch
             else _split(producer, values))
    if isinstance(split, Widened):
        # Its base read at its own dtype, the product computing in the widened one (`gemm`'s `compute`): the
        # launch's own stage, its selector's to take and report as a staged one's is, so a pass weighing the
        # region reads its prologue as the kernel's (`Analysis.prologue`); in XLA where the run names it.
        if _stage(PROLOGUE, split) is not None:
            return split.base, {}, None, split.dtype
        return fusion(), {}, None, None
    if gathered and not (isinstance(split, Refusal) and split.code == 'no_producer'):
        split = Refusal('gathered', "a gathered product's producer runs in its tokens' order, its derivative "
                                    "the tokens' routes summed")
    # An operand as given has no producer to fuse, and no stage to choose.
    if isinstance(split, Refusal) and split.code == 'no_producer':
        return fusion(), {}, None, None
    stage = _stage(PROLOGUE, split)
    if stage is None:
        return fusion(), {}, None, None
    base, function, sides, axes, derivative, formed = stage
    # Its stage, from the producer's program the algebra pass rewrote (`_split`), the launch takes as it is
    # (`tuning.prepared_as`), stating what it computes (`hooks.prologue_form`), which a receipt keys the
    # product's formed cell by; its derivative the producer's (`_split`'s `derivative`).
    stated = StatedPrologue(function, prologue_form(formed.stage, axes))
    return base, {'prologue': Hook(tuning.prepared_as(stated), tuple(map(Side, sides, axes))),
                  **derivative}, formed, None


def stated_epilogue(consumer, values: tuple, acc) -> tuple:
    """What `consumer(values, acc)` computes as a fused call states its epilogue (`hooks.consumer_form`): its
    names lifted (`_named`), rewritten and opened (`_rewritten_consumer`), as `_fused` reads a call's, at the
    shapes and dtypes `values` and `acc` give. The one statement a live call's epilogue and a receipt's
    declared one (`grouped_cells.Epilogue`) are both keyed by."""
    named, _ = _named(consumer, values, acc)
    return consumer_form(_rewritten_consumer(named, values, acc).flat, len(jax.tree.leaves(values)))


def stated_prologue(producer, values: tuple) -> tuple:
    """What `producer(values)` computes as a fused call states the prologue it stages (`hooks.prologue_form`):
    its stage as `_split` takes it, as `_prologue` reads a call's, at the shapes and dtypes `values` give
    (traced abstractly, `jax.eval_shape`). The one statement a live call's prologue and a receipt's declared
    one (`grouped_cells.Prologue`) are both keyed by; a producer the kernels stage none of raises."""
    leaves, treedef = jax.tree.flatten(values)
    stated = []

    def staged(*leaves):
        split = _split(producer, jax.tree.unflatten(treedef, list(leaves)))
        if isinstance(split, (Refusal, Widened)):
            raise ValueError(f"{producer} stages no prologue: {split}")
        _, _, _, axes, _, formed = split
        stated.append(prologue_form(formed.stage, axes))

    jax.eval_shape(staged, *leaves)
    return stated[0]


def _rewritten_consumer(consumer, values, acc) -> "_Rewritten":
    """The consumer as the algebra pass rewrites it (docs/design/algebra.md §2), traced and rewritten once at
    the whole product `acc` beside its captured `values`, its calls opened once (`_Rewritten`)."""
    closed, shapes = jax.make_jaxpr(algebra.rewritten(consumer), return_shape=True)(values, acc)
    return _Rewritten(programs.flattened(closed.jaxpr)[0], jax.tree.structure(shapes), closed)


@dataclasses.dataclass(frozen=True, eq=False)
class _Rewritten:
    """A consumer's program as the algebra pass rewrote it (`closed`, `_rewritten_consumer`'s) and its
    outputs' tree, evaluated two ways from that one program: as written, each call it makes kept, its declared
    tangent its derivative (`_declared`), what XLA runs whole where the kernels refuse it; and inlined, its
    calls opened once and run in it (`flat`, `programs.flattened`: a marked span's, Dew's one logistic in a
    gated product's arithmetic, as a kernel's body lowers a call), where the fuser has no rule to tile a call
    (`_pulled`): the program the analysis tiles (`_axes`) and the epilogue runs on each tile (`_tiled`, pulled
    at the whole product), as the producer's stage is (`_split`). That flat program is also the one whose work
    a launch prices (`Region.consumers`, a fused multiply-add across a call one) and whose form its epilogue
    states (`hooks.consumer_form`): never traced again nor opened twice. Pickled as its flat program alone
    (`programs.pickled`) and its tree, which a lowering worker's launch runs (`templates.lowering_workers`):
    its calls' custom derivatives are rules of the process that traced them, which no pickle carries, and a
    worker certifies no GEMM launch as reverse mode runs it (`tuning.KernelOp.CARRIES_DERIVATIVE`): there its
    program as written is None."""

    flat: jax_core.Jaxpr = dataclasses.field(repr=False)
    structure: Any
    closed: jax_core.Jaxpr | None = dataclasses.field(default=None, repr=False)

    def __reduce__(self):
        return _rewritten_back, (programs.pickled(self.flat), self.structure)

    def written(self, values, acc):
        """Its program as written, each call kept, in the process that traced it."""
        if self.closed is None:
            raise NotImplementedError("a consumer's program as written, its calls' custom derivatives among "
                                      "it, is its tracing process's alone: a lowering worker runs its flat "
                                      "program")
        leaves = jax.tree.leaves((values, acc))
        return jax.tree.unflatten(self.structure, jax_core.jaxpr_as_fun(self.closed)(*leaves))

    def inlined(self, values, acc):
        """Its program, its calls run in it (`flat`)."""
        leaves = jax.tree.leaves((values, acc))
        return jax.tree.unflatten(self.structure, _evaluated(self.flat, self.flat.consts, leaves))


def _rewritten_back(carried: bytes, structure) -> _Rewritten:
    """A `_Rewritten` a pickle carried (`_Rewritten.__reduce__`): its flat program alone."""
    return _Rewritten(programs.unpickled(carried), structure)


@dataclasses.dataclass(frozen=True, eq=False)
class _Epilogue:
    """A launch's epilogue (`_launched_epilogue`'s): the consumer (`rewritten`) on a tile and its sides'
    (`_tiled`), its derivative the consumer's as written, bound once a process (`_declared`). Pickled as the
    consumer and its operands' trees and types, from which a lowering worker binds it alike
    (`templates.lowering_workers`), never as the binding's closures, which no pickle carries."""

    rewritten: _Rewritten
    treedef: Any
    value_types: tuple
    kept: tuple
    out_treedef: Any
    acc: jax.ShapeDtypeStruct

    def __reduce__(self):
        return type(self), (self.rewritten, self.treedef, self.value_types, self.kept, self.out_treedef,
                            self.acc)

    @functools.cached_property
    def bound(self) -> Callable:
        """The epilogue as `_declared` binds it."""
        tiled = functools.partial(_tiled, self.rewritten.inlined, self.treedef, self.value_types, self.kept,
                                  self.out_treedef, self.acc)
        return _declared(tiled, self.rewritten.written, self.treedef, self.out_treedef, self.acc,
                         self.value_types, self.kept)

    def __call__(self, acc, *tiles):
        return self.bound(acc, *tiles)


def _declared(tiled, written, treedef, out_treedef, whole: jax.ShapeDtypeStruct, value_types: tuple,
              kept: tuple):
    """The epilogue a launch applies: `tiled` (`_tiled`, the consumer's arithmetic with each call read
    through to its body, which the fuser tiles) on a kernel's tiles and on XLA's whole arrays alike, its
    derivative the consumer's as written (`written`, each call kept), bound as its meaning
    (`derivatives.bind`): a marked span's declared tangent, Dew's one logistic's in a gated product, where the
    arithmetic's own derivative is no number past exp's overflow (a gated product's gate and rows gradients
    not finite at some of a draw's entries). The launch's glue (`gemm`'s `KernelGlue`) as the prologue's
    derivative is (`gemm._prologued`). Each side's dimensions of one it dropped given back
    (`_expanded`)."""
    def as_written(acc, *tiles):
        outs = jax.tree.leaves(written(jax.tree.unflatten(treedef, _expanded(tiles, value_types, kept)),
                                       acc.astype(whole.dtype)))
        return tuple(outs) if out_treedef.num_leaves > 1 else outs[0]

    return bind(Statement("test_a_fused_gemm_epilogue_holds_every_order", meaning=as_written),
                Realization(tiled, kind=KernelGlue()))


def _named(consumer, values, acc, traced: tuple | None = None):
    """`consumer` with the values its program names (`checkpoint_name`, a gate's projection before its
    SwiGLU) as outputs after its own, unnamed in it, and their names in order: `consumer(values, acc)` gives
    `(outputs, named)`. A launch's body runs no name (Mosaic's lowering has no rule for one); the launch's
    derivative names its outputs (`gemm`'s `named`), so a remat policy keeping a name keeps that output and
    the reverse pass recomputes no product (row 7131). `traced`, where given, the consumer's program and
    outputs' shapes as its caller traced it (`jax.make_jaxpr`'s), read in place of a trace of its own."""
    closed, shapes = traced or jax.make_jaxpr(consumer, return_shape=True)(values, acc)
    jaxpr = closed.jaxpr
    aliases, eqns, names, kept = {}, [], [], []
    for eqn in jaxpr.eqns:
        invars = [aliases.get(var, var) if isinstance(var, jax_core.Var) else var for var in eqn.invars]
        if eqn.primitive is primitives.name_p:
            aliases[eqn.outvars[0]] = invars[0]
            names.append(eqn.params['name'])
            kept.append(invars[0])
            continue
        if eqn.primitive is offered_p:
            # A residual its producer offers beside a value (`dew.nn.residuals.offer`) is the value itself.
            aliases[eqn.outvars[0]] = invars[0]
            continue
        eqns.append(eqn.replace(invars=invars))
    if not names:
        return (lambda values, acc: (consumer(values, acc), ())), ()
    outvars = [aliases.get(var, var) if isinstance(var, jax_core.Var) else var for var in jaxpr.outvars]
    unnamed = closed.replace(jaxpr=jaxpr.replace(eqns=eqns, outvars=[*outvars, *kept]))
    structure = jax.tree.structure(shapes)

    def renamed(values, acc):
        flat = jax_core.jaxpr_as_fun(unnamed)(*jax.tree.leaves((values, acc)))
        return jax.tree.unflatten(structure, flat[:len(outvars)]), tuple(flat[len(outvars):])

    return renamed, tuple(names)


class Widened(NamedTuple):
    """A producer that only widens its base losslessly (`_cast_from`: a bf16 norm's output read as fp32), no
    stage of its own: the product reads `base` at its own dtype and computes in `dtype` (`gemm`'s
    `compute`), its rows' bf16 parts its base's (`gemm_route._parts_counted`: one where two all-zero parts
    were split off and stored)."""

    base: jax.Array
    dtype: jnp.dtype


def _cast_from(jaxpr) -> int | None:
    """The input `jaxpr`'s one output is cast from alone, each cast exact (`dtype_lossless_in`: bf16, fp16
    or an 8-bit float into fp32), by its place among the inputs: its value unchanged, only its dtype wider.
    None where the output is computed, or cast from an input of its own dtype."""
    made = {eqn.outvars[0]: eqn for eqn in jaxpr.eqns}
    if len(jaxpr.outvars) != 1 or not isinstance(var := jaxpr.outvars[0], jax_core.Var):
        return None
    while (eqn := made.get(var)) is not None:
        if eqn.primitive is not jax.lax.convert_element_type_p:
            return None
        source, cast = programs.dtype_of(eqn.invars[0]), programs.dtype_of(var)
        if source is None or cast is None or not dtype_lossless_in(source, cast):
            return None
        var = eqn.invars[0]
    base = programs.dtype_of(var) if var in jaxpr.invars else None
    if base is None or base == programs.dtype_of(jaxpr.outvars[0]):
        return None
    return jaxpr.invars.index(var)


def _widening(source, closed, leaves) -> Widened | None:
    """`Widened` of a producer whose program, its calls opened (`closed`), casts one of its inputs to its
    output alone (`_cast_from`), and as written, its calls unopened (`source`), casts that same input: a call
    stating its own derivative (a custom JVP whose primal casts) is the producer's to keep. None else."""
    index = _cast_from(closed.jaxpr)
    if index is None or _cast_from(source.jaxpr) != index:
        return None
    return Widened(leaves[index], jnp.dtype(programs.dtype_of(closed.jaxpr.outvars[0])))


class _Traced(NamedTuple):
    """A producer's program as the algebra pass rewrites it, before the fuser stages it (docs/design/
    algebra.md §2: its calls unopened, `source`), the same opened (`closed`, `_inlined`: a fused norm's launch
    it reads opened to its meaning where its rows are the operand's, `_opened`), its values' `leaves`, and the
    producer of them (`flat`)."""

    source: Any
    closed: Any
    leaves: list
    flat: Callable


def _traced(producer, values) -> _Traced:
    """`producer(values)` traced (`_Traced`)."""
    leaves, treedef = jax.tree.flatten(values)

    def flat(*leaves):
        return producer(jax.tree.unflatten(treedef, list(leaves)))

    source = jax.make_jaxpr(algebra.rewritten(flat))(*leaves)
    operand = tuple(programs.shape_of(source.jaxpr.outvars[0])) if len(source.jaxpr.outvars) == 1 else None
    closed = jax.make_jaxpr(functools.partial(_inlined, source, operand=operand))(*leaves)
    return _Traced(source, closed, leaves, flat)


def _matrix(fusion):
    """A product's matrix from its fusion: its producer's base read at its own dtype where the producer only
    widens it (a bf16 matrix cast to fp32, its parts then its own one), else as made. A cast-only chain
    opens no call and states no derivative of its own, so the producer as the fuser staged it is matched
    alone (`_cast_from`, one trace of it); one reading no value of its own shape at another dtype (a weight
    as given) is not traced at all."""
    producer, values, prefetch = fuser.get_fusion_values(fusion)
    leaves, treedef = jax.tree.flatten(values)
    made = fusion.type
    if prefetch or not any(leaf.shape == made.shape and leaf.dtype != made.dtype for leaf in leaves):
        return fusion()
    staged = jax.make_jaxpr(lambda *leaves: producer(jax.tree.unflatten(treedef, list(leaves))))(*leaves)
    index = _cast_from(staged.jaxpr)
    return fusion() if index is None else leaves[index]


def _split(producer, values):
    """`producer(values)`'s kernel stage and what it reads (`_prologue`): the base array, the prologue on its
    tile and the side arrays' tiles, the side arrays, the launch axes each follows, the prologue's derivative
    as `gemm.gemm` takes it, and its pricing; the refusal where the kernels cannot take it; its base and the
    widened dtype where it only widens it losslessly (`Widened`), its product computing in that dtype.

    The prologue's derivative is the whole producer's, the side arrays it computes (a row's statistics)
    taking none of their own, so every path from an input joins where the producer joins it, at its
    precision, its custom derivatives kept, and none twice: the producer itself as the prologue's meaning
    (`_whole_value`, `gemm.gemm`'s `prologue_meaning`), which the binder differentiates at every order,
    where only whole arrays meet it; where a launch's derivative takes the prologue's on its tiles too (a
    producer of custom derivatives), each order's derivative the meaning's on its tiles (`ProducerTiles`,
    `prologue_tiling`); none where JAX's derivative of the stage is the producer's."""
    source, closed, leaves, flat = _traced(producer, values)
    if (widened := _widening(source, closed, leaves)) is not None:
        return widened
    jaxpr = closed.jaxpr
    [out] = jaxpr.outvars
    shape = programs.shape_of(out)
    if len(shape) != 2 or not isinstance(out, jax_core.Var) or not jaxpr.eqns:
        return Refusal('no_producer', "the operand is an array as given")
    stage, inputs = _tile_stage(jaxpr, out, shape)
    full = [var for var in inputs if programs.shape_of(var) == shape and var in jaxpr.invars]
    if not full:
        return Refusal('no_base', "the operand's every element is computed, none loaded")
    base = full[0]
    if (stored := programs.dtype_of(base)) != (made := programs.dtype_of(out)):
        return Refusal('dtype_changes', f"the producer turns its {stored} base into {made}, which the "
                                        "kernels would multiply in")
    sides = [var for var in inputs if var is not base]
    given = {var: index for index, var in enumerate(jaxpr.invars)}
    read = {given[var] for var in (base, *sides) if var in given}
    if any(index not in read for index, leaf in enumerate(leaves)
           if jnp.issubdtype(jnp.result_type(leaf), jnp.inexact)):
        return Refusal('input_unstaged',
                                  "an input reaches the operand only through a row or depth value")
    # What the stage reads, each computed whole in XLA (the operand itself, unread, is left out there).
    arrays = jax_core.jaxpr_as_fun(jax_core.Jaxpr(jaxpr.replace(outvars=[base, *sides]),
                                                  closed.consts))(*leaves)
    debug = jax_core.DebugInfo("gemm_prologue", "prologue tile", None, None)
    staged = jax_core.Jaxpr(jaxpr.constvars, [base, *sides], [out], stage, debug_info=debug)
    whole = functools.partial(_staged, jax_core.Jaxpr(staged, closed.consts))
    axes = _prologue_axes(whole, arrays, shape)
    if isinstance(axes, Refusal):
        return axes
    squeezed = [array.reshape(tuple(size for size, axis in zip(array.shape, side_axes, strict=True)
                                    if axis is not None))
                for array, side_axes in zip(arrays[1:], axes, strict=True)]
    named = tuple(tuple(axis for axis in side_axes if axis is not None) for side_axes in axes)
    types = tuple(jax.typeof(array) for array in arrays)
    function = functools.partial(_prologue_tile, whole, types, axes)
    places = tuple(given.get(var) for var in (base, *sides))
    # Priced (`Formed`): the element stage the prologue runs, counted as its launch's body is (`priced`), and
    # XLA's programs beside it.
    # XLA's program of the sides: the producer's, read back from them (its extraction prices what they read
    # alone); none where every side is an input the stage reads as given.
    computed = any(not isinstance(var, jax_core.Literal) and var not in jaxpr.invars for var in sides)
    def produced():
        return functools.partial(_whole_value, flat, tuple(leaves), places,
                                 tuple(array.shape for array in arrays))

    if computed or any(not jnp.issubdtype(array.dtype, jnp.inexact) for array in arrays):
        derivative = {'prologue_meaning': produced()}
    elif any(programs.own_derivative(eq.primitive) for eq in programs.equations(source.jaxpr)):
        tiles = ProducerTiles(types, axes)
        if isinstance(refused := tiles.refusal(produced(), arrays), Refusal):
            return refused
        derivative = {'prologue_meaning': produced(), 'prologue_tiling': tiles}
    else:
        derivative = {}
    formed = Formed(staged, closed.replace(jaxpr=jaxpr.replace(outvars=list(sides))) if computed else None,
                    closed, float(sum(array.size * array.dtype.itemsize for array in squeezed)))
    return arrays[0], function, squeezed, named, derivative, formed


@dataclasses.dataclass(frozen=True)
class ProducerTiles:
    """A fused producer's tiling (`derivatives.Tiling`, `gemm.gemm`'s `prologue_tiling`): its base's and side
    arrays' types and the launch axes each side follows (`_prologue_axes`). A function of whole operands runs
    on whole arrays as given outside a launch's body, else traced at those types with its calls opened
    (`_inlined`, its custom derivatives' bodies the producer's) and each output pulled to the kernel's tile
    (`_prologue_tile`); doubled, the operands then their tangents, each tangent tiled as its operand is."""

    types: tuple
    axes: tuple

    def evaluate(self, function: Callable, *tiles):
        if not _on_tiles() and all(tile.shape == aval.shape for tile, aval in zip(tiles, self.types,
                                                                                    strict=True)):
            return function(*tiles)
        closed, shapes = jax.make_jaxpr(function, return_shape=True)(*self.types)
        made = [_prologue_tile(functools.partial(_output, closed.replace(jaxpr=closed.jaxpr.replace(
            outvars=[out]))), self.types, self.axes, *tiles) for out in closed.jaxpr.outvars]
        return jax.tree.unflatten(jax.tree.structure(shapes), made)

    def doubled(self) -> "ProducerTiles":
        return ProducerTiles((*self.types, *self.types), (*self.axes, PROLOGUE_AXES, *self.axes))

    def refusal(self, meaning: Callable, arrays: list) -> Refusal | None:
        """The refusal where the meaning's forward derivative reads other tiles of the operands and their
        tangents than the value does (`_prologue_axes`: a transpose, a whole row read in depth)."""
        def pushed(*values):
            return jax.jvp(meaning, values[:len(arrays)], values[len(arrays):])[1]

        tangent = functools.partial(_inlined, jax.make_jaxpr(pushed)(*arrays, *arrays))
        taken = _prologue_axes(tangent, [*arrays, *arrays], arrays[0].shape)
        if isinstance(taken, Refusal):
            return taken
        return None if taken == self.doubled().axes else Refusal(
            "derivative_tiles", "the producer's derivative needs different tiles than its value")


def _output(closed, *args):
    """`closed`'s one output evaluated over `args`, its calls run in it (`_inlined`)."""
    return _inlined(closed, *args)[0]


def _whole_value(flat, leaves: tuple, places: tuple, shapes: tuple, base, *sides):
    """The producer's value as the prologue's meaning (`gemm.gemm`'s `prologue_meaning`): the template's
    base and side arrays put back among the producer's inputs (`places`, each one's index there, None for a
    computed one, which the producer computes again: its own derivative carries its statistics), every
    other input as given."""
    inputs = list(leaves)
    for place, array, shape in zip(places, (base, *sides), shapes, strict=True):
        if place is not None:
            inputs[place] = array.reshape(shape)
    return flat(*inputs)


def _inlined(closed, *args, operand: tuple | None = None):
    """`closed` evaluated with every call (`dew.nn.programs.called`: a jitted, checkpointed or
    custom-derivative call, as Dew's own norms are) run in its caller (`dew.nn.programs.flattened`, the one
    opener of calls the region's pricing reads too), so the split sees a norm's statistics however its
    producer wraps them: their values are their bodies', a fused norm's launch normalizing the product's
    `operand` rows (its shape, `_split`'s) its meaning's (`_opened`); their derivatives stay the producer's
    (`_whole_value`)."""
    opened = functools.partial(_opened, operand=operand)
    return _evaluated(programs.flattened(closed.jaxpr, opened)[0], closed.consts, args)


def _opened(equation, *, operand: tuple | None) -> tuple | None:
    """`_inlined`'s opening of a call (`programs.flattened`'s): a fused RMS norm's launch whose rows are the
    product's `operand`'s as its meaning (`norm_swiglu.norm_stage`, XLA's arithmetic of the norm), so a
    product's prologue takes the norm's scaling on each loaded tile and its statistic in XLA where the
    launch's body is a kernel; every other call its body, as XLA runs it."""
    from dew.nn.kernels import norm_swiglu

    stage = None if operand is None else norm_swiglu.norm_stage(equation, operand)
    inner, consts = ((programs.called(equation), None) if stage is None
                     else (stage.program.jaxpr, stage.program.consts))
    if inner is None:
        return None
    return inner, tuple(inner.consts if consts is None else consts), list(equation.invars), None


def _evaluated(program, consts, args, *, lifted: Mapping = MappingProxyType({}), eqns: Sequence | None = None,
               outvars: Sequence | None = None):
    """`program` evaluated over `args` and its constants `consts`, each equation bound as JAX evaluates it
    (`programs.bound`: under its own context, at its types' widths) but a recorded cast along manual axes
    where nothing checks them; a program whose calls run in it (`_inlined`) reads each through. `lifted`,
    rank-0 variables given as vectors of their values (`_scalars_lifted`): a broadcast of one along no axis
    one along the last; an operand of an equation into an array, its vector broadcast along that array's
    last axis. `eqns` and `outvars`, the equations evaluated and the values returned where not the
    program's own."""
    env = (dict(zip(program.invars, args, strict=True)) | dict(zip(program.constvars, consts, strict=True))
           | dict(lifted))

    def read(var):
        return var.val if isinstance(var, jax_core.Literal) else env[var]

    for eqn in program.eqns if eqns is None else eqns:
        invals = [read(var) for var in eqn.invars]
        reached = [not isinstance(var, jax_core.Literal) and var in lifted for var in eqn.invars]
        if any(reached):
            # A broadcast of the scalar, or an array's entrywise arithmetic with it: its vector along the
            # array's last axis, each entry then in the scalar's own dtype (the vector at least fp32, so the
            # broadcast's transpose sums its rows' cotangents wide).
            shape = eqn.outvars[0].aval.shape
            invals = [jax.lax.broadcast_in_dim(value, shape, (len(shape) - 1,)).astype(var.aval.dtype)
                      if vector else value
                      for value, var, vector in zip(invals, eqn.invars, reached, strict=True)]
            if eqn.primitive is jax.lax.broadcast_in_dim_p:
                env.update(zip(eqn.outvars, invals[:1], strict=True))
                continue
        if eqn.primitive in _MANUAL_CASTS and not jax_config._check_vma.value:
            # A recorded cast of a value's type along manual axes, where nothing checks them (a kernel's
            # tile, `_tiled`, which carries no mesh's types and binds no manual axis): the value as it is.
            outvals = invals
        else:
            # Each other equation (a call: a custom derivative's, a jit's) bound as JAX's evaluation binds it.
            outvals = programs.bound(eqn, invals)
        env.update(zip(eqn.outvars, outvals, strict=True))
    return [read(var) for var in (program.outvars if outvars is None else outvars)]


def _scalars_lifted(staged, values, acc) -> tuple:
    """The consumer `staged` (of the captured `values`, then the product `acc`) with each scalar its arrays
    meet read as a vector of its value along the product's columns, `[columns]`, a bias's form, which every
    launch's epilogue takes as a side (`_axes`): a manual body's literals, each a cast along its axes
    (`pvary`, under `check_vma`), and a step's traced scalars alike, each scalar an array meets computed from
    them before the launch as the consumer computes it (`_lifts`); the values the captured arrays then those
    vectors. Each as it was where a scalar reaches more, which the consumer's analysis then refuses (`_axes`).
    Each vector holds its value widened (`_widened`), each entry read in the scalar's dtype past its
    broadcast, so a 16-bit scalar's gradient sums its columns' cotangents in fp32 before its one rounding."""
    leaves, treedef = jax.tree.flatten(values)
    at = frozenset(place for place, leaf in enumerate(leaves) if not jnp.shape(leaf))
    if not at:
        return staged, values
    width = acc.shape[-1]
    closed, shapes = jax.make_jaxpr(lambda leaves, acc: staged(jax.tree.unflatten(treedef, leaves), acc),
                                    return_shape=True)(leaves, acc)
    program = closed.jaxpr
    found = _lifts(program, frozenset(program.invars[place] for place in at), width)
    if found is None:
        return staged, values
    region, met = found
    scalars = [leaf if place in at else None for place, leaf in enumerate(leaves)]
    met_values = _evaluated(program, closed.consts, [*scalars, None], eqns=region, outvars=met)
    vectors = tuple(jnp.broadcast_to(_widened(value), (width,)) for value in met_values)
    rest = tuple(eqn for eqn in program.eqns if all(eqn is not each for each in region))
    structure = jax.tree.structure(shapes)

    def lifted(sides, acc):
        arrays, columns = sides
        captured = iter(arrays)
        args = [None if place in at else next(captured) for place in range(len(leaves))]
        given = dict(zip(met, columns, strict=True))
        return jax.tree.unflatten(structure, _evaluated(program, closed.consts, [*args, acc], lifted=given,
                                                        eqns=rest))

    return lifted, (tuple(leaf for place, leaf in enumerate(leaves) if place not in at), vectors)


def _widened(value: jax.Array) -> jax.Array:
    """A lifted scalar's value as its vector holds it (`_scalars_lifted`): a float at least fp32, exactly, so
    the cotangents of its columns sum wide before the one rounding to its dtype; any other as it is."""
    return value.astype(at_least_fp32(value.dtype)) if jnp.issubdtype(value.dtype, jnp.floating) else value


def _lifts(program, scalars: frozenset, width: int) -> tuple[tuple, tuple] | None:
    """The equations of `program` computing from `scalars` (its rank-0 inputs) alone, constants aside, into
    scalars (their arithmetic, a cast, a branch's program of theirs), which `_scalars_lifted` computes before
    the launch, and the scalars of theirs an array meets (a broadcast whose last axis is `width`, an array's
    entrywise arithmetic: `_lifted_broadcast`, `_lifted_operand`), none a program of its own (a call's, a
    branch's: `programs.bodies`); None where they reach anything else, an output of `program` or an
    effect (an ordered callback's, a program's carrying one), which computed before the launch would run again
    where the region runs apart."""
    reached, region, met, constants = set(scalars), [], {}, set(program.constvars)
    for eqn in program.eqns:
        read = [var for var in eqn.invars if not isinstance(var, jax_core.Literal)]
        if not any(var in reached for var in read):
            continue
        if eqn.effects:
            return None  # an effect (its programs' too) runs where the region states it, once
        if (all(not jnp.shape(var.aval) for var in (*eqn.invars, *eqn.outvars))
                and all(var in reached or var in constants for var in read)):
            region.append(eqn)
            reached.update(eqn.outvars)
            continue
        if (_lifted_broadcast(eqn, width) or _lifted_operand(eqn, width)) and not programs.bodies(eqn):
            met.update(dict.fromkeys(var for var in read if var in reached))
            continue
        return None
    if any(var in reached for var in program.outvars if not isinstance(var, jax_core.Literal)):
        return None
    return tuple(region), tuple(met)


def _lifted_operand(eqn, width: int) -> bool:
    """Whether `eqn` is entrywise arithmetic of an array whose last axis is `width` (a product's columns) with
    scalars, its one output of that array's shape (a lax binary op's scalar operand), which reads a `[width]`
    vector of a scalar broadcast along that axis (`_scalars_lifted`)."""
    if len(eqn.outvars) != 1:
        return False
    shape = eqn.outvars[0].aval.shape
    return (len(shape) > 0 and shape[-1] == width
            and all(jnp.shape(var.aval) in ((), shape) for var in eqn.invars))


def _lifted_broadcast(eqn, width: int) -> bool:
    """Whether `eqn` broadcasts a scalar along no axis into a shape whose last axis is `width` (a product's
    columns), which a `[width]` vector of its value broadcasts into along that axis (`_scalars_lifted`)."""
    shape = eqn.params.get('shape', ())
    return (eqn.primitive is jax.lax.broadcast_in_dim_p and eqn.params['broadcast_dimensions'] == ()
            and len(shape) > 0 and shape[-1] == width)


def _staged(closed, *arrays):
    """The producer's kernel stage evaluated on whole arrays or on tiles (under `pull_block_spec`), a
    recorded cast along manual axes the value as it is on tiles (`_evaluated`)."""
    return _evaluated(closed.jaxpr, closed.consts, arrays)[0]


VIEWS = (jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.squeeze_p, jax.lax.convert_element_type_p)
"""The equations that only reshape, broadcast or cast one array: an input viewed through them is the
stage's to read (a norm's weight broadcast to a row), not a computed value."""


def _tile_stage(jaxpr, out, shape: tuple) -> tuple[list, list]:
    """The equations computing `out` element by element, backward from it until a variable is not of its
    `shape` (a row's or a depth's value, which XLA computes whole) or is an input, an input viewed through
    reshapes, broadcasts and casts (`VIEWS`) read through to it; and the stage's inputs, the producer's
    constants aside."""
    producers = {var: eqn for eqn in jaxpr.eqns for var in eqn.outvars}
    constants, given = set(jaxpr.constvars), set(jaxpr.invars)
    stage, inputs, seen = [], [], set()

    def viewed(var) -> list | None:
        """The view equations from an input to `var`, in order, or None where `var` is computed."""
        chain = []
        while var not in given:
            eqn = producers.get(var)
            if eqn is None or eqn.primitive not in VIEWS or not isinstance(eqn.invars[0], jax_core.Var):
                return None
            chain.append(eqn)
            var = eqn.invars[0]
        return chain[::-1]

    def visit(var):
        if not isinstance(var, jax_core.Var) or var in seen or var in constants:
            return
        seen.add(var)
        eqn = producers.get(var)
        if eqn is None or programs.shape_of(var) != shape:
            chain = None if eqn is None else viewed(var)
            if chain:
                visit(chain[0].invars[0])
                stage.extend(view for view in chain if view not in stage)
            else:
                inputs.append(var)
            return
        for operand in eqn.invars:
            visit(operand)
        if eqn not in stage:
            stage.append(eqn)

    visit(out)
    return stage, inputs


def _prologue_axes(whole, arrays: list, shape: tuple) -> tuple | Refusal:
    """The launch axes each side array follows, one per dimension (None for a dimension of one the tile
    broadcasts), from its block spec at a probe tile of the operand; the refusal where one follows none,
    or the producer reads its base at other than the tile or its tile's position."""
    probe = (_probe(shape[0]), _probe(shape[1]))
    spec = pl.BlockSpec(probe, lambda row, depth: (row, depth))
    pulled = _pulled(whole, spec, *arrays)
    if isinstance(pulled, Refusal):
        return pulled
    tiled, specs, _ = pulled
    if not locality.follows(specs[0], (0, 1), probe):
        return Refusal('base_untiled', "the producer reads its base at other than the tile")
    axes = _named_axes(arrays[1:], specs[1:], probe, shape, PROLOGUE_AXES, "side")
    if isinstance(axes, Refusal):
        return axes
    blocks = [jax.ShapeDtypeStruct(block.block_shape, array.dtype)
              for block, array in zip(specs, arrays, strict=True)]
    # Read on tiles, which carry no mesh's types (`_on_tiles`).
    with _unchecked(on_tiles=True):
        position = locality.reads_position(locality.tiled_body(tiled, *blocks))
    if position:
        return Refusal('reads_position', "the producer reads its tile's position")
    return axes


def _named_axes(arrays, specs, probe: tuple, extent: tuple, names: tuple, what: str) -> tuple | Refusal:
    """The launch axes (`names`') each of `arrays` follows by its block spec at the `probe` tile of an
    `extent` operand, one per dimension (None for a dimension of one the tile broadcasts); the refusal where
    one has no block or follows no launch axis tile by tile."""
    axes = []
    for array, spec in zip(arrays, specs, strict=True):
        block_shape, index_map = _block_and_map(spec)
        if block_shape is None or index_map is None:
            return Refusal('value_unblocked', f"a {what} {array.shape} array has no block")
        named = []
        for block, axis, size in zip(block_shape, _followed(index_map), array.shape, strict=True):
            if axis is not None and block == probe[axis] and size == extent[axis]:
                named.append(names[axis])
            elif size == 1 and block == 1:
                named.append(None)
            else:
                return Refusal(
                    'value_off_axes', f"a {what} {array.shape} array follows no launch axis tile by tile")
        if all(axis is None for axis in named):
            return Refusal('value_off_axes', f"a {what} {array.shape} array follows no launch axis")
        axes.append(tuple(named))
    return tuple(axes)


def _prologue_tile(whole, types: tuple, axes: tuple, tile, *side_tiles):
    """The producer's kernel stage on one loaded tile of its base and its side arrays' tiles beside it,
    each side tile given back the dimensions of one the template squeezed (`_split`), by a broadcast:
    Mosaic GPU's layout inference finds a layout for a broadcast's dimension of one, and none for a
    reshape's. Its block spec pulled at the tile, read as `_on_tiles` reads it."""
    shaped = [locality.restored(side, tuple(None if axis is None else PROLOGUE_AXES.index(axis)
                                            for axis in side_axes), *tile.shape)
              for side, side_axes in zip(side_tiles, axes, strict=True)]
    on_tiles = _on_tiles()
    with _unchecked(on_tiles):
        tiled, _, _ = fuser.pull_block_spec(whole, pl.BlockSpec(tile.shape, lambda row, depth: (row, depth)),
                                            grid_len=2)(*(_shaped(each, on_tiles) for each in types))
        return tiled((jnp.int32(0), jnp.int32(0)), (), tile, *shaped)


def _axes(consumer, values, acc) -> tuple | Refusal:
    """The launch axes each captured array follows, one per dimension (None for a dimension of one the tile
    broadcasts: a routing weight's `[rows, 1]`), from its block spec at a probe tile; the refusal where the
    product's own block is not the tile at its place (a transpose), a captured array follows no launch axis
    (a scalar) or its block is not the tile's, or the consumer reads the tile's position."""
    probe = (_probe(acc.shape[0]), _probe(acc.shape[1]))
    pulled = _pulled(consumer, _specs(consumer, values, acc, probe), values, acc)
    if isinstance(pulled, Refusal):
        return pulled
    tiled, (value_specs, acc_spec), _ = pulled
    if not locality.follows(acc_spec, (0, 1), probe):
        return Refusal('product_untiled', "the consumer reads the product at other than its tile")
    axes = _named_axes(jax.tree.leaves(values), jax.tree.leaves(value_specs, is_leaf=_is_spec), probe,
                       acc.shape, AXES, "captured")
    if isinstance(axes, Refusal):
        return axes
    if _reads_position(tiled, value_specs, values, probe, acc.dtype):
        return Refusal('reads_position', "the consumer reads its tile's position")
    return axes


def _pulled(function, specs, *args):
    """`function`'s block specs pulled back from `specs` at `args` (`fuser.pull_block_spec`), or the refusal
    where the fuser has no rule to tile one of its equations (an unsupported primitive, strides), which it
    states by NotImplementedError alone, naming the primitive (its public API has no query): XLA runs it
    whole, reported. Any other error the fuser raises is a fault, and propagates."""
    try:
        return fuser.pull_block_spec(function, specs, grid_len=2)(*args)
    except NotImplementedError as error:
        what = error.args[0] if error.args else "one of its equations"
        return Refusal('untileable', f"the fuser has no rule to tile {what}")


def _specs(consumer, values, acc, block: tuple):
    """One block spec of `block` at the tile's (row, column) for each of the consumer's outputs."""
    spec = pl.BlockSpec(block, lambda row, column: (row, column))
    return jax.tree.map(lambda _: spec, jax.eval_shape(consumer, values, acc))


def _followed(index_map) -> tuple[int | None, ...]:
    """Which launch axis each block index of `index_map` is, read off its program over the two launch
    indices: an index that is a launch index itself names its axis, any other (one computed from them, a
    constant) none. What it gives at one point proves nothing of the map: (row, column) -> (row * row,
    column) gives (1, 2) at (1, 2)."""
    closed = jax.make_jaxpr(index_map)(jnp.int32(0), jnp.int32(0))
    invars = closed.jaxpr.invars
    return tuple(next((axis for axis, var in enumerate(invars) if out is var), None)
                 for out in closed.jaxpr.outvars)


def _block_and_map(spec):
    """A block spec's block and index map; none for a spec that is not a block spec (a scalar's)."""
    if not isinstance(spec, pl.BlockSpec):
        return None, None
    return spec.block_shape, spec.index_map


def _probe(size: int) -> int:
    """A probe block of `size`: a power of two dividing it where one does, so the block spec is exact."""
    for block in (64, 32, 16, 8):
        if size % block == 0 and size > block:
            return block
    return size


def _is_spec(node) -> bool:
    return isinstance(node, pl.BlockSpec)


def _reads_position(tiled, value_specs, values, probe, dtype) -> bool:
    """Whether the tiled consumer's outputs depend on the program ids it is given (an iota, a position
    mask): the template's kernels place ragged tiles where no grid index says. Its product tile is of
    `dtype`, the product's declared one (`product`)."""
    tiles = jax.tree.map(lambda leaf, leaf_spec: jax.ShapeDtypeStruct(leaf_spec.block_shape, leaf.dtype),
                         values, value_specs, is_leaf=_is_spec)
    # Read on tiles, which carry no mesh's types (`_on_tiles`).
    with _unchecked(on_tiles=True):
        return locality.reads_position(locality.tiled_body(tiled, tiles, jax.ShapeDtypeStruct(probe, dtype)))


def _tiled(consumer, treedef, value_types: tuple, kept: tuple, out_treedef, whole: jax.ShapeDtypeStruct, acc,
           *tiles):
    """The consumer on one fp32 accumulator tile of `acc.shape`, rounded first to the product's declared
    dtype (`whole`'s, the product it was traced at), and the captured arrays' tiles beside it, each given
    back the dimensions of one its side dropped (`_expanded`): its block spec pulled at that block of
    `whole`, so the same function serves every kernel tile and XLA's whole array, each read as `_on_tiles`
    reads it."""
    on_tiles = _on_tiles()
    values = jax.tree.unflatten(treedef, [_shaped(t, on_tiles) for t in value_types])
    product = _shaped(whole, on_tiles)
    with _unchecked(on_tiles):
        tiled, _, _ = fuser.pull_block_spec(consumer, _specs(consumer, values, product, acc.shape),
                                            grid_len=2)(values, product)
        sides = jax.tree.unflatten(treedef, _expanded(tiles, value_types, kept))
        outs = tiled((jnp.int32(0), jnp.int32(0)), (), sides, acc.astype(whole.dtype))
    return tuple(jax.tree.leaves(outs)) if out_treedef.num_leaves > 1 else jax.tree.leaves(outs)[0]


def _expanded(tiles: tuple, value_types: tuple, kept: tuple) -> list:
    """Each side's tile (a kernel's, or XLA's whole array) as its captured array is shaped (`value_types`):
    the dimensions of one its side dropped (those not `kept`) given back by a broadcast, for which Mosaic
    GPU's layout inference finds a layout, where a reshape's it does not."""
    def given_back(tile, value, dims):
        shape = tuple(tile.shape[dims.index(dim)] if dim in dims else 1 for dim in range(len(value.shape)))
        return jax.lax.broadcast_in_dim(tile, shape, dims)

    return [tile if len(dims) == len(value.shape) else given_back(tile, value, dims)
            for tile, value, dims in zip(tiles, value_types, kept, strict=True)]


def _on_tiles() -> bool:
    """Whether a stage runs on a kernel's tiles, in a launch's body (`launches.interpreting`), which carry
    no mesh's types: its program pulled and run there with the check of manual axes off (`_unchecked`), a
    recorded cast along them the value as it is (`_evaluated`). Elsewhere it runs on XLA's whole arrays,
    typed as the program made them (a checked manual mesh's, row 9808), each cast bound."""
    return launches.interpreting() is not None


def _shaped(aval, on_tiles: bool):
    """`aval` (a value's type: an aval, or a struct stating its manual axes' type) as a stage is pulled at
    it: its shape and dtype alone on a kernel's tiles (`_on_tiles`), as it is on whole arrays."""
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype) if on_tiles else aval


def _unchecked(on_tiles: bool):
    """No check of manual axes on a kernel's tiles (`_on_tiles`); the context's on whole arrays."""
    return jax_config._check_vma(new_val=False) if on_tiles else contextlib.nullcontext()


def unhooked_facts[Value](bare: Callable[[], Value]) -> Sequence[grouped_matmul.Weighed]:
    """The bare product's call (`bare`, as its unfused path makes it) weighed, its routes no program's: its
    Mosaic binding's tile whatever launch it selects (`grouped_matmul.bare_facts`), what a hooked launch's
    residency is judged against (`hooked_resident`); none where the call's named kernel refuses it unhooked,
    which has no launch to weigh (as `gemm_route._keeps_launch` reads a call a chosen kernel refuses)."""
    try:
        with generation.probing(), grouped_matmul.bare_facts() as found:
            bare()
    except KernelRefused:
        return []
    return found


def hooked_resident(hooked: Sequence[grouped_matmul.Weighed], bare: Sequence[grouped_matmul.Weighed]) -> bool:
    """Whether a product's Mosaic launch with its hooks keeps the residency the same launch takes without
    them, each the last call `grouped_matmul.weighed_facts` collected, `bare` weighed only where
    `hooked`'s is a Mosaic launch (kernel-templates §4: a neighbour joins the kernel where the kernel with
    it still holds its residency and stays spill-free; row 9032): the programs a
    multiprocessor of the tile it derives (`Template.derived`, its plan's: the residency
    `mosaic.Family.kernel` launches at, its registers within the family's budget) at least those of the
    tile it derives for the product unhooked on the same bundle, whatever launch that call selects. A
    hooked launch that derives no tile holds none; any other launch, no product unhooked, or a bare tile on
    another bundle (a quantizing epilogue's tcgen05 where the bare product's few rows take mma.sync, each
    bundle's programs its own) is not judged: the region price decides. On an A100 an epilogue reading
    four float32 arrays of the product's shape derived 64 x 64 at one program a multiprocessor, where the
    product alone takes two."""
    launched = _mosaic_launch(hooked)
    if launched is None:
        return True
    config = launched.mosaic
    if config is None:
        return False
    if not bare:
        return True
    plain = bare[-1].mosaic
    return plain is None or plain.family != config.family or config.programs >= plain.programs


def special_forms(hooked: Sequence[grouped_matmul.Weighed]) -> Mapping | None:
    """The special functions' forms the last launch `grouped_matmul.weighed_facts` collected compiles its
    hooks' in, where it is a Mosaic template's at a tile it derives: its family's (`hook_forms`); None for
    any other launch, or none (one MUFU an element, `operation_work.operation_work`)."""
    launched = _mosaic_launch(hooked)
    if launched is None or launched.mosaic is None or launched.tokens is None:
        return None
    return hook_forms(pricing.family_of(launched.mosaic, launched.tokens, generation.gpu_target()))


def _mosaic_launch(hooked: Sequence[grouped_matmul.Weighed]) -> grouped_matmul.Weighed | None:
    """The last launch `grouped_matmul.weighed_facts` collected where it is a Mosaic template's; None for any
    other launch, or none."""
    return hooked[-1] if hooked and hooked[-1].kernel == 'mosaic' else None
