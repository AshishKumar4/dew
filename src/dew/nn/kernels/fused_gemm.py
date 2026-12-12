"""The grouped GEMM template under `jax.experimental.pallas.fuser`: a call site's consumers of the
product become the template's epilogue, and its left operand's producer the template's prologue.

Inside a function `fuser.fuse` transforms, `fusible_gemm(lhs, rhs, group_sizes)` is `gemm.gemm`'s
fp32 product, and whatever the function computes from it elementwise or by broadcasting (a bias, a scale,
a residual, an activation, the final cast) runs in the kernel's epilogue on each accumulator tile, the
arrays it reads loaded beside the tile:

    @fuser.fuse
    def layer(x, w, group_sizes, bias):
        return (fused.fusible_gemm(x, w, group_sizes) + bias).astype(jnp.bfloat16)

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
from typing import TYPE_CHECKING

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
from dew.algebra import cost as algebra_cost, program as algebra_program
from dew.nn import programs
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import gemm, generation, grouped_matmul, launches, targets, tuning, xla_products
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.selection import Kernel, KernelRefused, Op, Refusal, analysed, select
from dew.nn.kernels.templates import base, cost, emission
from dew.nn.kernels.templates.gemm import pricing, rows_permuted
from dew.nn.kernels.templates.gemm.hooks import (
    StatedEpilogue,
    StatedPrologue,
    consumer_form,
    hook_forms,
    prologue_form,
)
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side
from dew.nn.sharding import computed_from

if TYPE_CHECKING:
    import tokamax


FUSION_ROW = 'ledger 1295'
"""The fusion analysis's limits."""

_MANUAL_CASTS = frozenset({pvary_p, reduced_vary_cast_p})
"""Casts of a value's type along manual mesh axes, which change no value (`_evaluated`)."""


AXES = ('rows', 'columns')
"""The epilogue's launch axes, in a tile's order."""


def fusible_gemm(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array | None = None, *,
                 transpose_rhs: bool = False, interpret_on_cpu: bool = False) -> jax.Array:
    """`gemm.gemm`'s fp32 product of each group's rows of `lhs` and its matrix of `rhs`, its consumers
    fused into the epilogue under `fuser.fuse` (the module's docstring): `product` declared fp32."""
    return product(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, out_dtype=jnp.float32,
                   interpret_on_cpu=interpret_on_cpu)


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
    Grouped calls may also pass `gather` and `scatter` index tables (`gemm.gemm`'s, rows 1376, 5391)."""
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
        values = lhs if gather is None else lhs[gather]
        out = xla_products.placed_ragged_dot(values, matrices, group_sizes, precision=precision,
                                             preferred_element_type=declared[1])
        return gemm.scattered(out, scatter)
    fusible = fuser.fusible(output_fusion_prefix=True)(
        functools.partial(_product, transpose_rhs, interpret_on_cpu, group_sizes is None,
                          gather is not None, scatter is not None, declared))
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
        with (gemm.unbuilt(), generation.routes(alone=True) as routes, _cache.KERNEL_SEEN(None),
              grouped_matmul.weighed()):
            jax.eval_shape(region, *inputs)
    finally:
        _FUSIBLES.reset(token)
    return made, routes


def _fuse(region, inputs):
    fusing = _FUSING.set(True)
    try:
        return fuser.fuse(region)(*inputs)
    finally:
        _FUSING.reset(fusing)


_FUSIBLES: contextvars.ContextVar[list | None] = contextvars.ContextVar('fused_gemm_fusibles', default=None)
"""The fusible products a region makes while `fused` traces it."""

_FUSING: contextvars.ContextVar[bool] = contextvars.ContextVar('fused_gemm_fusing', default=False)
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
            with (generation.routes(alone=True) as found, _cache.KERNEL_SEEN(None), grouped_matmul.weighed(),
                  gemm.unbuilt()):
                jax.eval_shape(functools.partial(_fuse, region), inputs)
    except KernelRefused as refusal:
        return Analysis(None, None, None, refused=str(refusal))
    finally:
        _PRICED.reset(token)

    def last(choice):
        return next((route for route in reversed(found) if route.choice == choice), None)
    seconds = priced(priced_calls[-1], generation.gpu_target()) if priced_calls else (None, None, False)
    return Analysis(last(EPILOGUE.choice), last(PROLOGUE.choice), last('grouped_matmul'), *seconds,
                    resident=priced_calls[-1].resident if priced_calls else True)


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


_PRICED: contextvars.ContextVar[list | None] = contextvars.ContextVar('fused_gemm_priced', default=None)
"""The regions `_product` traces while `analysis` collects them."""


def priced(region: Region, target: targets.GpuTarget) -> tuple[float | None, float | None, bool]:
    """`region`'s seconds on `target`, fused and unfused, from one model (`templates.cost`): the launch's
    seconds as a step's launch is priced (`cost.seconds`: its units overlapped at the whole device's rates,
    its products in their tensor mode, its operands, captured arrays and outputs in device memory, or its
    in-kernel span where longer, and its fixed launch, `GpuTarget.launch_seconds`), with its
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
    fused_seconds = sides + cost.seconds(launch_fused, target)
    if region.permuted_bytes:
        permuted = cost.Work(device_bytes=region.permuted_bytes, kernels=1.0)
        fused_seconds += xla(permuted)
        fused_work = fused_work + permuted
    unfused_seconds = forming + cost.seconds(launch_unfused, target)
    fused_work, unfused_work = fused_work + launch_fused, unfused_work + launch_unfused
    if region.consumers is not None:
        chain = counted(region.consumers) + cost.Work(
            device_bytes=written + region.captured_bytes + region.output_bytes, kernels=1.0)
        unfused_seconds += xla(chain)
        unfused_work += chain
    no_more = fused_work.unpriced_operations <= unfused_work.unpriced_operations
    return fused_seconds, unfused_seconds, fused_seconds < unfused_seconds and no_more


def _written(program: algebra_cost.Seconds, written: float, xla: algebra_cost.Fused) -> float:
    """An XLA program's seconds as the algebra prices it (`algebra.program.priced`) with the `written` bytes
    of the arrays it stores beside its reads, its unreadable terms' seconds (`Seconds.extra`) kept."""
    return xla(program.work + cost.Work(device_bytes=written)) + program.extra


def _indexed_rows(sides: tuple[Side, ...], table: jax.Array) -> tuple[Side, ...]:
    """Each side operand's rows along its `'rows'` axis at `table`'s order (`scatter`), placed as it was
    (`templates.gemm.rows_permuted`)."""
    return tuple(Side(rows_permuted(side.value, table, side.axes.index('rows')), side.axes)
                 if 'rows' in side.axes else side for side in sides)


def _product(transpose_rhs: bool, interpret_on_cpu: bool, dense: bool, has_gather: bool, has_scatter: bool,
             declared: tuple, *fusions):
    """The fusible product: its operands from their fusions, its consumers (`fusions`' last) as the
    template's epilogue where the kernels take them tile by tile, after its product in XLA otherwise,
    reading it as `declared` (its precision and result dtype, `product`)."""
    precision, out_dtype = declared
    *operand_fusions, out_fusion = fusions
    lhs_fusion, *rest_fusions = operand_fusions
    lhs, prologue, formed = _prologue(lhs_fusion, gathered=has_gather)
    rhs, *rest = (fusion() for fusion in rest_fusions)
    it = iter(rest)
    group_sizes = None if dense else next(it)
    gather = next(it) if has_gather else None
    scatter = next(it) if has_scatter else None
    rows_count = lhs.shape[0] if gather is None else gather.shape[0]
    width = rhs.shape[-2] if transpose_rhs else rhs.shape[-1]
    # Typed as the launch's result is (`dew.nn.sharding.computed_from`, row 9808): a consumer reading it
    # beside a value each device holds its own of is traced as the program wrote it.
    # The routing tables too: a table each device holds its own of routes rows that vary with it.
    acc = computed_from(jax.ShapeDtypeStruct((rows_count, width), out_dtype), lhs, rhs, group_sizes, gather,
                        scatter, [side.value for side in prologue.get('prologue', NO_HOOK).sides])
    operand_bytes = float(rows_count * lhs.shape[-1] * lhs.dtype.itemsize + rhs.size * rhs.dtype.itemsize)
    collected = _PRICED.get()

    def bare(**hooks):
        # The product as its unfused path launches it, at its declared result, with `hooks`.
        return gemm.gemm(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, out_dtype=out_dtype,
                         precision=precision, gather=gather, scatter=scatter,
                         interpret_on_cpu=interpret_on_cpu, **hooks)

    def weighed(call):
        # `call()`'s value, whether its launch keeps the residency of the same launch of the bare product
        # (`hooked_resident`) and the forms it compiles its hooks' special functions in
        # (`special_forms`), where `analysis` collects the region.
        with grouped_matmul.weighed() as hooked:
            value = call()
        return value, hooked_resident(hooked, unhooked), special_forms(hooked)

    def unhooked():
        # The bare product's call as its unfused path makes it, weighed and its routes no program's; one the
        # call's named kernel refuses unhooked has no launch to weigh (as `gemm_route._keeps_launch` reads a
        # call a chosen kernel refuses).
        try:
            with generation.routes(alone=True), grouped_matmul.weighed() as found:
                bare()
        except KernelRefused:
            return []
        return found

    def plain():
        # The product with no consumer the launch takes: its prologue alone priced, where it takes one.
        if collected is None or formed is None:
            return bare(**prologue)
        value, resident, forms = weighed(functools.partial(bare, **prologue))
        collected.append(Region(rows_count, lhs.shape[-1], width, jnp.dtype(lhs.dtype),
                                jnp.dtype(out_dtype), precision, operand_bytes, None, 0.0,
                                float(math.prod(acc.shape) * acc.dtype.itemsize), formed, forms=forms,
                                resident=resident))
        return value

    if out_fusion is None:
        return plain()
    consumer, values, prefetch = fuser.get_fusion_values(out_fusion, acc)
    # The program's names lifted first (`_named`): the algebra's rewriting reads a name as an identity.
    named_consumer = consumer
    consumer, names = _named(consumer, values, acc)
    written, consumer, program = _rewritten_consumer(consumer, values, acc)
    leaves, treedef = jax.tree.flatten(values)
    axes = _stage(EPILOGUE, Refusal('scalar_prefetch', "the consumer reads scalar prefetch")
                  if prefetch else _axes(consumer, values, acc))
    if axes is None:
        # A consumer the launch takes not runs after the plain product, XLA's, unpriced, the program's
        # names where it wrote them.
        return _rewritten_consumer(named_consumer, values, acc)[0](values, plain())
    out_leaves, out_treedef = jax.tree.flatten(jax.eval_shape(consumer, values, acc))
    value_types = tuple(jax.typeof(leaf) for leaf in leaves)
    # Its stage and declared derivative, from the consumer's program the algebra pass rewrote
    # (`_rewritten_consumer`), the launch takes as they are (`tuning.prepared_as`), stating what it
    # computes (`hooks.consumer_form`), which a receipt keys the product's cell by.
    # A dimension of one a captured array broadcasts its side drops, its tiles given it back (`_expanded`).
    kept = tuple(tuple(dim for dim, axis in enumerate(leaf_axes) if axis is not None) for leaf_axes in axes)
    epilogue = tuning.prepared_as(StatedEpilogue(_declared(
        functools.partial(_tiled, consumer, treedef, value_types, kept, out_treedef, acc), written, treedef,
        out_treedef, acc, value_types, kept), consumer_form(program, len(leaves))))
    dtypes = tuple(leaf.dtype for leaf in out_leaves)
    several = len(dtypes) > 1
    # Each value the program names (`checkpoint_name`) an output of the launch's, a residual of its
    # derivative under that name (`gemm`'s `named`), the consumer's outputs then the named values (`_named`).
    outputs = len(out_leaves) - len(names)
    sides = tuple(Side(leaf.reshape(tuple(leaf.shape[dim] for dim in dims)),
                       tuple(axis for axis in leaf_axes if axis is not None))
                  for leaf, leaf_axes, dims in zip(leaves, axes, kept, strict=True))
    if scatter is not None:
        # Epilogue runs before scatter: align post-scatter `'rows'` sides to pre-scatter row order.
        sides = _indexed_rows(sides, scatter)

    def hooked():
        return gemm.gemm(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs, epilogue=Hook(epilogue, sides),
                         out_dtype=dtypes[0],
                         out_dtypes=dtypes if several else None, precision=precision,
                         gather=gather, scatter=scatter, interpret_on_cpu=interpret_on_cpu,
                         named=(None,) * outputs + names, **prologue)

    if collected is None:
        consumed = hooked()
    else:
        # A consumer the launch takes as its epilogue is priced (`priced`), its work counted as the launch's
        # body counts it, and its launch's residency weighed against the bare product's.
        consumed, resident, forms = weighed(hooked)
        collected.append(Region(
            rows_count, lhs.shape[-1], width, jnp.dtype(lhs.dtype), jnp.dtype(out_dtype), precision,
            operand_bytes, program,
            float(sum(leaf.size * leaf.dtype.itemsize for leaf in leaves)),
            float(sum(math.prod(out.shape) * out.dtype.itemsize for out in out_leaves)), formed, forms=forms,
            resident=resident, permuted_bytes=0.0 if scatter is None else float(sum(
                2 * side.value.size * side.value.dtype.itemsize + scatter.size * scatter.dtype.itemsize
                for side in sides if 'rows' in side.axes))))
    return jax.tree.unflatten(out_treedef, consumed if several else (consumed,))[0]


@dataclasses.dataclass(frozen=True)
class Tiling:
    """A stage as its selector reads it (`EPILOGUE`, `PROLOGUE`): what its analysis `found` (`_axes`,
    `_split`), a refusal where the kernels cannot take the stage tile by tile."""

    found: tuple | Refusal

    @property
    def refusal(self) -> Refusal | None:
        return self.found if isinstance(self.found, Refusal) else None


def _stage[S: tuple](op: Op[Tiling], found: S | Refusal) -> S | None:
    """The stage its analysis `found`, where `op`'s selector runs it in the kernel; None where it runs in
    XLA's program. The selector decides and reports either way: a refusal is a requirement the fused kernel
    fails, so it selects XLA, or raises where the call names the fused kernel."""
    match found:
        case Refusal():
            select(op, Tiling(found))
            return None
        case _:
            return found if select(op, Tiling(found)).kernel == 'fused' else None


EPILOGUE: Op[Tiling] = Op(Choice.GEMM_EPILOGUE, (
    Kernel('fused', (analysed('tiled', lambda case: case.refusal, FUSION_ROW),)),
    Kernel('xla', (), generic=True)))
"""The epilogue's selector: the consumers in the kernel's epilogue where the analysis takes them tile by
tile (`_axes`), else after the product in XLA."""

PROLOGUE: Op[Tiling] = Op(Choice.GEMM_PROLOGUE, (
    Kernel('fused', (analysed('tiled', lambda case: case.refusal, FUSION_ROW),)),
    Kernel('xla', (), generic=True)))
"""The prologue's selector: the producer's element stage in the kernel's prologue where the analysis
takes it tile by tile (`_split`), else before the product in XLA."""


PROLOGUE_AXES = ('rows', 'depth')
"""The prologue's launch axes, in a tile's order."""


def _prologue(fusion, gathered: bool = False) -> tuple[jax.Array, dict, Formed | None]:
    """The left operand's base array, the template's prologue arguments that give the operand from it (the
    module's docstring) and its producer as priced (`Formed`), or the operand itself, none and None where the
    kernels cannot take its producer, each reported ('gemm_prologue'). A `gathered` product's producer runs
    in XLA, in its tokens' order: its derivative then sums each token's routes' cotangents before the
    producer's, as the program it came from does, where the gathered rows' prologue would pull each route
    back through the producer apart (cotangents of 2**126 and -2**126 at a producer's 4, inf - inf)."""
    producer, values, prefetch = fuser.get_fusion_values(fusion)
    split = (Refusal('scalar_prefetch', "the producer reads scalar prefetch") if prefetch
             else _split(producer, values))
    if gathered and not (isinstance(split, Refusal) and split.code == 'no_producer'):
        split = Refusal('gathered', "a gathered product's producer runs in its tokens' order, its derivative "
                                    "the tokens' routes summed")
    # An operand as given has no producer to fuse, and no stage to choose.
    if isinstance(split, Refusal) and split.code == 'no_producer':
        return fusion(), {}, None
    stage = _stage(PROLOGUE, split)
    if stage is None:
        return fusion(), {}, None
    base, function, sides, axes, derivative, formed = stage
    # Its stage, from the producer's program the algebra pass rewrote (`_split`), the launch takes as it is
    # (`tuning.prepared_as`), stating what it computes (`hooks.prologue_form`), which a receipt keys the
    # product's formed cell by; its derivative the producer's (`_split`'s `derivative`).
    stated = StatedPrologue(function, prologue_form(formed.stage, axes))
    return base, {'prologue': Hook(tuning.prepared_as(stated), tuple(map(Side, sides, axes))),
                  **derivative}, formed


def stated_epilogue(consumer, values: tuple, acc) -> tuple:
    """What `consumer(values, acc)` computes as a fused call states its epilogue (`hooks.consumer_form`): its
    names lifted (`_named`), rewritten and opened (`_rewritten_consumer`), as `_fused` reads a call's, at the
    shapes and dtypes `values` and `acc` give. The one statement a live call's epilogue and a receipt's
    declared one (`grouped_cells.Epilogue`) are both keyed by."""
    named, _ = _named(consumer, values, acc)
    return consumer_form(_rewritten_consumer(named, values, acc)[2], len(jax.tree.leaves(values)))


def stated_prologue(producer, values: tuple) -> tuple:
    """What `producer(values)` computes as a fused call states the prologue it stages (`hooks.prologue_form`):
    its stage as `_split` takes it, as `_prologue` reads a call's, at the shapes and dtypes `values` give
    (traced abstractly, `jax.eval_shape`). The one statement a live call's prologue and a receipt's declared
    one (`grouped_cells.Prologue`) are both keyed by; a producer the kernels stage none of raises."""
    leaves, treedef = jax.tree.flatten(values)
    stated = []

    def staged(*leaves):
        split = _split(producer, jax.tree.unflatten(treedef, list(leaves)))
        if isinstance(split, Refusal):
            raise ValueError(f"{producer} stages no prologue: {split}")
        _, _, _, axes, _, formed = split
        stated.append(prologue_form(formed.stage, axes))

    jax.eval_shape(staged, *leaves)
    return stated[0]


def _rewritten_consumer(consumer, values, acc) -> tuple[Callable, Callable, jax_core.Jaxpr]:
    """The consumer as the algebra pass rewrites it (docs/design/algebra.md §2), traced and rewritten once at
    the whole product `acc` beside its captured `values`, evaluated two ways from that one program: as
    written, each call it makes kept, its declared tangent its derivative (`_declared`), what XLA runs whole
    where the kernels refuse it; and inlined, its calls opened once and run in it (`programs.flattened`: a
    marked span's, Dew's one logistic in a gated product's arithmetic, as a kernel's body lowers a call),
    where the fuser has no rule to tile a call (`_pulled`): the program the analysis tiles (`_axes`) and the
    epilogue runs on each tile (`_tiled`, pulled at the whole product), as the producer's stage is (`_split`).
    That flat program is also the one whose work a launch prices (`Region.consumers`, a fused multiply-add
    across a call one) and whose form its epilogue states (`hooks.consumer_form`), returned third: never
    traced again nor opened twice."""

    closed, shapes = jax.make_jaxpr(algebra.rewritten(consumer), return_shape=True)(values, acc)
    structure = jax.tree.structure(shapes)

    def written(values, acc):
        return jax.tree.unflatten(structure, jax_core.jaxpr_as_fun(closed)(*jax.tree.leaves((values, acc))))

    # Its calls opened once (`programs.flattened`): the program its epilogue evaluates and its launch prices
    # (a second opener of its own walked the same calls again).
    flat = programs.flattened(closed.jaxpr)[0]

    def inlined(values, acc):
        return jax.tree.unflatten(structure, _evaluated(flat, closed.consts, jax.tree.leaves((values, acc))))

    return written, inlined, flat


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


def _named(consumer, values, acc):
    """`consumer` with the values its program names (`checkpoint_name`, a gate's projection before its
    SwiGLU) as outputs after its own, unnamed in it, and their names in order: `consumer(values, acc)` gives
    `(outputs, named)`. A launch's body runs no name (Mosaic's lowering has no rule for one); the launch's
    derivative names its outputs (`gemm`'s `named`), so a remat policy keeping a name keeps that output and
    the reverse pass recomputes no product (row 7131)."""
    closed, shapes = jax.make_jaxpr(consumer, return_shape=True)(values, acc)
    jaxpr = closed.jaxpr
    aliases, eqns, names, kept = {}, [], [], []
    for eqn in jaxpr.eqns:
        invars = [aliases.get(var, var) if isinstance(var, jax_core.Var) else var for var in eqn.invars]
        if eqn.primitive is primitives.name_p:
            aliases[eqn.outvars[0]] = invars[0]
            names.append(eqn.params['name'])
            kept.append(invars[0])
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


def _split(producer, values):
    """`producer(values)`'s kernel stage and what it reads (`_prologue`): the base array, the prologue on its
    tile and the side arrays' tiles, the side arrays, the launch axes each follows, the prologue's derivative
    as `gemm.gemm` takes it, and its pricing; the refusal where the kernels cannot take it.

    The prologue's derivative is the whole producer's, the side arrays it computes (a row's statistics)
    taking none of their own, so every path from an input joins where the producer joins it, at its
    precision, its custom derivatives kept, and none twice: the producer itself as the prologue's meaning
    (`_whole_value`, `gemm.gemm`'s `prologue_meaning`), which the binder differentiates at every order,
    where only whole arrays meet it; where a launch's derivative takes the prologue's on its tiles too (a
    producer of custom derivatives), each order's derivative the meaning's on its tiles (`ProducerTiles`,
    `prologue_tiling`); none where JAX's derivative of the stage is the producer's."""
    leaves, treedef = jax.tree.flatten(values)

    def flat(*leaves):
        return producer(jax.tree.unflatten(treedef, list(leaves)))

    # The producer as the algebra pass rewrites it, before the fuser stages it (docs/design/algebra.md §2).
    source = jax.make_jaxpr(algebra.rewritten(flat))(*leaves)
    closed = jax.make_jaxpr(functools.partial(_inlined, source))(*leaves)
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


def _inlined(closed, *args):
    """`closed` evaluated with every call (`dew.nn.programs.called`: a jitted, checkpointed or
    custom-derivative call, as Dew's own norms are) run in its caller (`dew.nn.programs.flattened`, the one
    opener of calls the region's pricing reads too), so the split sees a norm's statistics however its
    producer wraps them: their values are their bodies'; their derivatives stay the producer's
    (`_whole_value`)."""
    return _evaluated(programs.flattened(closed.jaxpr)[0], closed.consts, args)


def _evaluated(program, consts, args):
    """`program` evaluated over `args` and its constants `consts`, each equation bound as it is but a recorded
    cast along manual axes where nothing checks them; a program whose calls run in it (`_inlined`) reads
    each through."""
    env = dict(zip(program.invars, args, strict=True)) | dict(zip(program.constvars, consts, strict=True))

    def read(var):
        return var.val if isinstance(var, jax_core.Literal) else env[var]

    for eqn in program.eqns:
        invals = [read(var) for var in eqn.invars]
        if eqn.primitive in _MANUAL_CASTS and not jax_config._check_vma.value:
            # A recorded cast of a value's type along manual axes, where nothing checks them (a kernel's
            # tile, `_tiled`, which carries no mesh's types and binds no manual axis): the value as it is.
            outvals = invals
        else:
            outvals = eqn.primitive.bind(*invals, **eqn.params)
            outvals = outvals if eqn.primitive.multiple_results else [outvals]
        env.update(zip(eqn.outvars, outvals, strict=True))
    return [read(var) for var in program.outvars]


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
    if not _is_tile(specs[0], probe):
        return Refusal('base_untiled', "the producer reads its base at other than the tile")
    axes = []
    for array, side_spec in zip(arrays[1:], specs[1:], strict=True):
        block_shape, index_map = _block_and_map(side_spec)
        if block_shape is None or index_map is None:
            return Refusal('value_unblocked', f"a {array.shape} side array has no block")
        named = []
        for block, axis, size in zip(block_shape, _followed(index_map), array.shape, strict=True):
            if axis is not None and block == probe[axis] and size == shape[axis]:
                named.append(PROLOGUE_AXES[axis])
            elif size == 1 and block == 1:
                named.append(None)
            else:
                return Refusal(
                    'value_off_axes', f"a {array.shape} side array follows no launch axis tile by tile")
        if all(axis is None for axis in named):
            return Refusal('value_off_axes', f"a {array.shape} side array follows no launch axis")
        axes.append(tuple(named))
    blocks = [jax.ShapeDtypeStruct(block.block_shape, array.dtype)
              for block, array in zip(specs, arrays, strict=True)]
    ids = (jnp.int32(0), jnp.int32(0))
    # Read on tiles, which carry no mesh's types (`_on_tiles`).
    with _unchecked(on_tiles=True):
        closed = jax.make_jaxpr(lambda ids, *blocks: tiled(ids, (), *blocks))(ids, *blocks)
    if any(var in programs.read_by(closed.jaxpr, closed.jaxpr.outvars) for var in closed.jaxpr.invars[:2]):
        return Refusal('reads_position', "the producer reads its tile's position")
    return tuple(axes)


def _prologue_tile(whole, types: tuple, axes: tuple, tile, *side_tiles):
    """The producer's kernel stage on one loaded tile of its base and its side arrays' tiles beside it,
    each side tile given back the dimensions of one the template squeezed (`_split`), by a broadcast:
    Mosaic GPU's layout inference finds a layout for a broadcast's dimension of one, and none for a
    reshape's. Its block spec pulled at the tile, read as `_on_tiles` reads it."""
    shaped = [jax.lax.broadcast_in_dim(
        side, tuple(1 if axis is None else tile.shape[PROLOGUE_AXES.index(axis)] for axis in side_axes),
        tuple(index for index, axis in enumerate(side_axes) if axis is not None))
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
    if not _is_tile(acc_spec, probe):
        return Refusal('product_untiled',
                                  "the consumer reads the product at other than its tile")
    axes = []
    specs = jax.tree.leaves(value_specs, is_leaf=_is_spec)
    for leaf, leaf_spec in zip(jax.tree.leaves(values), specs, strict=True):
        block_shape, index_map = _block_and_map(leaf_spec)
        if block_shape is None or index_map is None:
            return Refusal('value_unblocked', f"a captured {leaf.shape} array has no block")
        named = []
        for block, axis, size in zip(block_shape, _followed(index_map), leaf.shape, strict=True):
            if axis is not None and block == probe[axis] and size == acc.shape[axis]:
                named.append(AXES[axis])
            elif size == 1 and block == 1:
                named.append(None)
            else:
                return Refusal(
                    'value_off_axes', f"a captured {leaf.shape} array follows no launch axis tile by tile")
        if all(axis is None for axis in named):
            return Refusal('value_off_axes', f"a captured {leaf.shape} array follows no launch axis")
        axes.append(tuple(named))
    if _reads_position(tiled, value_specs, values, probe, acc.dtype):
        return Refusal('reads_position', "the consumer reads its tile's position")
    return tuple(axes)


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


def _is_tile(spec, probe: tuple) -> bool:
    """Whether `spec` is the probe tile at its own place: a block of `probe` at (row, column), its index map
    the identity (`_followed`)."""
    block_shape, index_map = _block_and_map(spec)
    return (block_shape is not None and index_map is not None and tuple(block_shape) == probe
            and _followed(index_map) == (0, 1))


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
    tile = jax.ShapeDtypeStruct(probe, dtype)
    # Read on tiles, which carry no mesh's types (`_on_tiles`).
    with _unchecked(on_tiles=True):
        closed = jax.make_jaxpr(lambda ids, tiles, tile: tiled(ids, (), tiles, tile))(
            (jnp.int32(0), jnp.int32(0)), tiles, tile)
    needed = programs.read_by(closed.jaxpr, closed.jaxpr.outvars)
    return any(var in needed for var in closed.jaxpr.invars[:2])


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


def hooked_resident(hooked: Sequence[tuple[base.Call, str]],
                    unhooked: Callable[[], Sequence[tuple[base.Call, str]]]) -> bool:
    """Whether a product's Mosaic launch with its hooks keeps the residency the same launch takes without
    them, each the last call `grouped_matmul.weighed` collected, `unhooked`'s weighed only where
    `hooked`'s is a Mosaic launch (kernel-templates §4: a neighbour joins the kernel where the kernel with
    it still holds its residency and stays spill-free; row 9032): the programs a
    multiprocessor of the tile it derives (`Template.derived`, its plan's: the residency
    `mosaic.Family.kernel` launches at, its registers within the family's budget) at least those of the
    tile it derives for the product unhooked, whatever launch that call selects. A hooked launch that
    derives no tile holds none; any other launch, or no product unhooked, is not judged. On an A100 an
    epilogue reading four float32 arrays of the product's shape derived 64 x 64 at one program a
    multiprocessor, where the product alone takes two (FS-HOOKED-RES)."""
    launched = _mosaic_launch(hooked)
    if launched is None:
        return True
    kernel, template, ba = launched
    target = generation.gpu_target()
    config = template.derived(ba, target)
    if config is None:
        return False
    bare = unhooked()
    if not bare:
        return True
    plain_template, plain_ba = bare[-1][0].bound[kernel]
    plain = plain_template.derived(plain_ba, target)
    return plain is None or config.programs >= plain.programs


def special_forms(hooked: Sequence[tuple[base.Call, str]]) -> Mapping | None:
    """The special functions' forms the last launch `grouped_matmul.weighed` collected compiles its hooks'
    in, where it is a Mosaic template's at a tile it derives: its family's (`hook_forms`); None for any
    other launch, or none (one MUFU an element, `operation_work.operation_work`)."""

    launched = _mosaic_launch(hooked)
    if launched is None:
        return None
    _, template, ba = launched
    target = generation.gpu_target()
    config = template.derived(ba, target)
    if config is None:
        return None
    return hook_forms(pricing.family_of(config, ba.arguments['tokens'].dtype, target))


def _mosaic_launch(hooked: Sequence[tuple[base.Call, str]]
                   ) -> "tuple[str, base.Template, tokamax.BoundArguments] | None":
    """The last launch `grouped_matmul.weighed` collected where it is a Mosaic template's: its kernel's
    name, its template and its call's bindings; None for any other launch, or none."""
    if not hooked:
        return None
    call, kernel = hooked[-1]
    if kernel != 'mosaic' or kernel not in call.bound:
        return None
    template, ba = call.bound[kernel]
    return kernel, template, ba
