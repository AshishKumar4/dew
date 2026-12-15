"""Fusion search (docs/design/algebra.md §2 "Fusion"): a program's products fused with their elementwise
producers and consumers into the GEMM template's prologue and epilogue, where the template takes them and
fusing is the cheaper.

The compile-time pass (`program._rewritten`) hands each body here after its algebra: the compile point at
which a plain JAX program gets the template (row 3450). Each matrix product of the body the template takes
(`Form`: a `dot_general` of rows, x @ W, dy @ Wᵀ or a kernel gradient's xᵀ @ dy; a `ragged_dot_general`
of each group's rows, an MoE's; floating operands, no batch) and the elementwise equations that follow it,
up to the first equation outside them that reads one of their values, with the broadcasts only they read of
their captured operands (a bias's), are one region (`_regions`), a product alone among them: its inputs the
values it reads from before it, its outputs the values read after it. A product of rows held in several axes
(a model's `[batch, sequence, features]` projection, as Dew's layers trace them) is the template's over its
rows flattened, its region replayed so by one layout plan (`_Laid`): its stages fuse as a matrix's do, so a
cast after it is the launch's epilogue, not a float32 output XLA then converts (its kernel gradient alone,
whose rows are contracted). A product whose left operand is its rows (x @ W, dy @ Wᵀ, a group's
rows) takes as its prologue the elementwise equations of the operand's shape that make it, back to a value
of another shape or another kind (an RMSNorm's row statistic, a reduction, stays outside, a captured input;
its normalization, x · inv · scale and its cast, the prologue), with the broadcasts only they read: replayed
in the region, and removed from the program where nothing else reads them (q, k and v projections of one
normalized row each replay it, and the row it made then goes unread). A region is substituted where its
launch is the template's, its selector's choice (`grouped_matmul.DECLARED`, or a call's,
`generation.chosen`), and where it has an epilogue, where the template takes it and its price says fused
wins (`_takes`): its equations replaced by one nested program of its replay (`_replayed`, written where its
first reader stood, `_spliced`). Only regions with a prologue or epilogue to fuse go through
`fused_gemm.fused`, with their product lowered as `fused_gemm.product`; bare products (`gemm.gemm`) and
kernel gradients (`gemm.gemm_t`, with any consumers after them in XLA) call their replay directly (`_fusing`)
and skip `fused_gemm.fused`. Every other region, and every body with none, is kept as traced: the body
itself, so an unchanged body keeps its identity (`program._within`'s). A region's decision is held by its
structure and the context it was weighed in (`_decided`), so every layer of a stack, and every retrace,
weighs it once.
A softmax attention, RMSNorm or SwiGLU is written as Dew's call where the e-graph proves the region computes
it and a kernel of Dew's takes it (`recognize`), through the same splice (`_spliced`): attention first, so a
product inside it is none of the products' regions, the norms after the products, so an epilogue's norm is
the product's.

A region's written program is Dew's call traced over the region's inputs' types (`_traced`): a program the
step's own trace does not hold (the template's launch, Dew's attention or norm), which only a trace of that
call makes. It is traced once a process for the region's identity (`Written.key`: its structure, the values
of the constants its call reads, and which call writes it) in the context a kernel is chosen in
(`choice_context`: the derivation's context and `options.trace_context`, with per-launch refusals
validated through `_cache.holding`), and written
relowerings, its planner's candidates and every layer of a stack share one trace, which reports its kernels'
routes and launches where each program is written as it did when it traced.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import functools
import itertools
import math
import weakref
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, TypeGuard

import jax
import jax.numpy as jnp
from jax._src import core as jax_core
from jax._src.interpreters import partial_eval
from jax._src.named_sharding import UNSPECIFIED
from jax.core import ShapedArray
from jax.extend import core as jcore

from dew import _cache
from dew._facts import Held
from dew.algebra import forms
from dew.nn import derivative_kinds
from dew.nn.kernels import generation
from dew.nn.nested import nested
from dew.nn.programs import (
    RaggedLayout,
    bound,
    called,
    canonical_precision,
    dot_arithmetic,
    dtype_of,
    entrywise,
    inlined,
    interpreted,
    own_preset,
    ragged_layout,
    shape_of,
    with_bodies,
    with_equations,
)

if TYPE_CHECKING:
    from dew.algebra import terms
    from dew.nn.kernels import fused_gemm, tuning

CAPTURED = (jax.lax.broadcast_in_dim_p, jax.lax.reshape_p)
"""The layout equations a region takes of a captured operand only it reads (a bias broadcast over rows), so
the epilogue captures the operand itself."""

DECISIONS_HELD = 256
"""How many regions' decisions are held (`_decided`), and their written programs (`_traced`), the least
recently weighed dropped past them: a model's distinct projections, each shape once."""


class Region(NamedTuple):
    """A product, the elementwise equations making its rows (its prologue) and its elementwise consumers in
    a body (`_regions`): the places of the equations the fused region replaces (`places`, in the body's
    order: its prologue's equations nothing outside it reads, the product, its consumers), those of its
    prologue (`prologue`, each replayed in the region, the ones something else reads kept in the program
    too), the values they read from before them (`inputs`), the values read after them (`outputs`), and
    the place of the first equation after them that reads one (where the fused region is written), together
    with the product equation's place (`product`) and template form (`form`), and its layout plan where its
    product holds its rows in several axes (`laid`, `_planned`), the one its weighing, replay and writing
    read."""

    places: tuple[int, ...]
    inputs: tuple[jcore.Var, ...]
    outputs: tuple[jcore.Var, ...]
    at: int
    product: int
    form: Form
    prologue: tuple[int, ...] = ()
    laid: _Laid | None = None
    narrowed: _Narrowing | None = None
    """Where its epilogue ends in a sum over runs of its columns (`_narrowed`): the plan of its narrowed
    read (`wide.Narrowed`), its matrix's runs side by side; None for any other region."""

    @property
    def replayed(self) -> tuple[int, ...]:
        """The places the fused region computes, in the body's order: its prologue's, a narrowed read's sides'
        layouts (`_Narrowing.laid`) and its own."""
        laid = () if self.narrowed is None else self.narrowed.laid
        return tuple(sorted({*self.prologue, *laid, *self.places}))


def fused_program(jaxpr: jcore.Jaxpr, *, _base: tuple[Hashable, Hashable] | None = None) -> jcore.Jaxpr:
    """`jaxpr` with each attention and recurrence region a kernel of Dew's takes written as Dew's call,
    each product region the template takes fused (the module's account), and each RMSNorm and SwiGLU region
    the fused norms take written as Dew's, every call by `recognize`; `jaxpr` itself where none is."""
    from dew.algebra import leaves, recognize
    from dew.nn.kernels import launches

    # A body binding no product and no family's anchor at any depth holds no region of either, neither
    # weighed nor recognized (row 15691: the pass visits every nested body); its leaves' maps alone, launched
    # where Pallas Triton lowers (`leaves.leaf_maps`).
    # Never within a launch's own body (`launches.interpreting`): a leaf map's transform, its tiles one
    # leaf's, is no update of leaves, and a launch inside it maps no shards.
    mapped = generation.triton_runs() and launches.interpreting() is None
    if not recognize.binds_any(jaxpr, (*PRODUCTS, *recognize.ANCHORS)):
        maps = leaves.leaf_maps(Index(jaxpr), set()) if mapped else []
        return _spliced(jaxpr, maps, _base=choice_context(_base)) if maps else jaxpr
    base = choice_context(_base)
    index = Index(jaxpr)
    eligible_products, front = eligible(index, _base=base)
    held = {place for region in front for place in region.places}
    products = []
    for found in eligible_products:
        if (selection := _taken(index, found, base, report=True)) is not None:
            region, decision = selection
            held.update(region.replayed)
            products.append(_written_product(index, region, decision))
    # A norm taken by a product cannot also be written as a separate launch.
    norms = recognize.recognized(jaxpr, index, recognize.NORMS, frozenset(held), _base=base)
    held.update(place for region in norms for place in region.places)
    # The products left to XLA, each as JAX's own dot writes it best (`_xla_dots`).
    dots = _xla_dots(index, held) if launches.interpreting() is None else []
    held.update(place for region in dots for place in region.places)
    # The entrywise maps alike over leaves of their own shapes (an optimizer's update of each parameter),
    # one launch over them all (`leaves.leaf_maps`).
    maps = leaves.leaf_maps(index, held) if mapped else []
    return _spliced(jaxpr, [*front, *norms, *products, *dots, *maps], _base=base)


def _xla_dots(index: Index, held: set[int]) -> list[Written]:
    """The products of `index`'s body no region of which the pass takes (`held` none of them), each with
    what reads its result alone written into JAX's own dot (the custom-call boundaries' proposal: XLA folds
    neither into a cuBLAS call, each a kernel of its own and a round trip through memory): a sum over its
    batch dimensions, those dimensions contracted in the dot instead (`_batch_summed`: a transposed batched
    dot's weight gradients), where the run's forms are the fast ones (`setting.accurate`: a reordering of the
    sums, which the accurate forms keep as written); and a narrowing convert of its float32 sums of 16-bit
    operands, the dot storing that dtype from its own preset's float32 sums, rounded once as the convert
    rounded them (`_narrowed_dot`), where the program lowers as rewritten (`LOWERED_AS_REWRITTEN`: a JVP
    past it gives each of its tangent's products the narrow type, rounding each before their sum where the
    program as written rounds their sum once). Each only where the value it absorbs has no other reader; the
    sums' order within float32 changes (check 1, not bit for bit)."""
    from dew.algebra import setting

    reorders, narrows = not setting.accurate(), LOWERED_AS_REWRITTEN.get()
    jaxpr, written = index.jaxpr, []
    for place, equation in enumerate(jaxpr.eqns):
        if place in held or equation.primitive is not jax.lax.dot_general_p:
            continue
        params, places, made = dict(equation.params), [place], equation.outvars[0]
        if reorders and (summing := _sole_reader(index, made, held)) is not None and (
                summed := _batch_summed(params, jaxpr.eqns[summing])) is not None:
            params, made = summed, jaxpr.eqns[summing].outvars[0]
            places.append(summing)
        if narrows and (converting := _sole_reader(index, made, held)) is not None and (
                narrowed := _narrowed_dot(params, equation.invars, jaxpr.eqns[converting])) is not None:
            params, made = narrowed, jaxpr.eqns[converting].outvars[0]
            places.append(converting)
        if len(places) == 1:
            continue
        inputs = tuple(var for var in equation.invars if isinstance(var, jcore.Var))
        if len(inputs) != len(equation.invars):
            continue
        written.append(Written(tuple(places), inputs, (made,), place, functools.partial(_dotted, params),
                               ("xla dot", index.structure(inputs, tuple(places), (made,)))))
    return written


def _dotted(params: Mapping, lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    """JAX's dot of `lhs` and `rhs` under the dot equation's `params` (`_xla_dots`)."""
    return jax.lax.dot_general_p.bind(lhs, rhs, **params)


def _sole_reader(index: Index, var: jcore.Var, held: set[int]) -> int | None:
    """The one equation of `index`'s body reading `var`, none held, where its body returns it not."""
    readers = index.readers.get(var, set())
    if var in index.escaping or len(readers) != 1:
        return None
    (place,) = readers
    return None if place in held else place


def _batch_summed(params: dict, summing: jcore.JaxprEqn) -> dict | None:
    """A dot's `params` with the batch dimensions `summing` sums its result over contracted instead, where it
    is a plain sum of the dot's own dtype over batch dimensions alone (its result's leading ones) and the
    dot places its result by none (`out_sharding`); None otherwise. The dot lands its sums where the sum
    placed them (`sharding.explicit_placement`): batch dimensions Explicit axes split on both operands,
    contracted, are a split contraction whose result's placement JAX asks to be told."""
    from dew.nn.sharding import explicit_placement

    if summing.primitive is not jax.lax.reduce_sum_p:
        return None
    (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = params["dimension_numbers"]
    axes = tuple(summing.params["axes"])
    if (not axes or max(axes) >= len(lhs_batch)
            or params.get("out_sharding") is not None
            or summing.params.get("out_sharding") is not None
            or dtype_of(summing.invars[0]) != dtype_of(summing.outvars[0])):
        return None
    kept = [at for at in range(len(lhs_batch)) if at not in axes]
    return {**params, "dimension_numbers": (
        (tuple(lhs_contract) + tuple(lhs_batch[at] for at in axes),
         tuple(rhs_contract) + tuple(rhs_batch[at] for at in axes)),
        (tuple(lhs_batch[at] for at in kept), tuple(rhs_batch[at] for at in kept))),
        "out_sharding": explicit_placement(summing.outvars[0].aval)}


def _narrowed_dot(params: dict, operands: Sequence, converting: jcore.JaxprEqn) -> dict | None:
    """A dot's `params` storing its result in the dtype `converting` narrows its float32 sums to, where that
    is the dtype of both its 16-bit float operands, the dot sums them exactly in float32 (`_sums_once`) and
    the platform runs their own preset (`programs.own_preset`) storing it; None otherwise."""
    if converting.primitive is not jax.lax.convert_element_type_p:
        return None
    narrow = jnp.dtype(converting.params["new_dtype"])
    own = own_preset(narrow)
    if (own is None or converting.params.get("weak_type") or converting.params.get("sharding") is not None
            or {dtype_of(operand) for operand in operands} != {narrow}
            or jnp.dtype(params.get("preferred_element_type") or narrow) != jnp.float32
            or not _sums_once(params.get("precision"), narrow) or not _own_runs(narrow)):
        return None
    return {**params, "precision": own, "preferred_element_type": narrow}


def _sums_once(precision, dtype) -> bool:
    """Whether a dot of two `dtype` operands under `precision` is their float32 sums: no mode named (the
    backend's float32 sums of 16-bit operands, `programs.dot_arithmetic`), or the dtype's own preset."""
    return (dot_arithmetic(precision, dtype, dtype) is None
            or canonical_precision(precision) == own_preset(dtype))


def _own_runs(dtype) -> bool:
    """Whether the platform a call is placed on runs a 16-bit dtype's own preset (`programs.own_preset`):
    bfloat16's where its dot runs (`generation.bf16_dot_runs`), float16's on a GPU alone."""
    if jnp.dtype(dtype) == jnp.bfloat16:
        return generation.bf16_dot_runs()
    return generation.placed_platform() == 'gpu'


def _written_product(index: Index, region: Region, decision: RegionDecision) -> Written:
    """A bare product can run the launch selected while pricing it; a region taken past its launch's measured
    cell (`RegionDecision.candidate`, `_takes`) runs the launch's preferred kernel, named for its call."""
    from dew.nn.kernels import fused_gemm

    launch = None
    if _is_direct(region) and not region.form.transpose_lhs and decision.analysis is not None:
        launch = decision.analysis.launch
    call = _fusing(index.jaxpr, region, fused_gemm, launch)
    if decision.candidate is not None and decision.analysis is not None:
        call = _named_launch(call, decision.analysis.launch)
    return Written(region.places, region.inputs, region.outputs, region.at, call,
                   ("product", index.structure(region.inputs, region.replayed, region.outputs)))


def _named_launch(call: Callable, launch) -> Callable:
    """`call` with its product's launch the kernel `launch` (a `generation.Route`) prefers, named as an A/B's
    arm names it (`generation.chosen`), where a measured cell gave it XLA's."""
    def named(*inputs):
        with generation.chosen(**{str(launch.choice): launch.preferred}):
            return call(*inputs)

    return named


def opened_launches(jaxpr: jcore.Jaxpr, *, _base: tuple[Hashable, Hashable] | None = None) -> jcore.Jaxpr:
    """`jaxpr` with each bound launch and each Algebra span a product region the pass takes reaches across
    opened in place (`_opened_where_fused`), before the pass rewrites its bodies (`program._rewritten`),
    which would leave its span declaring its statement no more; `jaxpr` itself where it holds neither a
    product nor a span."""
    from dew.algebra import recognize

    if not recognize.binds_any(jaxpr, (*PRODUCTS, derivative_kinds.marked_call_p)):
        return jaxpr
    return _opened_where_fused(jaxpr, choice_context(_base))


def _opened_where_fused(jaxpr: jcore.Jaxpr, base: tuple[Hashable, Hashable]) -> jcore.Jaxpr:
    """`jaxpr` with each bound launch read as its statement states it (`_launched_meaning`: a projection's
    product, a norm's arithmetic, a launch's reverse mode), each call of an epilogue's value laid out to its
    shape (`_laid_call`) and each Algebra span (`program.opening`) opened in place where a product region
    the pass takes and its splice writes (`_writes`, of the trace the splice then takes, reporting nothing:
    the splice reports what it writes) reaches across it (`_joined`), and as written elsewhere: a launch's
    elementwise part then a product's prologue and its row statistic outside it, as a plain norm's
    (`_prologue`), or its product's epilogue the equations after it, its derivatives JAX's of the meaning it
    ran, which the launch's were. Opened, a launch's products read their rows as the program holds them and
    the barriers of its reverse mode keep their consumers' values (`_canonical`). A launch no written region
    reaches across keeps its own rule, its kernels, its recomputation and its weight gradient's order."""
    from dew.algebra.program import opening

    epilogued = _epilogued(jaxpr)
    meanings: dict[int, tuple[jcore.Jaxpr, list]] = {}
    launches = set()
    for place, equation in enumerate(jaxpr.eqns):
        if (meaning := _launched_meaning(equation)) is not None:
            launches.add(place)
        elif (body := opening(equation)) is not None:
            meaning = body, list(equation.invars)
        else:
            meaning = _laid_call(equation, epilogued)
        if meaning is not None:
            meanings[place] = meaning
    if not meanings:
        return jaxpr
    trial, owned = _canonical(*_opened(jaxpr, meanings), launches)
    if not any(product_form(equation) for equation in trial.eqns):
        return jaxpr
    index = Index(trial)
    products, _ = eligible(index, _base=base)
    opened = set().union(*owned.values())
    written = []
    for product in products:
        # Dropping stages cannot introduce a use of an opened launch. Trace only
        # replacements that can affect whether this trial changes the program.
        if opened.isdisjoint(product.replayed):
            continue
        # A question, on a trial program the final regions are formed apart from: its launches certify
        # nothing (`_cache.trial`), the final splice tracing its own (`_spliced`).
        with _cache.trial():
            selection = _taken(index, product, base)
            if selection is None or opened.isdisjoint(selection[0].replayed):
                continue
            if _writes(region := _written_product(index, *selection), _held_trace(region, base)):
                written.append(frozenset(selection[0].replayed))
    kept = {place: meanings[place] for place, laid in owned.items()
            if _joined(trial, laid, written, launch=place in launches)}
    if len(kept) == len(meanings):
        return trial
    return _canonical(*_opened(jaxpr, kept), launches)[0] if kept else jaxpr


def _joined(program: jcore.Jaxpr, laid: frozenset[int], written: Sequence[frozenset[int]], *,
            launch: bool) -> bool:
    """Whether a call opened at the places `laid` of `program` stays open (`_opened_where_fused`): a call
    (a laid one's, an Algebra span's) where a written region replays any of it; a launch where its every
    product is written in a region, at least one region reaches past it into the program around it (a
    neighbour joins the launch: written alone, its products would only be launched again), and, holding a
    product, it holds nothing else but what a region takes or XLA fuses for free (`_free`: no gather,
    scatter or reduction its launch read in place, which opened would run apart)."""
    replays = [region for region in written if not region.isdisjoint(laid)]
    if not launch:
        return bool(replays)
    shaped = {place: form for place in laid if (form := product_form(program.eqns[place])) is not None}
    # One product a value reads, beside kernel gradients (a projection's reverse: its rows' cotangent and its
    # matrix's gradient); a launch of several (a pair's, products side by side or chained) runs as one
    # launch its regions would split.
    if sum(not form.transpose_lhs for form in shaped.values()) > 1:
        return False
    products = set(shaped)
    if products and not all(_free(program.eqns[place]) for place in laid - products):
        return False
    return (all(any(place in region for region in replays) for place in products)
            and any(not region <= laid for region in replays))


_FREE = (jax.lax.reshape_p, jax.lax.broadcast_in_dim_p, jax.lax.squeeze_p, jax.lax.transpose_p,
         jax.lax.optimization_barrier_p, jax.lax.copy_p)
"""The layouts and barriers an opened launch may hold beside its products (`_joined`): XLA lays a reshape, a
broadcast, a copy and a transpose (a kernel gradient's, which a product's dimension numbers take) into their
neighbours, and a barrier orders no work of its own."""


def _free(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation`, beside an opened launch's products, costs nothing a launch saved: an entrywise
    operation (a cast among them), a layout or barrier of `_FREE`, or a sum over axes of one entry (a
    broadcast's transpose, a reshape in effect)."""
    if equation.primitive is jax.lax.reduce_sum_p:
        return all(shape_of(equation.invars[0])[axis] == 1 for axis in equation.params["axes"])
    return entrywise(equation.primitive) or equation.primitive in _FREE


def _launched_meaning(equation: jcore.JaxprEqn
                      ) -> tuple[jcore.Jaxpr, list[jcore.Var | jcore.Literal]] | None:
    """A bound launch read as its statement states it (`derivatives.bind`'s `Realization.launch`: its value,
    its forward and its pullback each a `KernelGlue` span declared with a statement, `derivatives._launched`),
    whatever kernel its body runs: the declared span's statement traced at its operands (`_stated_program`),
    its jits and checkpoints unwrapped (`_unwrapped`), its results the launch's that survive the pass's
    pruning (`_declared_launch`), and the span's operands as the launch reads them; None for any other
    equation, for a span its statement no longer states (`_stated_program`), and for a forward whose saved
    values the launch's results hold (a step's forward, whose pullback reads them): its statement states
    its value alone."""
    found = _declared_launch(equation)
    if found is None:
        return None
    span, operands, outputs = found
    stated = _stated_program(span)
    if stated is None:
        return None
    program, places = stated
    if any(places[index] >= len(program.outvars) for index in outputs):
        return None
    program = with_equations(program, list(program.eqns),
                             outvars=[program.outvars[places[index]] for index in outputs])
    # What the launch's results read alone: a reverse mode's trace holds the forward it linearized.
    read, _ = partial_eval.dce_jaxpr(program, used_outputs=True, instantiate=True)
    return _unwrapped(with_equations(program, list(read.eqns))), operands


_STATED: weakref.WeakKeyDictionary[jcore.Jaxpr, dict[tuple, jcore.Jaxpr | None]] = (
    weakref.WeakKeyDictionary())
"""Each declared span's statement traced at its operands' types (`_traced_statement`), by the span's body:
every layer's launch of one body and types traces it once."""


def _stated_program(span: jcore.JaxprEqn) -> tuple[jcore.Jaxpr, Sequence[int]] | None:
    """The program a declared span's statement states at its operands (`KernelGlue.declared`, called over its
    arrays by its `layout`), traced as XLA's arithmetic, every kernel choice within it its op's generic
    program (`generation.drawing`), and the place among its results of each of the span's
    (`KernelGlue.kept`); None where the span's operands are no longer those it was declared over (a
    transformed span's: batched, pruned, linearized), where the statement makes other types than the span
    (beyond its results, a forward's saved values follow its value), or where it holds constants of its
    own."""
    kind = span.params["kind"]
    if (kind.layout is None or kind.declared is None or kind.declared.meaning is None
            or len(kind.operands) != len(span.invars) or not all(map(_variable, span.invars))
            or not all(map(jax_core.typematch, (forms.aval(var) for var in span.invars), kind.operands))):
        return None
    held = _STATED.setdefault(span.params["call_jaxpr"].jaxpr, {})
    key = tuple(forms.aval(var) for var in span.invars)
    if key not in held:
        held[key] = _traced_statement(span)
    program = held[key]
    places = range(len(span.outvars)) if kind.kept is None else kind.kept
    if program is None or len(places) != len(span.outvars) or not all(
            jax_core.typematch(program.outvars[place].aval, own.aval)
            for place, own in zip(places, span.outvars, strict=True) if place < len(program.outvars)):
        return None
    return program, places


def _traced_statement(span: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """`_stated_program`'s trace of `span`'s statement at its operands' types, None where it holds constants
    of its own."""
    kind = span.params["kind"]
    variables = [var for var in span.invars if _variable(var)]
    with forms.meshed(variables), generation.drawing():
        closed = jax.make_jaxpr(lambda *arrays: kind.layout(kind.declared.meaning, *arrays))(
            *_shapes(variables, placed=forms.mesh_named(variables) is not None))
    return None if closed.consts else closed.jaxpr


def _epilogued(jaxpr: jcore.Jaxpr) -> set[jcore.Var]:
    """The values of `jaxpr` a product makes and those its entrywise equations make of them, in order: the
    values an epilogue may read (`_laid_call`)."""
    found: set[jcore.Var] = set()
    for equation in jaxpr.eqns:
        if product_form(equation) is not None or (entrywise(equation.primitive) and any(
                not isinstance(var, jcore.Literal) and var in found for var in equation.invars)):
            found.update(equation.outvars)
    return found


def _laid_call(equation: jcore.JaxprEqn, epilogued: set[jcore.Var]
               ) -> tuple[jcore.Jaxpr, list[jcore.Var | jcore.Literal]] | None:
    """A plain call (`_called_body`'s jit) of an epilogue's value (`_epilogued`) whose body is entrywise but
    for values it lays out to their shape (`jnp.where`'s: its fill and its mask broadcast to the values'
    shape before its select), which a region cannot take whole (`_entrywise_called`): its body and operands,
    opened where a region the pass takes replays it (`_opened_where_fused`), each broadcast then a captured
    layout of the region (`CAPTURED`), as a bias's; None for any other equation."""
    if (equation.primitive is not jcore.primitives.jit_p
            or not any(not isinstance(var, jcore.Literal) and var in epilogued for var in equation.invars)):
        return None
    body = plain_call(equation)
    if body is None:
        return None
    laid = False
    for inner in body.eqns:
        if inner.primitive is jax.lax.broadcast_in_dim_p:
            laid = True
        elif not (entrywise(inner.primitive) and not inner.effects):
            return None
    return (body, list(equation.invars)) if laid else None


_WRAPPING = frozenset({"pjit", "jit", "closed_call", "core_call", "remat2", "checkpoint"})
"""The calls an opened meaning's program runs as its own equations (`_unwrapped`): a jit's, an evaluated
jaxpr's, a checkpoint's, whose body's elementwise part a product's prologue then reads; a custom derivative
and a marked span keep their rules."""


def _unwrapped(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """`jaxpr` with each call of `_WRAPPING` run in place as its body's equations (`_opened`), at any
    depth."""
    bodies = {place: (_unwrapped(body), list(equation.invars))
              for place, equation in enumerate(jaxpr.eqns)
              if str(equation.primitive) in _WRAPPING and (body := called(equation)) is not None
              and not body.constvars}
    return _opened(jaxpr, bodies)[0] if bodies else jaxpr


_RULED = (jcore.primitives.custom_jvp_call_p, jcore.primitives.custom_vjp_call_p,
          derivative_kinds.marked_call_p)
"""The calls a bound launch's rule runs its declared span through (`_declared_launch`): its custom derivative
and its rule's glue spans (`KernelGlue`, undeclared)."""


def _declared_launch(equation: jcore.JaxprEqn
                     ) -> tuple[jcore.JaxprEqn, list[jcore.Var | jcore.Literal], list[int]] | None:
    """The span declared with a statement (`KernelGlue.declared`) that a bound launch's equation runs, the
    equation itself or reached through the rule's own calls (its custom derivative, the undeclared glue
    span of its rule around a level, its nested level's custom derivative: `_RULED`), each the one call of
    its program and reading only that program's operands; the launch's operands in the span's operands'
    places; and the place among the span's results of each of the launch's (the pass's pruning keeps some
    of them, `program._read`). None where no such chain reaches one: never through a checkpoint, whose
    boundary decides what a derivative recomputes, nor any other call."""
    operands: list[jcore.Var | jcore.Literal] = list(equation.invars)
    outputs = list(range(len(equation.outvars)))
    current = equation
    for _ in range(8):
        kind = current.params.get("kind") if current.primitive is derivative_kinds.marked_call_p else None
        if isinstance(kind, derivative_kinds.KernelGlue) and kind.declared is not None:
            return current, operands, outputs
        if current.primitive not in _RULED or (current.primitive is derivative_kinds.marked_call_p
                                               and not isinstance(kind, derivative_kinds.KernelGlue)):
            return None
        body = called(current)
        if body is None or len(body.eqns) != 1 or body.constvars:
            return None
        (inner,) = body.eqns
        given = {id(var): atom for var, atom in zip(body.invars, operands, strict=True)}
        if not all(isinstance(atom, jcore.Literal) or id(atom) in given for atom in inner.invars):
            return None
        made = {id(atom): place for place, atom in enumerate(inner.outvars)}
        if not all(id(body.outvars[index]) in made for index in outputs):
            return None
        outputs = [made[id(body.outvars[index])] for index in outputs]
        operands = [atom if isinstance(atom, jcore.Literal) else given[id(atom)] for atom in inner.invars]
        current = inner
    return None


def _opened(jaxpr: jcore.Jaxpr, meanings: Mapping[int, tuple[jcore.Jaxpr, list]]
            ) -> tuple[jcore.Jaxpr, dict[int, range]]:
    """`jaxpr` with each bound launch at a place of `meanings` run in place as its meaning's own equations
    (`_launched_meaning`'s, `programs.inlined`) over the launch's operands, each named within the launch's
    scope (a model's `layers_0._read/...`, which a profile reads its work by), every later reader of its
    results reading the meaning's; and each opened launch's places in the result."""
    renamed: dict[jcore.Var, jcore.Var | jcore.Literal] = {}
    written: list[jcore.JaxprEqn] = []
    made: dict[int, range] = {}

    def read(atom: jcore.Var | jcore.Literal) -> jcore.Var | jcore.Literal:
        return renamed.get(atom, atom) if _variable(atom) else atom

    for place, equation in enumerate(jaxpr.eqns):
        equation = equation.replace(invars=[read(atom) for atom in equation.invars])
        found = meanings.get(place)
        if found is None:
            written.append(equation)
            continue
        meaning, operands = found
        inner, opened = inlined(meaning, [read(atom) for atom in operands])
        scope = equation.source_info.name_stack
        inner = [each.replace(source_info=each.source_info.replace(
            name_stack=scope + each.source_info.name_stack)) for each in inner]
        made[place] = range(len(written), len(written) + len(inner))
        written.extend(inner)
        renamed.update(zip(equation.outvars, opened, strict=True))
    return with_equations(jaxpr, written, outvars=[read(atom) for atom in jaxpr.outvars]), made


def _canonical(jaxpr: jcore.Jaxpr, made: Mapping[int, range], launches: Collection[int]
               ) -> tuple[jcore.Jaxpr, dict[int, frozenset[int]]]:
    """`jaxpr`, the calls at `made`'s places opened (`_opened`), with each opened launch's (`launches`)
    products and barriers read as the program around it holds their values, so a region reaches across it
    (`_opened_where_fused`): each barrier of its reverse mode (`derivatives.with_gradients_formed`'s, its
    rule's entry's) holding the values the launch's neighbours make of its own and the rows they read in
    their own layout (`_Program.through`), and each of its products laid out as it makes its value
    (`_Program.untransposed`) over rows a model holds in several axes taking them so (`_Program.folded`), as
    a product of `[batch, sequence, features]` traces; and each opened
    call's places in the result, every equation it made or reads within it, its neighbours' none."""
    program = _Program(jaxpr, made)
    for equation in program.launched(launches, jax.lax.optimization_barrier_p):
        program.through(equation)
    for equation in program.launched(launches):
        program.folded(program.untransposed(equation))
    return program.written()


class _Program:
    """An opened program's equations, rewritten in place by `_canonical`: each equation's owner (the place of
    the opened call that made it, None for the program's own), and each value's readers, read afresh. Each
    equation is held by its order key (`order`): a given equation's its place, one written before or after
    another its neighbour's key extended, so no rewrite shifts or scans the program (row 16828: a training
    step's thousands of equations); the program is laid out in order once (`_ordered`)."""

    def __init__(self, jaxpr: jcore.Jaxpr, made: Mapping[int, range]):
        self.jaxpr = jaxpr
        self.eqns: dict[int, jcore.JaxprEqn] = {id(equation): equation for equation in jaxpr.eqns}
        self.order: dict[int, tuple] = {id(equation): (place, 0) for place, equation in enumerate(jaxpr.eqns)}
        self.written_since = itertools.count(1)
        self.owner: dict[int, int] = {id(jaxpr.eqns[at]): owner for owner, laid in made.items()
                                      for at in laid}
        self.returned = {var for var in jaxpr.outvars if _variable(var)}
        # Each value's maker and readers, kept as equations move: a launch's moves read them, not the program.
        self.makers: dict[jcore.Var, jcore.JaxprEqn] = {}
        self.reading: dict[jcore.Var, list[jcore.JaxprEqn]] = collections.defaultdict(list)
        for equation in jaxpr.eqns:
            self._listed(equation)
        # Every equation rewritten away stays alive while its owner is read by identity.
        self.gone: list[jcore.JaxprEqn] = []

    def _listed(self, equation: jcore.JaxprEqn, *, listed: bool = True) -> None:
        """`equation` entered (or, not `listed`, taken out of) its values' makers and readers."""
        for var in equation.outvars:
            if listed:
                self.makers[var] = equation
            elif self.makers.get(var) is equation:
                del self.makers[var]
        for var in {id(atom): atom for atom in equation.invars if _variable(atom)}.values():
            if listed:
                self.reading[var].append(equation)
            else:
                self.reading[var] = [each for each in self.reading[var] if each is not equation]

    def launched(self, launches: Collection[int], primitive: jcore.Primitive | None = None
                 ) -> list[jcore.JaxprEqn]:
        """The equations the launches at `launches` made (of `primitive` where given), as the program
        holds them now."""
        held = frozenset(launches)
        return [equation for equation in self._ordered() if self.owner.get(id(equation)) in held
                and (primitive is None or equation.primitive is primitive)]

    def lone_reader(self, var) -> jcore.JaxprEqn | None:
        """The one equation reading `var`, None where others do too, none does, or the program returns it."""
        if not _variable(var) or var in self.returned:
            return None
        found = self.reading.get(var, ())
        return found[0] if len(found) == 1 else None

    def _ordered(self) -> list[jcore.JaxprEqn]:
        return sorted(self.eqns.values(), key=lambda equation: self.order[id(equation)])

    def at(self, equation: jcore.JaxprEqn) -> tuple:
        """`equation`'s order key."""
        return self.order[id(equation)]

    def before(self, equation: jcore.JaxprEqn) -> tuple:
        """The key of a place right before `equation`, after any written there before it."""
        return (*self.order[id(equation)][:-1], -1, next(self.written_since), 0)

    def after(self, equation: jcore.JaxprEqn) -> tuple:
        """The key of the place right after `equation`."""
        return (*self.order[id(equation)][:-1], 1, -next(self.written_since), 0)

    def made_before(self, atom, place: tuple) -> bool:
        """Whether `atom` is a literal, one of the program's binders or made by an equation before `place`."""
        maker = self.makers.get(atom) if _variable(atom) else None
        return maker is None or self.at(maker) < place

    def put(self, place: tuple, equation: jcore.JaxprEqn, owner: int | None) -> None:
        """`equation` written at the order key `place`, owned by `owner` (None: the program's own)."""
        if owner is None:
            self.owner.pop(id(equation), None)
        else:
            self.owner[id(equation)] = owner
        self.eqns[id(equation)] = equation
        self.order[id(equation)] = place
        self._listed(equation)

    def replace(self, old: jcore.JaxprEqn, new: jcore.JaxprEqn) -> None:
        """`old` rewritten as `new` in its place, owned as `old` was."""
        place = self.at(old)
        self.remove(old)
        self.put(place, new, self.owner.get(id(old)))

    def remove(self, old: jcore.JaxprEqn) -> None:
        del self.eqns[id(old)], self.order[id(old)]
        self.gone.append(old)
        self._listed(old, listed=False)

    def through(self, barrier: jcore.JaxprEqn) -> None:
        """A launch's `barrier` taking its neighbours' value-wise work on what it holds (`_canonical`): each
        operand that flattens the rows of a model's `[batch, sequence, ...]` value (`_flattening`) held as
        those rows, flattened again after the barrier (any other reader reads the flattening as it did); and
        each value it releases that one entrywise equation or the laying back of its rows alone reads
        (`_rows_laid_back`), its other operands made before the barrier, released as that equation's value,
        the equation before it: a barrier is the identity, so each value is the program's own, and what it
        ties (a cotangent to the gradients a reverse mode forms) leaves it together still. Each equation moved
        or made stays the program's own, never the launch's."""
        for index, operand in enumerate(barrier.invars):
            flattening = self._flattening(operand)
            if flattening is None or id(flattening) in self.owner:
                continue
            (rows,) = flattening.invars
            held = jcore.Var(rows.aval)
            released = barrier.outvars[index]
            tied = barrier.replace(invars=[*barrier.invars[:index], rows, *barrier.invars[index + 1:]],
                                   outvars=[*barrier.outvars[:index], held, *barrier.outvars[index + 1:]])
            self.replace(barrier, tied)
            self.put(self.after(tied), flattening.replace(invars=[held], outvars=[released]), None)
            barrier = tied
        for index in range(len(barrier.outvars)):
            while (reader := self.lone_reader(barrier.outvars[index])) is not None:
                released = barrier.outvars[index]
                # A neighbour's work alone: the launch's own reads what its barrier releases as it does.
                valuewise = id(reader) not in self.owner and (
                    (entrywise(reader.primitive) and not reader.effects) or _rows_laid_back(reader))
                place = self.at(barrier)
                if len(reader.outvars) != 1 or not valuewise or not all(
                        self.made_before(atom, place) for atom in reader.invars if atom is not released):
                    break
                (made,) = reader.outvars
                formed = jcore.Var(made.aval)
                moved = reader.replace(invars=[barrier.invars[index] if atom is released else atom
                                               for atom in reader.invars], outvars=[formed])
                tied = barrier.replace(invars=[*barrier.invars[:index], formed, *barrier.invars[index + 1:]],
                                       outvars=[*barrier.outvars[:index], made, *barrier.outvars[index + 1:]])
                self.remove(reader)
                self.replace(barrier, tied)
                self.put(self.before(tied), moved, self.owner.get(id(reader)))
                barrier = tied

    def untransposed(self, product: jcore.JaxprEqn) -> jcore.JaxprEqn:
        """`product`, where a launch's matrix product's value one transpose alone reads back to front (a
        reverse mode's input gradient, as JAX transposes a product), as the product of its operands swapped,
        which makes the transpose's value, the transpose gone; `product` itself otherwise."""
        if product.primitive is not jax.lax.dot_general_p or product.params.get("out_sharding") is not None:
            return product
        (lhs_axes, rhs_axes), batch = product.params["dimension_numbers"]
        reader = self.lone_reader(product.outvars[0])
        if (any(batch) or len(shape_of(product.outvars[0])) != 2 or reader is None
                or reader.primitive is not jax.lax.transpose_p
                or tuple(reader.params["permutation"]) != (1, 0)):
            return product
        precision = product.params.get("precision")
        swapped = product.replace(
            invars=product.invars[::-1], outvars=list(reader.outvars),
            params={**product.params, "dimension_numbers": ((rhs_axes, lhs_axes), batch),
                    "precision": precision[::-1] if isinstance(precision, tuple) else precision})
        self.remove(reader)
        self.replace(product, swapped)
        return swapped

    def folded(self, product: jcore.JaxprEqn) -> None:
        """`product`, a launch's `x @ W` or `dy @ Wᵀ` over rows a model's `[batch, sequence, ...]` value holds
        flattened (`_flattening`), whose value one chain of entrywise equations of one operand leads to its
        rows laid back alone: the product over the value's own rows, as a model's projection traces
        (`product_form`), the chain after it at those rows, the laying back gone."""
        form = product_form(product)
        if (form is None or form.grouped or form.transpose_lhs
                or product.params.get("out_sharding") is not None):
            return
        flattening = self._flattening(product.invars[0])
        if flattening is None:
            return
        (rows,) = flattening.invars
        chain, value = [], product.outvars[0]
        while (reader := self.lone_reader(value)) is not None and len(reader.outvars) == 1:
            # The rows laid back as the flattening took them, in order: never a permuting reshape.
            if _rows_laid_back(reader) and shape_of(reader.outvars[0]) == (
                    *shape_of(rows)[:-1], shape_of(value)[-1]):
                break
            # A cast placing its value (`sharding`) states the matrix's placement, which no row axes take.
            if (len(reader.invars) != 1 or not entrywise(reader.primitive) or reader.effects
                    or reader.params.get("sharding") is not None):
                return
            chain.append(reader)
            value = reader.outvars[0]
        else:
            return
        laid_back = reader
        (laid,) = laid_back.outvars
        (_, against), batch = product.params["dimension_numbers"]
        made = laid if not chain else jcore.Var(laid.aval.update(dtype=dtype_of(product.outvars[0]),
                                                                  weak_type=False))
        self.replace(product, product.replace(
            invars=[rows, *product.invars[1:]], outvars=[made],
            params={**product.params,
                    "dimension_numbers": (((len(shape_of(rows)) - 1,), tuple(against)), batch)}))
        for place, equation in enumerate(chain):
            out = equation.outvars[0]
            typed = laid if place == len(chain) - 1 else jcore.Var(
                laid.aval.update(dtype=out.aval.dtype, weak_type=out.aval.weak_type))
            self.replace(equation, equation.replace(invars=[made], outvars=[typed]))
            made = typed
        self.remove(laid_back)

    def _flattening(self, var) -> jcore.JaxprEqn | None:
        """The reshape that makes `var`, the `[rows, features]` matrix of a value holding its rows in several
        axes (`[batch, sequence, features]`), None for any other value."""
        maker = self.makers.get(var) if _variable(var) else None
        if maker is None or maker.primitive is not jax.lax.reshape_p or maker.params.get("dimensions"):
            return None
        (source,) = maker.invars
        shape, flat = shape_of(source), shape_of(var)
        return maker if (isinstance(source, jcore.Var) and len(shape) > 2 and len(flat) == 2
                         and flat == (math.prod(shape[:-1]), shape[-1])) else None

    def written(self) -> tuple[jcore.Jaxpr, dict[int, frozenset[int]]]:
        """The program as rewritten (the given one where nothing changed) and each owner's places in it."""
        owned: dict[int, set[int]] = collections.defaultdict(set)
        ordered = self._ordered()
        for place, equation in enumerate(ordered):
            if (owner := self.owner.get(id(equation))) is not None:
                owned[owner].add(place)
        same = len(ordered) == len(self.jaxpr.eqns) and all(
            mine is given for mine, given in zip(ordered, self.jaxpr.eqns, strict=True))
        program = self.jaxpr if same else with_equations(self.jaxpr, ordered)
        return program, {owner: frozenset(places) for owner, places in owned.items()}


def _variable(atom: jcore.Var | jcore.Literal | None) -> TypeGuard[jcore.Var]:
    """Whether `atom` is a program's value (a variable), not a literal."""
    return isinstance(atom, jcore.Var) and not isinstance(atom, jcore.Literal)


def _rows_laid_back(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` lays its one operand's rows back out in more axes alone, its last axis kept (a
    model's `[rows, features]` laid back as `[batch, sequence, features]`), never flattening them."""
    if equation.primitive is not jax.lax.reshape_p or equation.params.get("dimensions"):
        return False
    (source,), (made,) = equation.invars, equation.outvars
    return (isinstance(source, jcore.Var) and shape_of(source)[-1:] == shape_of(made)[-1:]
            and len(shape_of(made)) > len(shape_of(source))
            and math.prod(shape_of(source)) == math.prod(shape_of(made)))


def eligible(index: Index, *, _base: tuple[Hashable, Hashable] | None = None
             ) -> tuple[tuple[Region, ...], list[Written]]:
    """The products `fused_program` weighs, and the attention/recurrence calls that claim the others.
    Layer planning uses the same claims for its report rather than recognizing those calls twice."""
    front = _front(index, choice_context(_base))
    return tuple(_outside(index, {place for region in front for place in region.places})), front


def _front(index: Index, base: tuple[Hashable, Hashable]) -> list[Written]:
    """The attention and recurrence regions `recognize` writes as Dew's calls in `index`'s body, weighed
    before its product regions (`fused_program`)."""
    from dew.algebra import recognize

    families = (*recognize.ATTENTION, *recognize.RECURRENCES)
    return recognize.recognized(index.jaxpr, index, families, _base=base)


def _outside(index: Index, held: set[int]) -> Iterator[Region]:
    """`index`'s product regions (`_regions`) holding none of `held`'s equations."""
    return (found for found in regions(index) if held.isdisjoint(found.places))


def _taken(index: Index, found: Region, base: tuple[Hashable, Hashable], *,
           report: bool = False) -> tuple[Region, RegionDecision] | None:
    """Keep the first accepted decision beside its region, including the bare launch."""
    for region, decision in _walked(index, found, lambda r: decided(index, r, _base=base)):
        if decision.taken:
            return region, decision
        if report and region is found and decision.candidate is not None:
            _listed(decision.candidate)
    return None


def _walked(index: Index, found: Region, decided: Callable[[Region], RegionDecision]
            ) -> Iterator[tuple[Region, RegionDecision]]:
    """`found` and each region of fewer of its stages `_fewer` reaches as each one's `decided` allows, each
    with its decision, breadth first, each once (a product alone reached without its prologue and without its
    epilogue alike): the walk `_taken` stops at its first taken region and `fewer` reads whole."""
    level, seen = [found], {(found.places, found.prologue)}
    while level:
        reached = []
        for region in level:
            decision = decided(region)
            yield region, decision
            reached += _fewer(index, region, decision)
        level = []
        for region in reached:
            if (region.places, region.prologue) not in seen:
                seen.add((region.places, region.prologue))
                level.append(region)


def _fewer(index: Index, region: Region, decision: RegionDecision) -> list[Region]:
    """`region` with one stage fewer, as its `decision` allows each: without its prologue (its product and
    its epilogue, reading the product's rows as given) where its launch is XLA's for no reason a prologue
    enters (`RegionDecision.launchable`); without its epilogue (its prologue and its product, before the
    first of its consumers, which read the product's value as the program wrote them) where its launch may
    be the template's without it (`RegionDecision.launched`: an epilogue keys a cell of its own, so a launch
    XLA's with it may not be without it). Each where the region has the stage it drops."""
    jaxpr = index.jaxpr
    product = region.product
    if region.narrowed is not None:
        return [region.narrowed.plain]
    fewer = []
    if region.prologue and decision.launchable:
        places = tuple(place for place in region.places if place not in region.prologue)
        fewer.append(_planned(jaxpr, Region(places, region_inputs(jaxpr, places), region.outputs, region.at,
                                            product, region.form)))
    if decision.launched and any(place > product for place in region.places):
        made = tuple(jaxpr.eqns[product].outvars)
        # The prologue's equations it replaces read again: one a consumer it leaves reads stays.
        computed = {*region.prologue, product}
        places = tuple(sorted({*_alone(index, region.prologue, computed), product}))
        first = min(place for var in made for place in index.readers[var])
        fewer.append(_planned(jaxpr, Region(places, region_inputs(jaxpr, sorted(computed)), made, first,
                                            product, region.form, region.prologue)))
    return fewer


def region_inputs(jaxpr: jcore.Jaxpr, places: Sequence[int]) -> tuple[jcore.Var, ...]:
    """The values the equations at `places` read that none of them makes, in the order they are read."""
    made = {var for place in places for var in jaxpr.eqns[place].outvars}
    return tuple(dict.fromkeys(var for place in places for var in jaxpr.eqns[place].invars
                               if isinstance(var, jcore.Var) and var not in made))


def _is_direct(region: Region) -> bool:
    """Whether `region` needs no `pallas.fuser.fuse` pass: a bare product (one equation and no prologue,
    which lowers straight to `gemm.gemm`) or a kernel gradient (`Form.transpose_lhs`, which calls
    `gemm.gemm_t` directly and runs any consumers in XLA)."""
    return (len(region.places) == 1 and not region.prologue) or region.form.transpose_lhs


def _fusing(jaxpr: jcore.Jaxpr, region: Region, fused_gemm, selected=None) -> Callable:
    """A product region's call: `_replayed` directly where it needs no fuser pass (`_is_direct`), its bare
    product running the launch `selected` where given (`_written_product`), else `fused_gemm.fused` over the
    region as the program wrote it (`_replayed`)."""
    if region.narrowed is not None:
        return _narrowed_call(jaxpr, region)
    if (chain := _gradient_chain(jaxpr, region)) is not None:
        return _chained_gradient(jaxpr, region, chain, fused_gemm)
    replay = _replayed(jaxpr, region, fused_gemm, selected)
    return _laid(region, replay if _is_direct(region) else (
        lambda *inputs: fused_gemm.fused(replay, *inputs)))


def _gradient_chain(jaxpr: jcore.Jaxpr, region: Region) -> list[jcore.JaxprEqn] | None:
    """The epilogue of `region`, a kernel gradient's (`Form.transpose_lhs`), where its stages are one chain
    of entrywise equations each of one operand, the gradient's value the first reads and each the next's,
    the last its one output: the chain but its last widening casts (a gradient widened to its master's
    dtype), which the launch's store makes (`gemm.gemm_t`'s `out_dtype`), its sums the narrow value's
    (`gemm._summed_dtype`), no side operand, its narrow value never stored and read back. None for any other
    region, and where the launch would so sum the product otherwise than its own dtype does
    (`product.declared`'s exact sums: an fp32 product above the default precision read only through a bf16
    cast), as `fused_gemm`'s quantizing stage is refused."""
    from dew.nn.kernels.templates.product import declared

    if not region.form.transpose_lhs or len(region.places) < 2:
        return None
    product = jaxpr.eqns[region.product]
    (value,) = product.outvars
    chain = [jaxpr.eqns[place] for place in region.places if place != region.product]
    for equation in chain:
        if (not entrywise(equation.primitive) or equation.effects or equation.invars != [value]
                or len(equation.outvars) != 1):
            return None
        (value,) = equation.outvars
    if tuple(region.outputs) != (value,):
        return None
    while chain and _widens(chain[-1]):
        chain.pop()
    narrow = forms.aval((chain[-1] if chain else product).outvars[0]).dtype
    operands = tuple(forms.aval(var).dtype for var in product.invars[:2])

    def summed(dtype) -> bool:
        return declared(operands[0], product.params["precision"], outputs=(dtype,),
                        operands=operands).promoted

    return chain if summed(forms.aval(product.outvars[0]).dtype) == summed(narrow) else None


def _widens(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` casts a floating value to a wider floating dtype, which no rounding takes."""
    (source,), (made,) = equation.invars, equation.outvars
    before, after = forms.aval(source).dtype, forms.aval(made).dtype
    return (equation.primitive is jax.lax.convert_element_type_p and jnp.issubdtype(before, jnp.floating)
            and jnp.issubdtype(after, jnp.floating) and after.itemsize > before.itemsize)


def _chained_gradient(jaxpr: jcore.Jaxpr, region: Region, chain: Sequence[jcore.JaxprEqn], fused_gemm
                      ) -> Callable:
    """`region`'s call where its stages are a kernel gradient's chain (`_gradient_chain`): one launch whose
    epilogue rounds each fp32 sum as the product does, then binds the chain over it, stored in the region's
    output dtype."""
    product = jaxpr.eqns[region.product]
    (made,), (out,) = product.outvars, region.outputs
    rounded = forms.aval(made).dtype
    last = (chain[-1] if chain else product).outvars[0]

    def epilogue(sums):
        return stages_bound(chain, {made: sums.astype(rounded)}, sums.shape)[last]

    def call(*inputs):
        values = dict(zip(region.inputs, inputs, strict=True))
        operands = [atom.val if isinstance(atom, jcore.Literal) else values[atom] for atom in product.invars]
        return (_product(region.form, operands, product.params["precision"], forms.aval(out).dtype,
                         fused_gemm, direct=True, epilogue=epilogue),)

    return call


class _Graph(NamedTuple):
    producer: dict[jcore.Var, int]
    readers: dict[jcore.Var, set[int]]
    escaping: set[jcore.Var]


def _graph(body: jcore.Jaxpr) -> _Graph:
    producer = {var: place for place, equation in enumerate(body.eqns) for var in equation.outvars}
    readers: dict[jcore.Var, set[int]] = collections.defaultdict(set)
    for place, equation in enumerate(body.eqns):
        for var in equation.invars:
            if isinstance(var, jcore.Var):
                readers[var].add(place)
    escaping = {var for var in body.outvars if isinstance(var, jcore.Var)}
    return _Graph(producer, readers, escaping)


type _Ranges = tuple[dict[jcore.Var, terms.Magnitude | None], dict[jcore.Var, terms.Apart]]


class _BodyAnalysis:
    """Facts about exact binders and equations, not the program's constant values or decisions."""

    def __init__(self):
        self.graph: _Graph | None = None
        self.barriers: frozenset[int] | None = None
        self.entrywise: frozenset[int] | None = None
        self.products: tuple[Region, ...] | None = None
        self.ranges: _Ranges | None = None
        self.anchors: dict[jcore.Primitive, tuple[int, ...]] = {}
        self.structures: dict[tuple, tuple] = {}
        self.walks: dict[tuple[bool, bool, jcore.Var, int], dict[jcore.Var, int]] = {}


class _FitAnalysis:
    """The fusion's own analyses of a fit's bodies (`fit_analysis`), each by its live owner
    (`terms.fit_body_owner`): its reboxings share one."""

    def __init__(self):
        self.bodies: weakref.WeakKeyDictionary[jcore.Jaxpr, _BodyAnalysis] = weakref.WeakKeyDictionary()

    def of(self, body: jcore.Jaxpr) -> _BodyAnalysis:
        from dew.algebra import terms

        if (found := self.bodies.get(body)) is not None:
            return found
        owner = terms.fit_body_owner(body)
        if (found := self.bodies.get(owner)) is None:
            found = self.bodies[owner] = _BodyAnalysis()
        self.bodies[body] = found
        return found


_FIT = _cache.untraced(contextvars.ContextVar[_FitAnalysis | None]("fit_algebra_analysis", default=None))


@contextlib.contextmanager
def fit_analysis() -> Iterator[None]:
    """Share binder-level analysis while a fit lowers alternative rungs of its original trace: its keys'
    (`terms.fitting`) and the fusion's own."""
    from dew.algebra import terms

    with terms.fitting():
        token = _FIT.set(_FitAnalysis())
        try:
            yield
        finally:
            _FIT.reset(token)


def _analysis_of(jaxpr: jcore.Jaxpr) -> _BodyAnalysis:
    scope = _FIT.get()
    return _BodyAnalysis() if scope is None else scope.of(jaxpr.jaxpr)


def proven_ranges(jaxpr: jcore.Jaxpr, targets: Collection[jcore.Var] | None = None) -> _Ranges:
    """Range proofs with all body constants treated as formal inputs, never read from a rung's values: of
    every value, or with `targets` of those values and what they read alone (`terms.proven`'s slice, each
    value's facts its operands', so a target's are the whole walk's), where a fit holds no whole walk of the
    program already (a step's windows read a few hundred of its thousands of values)."""
    from dew.algebra import terms

    if _FIT.get() is None:
        return terms.proven(jaxpr, targets=None if targets is None else list(targets))
    analysis = _analysis_of(jaxpr)
    if analysis.ranges is None:
        if targets is not None:
            return terms.proven(jaxpr, targets=list(targets))
        analysis.ranges = terms.proven(jaxpr)
    return analysis.ranges


class Index:
    """Exact typed graph facts shared by a fit and the current body's constants, which are not shared."""

    def __init__(self, jaxpr: jcore.Jaxpr):
        self.jaxpr = jaxpr
        held = len(jaxpr.consts) == len(jaxpr.constvars)
        self.consts = dict(zip(jaxpr.constvars, jaxpr.consts, strict=True)) if held else {}
        self.constants: frozenset[jcore.Var] | None = None
        self.analysis = _analysis_of(jaxpr)
        if self.analysis.graph is None:
            self.analysis.graph = _graph(jaxpr)
        self.producer, self.readers, self.escaping = self.analysis.graph
        self.walks = self.analysis.walks

    def structure(self, inputs: tuple[jcore.Var, ...], places: tuple[int, ...],
                  outputs: Sequence[jcore.Var]) -> tuple:
        """An exact typed region's structural key, independent of the chosen kernel or rung."""
        from dew.algebra import program, terms

        key = terms.keys_are_sized(), inputs, places, tuple(outputs)
        if (found := self.analysis.structures.get(key)) is None:
            found = program.structure_of(inputs, [self.jaxpr.eqns[place] for place in places], outputs)
            self.analysis.structures[key] = found
        return found


class Written(NamedTuple):
    """A region's equations (their places) replaced by one nested program of `call` over its `inputs`, making
    its `outputs`, written at place `at` (`_spliced`); `key` its identity, which its written program is held
    by (`_traced`): every value `call`'s trace reads of the region, its structure and the values of the
    constants it closes over, and which call it is."""

    places: tuple[int, ...]
    inputs: tuple[jcore.Var, ...]
    outputs: tuple[jcore.Var, ...]
    at: int
    call: Callable
    key: Hashable


class Form(NamedTuple):
    """A product the template takes (`product_form`): its right operand held columns by depth
    (`transpose_rhs`), its left one contracted over its rows (`transpose_lhs`: a kernel gradient's xᵀ @ dy),
    and its groups (`grouped`: a `ragged_dot_general`'s, its group sizes its third operand)."""

    transpose_rhs: bool
    transpose_lhs: bool
    grouped: bool


FORWARD = Form(transpose_rhs=False, transpose_lhs=False, grouped=False)
"""x @ W: rows by depth times depth by columns."""

GROUPED_FORMS = {RaggedLayout.ROWS: FORWARD._replace(grouped=True),
                 RaggedLayout.ROWS_TRANSPOSED: FORWARD._replace(transpose_rhs=True, grouped=True),
                 RaggedLayout.GROUPS: FORWARD._replace(transpose_lhs=True, grouped=True)}
"""A `ragged_dot_general`'s layout (`dew.nn.programs.ragged_layout`) to its form: rows times their group's
matrix (`[groups, depth, columns]`, or columns by depth), and the kernel gradient's rows contracted within
each group (`[groups, depth, columns]` out)."""

PRODUCTS = (jax.lax.dot_general_p, jcore.primitives.ragged_dot_general_p)
"""The primitives a product region is made of (`product_form`)."""


def product_form(equation: jcore.JaxprEqn) -> Form | None:
    """`equation`'s form as a product the template takes (`Form`): a `dot_general` of rows held in one or
    more leading axes (x @ W and dy @ Wᵀ, the left operand's last axis contracted with a matrix's; xᵀ @ dy,
    every row axis of both contracted), as a model's `[batch, sequence, features]` projections are traced,
    or a `ragged_dot_general` of rows ragged by group (`GROUPED_FORMS`), each of floating operands and a
    floating result (a product JAX traces into bools, `preferred_element_type=bool`, makes bits no launch
    writes, `is_bits`), no batch axes; None for any other equation (an integer product is XLA's own,
    `fused_gemm.product`), and of one dtype: the template casts its right operand to its left's
    (`gemm.gemm`), so a product of two dtypes stays JAX's, which multiplies each as it is (a float16 of 2^-8
    by a bfloat16 of 2^16 cast to float16 is infinite)."""
    primitive = equation.primitive
    if primitive not in PRODUCTS or not forms.of_arrays(equation):
        return None
    dtypes = {forms.aval(var).dtype for var in equation.invars[:2]}
    if len(dtypes) != 1 or not all(jnp.issubdtype(dtype, jnp.inexact) for dtype in dtypes) or any(
            not jnp.issubdtype(forms.aval(var).dtype, jnp.inexact) for var in equation.outvars):
        return None
    if primitive is jax.lax.dot_general_p:
        (left, right), batch = equation.params["dimension_numbers"]
        lhs, rhs = (shape_of(var) for var in equation.invars)
        if batch != ((), ()) or len(lhs) < 2:
            return None
        if len(rhs) == 2 and tuple(left) == (len(lhs) - 1,) and tuple(right) in ((0,), (1,)):
            return FORWARD._replace(transpose_rhs=tuple(right) == (1,))
        rows = tuple(range(len(lhs) - 1))
        if len(rhs) == len(lhs) and tuple(left) == tuple(right) == rows and lhs[:-1] == rhs[:-1]:
            return FORWARD._replace(transpose_lhs=True)
        return None
    layout = ragged_layout(len(shape_of(equation.invars[0])), len(shape_of(equation.invars[1])),
                           equation.params["ragged_dot_dimension_numbers"])
    return None if layout is None else GROUPED_FORMS[layout]


def _flattens(equation: jcore.JaxprEqn, form: Form) -> bool:
    """Whether the rows a product of `form` holds in several axes (`product_form`) merge into one as its
    operands are laid out (`_product`): no axis of either is empty, a product of no rows or depth having no
    work to launch, and each value of its rows lies flat as a merge keeps it (`_placeable`), each operand its
    rows are read from and, for x @ W, the rows it makes, which its replay lays back (`_laid`): each such
    product stays as written, every placement its own (a sequence axis placed on a mesh axis, a layout's
    sequence parallelism). Its region over them flattened then has a layout plan (`_laid_plan`)."""
    if any(0 in shape_of(var) for var in equation.invars):
        return False
    rows = equation.invars if form.transpose_lhs else (equation.invars[0], *equation.outvars)
    return all(_placeable(forms.aval(var), shape_of(var)[:-1]) for var in rows)


def _follows(operand: tuple[int, ...], shape: tuple[int, ...]) -> bool:
    """Whether an operand of `operand`'s shape follows the product's tiles of `shape`: a scalar, or of its
    rank with each axis the product's or one (a bias's `[1, columns]`, a row scale's `[rows, 1]`); of rows
    held in several axes, each of them its own or every one one, so the region's replay over its rows
    flattened reads it exactly (`_flat_shape`), never broadcast along some of them."""
    if not operand:
        return True
    if len(operand) != len(shape) or not all(axis in (1, extent)
                                             for axis, extent in zip(operand, shape, strict=True)):
        return False
    rows = shape[:-1]
    return len(rows) < 2 or _flat_shape(operand, rows) is not None


def _flat_shape(shape: tuple[int, ...], rows: tuple[int, ...]) -> tuple[int, ...] | None:
    """`shape`, a value's of a region whose product's rows a program holds in the axes `rows`, as the region
    replays it over its rows flattened (`_replayed`): `[*rows, x]` as `[R, x]`, `[*rows]` as `[R]`,
    `[1, ..., 1, x]` as `[1, x]`; a scalar or a column vector as it is; None for any other (a matrix's,
    which the product reads as it is)."""
    count, flat = len(rows), math.prod(rows)
    if len(shape) <= 1:
        return shape
    if shape == rows:
        return (flat,)
    if len(shape) == count + 1 and shape[:count] == rows:
        return (flat, shape[-1])
    if len(shape) == count + 1 and all(axis == 1 for axis in shape[:count]):
        return (1, shape[-1])
    return None


def _reads(equation: jcore.JaxprEqn, rows: tuple[int, ...], *,
           product: bool = False) -> tuple[bool, ...] | None:
    """How the replay of a region whose product holds its rows in the axes `rows` over them flattened
    (`_Laid`) reads each of `equation`'s operands: laid flat (True) or as written (False); None where it
    cannot bind `equation` so, every value the equation makes being laid flat (`_flat_shape`). The product
    reads its rows laid flat and its matrix and sizes as written; a reshape its operand as written, laid
    onto the flattened rows by its own sizes and dimensions; a broadcast a scalar or the columns' vector as
    written, and an operand of every row axis in order (each its own or every one one) laid flat; every
    other equation (entrywise, a gated activation, a call of entrywise equations, a name) a scalar as
    written and each other operand laid flat."""
    if product:
        return (True, *(False,) * (len(equation.invars) - 1))
    if any(_flat_shape(shape_of(var), rows) is None for var in equation.outvars):
        return None
    shapes = [shape_of(var) for var in equation.invars]
    if equation.primitive is jax.lax.reshape_p:
        return (False,)
    if equation.primitive is jax.lax.broadcast_in_dim_p:
        (operand,), dims = shapes, tuple(equation.params["broadcast_dimensions"])
        if not operand or (len(operand) == 1 and dims == (len(rows),)):
            return (False,)
        laid = _flat_shape(operand, rows)
        return (True,) if len(operand) > 1 and dims == tuple(range(len(operand))) and laid not in (
            None, operand) else None
    reads = tuple(bool(shape) for shape in shapes)
    return None if any(laid and _flat_shape(shape, rows) in (None, shape)
                       for laid, shape in zip(reads, shapes, strict=True)) else reads


def _placeable(aval: ShapedArray, rows: tuple[int, ...]) -> bool:
    """Whether a value of type `aval`, of rows held in the axes `rows`, lies flat over them as a merge of its
    axes keeps it: no row axis but the first placed on a mesh axis, as JAX merges a placed axis into another
    only as the major one (an Explicit sequence axis beside an unplaced batch in a partly manual map), and
    none held reduced or unreduced over a mesh axis, a contract no flattening keeps."""
    spec = aval.sharding.spec
    return not spec.reduced and not spec.unreduced and all(
        entry is None for entry in spec.partitions[1:len(rows)])


def _lays(equation: jcore.JaxprEqn, rows: tuple[int, ...] | None) -> bool:
    """Whether a region whose product holds its rows in the axes `rows` takes `equation` as a stage: never
    one reading or making a value of no array type (`forms.of_arrays`: a ref's read or write, a token's),
    which no launch replays; always another for a matrix's rows (None); else where its replay over them
    flattened binds it (`_reads`) and every value laid flat lies so as placed (`_placeable`), so a stage
    that does not stays outside. Every stage a region takes passes here (`_epilogued_region`'s, its
    quantize's, `_quantizing`, `_prologue`'s, `_captured`'s)."""
    if not forms.of_arrays(equation):
        return False
    if rows is None:
        return True
    reads = _reads(equation, rows)
    laid = [var for var, flat in zip(equation.invars, reads or (), strict=False)
            if flat and isinstance(var, jcore.Var)]
    return reads is not None and all(_placeable(forms.aval(var), rows) for var in (*laid, *equation.outvars))


def _elementwise(equation: jcore.JaxprEqn, shape: tuple[int, ...]) -> bool:
    """Whether `equation` computes each entry of a value of `shape` from the same entry of its operands, each
    following its tiles (`_follows`), on one mesh (`forms.one_mesh`): a member of a product's prologue or
    epilogue."""
    return (entrywise(equation.primitive) and not equation.effects and forms.one_mesh(equation)
            and all(shape_of(var) == shape for var in equation.outvars)
            and all(_follows(shape_of(var), shape) for var in equation.invars))


def _entrywise_called(equation: jcore.JaxprEqn, shape: tuple[int, ...]) -> bool:
    """Whether `equation` calls an entrywise function (`_called_body`) over values of `shape` and operands
    following its tiles (`_follows`), placed as its caller is (no compute placement or XLA metadata of its
    own, `_plain`), of no effect, every equation of its body entrywise (`programs.entrywise`) over arrays
    alone (row 15741: the SiLU's call ended its product's region where GELU's tanh form, traced inline, was
    its epilogue). A call kept apart past lowering (`Inline.XLA_LATE`) or placed apart is its region's
    boundary."""
    body = plain_call(equation)
    if body is None:
        return False
    return (all(entrywise(inner.primitive) and not inner.effects for inner in body.eqns)
            and all(map(forms.is_array, (*body.invars, *body.outvars)))
            and all(shape_of(var) == shape for var in equation.outvars)
            and all(_follows(shape_of(var), shape) for var in equation.invars))


def dews_logistic(equation: jcore.JaxprEqn) -> jcore.JaxprEqn | None:
    """Open only the logistic with Dew's own derivative, either its span or its single-span primal."""
    if equation.primitive is jcore.primitives.custom_jvp_call_p:
        primal = equation.params["call_jaxpr"].jaxpr
        if len(primal.eqns) != 1 or list(primal.outvars) != list(primal.eqns[0].outvars):
            return None
        (equation,) = primal.eqns
    if equation.primitive is not derivative_kinds.marked_call_p:
        return None
    from dew.nn.activations import LOGISTIC_KIND

    return equation if equation.params["kind"] == LOGISTIC_KIND else None


def _called_body(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """The body of a call an epilogue may open, None for any other equation: a `jit` as JAX jits a function
    it defines (`jax.nn.silu`), of its default inlining (`Inline.AUTO`, which XLA inlines where it lowers)
    and no constant, sharding, layout, donation or compiler option of its own; or Dew's one logistic
    (`dews_logistic`: `activations.logistic`, its span or its declaration), whose declared derivative
    the launch's consumer keeps as the epilogue's (`fused_gemm._declared`) while its tiles compute the
    span's body (row 15741: Dew's sigmoid gates' logistic ended its product's region). A span of any other
    kind is its own boundary: protection is the marker's, never its body's (docs/design/algebra.md)."""
    params = equation.params
    if (span := dews_logistic(equation)) is not None:
        body = span.params["call_jaxpr"]
        return None if body.constvars else body
    if equation.primitive is not jcore.primitives.jit_p:
        return None
    shardings = (*params["in_shardings"], *params["out_shardings"])
    layouts = (*params.get("in_layouts", ()), *params.get("out_layouts", ()))
    if (params.get("inline", jax.Inline.AUTO) is not jax.Inline.AUTO or params["jaxpr"].consts
            or any(params["donated_invars"]) or params.get("compiler_options_kvs")
            or any(sharding is not UNSPECIFIED for sharding in shardings)
            or any(layout is not None for layout in layouts)):
        return None
    return params["jaxpr"].jaxpr


def plain_call(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """The body of a call a launch may run opened over its tiles (`_called_body`'s, `stages_bound`), placed
    as its caller is, it and each equation of its body (`_plain`), of no effect on one mesh; None for any
    other equation."""
    body = _called_body(equation)
    if (body is None or equation.effects or not forms.one_mesh(equation) or not _plain(equation)
            or not all(map(_plain, body.eqns))):
        return None
    return body


def _plain(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` was traced placed as its caller is: no compute placement (a stream or host
    annotation JAX wraps it in) and no XLA metadata of its own (`set_xla_metadata`: a no-contraction
    directive), read from the configs it was traced under (`terms.equation_configs`). A fused consumer binds
    an opened call's equations without their contexts (`fused_gemm._evaluated`), so a call joins an epilogue
    only where it and every equation within it is plain."""
    from dew.algebra.terms import equation_configs

    return (equation_configs(equation.ctx)["compute_on_context_manager"] is None
            and not equation.ctx.xla_metadata)


def _named_value(equation: jcore.JaxprEqn, shape: tuple[int, ...]) -> bool:
    """Whether `equation` is a remat name (`checkpoint_name`) on a value of `shape`: an epilogue's member
    (`_regions`), its name lifted off the launch's consumer as a residual (`fused_gemm._named`), so never a
    name on bits, which the launch would write (`is_bits`)."""
    return (equation.primitive is jcore.primitives.name_p and not any(map(is_bits, equation.invars))
            and all(shape_of(var) == shape for var in (*equation.invars, *equation.outvars)))


def activation_name(equation: jcore.JaxprEqn, shape: tuple[int, ...] | None = None) -> str | None:
    """The gated activation replayed on a tile, never the marked body's kernel. For region discovery,
    require the stated tile shape; without one use the equation's output shape. An activation has one
    result: an equation of several (a tuple-valued call) is none."""
    if len(equation.outvars) != 1:
        return None
    kind = equation.params.get("kind") if equation.primitive is derivative_kinds.marked_call_p else None
    if isinstance(kind, derivative_kinds.Activation) and kind.gated and len(equation.invars) == 2:
        if shape is None:
            (out,) = equation.outvars
            shape = shape_of(out)
        if all(shape_of(var) == shape for var in (*equation.invars, *equation.outvars)):
            return kind.name
    return None


def _captured(index: Index, scanned: Sequence[int], members: set[int], claimed: set[int],
              rows: tuple[int, ...] | None) -> set[int]:
    """The layout equations of the captured operands of the equations at `scanned` that only `members` read
    (`CAPTURED`: a bias's broadcast, a row statistic's over the depth), no other region holds (`claimed`)
    and none escaping the program, each a stage a product holding its rows in the axes `rows` takes
    (`_lays`): a product's epilogue's (`scanned` its consumers, `members` them and the product) and its
    prologue's (`_prologue`)."""
    jaxpr, producer = index.jaxpr, index.producer

    def taken(var: jcore.Var | jcore.Literal, held: set[int]) -> int | None:
        if isinstance(var, jcore.Literal):
            return None
        source = producer.get(var)
        if (source is None or source in held or source in claimed or not index.readers[var] <= held
                or var in index.escaping):
            return None
        return source

    # Each layout equation taken joins the members its later readers are checked against.
    held, found = set(members), set()
    for place in scanned:
        for var in jaxpr.eqns[place].invars:
            source = taken(var, held)
            if (source is not None and jaxpr.eqns[source].primitive in CAPTURED
                    and forms.one_mesh(jaxpr.eqns[source]) and _lays(jaxpr.eqns[source], rows)):
                held.add(source)
                found.add(source)
    # A taken layout's operand cast from a literal alone (`jnp.where`'s fill) is made in the region too: read
    # in, it would be a scalar the launch's consumer prefetches, which it refuses.
    for place in sorted(found):
        for var in jaxpr.eqns[place].invars:
            source = taken(var, held)
            if (source is not None and jaxpr.eqns[source].primitive is jax.lax.convert_element_type_p
                    and all(isinstance(atom, jcore.Literal) for atom in jaxpr.eqns[source].invars)):
                held.add(source)
                found.add(source)
    return found


def _prologue(index: Index, start: int, claimed: set[int], form: Form,
              rows: tuple[int, ...] | None) -> tuple[int, ...]:
    """The product's entrywise producers, including a marked gated activation, before the first
    equation of another shape or kind or one another region holds (claimed); include their captured
    layout equations when nothing else reads them (a row statistic broadcast over the depth, a scale over
    the rows), each a stage a product holding its rows in the axes `rows` takes (`_lays`). A product whose
    left operand is not its rows (Xᵀ @ dY) has no prologue."""
    jaxpr, producer = index.jaxpr, index.producer
    lhs = jaxpr.eqns[start].invars[0]
    if form.transpose_lhs or not isinstance(lhs, jcore.Var):
        return ()
    shape, members, frontier = shape_of(lhs), set(), [lhs]
    while frontier:
        place = producer.get(frontier.pop())
        if place is None or place in members or place in claimed:
            continue
        producer_eqn = jaxpr.eqns[place]
        if not ((_elementwise(producer_eqn, shape) or activation_name(producer_eqn, shape))
                and _lays(producer_eqn, rows)) or any(map(is_bits, producer_eqn.invars)):
            continue
        members.add(place)
        frontier.extend(var for var in producer_eqn.invars if isinstance(var, jcore.Var))
    return tuple(sorted(members | _captured(index, sorted(members), members, claimed, rows)))


def regions(index: Index) -> tuple[Region, ...]:
    """Each product region of `index`'s body as `fused_program` finds it (`_regions`), before any is weighed:
    a caller weighing a region's variants itself (`fewer`, `analyzed`, over the same `index`, one a body as
    `recognize.recognized` takes it) starts from these. `fused_program` skips those an attention or
    recurrence region `recognize` writes holds an equation of."""
    if index.analysis.products is None:
        index.analysis.products = tuple(_regions(index))
    return index.analysis.products


def fewer(index: Index, region: Region) -> tuple[Region, ...]:
    """Every region of `region`'s product with stages fewer (`_fewer`, each stage it has dropped in turn:
    without its prologue, without its epilogue, the product alone), each once, whatever any launch decides,
    in the order `_taken` reaches them: a caller weighing them itself (`analyzed`) sees each one
    `fused_program` may weigh."""
    every = RegionDecision(taken=False, launchable=True, launched=True)
    return tuple(found for found, _ in _walked(index, region, lambda _: every))[1:]


def analyzed(index: Index, region: Region):
    """`region` of `index`'s body as `fused_program` weighs it (`_takes`): `fused_gemm.analysis` of the
    region replayed (`_replayed`, lowering bare products and kernel gradients directly so shared discovery
    observes their unbuilt direct call without running the fuser; a kernel gradient's chain as its launch's
    epilogue, `_chained_gradient`) over its inputs' types, each laid as its
    replay reads it (`_Laid`), its routes and both prices (`fused_gemm.Analysis`); a region of a program
    staged under x64 (the CPU arithmetic's float64 sums) analyzed under it, its 64-bit values as it states
    them, and under the mesh its values are typed on (`forms.meshed`: an Auto mesh's values in a pass run
    inside an Explicit region, a gathered loop's)."""
    from dew.nn.kernels import fused_gemm

    # A kernel gradient's chain weighed as the launch that runs it (`_chained_gradient`): an epilogue the
    # launch refuses refuses the region, its bare product weighed apart (`_fewer`).
    chain = _gradient_chain(index.jaxpr, region)
    replay = (_replayed(index.jaxpr, region, fused_gemm) if chain is None
              else _chained_gradient(index.jaxpr, region, chain, fused_gemm))
    with weighed_widths(region), forms.meshed((*region.inputs, *region.outputs)):
        return fused_gemm.analysis(replay, *_shapes(region.inputs, region.laid))


@contextlib.contextmanager
def weighed_widths(region: Region) -> Iterator[None]:
    """The x64 setting `region` is weighed under (`analyzed`), whatever the process's: on where any of its
    values is 64 bits wide, else off. A stored price's facts are re-asked under it (`fusion_prices.priced`),
    as its weighing read them. The facts read within reach every enclosing recording but the x64 setting
    itself (`_facts.x64`), which the region's widths answer, not the process: recorded, a program weighing a
    16-bit region within an x64 process held an answer its own context never gives, and compiled again at
    every call."""
    from dew import _facts

    wide = any(isinstance(var.aval, ShapedArray) and var.aval.dtype.itemsize == 8
               for var in (*region.inputs, *region.outputs))
    with _facts.answering(_facts.x64), jax.enable_x64(new_val=wide):
        yield


def decided(index: Index, region: Region, *, _base: tuple[Hashable, Hashable] | None = None
            ) -> RegionDecision:
    """`region` of `index`'s body as `fused_program` decides it (`_takes`), held for the region's type and
    context, lasting across processes where its key and fact reads are portable (`fusion_prices`).
    Its variants are weighed by the same rule, without copying the selection policy."""
    identity = index.structure(region.inputs, region.replayed, region.outputs)
    context = choice_context(_base)
    prologue = tuple(place in region.prologue for place in region.replayed)

    def weighed() -> RegionDecision:
        from dew.algebra import fusion_prices

        # Its probes' routes and launches are no program's: a report collects the calls a program runs, and
        # a program tracing a call for itself certifies its launches (`_cache.trial`).
        with generation.routes(alone=True), _cache.trial():
            return fusion_prices.priced(index, region, identity, context, lambda: _takes(index, region))

    return _cache.holding(_held, (identity, prologue, context), weighed, DECISIONS_HELD)


def taken(index: Index, region: Region, *, _base: tuple[Hashable, Hashable] | None = None) -> Region | None:
    """The region of `region`'s product `fused_program` selects to fuse, as it selects it (`_taken`):
    `region`, or the region of most stages of fewer that the pass's decisions reach (`decided`, each in one
    context, `_base`, computed once where the caller gives none), None where none is taken. A selection, not
    a written region: `fused_program` sets aside first a region an attention or recurrence region
    `recognize` writes holds an equation of (`regions`), and writes no selected region whose call's traced
    types differ from the program's (`_traced`, `_unwritten`)."""
    selection = _taken(index, region, choice_context(_base))
    return None if selection is None else selection[0]


def _regions(index: Index) -> list[Region]:
    """Each product of `jaxpr` (`product_form`), its prologue (`_prologue`) and the elementwise equations
    after it that read its values, each of the product's shape over operands that follow its tiles
    (`_elementwise`), up to the first equation outside them that reads one of their values, with the layout
    equations of its captured operands that no other equation reads (`CAPTURED`); a product of rows held in
    several axes the same, each stage one its replay over its rows flattened binds (`_lays`), the product
    alone where its stages read one value both laid flat and as written (`_laid_plan`), its kernel gradient
    alone. A prologue's equation nothing outside the region reads is replaced with it
    (`Region.places`); one something else reads stays in the program too. No stage reads bits from outside
    the region or makes bits read past it (`is_bits`)."""
    jaxpr, escaping = index.jaxpr, index.escaping
    found: list[Region] = []
    claimed: set[int] = set()
    for start, equation in enumerate(jaxpr.eqns):
        if (form := product_form(equation)) is None or start in claimed or not forms.one_mesh(equation):
            continue
        rows, alone = None, None
        if not form.grouped and len(shape_of(equation.invars[0])) > 2:
            # A product of rows held in several axes (a model's `[batch, sequence, features]`) is the
            # template's over its rows flattened, its region replayed so (`_Laid`); its kernel gradient,
            # whose rows it contracts, alone, its consumers XLA's after it (`gemm.gemm_t`'s).
            if not _flattens(equation, form):
                continue
            (out,) = equation.outvars
            alone = _planned(jaxpr, Region((start,), region_inputs(jaxpr, (start,)), (out,), start + 1, start,
                                           form))
            if form.transpose_lhs:
                if index.readers.get(out) or out in escaping:
                    found.append(alone)
                    claimed.add(start)
                continue
            rows = shape_of(equation.invars[0])[:-1]
        prologue = _prologue(index, start, claimed, form, rows)
        shape = shape_of(equation.outvars[0])
        # A stage making bits read past the region (its output a bool array) ends it there: rescanned
        # stopping at that stage until no output is bits (`is_bits`).
        stop = len(jaxpr.eqns)
        while (region := _epilogued_region(index, start, form, rows, prologue, shape, claimed, stop)) and (
                crossing := [index.producer[var] for var in region.outputs if is_bits(var)]):
            stop = min(crossing)
        if region is not None:
            if rows is not None and alone is not None:
                plan = _laid_plan(jaxpr, region, rows)
                # A value its stages read both laid flat and as written: the product alone.
                region = alone if plan is None else region._replace(laid=plan)
            # A sum over runs of its columns after its stages (a gated read of streams): its narrowed read,
            # which writes no value of its product's width (`_narrowed`), weighed first, the region as found
            # among its fewer (`_fewer`). Its launch reads its rows as written: a prologue (a gate's
            # activation) stays XLA's before it.
            bare = (_epilogued_region(index, start, form, rows, (), shape, claimed, stop) if prologue
                    else region)
            narrowed = None if bare is None else _narrowed(index, bare, claimed, plain=region)
            if narrowed is not None:
                found.append(narrowed)
                claimed.update(narrowed.places)
                continue
            found.append(region)
            claimed.update(region.places)
    return found


def is_bits(var: jcore.Var | jcore.Literal) -> bool:
    """Whether `var` is a program's array of bits (a bool), which no launch reads or writes: Mosaic GPU moves
    whole bytes between memories, a bool's element one bit (its transfers refuse a vector of fewer than
    eight). A region's stage reading one from outside it, or making one read past it, is its boundary
    (`_epilogued_region`); a mask a stage makes of the product and reads within the region stays in its
    registers (`jnp.where(product > 0, ...)`'s)."""
    return (isinstance(var, jcore.Var) and not isinstance(var, jcore.Literal) and forms.is_array(var)
            and forms.aval(var).dtype == jnp.bool_)


def _epilogued_region(index: Index, start: int, form: Form, rows: tuple[int, ...] | None,
                      prologue: tuple[int, ...], shape: tuple[int, ...], claimed: set[int],
                      stop: int) -> Region | None:
    """The region of the product at `start` (`_regions`): its `prologue`, the epilogue's stages after it up to
    the first equation reading its values that it cannot take (or none from `stop` on), their captured
    layouts, and the values read past them; None where nothing reads its values."""
    jaxpr, escaping = index.jaxpr, index.escaping
    equation = jaxpr.eqns[start]
    places, made, at = [start], set(equation.outvars), len(jaxpr.eqns)
    for place in range(start + 1, len(jaxpr.eqns)):
        later = jaxpr.eqns[place]
        if not any(isinstance(var, jcore.Var) and var in made for var in later.invars):
            continue
        # A product's epilogue takes each entry of its output from the same entry of its inputs: an
        # entrywise operation, or a remat name on such a value (`checkpoint_name`, a gate's projection
        # before its SwiGLU), which the launch's consumer hands out under its name (`fused_gemm._named`,
        # its residual, row 7131), where it ended the region (row 6102). A name on a prologue's value
        # stays its boundary: a producer's stage runs no name. A gated product's region (`_activation`) is
        # one too, its other projection a captured operand. So is a call of entrywise equations alone
        # (`_entrywise_called`: `jax.nn.silu`, jitted as JAX defines it), which the launch's consumer
        # opens as its own equations (`fused_gemm._rewritten_consumer`).
        # A stated block-scaled quantize of an epilogue's value is its last stage (`_quantizing`), as is a
        # sum of one over the product's columns (`_summing`).
        if place not in claimed and (_quantizing(later, made, shape, rows)
                                     or _summing(later, made, shape, rows)):
            places.append(place)
            made.update(later.outvars)
            break
        # A stage reading bits made outside it (a mask `jnp.where` reads) is its boundary (`is_bits`).
        if (place in claimed or place >= stop or any(is_bits(var) and var not in made for var in later.invars)
                or not ((_elementwise(later, shape) or _named_value(later, shape)
                         or activation_name(later, shape) or _entrywise_called(later, shape))
                        and _lays(later, rows))):
            at = place
            break
        places.append(place)
        made.update(later.outvars)
    captured = _captured(index, places[1:], set(places), claimed, rows)
    made.update(var for place in captured for var in jaxpr.eqns[place].outvars)
    places = sorted({*places, *captured})
    read_after = {var for later in jaxpr.eqns[places[-1] + 1:] for var in later.invars
                  if isinstance(var, jcore.Var)} | escaping
    outputs = tuple(var for place in places for var in jaxpr.eqns[place].outvars if var in read_after)
    if not outputs:
        return None
    computed = {*prologue, *places}
    made.update(var for place in prologue for var in jaxpr.eqns[place].outvars)
    inputs = tuple(dict.fromkeys(var for place in sorted(computed) for var in jaxpr.eqns[place].invars
                                 if isinstance(var, jcore.Var) and var not in made))
    replaced = tuple(sorted({*places, *_alone(index, prologue, computed)}))
    return Region(replaced, inputs, outputs, min(at, places[-1] + 1), start, form, prologue)


def _quantizing(equation: jcore.JaxprEqn, made: set[jcore.Var], shape: tuple[int, ...],
                rows: tuple[int, ...] | None) -> bool:
    """Whether `equation` quantizes a matrix product's epilogue value of its shape in blocks along its
    columns (`quantized.quantize_stage`: a stated MXFP8 or NVFP4 quantize, one span whatever route runs
    it): a region's last stage, the template's quantizing epilogue, its codes and scales the region's
    outputs."""
    from dew.nn.kernels.templates.gemm.quantized import quantize_stage

    return (rows is None and _lays(equation, rows) and bool(equation.invars)
            and isinstance(source := equation.invars[0], jcore.Var) and source in made
            and quantize_stage(equation, shape) is not None)


def _summing(equation: jcore.JaxprEqn, made: set[jcore.Var], shape: tuple[int, ...],
             rows: tuple[int, ...] | None) -> bool:
    """Whether `equation` sums a matrix product's epilogue value of its shape over its columns
    (`jnp.sum(f(x @ W), axis=-1)`): a region's last stage, the template's summing epilogue
    (`fused_gemm.Summing`: each 64 columns' row sums stored, `fused_gemm.SUMMED`, and summed after the
    launch), its sum the region's output and no value of the product's width written for it. A floating
    sum alone: the partials are fp32, which an integer sum past 2^24 does not hold."""
    return (rows is None and len(shape) == 2 and equation.primitive is jax.lax.reduce_sum_p
            and tuple(equation.params["axes"]) == (1,)
            and isinstance(source := equation.invars[0], jcore.Var) and source in made
            and shape_of(source) == shape and jnp.issubdtype(forms.aval(source).dtype, jnp.floating))


def _alone(index: Index, prologue: Sequence[int], computed: set[int]) -> tuple[int, ...]:
    """The equations of `prologue` a region computing `computed` replaces (`Region.places`): a prologue's
    equation goes with the region where only the region reads it and nothing kept reads it; one something
    else reads stays, and every one of the prologue it reads with it."""
    jaxpr, readers, escaping, producer = index.jaxpr, index.readers, index.escaping, index.producer
    kept = [place for place in prologue if any(not readers[var] <= computed or var in escaping
                                               for var in jaxpr.eqns[place].outvars)]
    held = set(kept)
    while kept:
        for var in jaxpr.eqns[kept.pop()].invars:
            source = producer.get(var) if isinstance(var, jcore.Var) else None
            if source is not None and source in prologue and source not in held:
                held.add(source)
                kept.append(source)
    return tuple(place for place in prologue if place not in held)


class _Narrowing(NamedTuple):
    """A product region whose epilogue ends in a sum over runs of its columns (`_narrowed`): its stages split
    the product's `ways * width` columns into `ways` streams of `width` (`split`, a reshape), read each
    stream beside values of that split shape from outside (`sides`) and sum the streams (`total`), as a
    gated read of a hyper-connection's streams does: written as one launch over its matrix's streams side
    by side a run at a time, its epilogue the narrowed read (`wide.Narrowed`), no value of the product's
    width written but its rounding where read past it."""

    ways: int
    width: int
    rounding: jcore.Var
    """The product as its epilogue reads it: its rounding (a narrowing convert right after it), or the
    product itself where it is its own 16-bit value."""
    chain: tuple[int, ...]
    """The places of its stages between the rounding and the split that the split reads through, each
    entrywise of the rounding alone: the epilogue's."""
    split: int
    tail: tuple[int, ...]
    """The places of its stages from the split on: each stream's, the sum, and the sum's own."""
    total: int
    sides: tuple[jcore.Var, ...]
    laid: tuple[int, ...]
    """The places of the layouts (`CAPTURED`) that make its sides of other values (the streams' normed rows
    reshaped to the split shape): bound again in the region before its launch (`Region.replayed`), each kept
    in the program for its other readers."""
    plain: Region
    """The region without the sum (`_epilogued_region`'s), its fewer (`_fewer`)."""


def _narrowed(index: Index, region: Region, claimed: set[int], *, plain: Region) -> Region | None:
    """`region` (`_epilogued_region`'s, ended at a reshape) with the stages after it where they split its
    product's columns into whole runs of streams and sum the streams (`_Narrowing`): a dense product of one
    dtype (`FORWARD`), its value read only through its rounding; between the rounding and the split, stages
    entrywise of it alone; from the split, stages entrywise over the split shape whose operands from
    outside are of that shape (`_Narrowing.sides`), then a sum over the streams' axis, then stages
    entrywise over the sum's shape; read past it only its last value, and its rounding or a stage of the
    chain, whose values the call forms again from the rounding it returns; `plain` the region weighed where
    it is not taken (`_fewer`). None where any of that fails."""
    from dew.nn.kernels.templates.gemm import wide

    if region.form != FORWARD:
        return None
    jaxpr, inside = index.jaxpr, set(region.places)
    made = {var for place in region.places for var in jaxpr.eqns[place].outvars}
    # The first equation past the region reading its values: the split, where it is one.
    at = min((reader for var in made for reader in index.readers.get(var, ()) if reader not in inside),
             default=None)
    if at is None or at in claimed:
        return None
    split = jaxpr.eqns[at]
    source = split.invars[0]
    if (split.primitive is not jax.lax.reshape_p or split.params.get("dimensions") is not None
            or not isinstance(source, jcore.Var) or source not in made):
        return None
    before, shape = shape_of(source), shape_of(split.outvars[0])
    if len(shape) != len(before) + 1 or shape[:-2] != before[:-1] or shape[-2] * shape[-1] != before[-1]:
        return None
    ways, width = shape[-2], shape[-1]
    # The streams a wide matrix interleaves, whole runs of its columns each (`wide.run_columns`).
    if ways not in (2, 4, 8) or width % wide.run_columns(ways):
        return None
    # The product as its epilogue reads it: a narrowing convert right after it, else its own 16-bit value.
    product = jaxpr.eqns[region.product]
    (value,) = product.outvars
    chain = [place for place in region.places if place != region.product]
    first = jaxpr.eqns[chain[0]] if chain else None
    wide_dtype = forms.aval(value).dtype
    narrow = None if first is None else forms.aval(first.outvars[0]).dtype
    if (first is not None and narrow is not None and first.primitive is jax.lax.convert_element_type_p
            and first.invars[0] is value and jnp.issubdtype(narrow, jnp.floating)
            and narrow.itemsize < wide_dtype.itemsize):
        rounding, rounds, chain = first.outvars[0], chain[:1], chain[1:]
    elif wide_dtype.itemsize == 2:
        rounding, rounds = value, []
    else:
        return None
    # The stages the split reads through, the epilogue's; any other (a reverse's residual of the chain's
    # values, a logistic's derivative) stays the program's, past the launch, reading what it returns.
    made_at = {var: place for place in chain for var in jaxpr.eqns[place].outvars}
    through, frontier = set(), [source]
    while frontier:
        place = made_at.get(frontier.pop())
        if place is not None and place not in through:
            through.add(place)
            frontier += [var for var in jaxpr.eqns[place].invars if isinstance(var, jcore.Var)]
    chain = [place for place in chain if place in through]
    known = {rounding}
    for place in chain:
        equation = jaxpr.eqns[place]
        if not all(not isinstance(var, jcore.Var) or var in known for var in equation.invars):
            return None
        known.update(equation.outvars)
    if source not in known or (streamed := _narrowed_tail(index, at, shape, made, claimed)) is None:
        return None
    tail, sides, total = streamed
    # A side the program lays out to the split shape from another value (the streams' normed rows, which a
    # reverse reads too): laid again in the region from that value, the program's layout kept for its other
    # readers, so the region is written where its rounding is first read whatever comes between.
    places = sorted({region.product, *rounds, *chain, *tail})
    # Only a layout of a value made outside the region: one of the region's own (a read gated by its own
    # rounding) is read after the launch makes it, an input the region cannot take.
    inside = {var for place in places for var in jaxpr.eqns[place].outvars}
    laid = [index.producer[var] for var in sides
            if var in index.producer and jaxpr.eqns[index.producer[var]].primitive in CAPTURED
            and not any(atom in inside for atom in jaxpr.eqns[index.producer[var]].invars
                        if isinstance(atom, jcore.Var))]
    covered = set(places)

    def read_past(var) -> bool:
        return var in index.escaping or any(reader not in covered for reader in index.readers.get(var, ()))

    final = jaxpr.eqns[tail[-1]].outvars
    # The split's view of the chain's value, which a reverse reads too (the streams' product's cotangent), is
    # formed again past the launch, as the chain's values are.
    known.update(split.outvars)
    if any(read_past(var) and var not in final and var not in split.outvars
           for place in tail for var in jaxpr.eqns[place].outvars):
        return None
    # Read past the launch only what it forms again from its rounding (an unrounded product read past it is
    # no region's).
    kept = [var for place in (region.product, *rounds, *chain, at) for var in jaxpr.eqns[place].outvars
            if read_past(var)]
    if any(var not in known for var in kept) or not any(map(read_past, final)):
        return None
    outputs = (*kept, *final)
    inputs = region_inputs(jaxpr, sorted({*places, *laid}))
    readers = [reader for var in outputs for reader in index.readers.get(var, ()) if reader not in covered]
    written = min([*readers, places[-1] + 1])
    if any((made_at := index.producer.get(var)) is not None and made_at >= written for var in inputs):
        return None
    plan = _Narrowing(ways, width, rounding, tuple(chain), at, tuple(tail), total, tuple(sides), tuple(laid),
                      plain)
    return Region(tuple(places), inputs, outputs, written, region.product, region.form, narrowed=plan)


def _narrowed_tail(index: Index, at: int, shape: tuple[int, ...], made: set[jcore.Var], claimed: set[int]
                   ) -> tuple[list[int], list[jcore.Var], int] | None:
    """The stages from the split at `at` (`_narrowed`): entrywise ones over its `shape` whose operands from
    outside are of that shape and made outside the region (`made`), its sides; a sum over the streams' axis;
    then entrywise ones over the sum's shape; the places (the split's first), the sides and the sum's place,
    None where no sum follows."""
    jaxpr = index.jaxpr
    tail, sides, total, summed = [at], [], None, ()
    reached = set(jaxpr.eqns[at].outvars)
    for place in range(at + 1, len(jaxpr.eqns)):
        equation = jaxpr.eqns[place]
        if not any(isinstance(var, jcore.Var) and var in reached for var in equation.invars):
            continue
        outside = [var for var in equation.invars if isinstance(var, jcore.Var) and var not in reached]
        if place in claimed or any(is_bits(var) for var in (*equation.invars, *equation.outvars)):
            break
        if total is None and _elementwise(equation, shape) and all(
                shape_of(var) == shape and var not in made for var in outside):
            sides += [var for var in outside if var not in sides]
        elif (total is None and equation.primitive is jax.lax.reduce_sum_p and not outside
              and tuple(equation.params["axes"]) == (len(shape) - 2,)):
            total, summed = place, shape_of(equation.outvars[0])
        elif total is not None and not outside and _elementwise(equation, summed):
            pass
        else:
            break
        tail.append(place)
        reached.update(equation.outvars)
    return None if total is None else (tail, sides, total)


def stages_bound(equations: Sequence[jcore.JaxprEqn], values: dict, tile: tuple[int, ...] | None = None
                  ) -> dict:
    """`values` with each of `equations` bound in order over the values it reads (`bound`), a literal by its
    own value: a narrowed read's stages, over a tile or a whole value alike. Over a launch's tiles of shape
    `tile`, each states nothing of the whole value's shape: a call an epilogue opens (`_called_body`: Dew's
    logistic) runs its body's equations so, a scalar's spread (`spread_scalar`) lays it over the tile, and
    no equation states a placement, which a tile has none of."""
    for equation in equations:
        operands = [atom.val if isinstance(atom, jcore.Literal) else values[atom] for atom in equation.invars]
        if tile is None:
            made = bound(equation, operands)
        elif (body := _called_body(equation)) is not None:
            inner = stages_bound(body.eqns, dict(zip(body.invars, operands, strict=True)), tile)
            made = [atom.val if isinstance(atom, jcore.Literal) else inner[atom] for atom in body.outvars]
        elif spread_scalar(equation):
            made = [jnp.broadcast_to(operands[0], tile)]
        else:
            from dew.algebra import terms

            # Under the launch's own mesh, never the traced program's (a map's run within `manual_map`).
            mesh = jax.sharding.get_abstract_mesh()
            unplaced = equation.replace(ctx=terms.meshed_context(equation.ctx, mesh))
            made = bound(unplaced, operands, {name: None if name == "sharding" else value
                                              for name, value in equation.params.items()})
        values.update(zip(equation.outvars, made, strict=True))
    return values


def spread_scalar(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` lays a scalar over an array's shape (`broadcast_in_dim` of a rank-0 value: a
    learning rate over a leaf, a literal over a tile), which a map over tiles lays over each tile."""
    return (equation.primitive is jax.lax.broadcast_in_dim_p and len(equation.invars) == 1
            and not shape_of(equation.invars[0]))


def _narrowed_epilogue(jaxpr: jcore.Jaxpr, region: Region, sides: Sequence, *, saved: bool, returned: bool):
    """The narrowed read of `region` (`_Narrowing`) as its launch's epilogue (`wide.Narrowed`) over `sides`
    (arrays or their types, each `[rows, ways, width]`, a `runs` side): each stream's stages over its part of
    the rounding and its tile of each side, summed over the streams as the program's sum is, then the sum's
    stages; the rounding `saved` for a reverse pass, `returned` where the program reads it past the
    launch."""
    from dew.nn.kernels.templates.axes import RUNS
    from dew.nn.kernels.templates.gemm import wide
    from dew.nn.kernels.templates.hooks import Hook, Side

    plan = region.narrowed
    assert plan is not None
    chain = [jaxpr.eqns[place] for place in plan.chain]
    split = jaxpr.eqns[plan.split]
    streams = [jaxpr.eqns[place] for place in plan.tail if plan.split < place < plan.total]
    total = jaxpr.eqns[plan.total]
    after = [jaxpr.eqns[place] for place in plan.tail if place > plan.total]
    (final,) = jaxpr.eqns[plan.tail[-1]].outvars
    ways, count = plan.ways, len(plan.sides)

    def combine(*tiles):
        parts, rows = tiles[:ways], tiles[ways:]

        def read(way):
            values = stages_bound(chain, {plan.rounding: parts[way]}, parts[way].shape)
            values[split.outvars[0]] = values[split.invars[0]]
            # A runs side's tile of this stream, laid as the stream's part is (its run axis of one dropped).
            values.update(zip(plan.sides, (rows[side * ways + way].reshape(parts[way].shape)
                                           for side in range(count)), strict=True))
            return stages_bound(streams, values, parts[way].shape)[total.invars[0]]

        # The streams summed in their order, as the program's sum adds them.
        summed = read(0)
        for way in range(1, ways):
            summed = summed + read(way)
        return stages_bound(after, {total.outvars[0]: summed}, summed.shape)[final]

    epilogue = wide.Narrowed(combine, ways, forms.aval(final).dtype, rounded=forms.aval(plan.rounding).dtype,
                             saved=saved, returned=returned)
    return Hook(epilogue, tuple(Side(side, ("rows", RUNS, "columns")) for side in sides))


def _narrowed_call(jaxpr: jcore.Jaxpr, region: Region) -> Callable:
    """`region`'s call where it ends in a narrowed read (`_Narrowing`): its product one launch over its
    matrix's streams side by side a run at a time (`wide.interleaved`), its epilogue the read
    (`_narrowed_epilogue`), its rows flattened; the rounding it returns where the program reads it past the
    launch laid back in the matrix's own column order, and each stage to the split read past it formed again
    from that rounding, as the program forms it (the chain's and the split's)."""
    from dew.nn.kernels import gemm
    from dew.nn.kernels.templates.gemm import wide

    plan = region.narrowed
    assert plan is not None
    product = jaxpr.eqns[region.product]
    (final,) = jaxpr.eqns[plan.tail[-1]].outvars
    kept = [var for var in region.outputs if var is not final]
    formed = [jaxpr.eqns[place] for place in (*plan.chain, plan.split)]
    ways, width, run = plan.ways, plan.width, wide.run_columns(plan.ways)
    rounded, out = forms.aval(plan.rounding).dtype, forms.aval(final).dtype

    def call(*inputs):
        values = dict(zip(region.inputs, inputs, strict=True))
        lhs, matrix = (values[var] for var in product.invars[:2] if isinstance(var, jcore.Var))
        rows = lhs.shape[:-1]
        streams = wide.interleaved(*(matrix[:, way * width:(way + 1) * width] for way in range(ways)))
        stages_bound([jaxpr.eqns[place] for place in plan.laid], values)
        sides = [values[var].reshape(-1, ways, width) for var in plan.sides]
        hook = _narrowed_epilogue(jaxpr, region, sides, saved=True, returned=bool(kept))
        assumed = generation.assumption()
        made = gemm.gemm(lhs.reshape(-1, lhs.shape[-1]), streams, None, epilogue=hook,
                         out_dtype=out, out_dtypes=(rounded, out), precision=product.params["precision"],
                         interpret_on_cpu=assumed is not None and assumed.interpreted)
        values[final] = made[-1].reshape(*rows, width)
        if kept:
            # The matrix's own column order: each stream's runs back in place.
            rounding = made[0].reshape(-1, width // run, ways, run).transpose(0, 2, 1, 3)
            values[plan.rounding] = rounding.reshape(*rows, ways * width)
            stages_bound(formed, values)
        return tuple(values[var] for var in region.outputs)

    return call


def _narrowed_takes(index: Index, region: Region) -> RegionDecision:
    """Whether `region`'s narrowed read (`_narrowed_call`) is taken (`_takes`): its launch the template's
    (its selector's choice, nothing refused), and its price below the region apart (`fused_gemm.priced`): its
    launch at the tile it derives through the read (`fused_gemm.launch_seconds`, the epilogue's work and its
    sides' reads its own) against the product's plain launch and XLA's fusion of the stages after it, each
    reading and writing what it does. Its epilogue a product's (`fused_gemm.EPILOGUE`, as `fused_gemm._stage`
    selects one): a call naming XLA's for it keeps the region as written."""
    from dew.nn.kernels import fused_gemm, gemm
    from dew.nn.kernels.selection import KernelRefused, select

    plan = region.narrowed
    assert plan is not None
    if select(fused_gemm.EPILOGUE, fused_gemm.Tiling((plan.ways, plan.width))).kernel != 'fused':
        named = fused_gemm.Analysis(None, None, None, refused="the call names XLA's for a product's epilogue")
        return RegionDecision(taken=False, launchable=False, launched=True, analysis=named)
    shapes = _shapes(region.inputs)
    try:
        with (weighed_widths(region), forms.meshed((*region.inputs, *region.outputs)),
              generation.routes(alone=True) as found, gemm.unbuilt()):
            jax.eval_shape(_narrowed_call(index.jaxpr, region), *shapes)
    except KernelRefused as refusal:
        refused = fused_gemm.Analysis(None, None, None, refused=str(refusal))
        return RegionDecision(taken=False, launchable=False, launched=True, analysis=refused)
    launch = next((route for route in reversed(found) if route.choice == "grouped_matmul"), None)
    template = launch is not None and launch.refusal is None and launch.kernel != "xla"
    fused, apart, cheaper = _narrowed_priced(index, region)
    return RegionDecision(taken=template and cheaper, launchable=False, launched=True,
                          analysis=fused_gemm.Analysis(None, None, launch, fused, apart, cheaper))


def _narrowed_priced(index: Index, region: Region) -> tuple[float | None, float | None, bool]:
    """`region`'s narrowed read priced both ways (`fused_gemm.priced`): fused, its launch's walk through the
    read at the tile it derives (`fused_gemm.launch_seconds`); apart, the product's plain launch, then the
    stages after it as XLA fuses them, writing the product's rounding and reading it back."""
    from dew.nn.kernels import fused_gemm

    jaxpr, plan = index.jaxpr, region.narrowed
    assert plan is not None
    target = generation.gpu_target()
    product = jaxpr.eqns[region.product]
    lhs, (value,) = product.invars[0], product.outvars
    (rows, depth), width = (math.prod(shape_of(lhs)[:-1]), shape_of(lhs)[-1]), plan.ways * plan.width
    dtype, precision = jnp.dtype(forms.aval(lhs).dtype), product.params["precision"]
    (final,) = jaxpr.eqns[plan.tail[-1]].outvars
    rounded, out = forms.aval(plan.rounding).dtype, forms.aval(final).dtype
    kept = [var for var in region.outputs if var is not final]
    sides = [jax.ShapeDtypeStruct((rows, plan.ways, plan.width), forms.aval(var).dtype)
             for var in plan.sides]
    # The launch a forward runs: its rounding stored only where the program reads it past the launch (a
    # reverse's residual alone is no forward's store, `wide.Narrowed.unsaved`).
    hook = _narrowed_epilogue(jaxpr, region, sides, saved=bool(kept), returned=bool(kept))
    walks = (fused_gemm.launch_seconds(rows, depth, width, dtype, precision, paired=False, epilogue=hook,
                                       out_dtypes=(rounded, out) if kept else (out,), target=target),
             fused_gemm.launch_seconds(rows, depth, width, dtype, precision, paired=False, epilogue=None,
                                       out_dtypes=(forms.aval(value).dtype,), target=target))
    stages = [place for place in region.places if place != region.product]
    consumers = window(jaxpr, (value, *plan.sides), stages, region.outputs)
    nbytes = sum(math.prod(shape_of(var)) * forms.aval(var).dtype.itemsize for var in region.outputs)
    side_bytes = sum(math.prod(side.shape) * side.dtype.itemsize for side in sides)
    return fused_gemm.priced(fused_gemm.Region(
        rows=rows, depth=depth, width=width, operands=dtype, result=forms.aval(value).dtype,
        precision=precision,
        operand_bytes=float((rows + width) * depth * dtype.itemsize), consumers=consumers,
        captured_bytes=float(side_bytes), output_bytes=float(nbytes), launches=walks), target)


def window(jaxpr: jcore.Jaxpr, inputs: Sequence, places: Sequence[int], outputs: Sequence) -> jcore.Jaxpr:
    """The open portion of a body evaluated by a recognition proof or replayed by a launch."""
    debug = (jaxpr.debug_info._replace(arg_names=None, result_paths=None) if jaxpr.debug_info is not None
             else jcore.DebugInfo("algebra", "window", None, None))
    equations = [jaxpr.eqns[place] for place in places]
    return jcore.Jaxpr([], list(inputs), list(outputs), equations, debug_info=debug)


def _replayed(jaxpr: jcore.Jaxpr, region: Region, fused_gemm, selected=None):
    """Run a product's region with the template product and the tile's layout rules."""
    body = window(jaxpr, region.inputs, region.replayed, region.outputs)
    product = jaxpr.eqns[region.product]
    issue = bound if region.laid is None else region.laid.bound

    def stage(equation, operands):
        if equation is product:
            (traced,) = _shapes(equation.outvars)
            return [_product(region.form, operands, equation.params["precision"], traced.dtype,
                             fused_gemm, direct=_is_direct(region), selected=selected)]
        if (activation := activation_name(equation)) is not None:
            from dew.nn import activations

            return [activations.gated_hook(activation)(*operands)]
        return issue(equation, operands)

    def replay(*inputs):
        return tuple(interpreted(body, (), inputs, stage))

    return replay


def _rows(jaxpr: jcore.Jaxpr, region: Region) -> tuple[int, ...] | None:
    """The axes `region`'s product holds its rows in where they are several (`product_form`), over which it
    replays flattened (`_Laid`); None for a matrix's rows, a grouped product's, or a kernel gradient's,
    which `_product` flattens itself."""
    lhs = shape_of(jaxpr.eqns[region.product].invars[0])
    return lhs[:-1] if len(lhs) > 2 and not region.form.grouped and not region.form.transpose_lhs else None


class _Laid(NamedTuple):
    """The layout plan of a region whose product holds its rows in the axes `rows` (`_rows`): its replay
    runs over them flattened, as a matrix's region's does, every value it makes and each input in `flat`
    laid flat (`_flat_shape`), every other input (the product's matrix, a reshape's or a broadcast's
    operand it reads as written) as written (`_reads`). The one account of the region's values: what its
    stages are (`_lays`, `_laid_plan`), the types its weighing reads (`analyzed`), the values its call lays
    flat and back outside its launch (`_laid`), and each equation its replay binds (`bound`)."""

    rows: tuple[int, ...]
    flat: frozenset[jcore.Var]

    def aval(self, aval: ShapedArray) -> ShapedArray:
        """`aval` laid flat: its shape `_flat_shape`'s, its sharding's spec its first row axis's and its
        last's (`_placeable`: no other row axis is placed), its manual axes, reduced and unreduced ones its
        own."""
        laid = _flat_shape(aval.shape, self.rows)
        return aval if laid == aval.shape else aval.update(shape=laid,
                                                            sharding=self.sharding(aval.sharding, aval.shape))

    def sharding(self, sharding, shape: tuple[int, ...]):
        """`sharding`, a value's of `shape`, laid flat as the value is (`aval`)."""
        given = sharding.spec
        spec = (*given.partitions, *(None,) * (len(shape) - len(given.partitions)))
        kept = spec[:1] if shape == self.rows else (spec[0], spec[-1])
        return sharding.update(spec=jax.sharding.PartitionSpec(
            *kept, reduced=given.reduced, unreduced=given.unreduced, unreduced_kind=given.unreduced_kind))

    def bound(self, equation: jcore.JaxprEqn, operands: Sequence) -> list:
        """`equation` bound over `operands` as the plan lays them (`_reads`), as `programs.on_tile` binds a
        program on a tile: a shape it states and its result's sharding laid flat, a broadcast's dimensions
        mapped onto its operand as read, and a program it runs (an entrywise call's) retraced at the laid
        types."""
        params = dict(equation.params)
        for key in ("shape", "new_sizes"):
            if isinstance(params.get(key), tuple):
                params[key] = _flat_shape(tuple(params[key]), self.rows)
        if isinstance(params.get("sharding"), jax.sharding.NamedSharding):
            (out,) = equation.outvars
            params["sharding"] = self.sharding(params["sharding"], shape_of(out))
        if equation.primitive is jax.lax.broadcast_in_dim_p:
            (laid, *_), (operand,) = _reads(equation, self.rows) or (False,), operands
            columns = (len(params["shape"]) - 1,) if jnp.ndim(operand) else ()
            params["broadcast_dimensions"] = tuple(range(jnp.ndim(operand))) if laid else columns

        def retraced(program):
            def evaluated(*values):
                held = dict(zip(program.constvars, program.consts, strict=True)) | dict(
                    zip(program.invars, values, strict=True))
                for inner in program.eqns:
                    given = [atom.val if isinstance(atom, jcore.Literal) else held[atom]
                             for atom in inner.invars]
                    held.update(zip(inner.outvars, self.bound(inner, given), strict=True))
                return [atom.val if isinstance(atom, jcore.Literal) else held[atom]
                        for atom in program.outvars]

            return jax.make_jaxpr(evaluated)(*(forms.typed(self.aval(aval)) for aval in program.in_avals
                                               if isinstance(aval, ShapedArray)))

        return bound(equation, operands, with_bodies(params, retraced))


def _laid_plan(jaxpr: jcore.Jaxpr, region: Region, rows: tuple[int, ...]) -> _Laid | None:
    """`region`'s layout plan over its rows `rows` (`_Laid`): each value its stages read laid flat or as
    written (`_reads`), the same way by every stage, a value the region makes laid flat; None where a stage
    reads one both ways or one as written that the region makes (a reshape of a laid value), or a laid
    value lies otherwise than flat as placed (`_placeable`)."""
    made: set[jcore.Var] = set()
    reads: dict[jcore.Var, bool] = {}
    for place in region.replayed:
        equation = jaxpr.eqns[place]
        found = _reads(equation, rows, product=place == region.product)
        if found is None:
            return None
        for var, laid in zip(equation.invars, found, strict=True):
            if not isinstance(var, jcore.Var):
                continue
            if (var in made and not laid) or reads.setdefault(var, laid) != laid:
                return None
        made.update(equation.outvars)
    laid = {var for var, flat in reads.items() if flat} | made
    if not all(_placeable(forms.aval(var), rows) for var in laid if len(shape_of(var)) > 1):
        return None
    return _Laid(rows, frozenset(var for var in laid if var not in made))


def _planned(jaxpr: jcore.Jaxpr, region: Region) -> Region:
    """`region` with its layout plan (`Region.laid`, `_laid_plan`) where its product holds its rows in several
    axes (`_rows`): every region `_regions` finds, and each with a stage fewer (`_fewer`), has one."""
    rows = _rows(jaxpr, region)
    if rows is None:
        return region
    plan = _laid_plan(jaxpr, region, rows)
    if plan is None:
        raise ValueError(f"a region of rows held in the axes {rows} that no replay over them flattened lays")
    return region._replace(laid=plan)


def _laid(region: Region, call: Callable) -> Callable:
    """`call`, `region` replayed over its rows flattened, as a function of the region's own inputs and
    outputs: each input its plan lays flat (`_Laid.flat`) laid so before it and each output laid back after
    it, outside any launch it fuses, whose tiles no reshape enters."""
    plan = region.laid
    if plan is None:
        return call

    def flattened(*inputs):
        made = call(*(value.reshape(_flat_shape(shape_of(var), plan.rows)) if var in plan.flat else value
                      for var, value in zip(region.inputs, inputs, strict=True)))
        return tuple(value.reshape(shape_of(var)) for var, value in zip(region.outputs, made, strict=True))

    return flattened


def _product(form: Form, operands: list, precision, out_dtype, fused_gemm, *,
             direct: bool = False, selected=None, epilogue: Callable | None = None) -> jax.Array:
    """A product of `form` over its equation's `operands` as the template computes it, at the dot's own
    precision and result dtype: `fused_gemm.product` where its consumers may be the launch's epilogue (x @
    W and dy @ Wᵀ, each group's rows times its matrix where grouped), `gemm.gemm` directly when `direct`
    (a bare product with no prologue or epilogue; its launch `selected` where given), and `gemm.gemm_t`
    for a kernel gradient (its consumers after it in XLA, but an entrywise `epilogue` of its fp32 sums,
    `_chained_gradient`), whose dense product is its one group's."""
    from dew.nn.kernels import gemm

    lhs, rhs, *sizes = operands
    if not form.grouped and lhs.ndim > 2:
        # Rows held in several axes (`product_form`): the product of them flattened, laid back over them.
        rows, depth = lhs.shape[:-1], lhs.shape[-1]
        rhs = rhs.reshape(-1, rhs.shape[-1]) if form.transpose_lhs else rhs
        made = _product(form, [lhs.reshape(-1, depth), rhs], precision, out_dtype, fused_gemm, direct=direct,
                        selected=selected, epilogue=epilogue)
        return made if form.transpose_lhs else made.reshape(*rows, made.shape[-1])
    assumed = generation.assumption()
    interpret_on_cpu = assumed is not None and assumed.interpreted
    if form.transpose_lhs:
        made = gemm.gemm_t(lhs, rhs, sizes[0] if form.grouped else None, out_dtype=out_dtype,
                           precision=precision, interpret_on_cpu=interpret_on_cpu, epilogue=epilogue)
        return made if form.grouped else made[0]
    if direct:
        return gemm.gemm(lhs, rhs, sizes[0] if form.grouped else None, transpose_rhs=form.transpose_rhs,
                         out_dtype=out_dtype, precision=precision, interpret_on_cpu=interpret_on_cpu,
                         selected=selected)
    return fused_gemm.product(lhs, rhs, *sizes, transpose_rhs=form.transpose_rhs, precision=precision,
                              out_dtype=out_dtype, interpret_on_cpu=interpret_on_cpu)


def _shapes(variables: Sequence[jcore.Var], plan: _Laid | None = None, *,
            placed: bool = False) -> list[jax.ShapeDtypeStruct]:
    """Each of `variables` as its type (each a region's value, an array's, `forms.typed`), unplaced outside a
    manual mesh but `placed`: the fusion's proof replays its product regions over unplaced operands; laid
    flat where `plan` lays it (`_Laid.aval`)."""
    return [forms.typed(plan.aval(var.aval) if plan is not None and var in plan.flat else var, placed=placed)
            for var in variables if isinstance(var.aval, ShapedArray)]


class RegionDecision(NamedTuple):
    """A product region's weighing (`_takes`): whether it is fused; whether its product's launch may be the
    template's without its prologue, so the region without it could be (`fused_program`): unless its launch
    is XLA's for a reason no prologue enters (`_xla_whatever_its_prologue`). A launch XLA's because the
    prologue's resources refused the template, or one no analysis reached (a stage refused first,
    `fused_gemm.Analysis.refused`), may be. And whether its launch may be the template's without its
    epilogue (`launched`), so the region without it could be: the template's or undecided, or XLA's by its
    selector with an epilogue stated, which keys a cell of its own where a receipt timed it
    (`grouped_cells.EPILOGUED`: the product's cell without it another); not XLA's by the call's naming it."""

    taken: bool
    launchable: bool
    launched: bool
    analysis: fused_gemm.Analysis | None = None
    """What the region was weighed by (`analyzed`: each stage's route, both prices, residency, a refusal),
    held with the decision, so a search reading it prices no region again; None for no region's (`fewer`'s
    walk of every variant)."""
    candidate: Candidate | None = None
    """Where the region is a whole step's A/B to decide (`_candidate`), what priced it so: its launch XLA's by
    a measured cell, its nearest receipt's ratio still pricing it fused cheaper than its product and its
    epilogue apart; None for every other region. Taken (its ratio within `BEHIND`), it is written with its
    launch named the template's (`_written_product`); not taken, the pass reports it (`_listed`), a step's
    routes listing it."""


BEHIND = 1.15
"""How far behind XLA's dot a template's product may run on its own, its receipt's ratio, and still take a
region its fused price at that ratio wins (`_takes`; kernel-templates.md §6: a template behind its reference
past parity takes the default where its fused region's price beats the reference's region, up to about 15%
behind, the whole step's A/B confirming it)."""


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A region a whole step's A/B decides (`RegionDecision.candidate`): the template's ratio to XLA's dot its
    matrix's nearest receipt timed (`grouped_cells.timed_ratio`, of its operands' and stored dtypes: an
    estimate for this call, timed at `timed_rows`, no measurement of its own cell), and the region's prices
    in seconds, fused at that ratio and its product and epilogue apart."""

    ratio: float
    timed_rows: int
    fused: float
    apart: float


_held: collections.OrderedDict[Hashable, Held[RegionDecision]] = collections.OrderedDict()


LOWERED_AS_REWRITTEN: contextvars.ContextVar[bool] = contextvars.ContextVar("lowered_as_rewritten",
                                                                            default=False)
"""Whether the program the pass rewrites lowers as rewritten, no transformation applied past it: the compile
point's (`program.rewritten_program`), not a program rewritten as it traces (`program.rewritten`: a jit of
Dew's under an eager transformation or within another trace), which a `jax.jvp` outside it may differentiate
in forward mode. A kernel that defines its reverse-mode derivative alone (`attention_kernels.reverse_only`:
cuDNN's, the TPU's) replaces a program's own call only where it is set, or where Dew's call supplies the
kernel's JVP (`attention.forward_mode_attention`): elsewhere the replacement would refuse a JVP the program as
written takes. Set, it is a context variable every held decision's key reads
(`options.trace_context`)."""


def choice_context(base: tuple[Hashable, Hashable] | None = None) -> tuple[Hashable, Hashable]:
    """The context a kernel of Dew's is chosen in, which every held kernel decision of the algebra's keys
    (`_cache.holding`: a region's fusion, its written program, a recognition, an attention call's kernel):
    the derivation's (`setting.context`: the mesh, the target priced for, the numerics and precision) beside
    the thread's trace context less the contexts a trace reads only as facts (`options.trace_context`'s
    `facts_apart`: the device a launch is certified on), reusing a precomputed `base` where given. Those facts
    and the individual launch refusals are recorded and validated per entry by `_cache.holding`
    (`_facts.traced_fact`, `report.refusals_of`), so a refusal on one launch invalidates only entries that
    read that launch's refusals, and a region traced inside a certifying block is the one traced outside it
    where its facts answer alike (keyed on the device, a step's 41 written regions traced 119 times)."""
    if base is not None:
        return base
    from dew.algebra import setting
    from dew.nn.kernels.options import trace_context

    return setting.context(), trace_context(facts_apart=True)


def _takes(index: Index, region: Region) -> RegionDecision:
    """Whether the region is fused (`fused_gemm.analysis`): its product's launch the template's (its
    selector's choice, or a call's, `generation.chosen`), its prologue and epilogue the kernel's, nothing
    refused, fused the cheaper (`fused_gemm.Analysis.cheaper`), and its launch keeping with them the
    residency it takes without (`fused_gemm.Analysis.resident`: KERNEL-TEMPLATES-13, row 9032); and whether
    its launch may be the template's without its prologue (`RegionDecision`). The prices are a roofline on the
    part's rates (each stage's units overlapped, plus the fixed launch), not the derived tile's walk: on a
    cell where the launch is not declared for the template (`grouped_matmul.DECLARED`, per generation) they
    favour fusion more than measurement does, so a region whose launch the selector gives XLA is never fused
    by price alone; a call naming the template (an A/B's arm) fuses it. Where that measured cell's receipt
    states the template's ratio `r` to XLA's dot and the region at it weighs cheaper fused
    (`found.fused_seconds * r < found.unfused_seconds`, `_candidate`), the template takes it while it runs at
    most `BEHIND` behind XLA's dot (`r <= BEHIND`), its launch named the template's where it is written
    (`_fusing`): the whole step's A/B then confirms it. Further behind, it stays XLA's, a candidate for that
    A/B, its fusions counted."""
    if region.narrowed is not None:
        return _narrowed_takes(index, region)
    found = analyzed(index, region)

    def kernel(route) -> bool:
        return route is not None and route.refusal is None and route.kernel != "xla"

    launchable = not _xla_whatever_its_prologue(found.launch)
    # A launch XLA's with its epilogue in it may be the template's without it: an epilogue keys a cell of its
    # own where a receipt timed it (`grouped_cells.EPILOGUED`), the bare product's cell another. An epilogue
    # the kernel declined keys no cell: a launch decided XLA's beside it is XLA's without it.
    launched = found.launch is None or kernel(found.launch) or (
        kernel(found.epilogue) and found.launch.forced is None)
    routes = [found.launch, *([found.prologue] if region.prologue else [])]
    if found.epilogue is None and not region.prologue:
        # No stage to weigh (a bare product, a kernel gradient's): its launch's selector decides alone.
        return RegionDecision(all(map(kernel, routes)), launchable, launched, found)
    # A prologue the template refuses (a row normalized from float32 to bfloat16, `dtype_changes`) is no
    # region's: the region without it is weighed instead (`fused_program`). Each stage it holds is weighed by
    # price, a prologue's as an epilogue's (`fused_gemm.priced`: the operand formed in the launch, not
    # written whole and read back).
    stages = (*routes, *([found.epilogue] if found.epilogue is not None else []))
    # A neighbour joins the kernel only where the kernel with it keeps its residency (KERNEL-TEMPLATES-13, row
    # 9032: `fused_gemm.Analysis.resident`); refused for it, the region is still weighed without its stages.
    # Fused where it is the cheaper (`fused_gemm.Analysis.cheaper`: no more work no rule prices than XLA's).
    taken = all(map(kernel, stages)) and found.cheaper and found.resident
    if taken or not all(map(kernel, stages[1:])) or not kernel(found.epilogue):
        return RegionDecision(taken, launchable, launched, found)
    candidate = _candidate(index, region, found)
    return RegionDecision(candidate is not None and candidate.ratio <= BEHIND, launchable, launched, found,
                          candidate=candidate)


def _candidate(index: Index, region: Region, found) -> Candidate | None:
    """Whether `region`, its epilogue the kernel's and its residency kept with it, is a whole step's A/B to
    decide (`RegionDecision.candidate`): its product's launch XLA's by a measured cell (a forward's or an
    input gradient's, `grouped_matmul.DECLARED`) whose matrix a receipt timed as a bare product of its
    operands' dtype storing what the region stores (`grouped_cells.timed_ratio`, the timed rows nearest its
    own: an estimate for this call; a dot summing into fp32 whose epilogue casts it to bf16 stores bf16, as a
    bf16-out receipt's product does, its sum in fp32 too), and the region fused at that ratio `r` the cheaper
    (`found.fused_seconds * r < found.unfused_seconds`: the product and its epilogue apart)."""
    from dew.nn.kernels import grouped_cells

    launch, fused, apart = found.launch, found.fused_seconds, found.unfused_seconds
    refusal = None if launch is None else launch.refusal
    if (launch is None or refusal is None or refusal.code != "measured" or launch.forced is not None
            or not found.resident or region.form.grouped or region.form.transpose_lhs or fused is None
            or apart is None):
        return None
    product = index.jaxpr.eqns[region.product]
    lhs, matrix = product.invars[:2]
    written = {dtype_of(var) for var in region.outputs}
    operands = dtype_of(lhs)
    stored = written.pop() if len(written) == 1 else dtype_of(product.outvars[0])
    if operands is None or stored is None:
        return None
    made = grouped_cells.Made.INPUT_GRADIENT if region.form.transpose_rhs else grouped_cells.Made.FORWARD
    shape = shape_of(matrix)
    rows = math.prod(shape_of(lhs)[:-1])
    timed = grouped_cells.timed_ratio(launch.target, made, (shape[0], shape[1]), rows,
                                      dtype=str(operands), stored=str(stored))
    if timed is None or fused * timed[1] >= apart:
        return None
    return Candidate(timed[1], timed[0], fused * timed[1], apart)


def _listed(candidate: Candidate) -> None:
    """The route a region not fused reports where it is a whole step's A/B candidate
    (`RegionDecision.candidate`): its epilogue XLA's beside the fused launch it prefers, refused for that A/B
    with its receipt's ratio and both prices, so the step's routes list it (`generation.routes`)."""
    from dew.nn.kernels.selection import Refusal

    generation.route(generation.Choice.GEMM_EPILOGUE, kernel="xla", preferred="fused", refusal=Refusal(
        "step_ab", f"estimated from its matrix's nearest receipt ({candidate.timed_rows} rows: the template "
        f"{candidate.ratio:.3f}x XLA's dot), fused {candidate.fused * 1e6:.1f} us against "
        f"{candidate.apart * 1e6:.1f} us apart: a whole step's A/B to decide",
        row="kernel-templates.md §6: a template behind its reference past parity", kind="measured"))


def _xla_whatever_its_prologue(launch) -> bool:
    """Whether a product's `launch` (a `generation.Route`) is XLA's for a reason its region's prologue does
    not enter: the call's naming XLA's. A cell's measurement is no such reason: a product's cell is keyed by
    whether its prologue forms its operand (`grouped_matmul`'s formed cells), so the product without it may
    be another cell's, the template's (a 4B normed projection's on an H100: its formed call XLA's, the call
    without its prologue FOUR_B's Mosaic)."""
    return launch is not None and launch.kernel == "xla" and launch.forced == "xla"


class Recorded(NamedTuple):
    """What a trace of Dew's reported as it ran (`recorded`): the routes it took and the launches it made
    (each its op and keyed arguments, and the config it took, `tuning.Observed`). A program written from
    that trace again, never traced again, reports them again (`replay`), so a report around the program
    that writes it holds them as one around the trace did; the facts the trace read go with its held value
    (`_cache.holding`, their one owner)."""

    routes: tuple
    launches: tuning.Seen

    def replay(self) -> None:
        """The trace's routes and launches reported where its program is written."""
        from dew.nn.kernels.tuning import noted

        generation.reported(self.routes)
        noted(self.launches)


def recorded[Made](make: Callable[[], Made]) -> tuple[Made, Recorded]:
    """`make()`, a trace of Dew's, and what it reported (`Recorded`): the one record-and-replay of a held
    trace's reports, a region's (`_traced`), a nested body's (`dew.algebra.program._closed`) and a marked
    span's (`dew.nn.derivatives._traced_span`), each held through `_cache.holding`."""
    # Imported where used: tuning imports the algebra's terms, which this module's package imports.
    from dew.nn.kernels.tuning import seen as launched

    with generation.routes(alone=True) as routes, launched() as seen:
        made = make()
    return made, Recorded(tuple(routes), seen)


class _Trace(NamedTuple):
    """A region's written program (`_traced`): its one equation, the inputs it reads them by, and what its
    trace reported (`Recorded`)."""

    equation: jcore.JaxprEqn
    invars: tuple[jcore.Var, ...]
    record: Recorded


_traces: collections.OrderedDict[Hashable, Held[_Trace]] = collections.OrderedDict()


def _traced(region: Written, *, _base: tuple[Hashable, Hashable] | None = None) -> _Trace | None:
    """`region`'s written trace (`_held_trace`) where its splice writes it (`_writes`), its routes and
    launches reported where it is written, as its trace reported them (`generation.reported`,
    `tuning.noted`), so a report around the program that writes it holds them as one around its trace did
    (row 6708); None where it is not written, its routes reported refused (`_unwritten`)."""
    held = _held_trace(region, _base)
    if not _writes(region, held):
        _unwritten(region, held)
        return None
    held.record.replay()
    return held


def _held_trace(region: Written, _base: tuple[Hashable, Hashable] | None) -> _Trace:
    """`region`'s call traced as one nested program over its inputs' types (`nested`), once a process for
    its identity (`Written.key`) in the context a kernel is chosen in (`choice_context`), held with the
    facts its trace read while each answers alike, those read again wherever it is taken
    (`_cache.holding`); nothing reported (`_traced` reports where it writes it)."""
    # A family's call (a recognized attention's) places its own values on the mesh they are typed on, its
    # shard map's specs read from the mesh's rules, so it traces at them as typed: unplaced under that mesh
    # they read as replicated and its shard map refused them. A product's replay places none (`_shapes`).
    product = isinstance(region.key, tuple) and region.key[0] == "product"
    placed = not product and forms.mesh_named(region.inputs) is not None

    def traced_once() -> _Trace:
        with forms.meshed(region.inputs):
            shapes = _shapes(region.inputs, placed=placed)
            traced, record = recorded(lambda: jax.make_jaxpr(nested(region.call))(*shapes))
        (equation,) = traced.jaxpr.eqns
        return _Trace(equation, tuple(traced.jaxpr.invars), record)

    # A trial's trace held apart (`_cache.trial`): its launches certified nothing, which a program's must.
    key = (region.key, choice_context(_base), _cache.KERNEL_TRIAL.value)
    return _cache.holding(_traces, key, traced_once, DECISIONS_HELD)


def _writes(region: Written, trace: _Trace) -> bool:
    """Whether `trace`'s outputs are the very types `region` made (`jax_core.typematch`: shape, dtype,
    sharding, the manual axes they vary over), where its splice writes it: a value of another type in its
    place is a program JAX refuses."""
    return all(jax_core.typematch(out.aval, made.aval)
               for out, made in zip(region.outputs, trace.equation.outvars, strict=True))


UNWRITTEN = "unwritten"
"""The code of the refusal a region's routes are reported with where its written call makes other types than
the region's own (`_unwritten`)."""


def _unwritten(region: Written, trace: _Trace) -> None:
    """Each route `trace` took to a kernel of Dew's reported again as XLA's, its kernel the one preferred and
    refused for it (`UNWRITTEN`, the two outputs' types named), its site, target and forcing its own: the
    region is not written, its equations kept as traced, and a kernel report says so (row 10719: the choice
    was dropped with no report; row 10856: reported anew, it took the reporting frame's site and lost its
    forcing). A route its call took to XLA already is reported as it ran, its own refusal kept: the region's
    routes reach no other report (`Recorded.replay` runs for a written region alone; row 10879)."""
    from dew.nn.kernels.selection import Refusal

    made = [str(var.aval) for var in trace.equation.outvars]
    own = [str(var.aval) for var in region.outputs]
    refusal = Refusal(UNWRITTEN, f"its written call makes {made}, not the region's own {own}")
    for route in trace.record.routes:
        generation.published(route if route.kernel == "xla" else dataclasses.replace(
            route, kernel="xla", preferred=route.kernel, refusal=refusal))


def _spliced(jaxpr: jcore.Jaxpr, regions: Sequence[Written], *,
             _base: tuple[Hashable, Hashable] | None = None) -> jcore.Jaxpr:
    """`jaxpr` with each of `regions`' equations replaced by one nested program of its call over its inputs
    (`_traced`), its outputs the very values the region made, written at its place."""
    traces = [(region, trace) for region in regions if (trace := _traced(region, _base=_base)) is not None]
    if not traces:
        # No region written: the program itself, whose identity JAX shares its lowering by.
        return jaxpr
    removed = {place for region, _ in traces for place in region.places}
    written: dict[int, list[jcore.JaxprEqn]] = {}
    for region, (equation, invars, *_) in traces:
        renamed = dict(zip(invars, region.inputs, strict=True))
        written.setdefault(region.at, []).append(equation.replace(
            invars=[renamed.get(var, var) if isinstance(var, jcore.Var) else var for var in equation.invars],
            outvars=list(region.outputs)))
    equations = []
    for place, equation in enumerate(jaxpr.eqns):
        equations.extend(written.get(place, []))
        if place not in removed:
            equations.append(equation)
    equations.extend(written.get(len(jaxpr.eqns), []))
    return with_equations(jaxpr, equations)
