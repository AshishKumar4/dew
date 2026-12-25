"""Declared derivatives: a function whose derivative is not its value's own.

A surrogate (`surrogate`) evaluates one function and differentiates as a declared rule: a straight-through
rounding, a quantized product differentiated as its float one, an estimate of a gradient no autodiff of
the value gives (node perturbation), or a gradient a learning rule supplies (`Objective.with_gradients`).
Each is a derivative of Dew's choosing, not of the value's, so it is one declaration here, which the seam
registry reads as a surrogate (tests/test_derivative_seams.py) and no rewrite of the program's algebra
replaces with the value's own derivative.

A marked span (`marked`) is a computation carried as one call of its kind (`Kind`), which every transform
keeps a call of that kind, its tangent and cotangent too (docs/design/algebra.md §6.10). Its kind states
what a reader of the program may do with it: a protected span (`Protected`, an error-free transform's) is
kept as it is, a surrogate's bodies (`Surrogate`) and a kernel derivative's glue (`KernelGlue`) may be
rewritten within their call, and a derivative written to restructure algebra (`Algebra`) opens into the
region around it.

A custom derivative is declared with its kind, which makes its primal and each of its rules one marked call
of that kind within the custom rule:
`declared_derivative` (a reverse-mode rule, as `jax.custom_vjp` takes one) and `declared_tangent` (a tangent
rule, as `jax.custom_jvp` takes one), each of any kind, and `surrogate` (a value and its declared derivative).
Each lane moves its sites onto them (rows 4026 to 4030); then the slop check refuses `jax.custom_vjp` and
`jax.custom_jvp` outside this module.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import inspect
import json
import logging
import math
import weakref
from collections.abc import Callable, Collection, Hashable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import ad_util, util as jax_util
from jax._src.ad_checkpoint import name_p
from jax._src.api import VJP
from jax._src.core import InternalMutableArrayEffect, NamedAxisEffect
from jax._src.interpreters import ad
from jax.ad_checkpoint import checkpoint_name
from jax.core import ShapedArray, Tracer, eval_context, eval_jaxpr
from jax.custom_derivatives import CustomVJPPrimal, SymbolicZero, zero_from_primal
from jax.extend import core as jax_core

from dew import _cache
from dew._facts import Held
from dew.algebra import records
from dew.nn import programs, widening
from dew.nn.derivative_kinds import (
    Algebra,
    KernelGlue,
    Kind,
    Ordered,
    Protected,
    Surrogate,
    TangentKind,
    marked_call_p,
    undeclared,
)

if TYPE_CHECKING:
    from dew.nn.kernels.tuning import Seen


_log = logging.getLogger(__name__)

programs.register_call(marked_call_p)

__all__ = [
    "LogicalShape",
    "Realization",
    "Reverse",
    "Statement",
    "StraightThrough",
    "Tiling",
    "added_cotangent",
    "bind",
    "bound_span",
    "contracted",
    "declared_derivative",
    "declared_tangent",
    "differentiable",
    "formed_together",
    "held_together",
    "linear_tangent",
    "live_tangent",
    "marked",
    "on_own_mesh",
    "straight_through",
    "surrogate",
    "symbolic_tangent",
    "with_gradients_formed",
    "with_gradients_formed_at",
    "with_tangents_formed",
    "with_tangents_formed_at",
    "zero_cotangent",
    "zero_like",
]


def with_gradients_formed[Input, Gradients](d_input: Input, gradients: Gradients
                                            ) -> tuple[Input, Gradients]:
    """A reverse mode's input cotangent, returned only with the parameter gradients it forms: `gradients`,
    each formed in the dtype it is stored in, and `d_input` leave through one `jax.lax.optimization_barrier`
    (the primitive `jax.checkpoint` binds a layer's recomputation to its incoming cotangent with), so the
    layer below, which reads `d_input` at once, waits on them and XLA's scheduler puts no parameter gradient,
    nor the cotangents it reads, off to the step's end. Every reverse mode that forms a parameter gradient
    calls it (`gemm`'s, the projection XLA's product takes, the conv's, the SSD skip's, the selective scan's).

    Row 6027: a Qwen3.5-4B four-row step, compile-only on a GH200, held 80.50 GB of temporaries without it
    (XLA's dot of each layer's up and gate kernel gradients put off to the end, every layer's SwiGLU backward
    pair held to it) and 22.36 GB with it, its schedule 55 GB under the best XLA's List, DFS and post-order
    memory schedulers built unordered. Bound at a layer's boundary instead, over its variables' cotangents,
    it held 28.35 GB: there it frees the optimizer's per-parameter update to move into the backward and hold
    its momenta to the update's stacked Newton-Schulz at the step's end, and leaves each gradient in its
    accumulation dtype until then. Its guards are tests/step_memory.py's (the step users run over every
    registered mixer, tests/test_step_memory.py), which a reverse mode forming a parameter gradient
    without it fails, and tests/test_declared_cells_memory.py's stack of every kernel family's products.
    Only floating arrays enter the barrier: an integer operand's zero cotangent (`float0`) and an unreached
    one (None) pass through as they are, and where no gradient is a floating array (an unhooked call's, a
    sinkless attention's) there is nothing to form and the cotangents leave as they are, fusing into their
    readers. A launch's rule holds its entry too (`with_cotangent_arrived`, `bind`'s launch arm)."""
    if not any(_floating(leaf) for leaf in jax.tree.leaves(gradients)):
        return d_input, gradients
    return held_together(d_input, gradients)


def with_cotangent_arrived[Cotangent, Operands](cotangent: Cotangent, operands: Operands
                                               ) -> tuple[Cotangent, Operands]:
    """The rule's entry (`with_gradients_formed`'s exit beside it): a reverse mode reads its operands only
    once its cotangent has arrived, both through one barrier, so XLA computes nothing of a reverse mode from
    its operands alone (a projection's kernel transposed for its input gradient) ahead of the cotangent,
    where it held one of them a layer to the backward's start (a Mamba-2 decoder's in-projection, 0.8 MB a
    layer: its temporaries' growth from two blocks to four 1.87 MB past what its forward saves, 0.23 MB under
    it with the entry; a four-layer Muon LM's measured need 6.34 MB joined and 4.27 MB parted with it, 7.76 MB
    either way without, so its planner could no longer part its stacks: row 6740's review in train 1113)."""
    return held_together(cotangent, operands)


def held_together(*trees) -> tuple:
    """`trees` with their floating arrays (`_floating`: no symbolic zero, an inexact dtype) through one
    `jax.lax.optimization_barrier`, a lone one too, every other leaf as it is; `trees` untouched where they
    hold none. Each keeps its dtype where it enters (XLA's excess-precision simplification,
    `SimplifyFPConversions`, drops a round trip through bf16 a fusion forms: a projection's bf16 direction
    or cotangent fused into a wider expression), and, holding several, a transpose returns each's cotangent
    only with the others' formed: the rule's entry and exit (`with_cotangent_arrived`,
    `with_gradients_formed`), its tangents' (`with_tangents_formed`) and a projection's
    (`dew.nn.kernels.xla_products.portable_projection`'s schedule, row 15835)."""
    leaves, tree = jax.tree.flatten(trees)
    floating = [index for index, leaf in enumerate(leaves) if _floating(leaf)]
    if not floating:
        return trees
    held = jax.lax.optimization_barrier(tuple(leaves[index] for index in floating))
    for index, leaf in zip(floating, held, strict=True):
        leaves[index] = leaf
    return jax.tree.unflatten(tree, leaves)


def with_tangents_formed[Input, Parameters](t_input: Input, t_parameters: Parameters
                                            ) -> tuple[Input, Parameters]:
    """The rule's dual (`with_gradients_formed`), for a reverse mode JAX derives by transposing a tangent
    rule (a `declared_tangent`, a custom JVP, a surrogate's tangent): where both the input and a parameter
    move, their live tangents enter the rule's linear part through the same barrier, whose transpose returns
    the input's cotangent only with the parameters' gradients formed; forward mode passes them through
    unchanged. Where either side moves nothing (a frozen parameter's, an input no derivative reaches: no
    floating array, its tangent a symbolic zero) there is nothing to tie and the tangents pass as they are,
    so a tangent rule takes symbolic zeros (`symbolic_zeros=True`): a zero JAX instantiates is a constant
    beside the tangents, which the barrier's transpose cannot take."""
    if not (any(_floating(leaf) for leaf in _leaves(t_input))
            and any(_floating(leaf) for leaf in _leaves(t_parameters))):
        return t_input, t_parameters
    return held_together(t_input, t_parameters)


def with_gradients_formed_at(cotangents: tuple, parameters: Collection[int]) -> tuple:
    """A reverse mode's cotangents by operand (`cotangents`), those at `parameters` its parameters' (an
    attention's bias and sinks, a recurrence's skip and rate), through the rule
    (`with_gradients_formed`): the inputs' leave only with the parameters' formed; where no parameter's
    cotangent is a floating array (a sinkless, biasless call's) they leave as they are."""
    inputs, formed = with_gradients_formed(*_apart(cotangents, parameters))
    return _together(inputs, formed, parameters)


def with_tangents_formed_at(tangents: tuple, parameters: Collection[int]) -> tuple:
    """A tangent rule's tangents by operand, those at `parameters` its parameters', through the rule's dual
    (`with_tangents_formed`)."""
    inputs, formed = with_tangents_formed(*_apart(tangents, parameters))
    return _together(inputs, formed, parameters)


def _apart(values: tuple, parameters: Collection[int]) -> tuple[tuple, tuple]:
    """`values` the rest's and the `parameters` positions', in order."""
    return (tuple(value for index, value in enumerate(values) if index not in parameters),
            tuple(value for index, value in enumerate(values) if index in parameters))


def _together(inputs: tuple, formed: tuple, parameters: Collection[int]) -> tuple:
    """`_apart`'s inverse: the values back at their positions."""
    rest, held = iter(inputs), iter(formed)
    return tuple(next(held) if index in parameters else next(rest)
                 for index in range(len(inputs) + len(formed)))


def _leaves(tree) -> list:
    """`tree`'s leaves, a symbolic zero one of them."""
    return jax.tree.leaves(tree, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))


def _floating(leaf) -> bool:
    """Whether `leaf` is an array of a floating dtype, which the rule's barrier holds: no symbolic zero (a
    tangent no derivative moves, `jax.custom_jvp`'s `SymbolicZero`), which carries no value to hold."""
    return not isinstance(leaf, SymbolicZero) and differentiable(leaf)


def differentiable(leaf) -> bool:
    """Whether a derivative moves `leaf`, a value or its shape (`jax.ShapeDtypeStruct`, an aval): one of an
    inexact dtype; an integer's, a boolean's or a key's not, nor anything holding no dtype. What every
    reverse rule splits its operands' leaves by, its float cotangents carried and every other leaf's a
    placeholder (`zero_cotangent`)."""
    dtype = getattr(leaf, "dtype", None)
    return dtype is not None and jnp.issubdtype(dtype, jnp.inexact)


def on_own_mesh(leaf) -> contextlib.AbstractContextManager:
    """A block run under the abstract mesh `leaf` is typed on (`_typed`), where that is another than the
    context's: a leaf a region reads where it lies (a gathered loop's caller-mesh leaves inside its Explicit
    region), whose zeros, sums and placeholders the block types on its own mesh, not the region's. The
    context's own for a leaf typed on none (an empty mesh's, a host value's), which carries no placement to
    keep."""
    typed = _typed(leaf)
    mesh = None if typed is None else typed.sharding.mesh
    if mesh is None or mesh.empty or mesh == jax.sharding.get_abstract_mesh():
        return contextlib.nullcontext()
    return jax.sharding.use_abstract_mesh(mesh)


def _typed(leaf) -> ShapedArray | None:
    """`leaf`'s type: an array's or a `ShapeDtypeStruct`'s (`jax.typeof`, its sharding on its abstract mesh),
    an aval itself; None for a host value."""
    if isinstance(leaf, ShapedArray):
        return leaf
    return jax.typeof(leaf) if isinstance(leaf, jax.Array | jax.ShapeDtypeStruct) else None


def zero_like(shape) -> jax.Array:
    """A zero typed as `shape` (a `ShapeDtypeStruct` or an aval) is, which a zero of its shape alone would
    differ from: JAX's own zero of its type (`zeros_like_aval`), its placement, its manual axes' varying,
    reduced and unreduced parts (a batch-split forward's statistic under `shard_map`, varying as its rows'
    maxima do) and its layout kept, made on the mesh it is typed on (`on_own_mesh`)."""
    typed = shape if isinstance(shape, ShapedArray) else jax.typeof(shape)
    with on_own_mesh(typed):
        return ad_util.zeros_like_aval(typed)


def zero_cotangent(leaf):
    """`leaf`'s zero cotangent, what a reverse rule returns for an operand it moves nothing of: a float's
    typed as its cotangent is (`to_ct_aval`: a reduced primal's unreduced, as a gathered loop's weights are
    over its FSDP axes on an Explicit mesh or a `shard_map`'s Manual one, a varying one's varying;
    `zero_like`); any other leaf's float0 (`zero_from_primal`)."""
    if not differentiable(leaf):
        return zero_from_primal(leaf)
    return zero_like(jax.typeof(leaf).to_ct_aval())


def added_cotangent(held: jax.Array, arrived: jax.Array) -> jax.Array:
    """`arrived` summed into the cotangent `held` (one a reverse rule's walk carries from `zero_cotangent`)
    on the mesh `held` is typed on (`on_own_mesh`): a caller-mesh leaf's sum inside an Explicit region is
    its own mesh's, never the region's, which no Auto leaf's type names."""
    with on_own_mesh(held):
        return jnp.add(held, arrived)


def live_tangent(fn: Callable, operands, tangents, output, *, jvp: Callable = jax.jvp, kept: bool = False):
    """`fn(*operands)`'s tangent along `tangents`, for a tangent rule declared with symbolic zeros: `operands`
    a tree (a call's arguments) and `tangents` its leaves' directions (a tree like it, or its leaves), whose
    `SymbolicZero` leaves hold their operands still (`held_tangent`); with none moving, `output`'s symbolic
    zeros. A bound meaning's tangent (`bind`'s) and a kernel's portable one
    (`symbolic_tangent`) alike (row 15819); `kept` as `held_tangent` takes it."""
    live, moving = _directions(tangents)
    return held_tangent(fn, operands, live, moving, output, jvp=jvp, kept=kept)


def _directions(tangents):
    directions = _leaves(tangents)
    live = [not isinstance(direction, SymbolicZero) for direction in directions]
    return live, [direction for direction, moves in zip(directions, live, strict=True) if moves]


def held_tangent(fn: Callable, operands, live: Sequence[bool], moving, output, *, jvp: Callable = jax.jvp,
                 kept: bool = False):
    """`fn`'s tangent at `operands` along `moving`, the directions of the leaves `live` masks alone, the
    others held as constants (`programs.holes`): a zero direction would meet an infinite factor (inf * 0, NaN,
    where a bias's own tangent was 1: rows 8757, 6740). With none live, `output`'s symbolic zeros in its
    dtypes (`zero_from_primal`): an instantiated zero met the next infinite factor past the rule (a held
    group of `dew.algebra.scan._portable_pairs`, its pairs zero, through a `sqrt`: 0 * (0.5 / 0), NaN; train
    1484's K-F2). Where some are live, an output of several the directions do not reach keeps its symbolic
    zero beside the others' tangents, as a rule taking each output's tangent apart did (a held group of
    several the meaning computes at once): the tangent traced once, as JAX's own rules state it, and each of
    its outputs no direction reaches through it (`programs.reached_tangent`: one a rule drops, a
    `stop_gradient`'s, an instantiated zero) a symbolic zero, a single output's too where `kept`
    (`Statement.kept_zeros`). `jvp` is the derivative it takes (an unintercepted one,
    `_cache.unintercepted`, where its caller's interceptions must not reach the meaning)."""
    zeros = zero_from_primal(output, symbolic_zeros=True)
    if not any(live):
        return zeros
    perturbed, fill = programs.holes(operands, live)

    def at(*values):
        return fn(*fill(values))

    if len(jax.tree.leaves(output)) < 2 and not kept:
        return jvp(at, tuple(perturbed), tuple(moving))[1]
    return programs.reached_tangent(lambda primals, directions: jvp(at, primals, directions)[1], perturbed,
                                    moving, zeros)


def held_jvp(fn: Callable, operands, live: Sequence[bool], moving, *, jvp: Callable = jax.jvp) -> tuple:
    """`fn(*operands)` and its tangent along `moving` (`held_tangent`'s, the leaves `live` masks alone, an
    output no direction reaches its symbolic zero), the value the jvp's own primal: one program the value
    and its derivative both read (`Realization.differentiated_meaning`). Some leaf is live. Its own trace,
    not `programs.reached_tangent`'s, which would set the value's outputs, which no direction reaches, to
    zeros."""
    perturbed, fill = programs.holes(operands, live)
    (value, tangent), (_, reached) = programs.reached_outputs(
        lambda primals, directions: jvp(lambda *values: fn(*fill(values)), primals, directions),
        perturbed, moving)
    zeros = zero_from_primal(value, symbolic_zeros=True)
    return value, jax.tree.map(lambda live, each, zero: each if live else zero, reached, tangent, zeros)


def _launched[Value](meaning: Callable[..., Value], realization: Realization, kind: KernelGlue
                     ) -> Callable[..., Value]:
    """`realization`'s value, a launch of `meaning`, an XLA program whose last operand is a parameter, or a
    tree of them (a projection's kernel and its bias, a norm's weight, an attention's sinks), its every
    derivative XLA's of `meaning` through `linear_tangent`, under the launch's policy
    (`Realization.unread`, `nested`, `primal`), its value's and primal's spans `kind` (the launch declared
    with its statement and its call's layout, `bound_kind`), the rule's own spans undeclared glue. Its
    reverse mode is the rule's: it reads its parameters only once its cotangent has arrived
    (`with_cotangent_arrived`; its rows through no barrier, which held them live from the forward to the
    backward's start) and returns the inputs' cotangents only with the parameters' gradients formed
    (`with_gradients_formed`), each formed only where a reverse pass differentiates it (`live_cotangents`: a
    frozen operand's never is). Its forward saves nothing; its backward recomputes the meaning as typed and
    pulls back with its routes' sums wide (`widening.wide_pullback`): every coefficient the forward's, each
    sum of routes (a row gathered twice, a value two products read) taken in float32 over routes no rounding
    reached and rounded once, as a kernel's pullback sums them (the routes' 256 and -255.5 each rounded
    first summed 0, not 0.5), the work no sum reads typed, each product reading the narrow values
    its wide operands upcast (`widening.narrowed`: bf16 inputs summed in float32), under any jit: Dew's
    launches' reverse precision policy. Forward mode and the orders above the first are
    `meaning`'s as typed. A launch stating its own pullback (`Realization.pulled`, a kernel's: gemm's
    templates) takes it in that backward's place, with its forward's saved values: its arrival, its
    gradients' formation, its precision and its operands' order its own (no parameter tree last).
    `bind`'s alone (`Realization.launch`)."""
    def backward(saved, operands, cotangent, live):
        del saved
        count = len(jax.tree.leaves(operands))
        first = count - len(jax.tree.leaves(operands[-1]))
        # The parameters (a frozen kernel the input's cotangent reads transposed among them) read once the
        # cotangent has arrived; the rows through no barrier, which held a layer's rows live from its forward
        # to the backward's start, past the step's saved residuals (row 15799). `live` chooses the cotangents
        # formed.
        leaves, structure = jax.tree.flatten(cotangent)
        arrived, parameters = with_cotangent_arrived(leaves, operands[-1])
        arrived, operands = structure.unflatten(arrived), (*operands[:-1], parameters)
        moving, fill = programs.holes(operands, [index in live for index in range(count)])

        def typed(*values):
            # `meaning` of the live leaves, the others held as they are.
            return meaning(*fill(values))

        pulled = widening.narrowed(lambda arrived, *moving: widening.wide_pullback(typed, moving, arrived))(
            arrived, *moving)
        placed = realization.placed
        if placed and len(placed) != count - first:
            raise ValueError(f"a launch's placements state {len(placed)} parameter leaves, its last operand "
                             f"has {count - first}")
        inputs, gradients = [], []
        for index, each in zip(live, pulled, strict=True):
            if index < first:
                inputs.append(each)
            else:
                gradients.append(_placed_gradient(placed[index - first] if placed else None, each))
        inputs, formed = with_gradients_formed(tuple(inputs), tuple(gradients))
        return (*inputs, *formed)

    # The launch's value, its primal where it states one, and its forward, each a span declared with its
    # statement, the forward's value its first outputs and what it saves after them; and its pullback a span
    # declared with this reverse mode of its meaning as the statement's (`pulled`): the spans a reader
    # replays as the meaning or its reverse, called as they are. The rule's own spans (its tangents, the rule
    # around a level) are undeclared glue, as partial evaluation splits them into pieces that compute neither.
    value = bound_span(kind, realization.value)
    primal = None if (stated := _primal(realization)) is None else bound_span(kind, stated)

    def saving_nothing(*operands):
        return value(*operands), ()

    # A forward told its live leaves (`live_forward`) takes them as its meaning does not: its span is glue.
    forward = (saving_nothing if realization.forward is None
               else bound_span(undeclared(kind) if realization.live_forward else kind, realization.forward,
                               saving=True))
    reverse = backward if realization.pulled is None else realization.pulled
    # The pullback states its meaning's reverse mode (`backward`), whatever pullback its launch runs: a
    # launch's own (gemm's) runs its products through its kernels' dispatch, which states none of them.
    pulled = (undeclared(kind) if kind.declared is None
              else dataclasses.replace(kind, declared=Statement(kind.declared.contract, meaning=backward),
                                       hooked=realization.hooked, formed=realization.formed,
                                       hooked_operands=realization.hooked_operands,
                                       hooked_scalars=realization.hooked_scalars,
                                       hooked_parts=realization.hooked_parts))
    return contracted("test_a_bound_launch_holds_every_order")(linear_tangent(
        forward, reverse, meaning, kind=KernelGlue(), live_cotangents=True,
        zero_cotangents=realization.zero_cotangents, primal=primal, nested=realization.nested,
        unread=realization.unread, live_forward=realization.live_forward, traced=realization.traced,
        wide_orders=True, pulled_kind=pulled))


def _primal(realization: Realization) -> Callable | None:
    """A launch's value where no derivative is taken: its stated `primal`, else, where its forward is told
    the live leaves (`live_forward`, which an undifferentiated call has none of), its realization's value."""
    if realization.primal is not None or not realization.live_forward:
        return realization.primal
    return realization.value


def _placed_gradient(spec: jax.sharding.PartitionSpec | None, gradient: jax.Array) -> jax.Array:
    """A launch's formed gradient of a parameter leaf, constrained to that leaf's placement `spec`
    (`Realization.placed`'s; None leaves it as formed), before the gradients' formation ties it: a gradient
    formed unconstrained is summed whole, its slice to the parameter's placement past the tie, which no
    partitioner joins into one reduce-scatter (row 15877)."""
    if spec is None:
        return gradient
    from dew.nn import sharding  # it imports this module

    return sharding.constrained(gradient, spec)


@dataclasses.dataclass(frozen=True)
class StraightThrough:
    """A straight-through law: the value's tangent is operand `operand`'s, at every order (the value read
    through the bound function, so a derivative of a derivative meets the law again, never the
    realization's own derivative): a rounding's or a settled value's, which keeps its bits exactly
    (`Realization.value`), where `x + stop_gradient(r - x)` would round again where `r` lies far from `x`
    (a clamp) and turn -0 into +0."""

    operand: int = 0


@dataclasses.dataclass(frozen=True)
class Reverse:
    """A reverse-only law: `forward(*operands)` returning the value and its residuals, `backward(residuals,
    cotangent)` the operands' cotangents, as `jax.custom_vjp` takes them (`symbolic_zeros` as it takes it):
    an intentional reverse program (a quantized cotangent, a probe's statistics), never transposed and
    never differentiated in forward mode."""

    forward: Callable
    backward: Callable
    symbolic_zeros: bool = False


@dataclasses.dataclass(frozen=True)
class Multilinear:
    """A sum of products. Each term names its factors by index, its reduction and layout, and an
    optional integer power. The binder expands the same product rule in both directions. The evaluator
    sums each result in one rounding, including all occurrences of a shared factor."""

    evaluate: Callable


@dataclasses.dataclass(frozen=True)
class Staged:
    """A composition whose fused kernel returns both stages in order. JAX differentiates the inner
    stage along the operands' directions and the outer stage at the saved intermediate, so the latter
    keeps the kernel's rounding and packed layout. Higher orders differentiate through both stages."""

    kept: Callable
    inner: Callable
    outer: Callable


type Law = StraightThrough | Reverse | Multilinear | Staged


@dataclasses.dataclass(frozen=True)
class Statement:
    """What a site's derivatives are, and the contract that holds them: exactly one of `meaning` (its
    derivatives JAX's of the meaning, a value computed otherwise), `derived` (the engine's generated
    tangent, `tools.algebra.tangent_cases`' declaration of that name, or a function of the static arguments
    naming one) or `law` (a stated law replacing the meaning's derivative); `contract` the one test function
    of tests/test_contracts_*.py holding every order of it (tools/lint_derivatives.py reads it here);
    `nondiff_argnums` its static arguments, as `jax.custom_jvp` takes them; `reads_value`, a meaning told the
    realization's own value at its operands held still (`meaning(*operands, value=...)`: a walk's anchor, so
    its derivatives are JAX's of the meaning without walking again), its every derivative the function's
    whatever that value, which the binder alone differentiates (no launch, no stated reverse);
    `kept_zeros`, a meaning of one output whose tangent may reach it from no direction (a ratio whose
    derived form reads no moving operand): that tangent's symbolic zero kept, never JAX's instantiated
    zero, which the next infinite factor past the rule meets (`0 * (0.5 / 0)`), at one more trace of its
    tangent's program (`programs.reached_tangent`), which a meaning of several outputs always takes."""

    contract: str
    meaning: Callable | None = None
    derived: str | Callable[..., str] | None = None
    law: Law | None = None
    nondiff_argnums: tuple[int, ...] = ()
    reads_value: bool = False
    kept_zeros: bool = False

    def __post_init__(self):
        if sum(part is not None for part in (self.meaning, self.derived, self.law)) != 1:
            raise ValueError(f"{self.contract}: a statement states exactly one of a meaning, a derived "
                             "tangent or a law")
        if (self.reads_value or self.kept_zeros) and self.meaning is None:
            raise ValueError(f"{self.contract}: a value is read, and a zero kept, by a meaning alone")

    def key(self) -> Hashable:
        """A protected span compares hashable statements directly. For an unhashable callable use
        its captured values, or a fresh identity where no statement describes them."""
        try:
            hash(self)
        except TypeError:
            from dew._stated import Unestablished, stated

            try:
                return json.dumps(stated(self, "a protected span's declaration"), sort_keys=True)
            except Unestablished as unstated:
                _log.debug("a protected span keys by its identity alone: %s", str(unstated))
                records.record_span("identified")
                return object()
        return self


@dataclasses.dataclass(frozen=True)
class Realization:
    """How a site's value and derivatives compute, not what they are: `value` its program over the
    operands (the static ones in their positions);
    `launch` a launch's (its reverse mode reads its operands once its cotangent has arrived and returns the
    inputs' cotangents with the parameters' gradients formed, each only where live: `_launched`), a launch's
    own first-order reverse (`pulled(saved, operands, cotangent, live)`, its kernels' pullback: its routes'
    sums and roundings its own, the binder's wide pullback in its place) with the `forward` it reads saved
    values from (`forward(*operands)` its value and them; its value saving nothing otherwise) and
    `zero_cotangents` (its own pullback's alone: the wide pullback's outputs no cotangent reaches are zeros
    at every order, `linear_tangent`'s nested derivative taking no structural selection of them), `hooked`
    that pullback with a hook on the cotangent of one of its operands at `hooked_operands` (its first by
    default, a product's matrix's kernel gradient at 1) before its store (`hooked(saved, operands, cotangent,
    live, *, hook, stored_as, operand) -> (fused, rest)`: `operand` the one whose cotangent the hook takes,
    the hook's results in `stored_as`' dtypes, and the pullback's other results as it returns them, that
    one's dropped; a scalar a side of no dimension where that operand is among `hooked_scalars`; with
    `hooked_parts`, a hook on its first operand's collapsed cotangent, `[*rows, parts, columns]`, taking every
    part of a tile of its rows at once, `formed_rows.AtOnce`, its outputs stored a part each or summed over
    the parts or along the row: a collapsed norm's reverse; `KernelGlue.hooked`, which its caller fills
    with that result's consumers), `formed` that
    pullback with its first operand formed in its pass (`formed(saved, operands, cotangent, live, *, formed)`:
    `formed` a `templates.hooks.Hook` whose program makes the operand's tiles from its sides', each a part of
    the operand's rows, that operand's own place among `operands` a zero of its type; its results as the
    pullback returns them; `hooked` takes `formed` too where both are stated; `KernelGlue.formed`, which the
    algebra pass fills with the row-local program making that operand where nothing else reads it), and its
    `unread` operands (positions no derivative reads), `nested` levels, `primal` value, `live_forward`
    (its forward told the live leaves, `forward(*operands, live=live)`: a leaf no derivative reaches runs its
    kernel statically) and `traced` orders (past the first, its forward and pullback differentiated as
    written), all as `linear_tangent` takes them; `placed` its parameters' placements, a
    PartitionSpec (or None) for each leaf of its last operand in its leaves' order, each gradient its
    backward forms constrained to its own (`dew.nn.sharding.constrained`), so the partitioner reduce-scatters
    it to the parameter's placement rather than summing it whole (row 15877), a launch stating its own
    pullback placing its own; without `launch`, a meaning's own first-order reverse beside its value,
    `pulled`, `forward` and `nested` as a launch's (a stated reverse: an inverse's transpose, a spread's
    compensated sum; unnested, a value its forward names, `checkpoint_name`, a residual an enclosing remat
    policy keeps, never replayed), its forward mode and every order above the first the meaning's, its span
    its realization's kind (`Protected` where None), no launch's barriers;
    `layout` its operands' layout (`dew.nn.derived.tangents.tangent`), a rows layout reducing `axes(*static)`
    (every axis where None); `schedule(*tangents)` the operands' tangents as the derivative takes them,
    values unchanged, its reverse mode the dual's (a formation barrier, `with_tangents_formed`);
    `intercepted` whether a model's interception takes its derivative; `differentiated_meaning`, a
    differentiated call's value its meaning's own, the tangent's primal (`held_jvp`), the realization's
    where none is taken: a fused launch whose meaning runs the launches its derivative reads apart, so the
    meaning's program runs once where differentiated, the fused launch never beside it. Its meaning returns
    the realization's shapes, dtypes and weak types exactly (`jax.custom_jvp` refuses a rule's primal
    otherwise, naming no flag)."""

    value: Callable
    kind: Kind | None = None
    """Its span's kind; None, its statement's own: a law's `Surrogate`, any other `Protected` (its value's
    arithmetic kept as written), a launch's `KernelGlue` (`bound_kind`)."""
    launch: bool = False
    layout: str = "elementwise"
    axes: Callable[..., int | Sequence[int] | None] | None = None
    schedule: Callable[..., tuple] | None = None
    intercepted: bool = True
    """Whether a model's interception (a quantization provider's custom rules, `dew._cache.unintercepted`)
    may take its meaning's derivative: False for Dew's own arithmetic, which no model's product is (a bias's
    spread, `precision.biased`)."""
    unread: tuple[int, ...] = ()
    nested: bool = True
    live_forward: bool = False
    traced: bool = False
    placed: tuple[jax.sharding.PartitionSpec | None, ...] = ()
    primal: Callable | None = None
    pulled: Callable | None = None
    forward: Callable | None = None
    zero_cotangents: bool = False
    hooked: Callable | None = None
    formed: Callable | None = None
    hooked_operands: tuple[int, ...] = (0,)
    hooked_scalars: tuple[int, ...] = ()
    hooked_parts: bool = False
    differentiated_meaning: bool = False
    tile: Tiling | None = None
    """How it runs on tiles of its operands (a kernel's stage, an epilogue on a tile of a row's columns, a
    product's prologue on its base's tile beside its sides'): its value the meaning traced at its operands'
    logical types and evaluated on each tile (`Tiling.evaluate`), each value derived from a shape the
    logical one's, and every order of it the meaning's derivative evaluated alike (`_tiled`)."""

    def __post_init__(self):
        policy = (self.unread, self.primal, self.live_forward, self.traced, self.placed)
        if not self.launch and any(policy):
            raise ValueError("a launch's policy (unread, primal, live_forward, traced, placed) is a launch's")
        if not self.nested and not self.launch and self.pulled is None:
            raise ValueError("a forward run unnested (nested=False) is a launch's or a stated reverse's "
                             "(pulled): a meaning's derivative runs no forward of its own")
        if self.live_forward and (self.nested or self.forward is None):
            raise ValueError("a forward told its live leaves is its own (forward), never nested: a nested "
                             "level's forward, or the value saving nothing, is called without them")
        if self.placed and self.pulled is not None:
            raise ValueError("a launch stating its own pullback (pulled) places its own gradients")
        if self.pulled is None and (self.forward is not None or self.zero_cotangents
                                    or self.hooked is not None or self.formed is not None):
            raise ValueError("a reverse's saved values, dropped outputs and hook are its own pullback's "
                             "(pulled)")
        if self.hooked is None and (self.hooked_operands != (0,) or self.hooked_scalars or self.hooked_parts):
            raise ValueError("the operand a hook takes, its scalar sides and its parts are its hook's "
                             "(hooked)")
        if not set(self.hooked_scalars) <= set(self.hooked_operands):
            raise ValueError(f"a hook takes scalar sides on operands it hooks ({self.hooked_operands}), not "
                             f"{self.hooked_scalars}")
        if self.differentiated_meaning and (self.launch or self.pulled is not None):
            raise ValueError("a differentiated meaning's value is the binder's, no launch's or stated "
                             "reverse's")


def bound_kind(statement: Statement, realization: Realization) -> Kind:
    """The kind of the span `bind` binds `realization`'s value in, as its arm binds it, stated once here: a
    launch's `KernelGlue` and a straight-through law's `Surrogate` (its value exact), each its arm's alone; a
    reverse law's its realization's, else `Surrogate`; a meaning's or a derived tangent's its realization's,
    else `Protected`, a tangent's span (`Protected`, `KernelGlue`, `Algebra`), a multilinear or staged law's
    undeclared (it states no meaning a reader could reach). A kind an arm does not bind
    is refused (`ValueError`), never dropped. A protected span that states its operation
    (`Protected.computes`) is declared with `statement`, so a reader that takes the span for that operation
    takes its derivative only where it is this statement's (`dew.nn.activations.LOGISTIC`)."""
    law, given = statement.law, realization.kind
    if realization.launch:
        return _launch_kind(statement, realization)
    if isinstance(law, StraightThrough):
        if given is not None and given != Surrogate():
            raise ValueError(f"{statement.contract}: its arm binds its value in a Surrogate span, not "
                             f"{given}")
        return Surrogate()
    if isinstance(law, Reverse):
        return given or Surrogate()
    if realization.pulled is not None:
        return _stated_kind(statement, realization)
    if isinstance(law, (Multilinear, Staged)):
        return undeclared(_tangent_kind(statement, realization))
    return _tangent_kind(statement, realization)


def _stated_kind(statement: Statement, realization: Realization) -> TangentKind:
    """`bound_kind` of a stated reverse (`Realization.pulled` without a launch): its realization's kind's
    classification alone, as a launch's rule's own spans are, so no reader takes its forward (its saved
    values beside its value) or its reverse for the meaning or an operation the kind names
    (`Protected.computes`)."""
    return undeclared(_tangent_kind(statement, realization))


def _launch_kind(statement: Statement, realization: Realization) -> KernelGlue:
    """`bound_kind` of a launch: its `KernelGlue`, declared with `statement`, so a reader reaches the meaning
    its derivatives are XLA's of (a typed replay's widening), as a protected span's is; refused
    (`ValueError`) where its arm binds it in another kind."""
    if realization.kind is not None and realization.kind != KernelGlue():
        raise ValueError(f"{statement.contract}: its arm binds its value in a KernelGlue span, not "
                         f"{realization.kind}")
    return KernelGlue(declared=statement)


def _tangent_kind(statement: Statement, realization: Realization) -> TangentKind:
    """`bound_kind` of a meaning's or a derived tangent's arm: its realization's kind, else `Protected`, a
    tangent's span (`TangentKind`), refused (`ValueError`) where it is another; a protected one declared with
    `statement`, so a reader of the span reaches its meaning (the logistic's recognition, a typed replay's
    widening)."""
    kind = realization.kind or Protected()
    if not isinstance(kind, (Protected, KernelGlue, Algebra)):
        raise ValueError(f"{statement.contract}: a meaning's or a derived tangent's value is a tangent's "
                         f"span, not {kind}")
    if isinstance(kind, Protected):
        return dataclasses.replace(kind, declared=statement)
    return kind


def _called(kind: Protected, statics: tuple[tuple[int, object], ...], plain: bool) -> Protected:
    """A declared protected `kind` as one call of it binds it: its call's `statics` beside its statement,
    held as a copy of their own (a list the caller mutates past the trace changes neither them nor the
    kind's key, `Protected.key`), where a reader rebuilds the call from the span's arrays and those statics
    alone (`plain`: each other positional argument one array, no keyword); undeclared where it does not, or
    where no statement holds the statics (a value of the enclosing trace among them), no statement standing
    without what its call passed. The span traced as before either way."""
    from dew._stated import Unestablished, stated

    undeclared = dataclasses.replace(kind, declared=None, statics=())
    if not plain:
        return undeclared
    if not statics:
        return kind
    try:
        stated(statics, "a protected span's statics")
        held = copy.deepcopy(statics)
    except (Unestablished, TypeError, copy.Error) as unheld:
        _log.debug("a protected span's statics no statement holds: its statement left out: %s", str(unheld))
        records.record_span("undeclared")
        return undeclared
    return dataclasses.replace(kind, statics=held)


def bind(statement: Statement, realization: Realization) -> Callable:
    """The one maker of a custom derivative (docs/design/algebra.md §1.3): `realization`'s value with
    `statement`'s derivatives, every order. A meaning's are JAX's of it (a launch's through its launch
    rule, `_launched`); a derived tangent's the engine's generated form
    (`dew.nn.derived.tangents.derived_rule`); a straight-through law's its operand's tangent; a reverse law's
    its reverse program, forward mode refused."""
    fixed, law = _static_places(statement.nondiff_argnums), statement.law
    kind = bound_kind(statement, realization)
    if statement.reads_value and (realization.launch or realization.pulled is not None):
        raise ValueError(f"{statement.contract}: a meaning reading its value is the binder's to "
                         "differentiate")
    if realization.differentiated_meaning and (statement.meaning is None or statement.reads_value):
        raise ValueError(f"{statement.contract}: a differentiated value is a meaning's own, one reading none "
                         "of the realization's")
    if realization.launch and isinstance(law, Reverse):
        raise ValueError(f"{statement.contract}: a launch's reverse mode is its rule's, not a reverse law's")
    if realization.tile is not None:
        if fixed or statement.meaning is None or realization.launch or realization.pulled is not None:
            raise ValueError(f"{statement.contract}: a tiled value is its meaning's of its operands alone")
        return _tiled(statement.meaning, realization.tile, kind)
    if isinstance(law, Reverse):
        return contracted("test_a_declared_derivative_holds_every_order")(declared_derivative(
            kind, realization.value, law.forward, law.backward, nondiff_argnums=fixed,
            symbolic_zeros=law.symbolic_zeros))
    if isinstance(law, (Multilinear, Staged)):
        span = undeclared(_tangent_kind(statement, realization))
        if isinstance(law, Multilinear):
            return _multilinear(law, realization, fixed, span)
        return _staged(law, realization, fixed, span)
    if realization.launch:
        if fixed or statement.meaning is None:
            raise ValueError(f"{statement.contract}: a launch binds a meaning of its operands alone")
        return _launched(statement.meaning, realization, _launch_kind(statement, realization))
    if (pulled := realization.pulled) is not None:
        if fixed or statement.meaning is None:
            raise ValueError(f"{statement.contract}: a stated reverse binds a meaning of its operands alone")
        return _stated(statement.meaning, realization, pulled, _stated_kind(statement, realization))
    scheduled = realization.schedule or (lambda *tangents: tangents)
    if isinstance(law, StraightThrough):
        return contracted("test_a_surrogate_holds_every_order")(surrogate(
            realization.value, lambda *arguments: scheduled(*arguments[-2])[law.operand],
            nondiff_argnums=fixed))
    if statement.derived is not None:
        from dew.nn.derived.tangents import derived_rule, numerics

        # The numerics in force where the value is called its first static argument, its rule run under them
        # wherever it runs (`derived_rule`'s): a scan's or a checkpoint's body is traced in the scope a call
        # is written in and differentiated past it, where a rule reading the numerics when it ran took the
        # default slope under an accurate scope.
        def value(*arguments):
            return declared(*arguments)

        def at_policy(chosen: str, *arguments):
            del chosen
            return realization.value(*arguments)

        derived = derived_rule(value, statement.derived, layout=realization.layout, axes=realization.axes)

        def tangent(*arguments):
            *static, primals, tangents = arguments
            return derived(*static, primals, scheduled(*tangents))

        declared = contracted("test_every_derived_tangent_holds_its_bound_orders")(
            declared_tangent(_tangent_kind(statement, realization), at_policy, tangent,
                             nondiff_argnums=(0, *(index + 1 for index in fixed)), rule_kind=Algebra()))

        @functools.wraps(realization.value)
        def bound_at(*arguments):
            return declared(numerics(), *arguments)

        return bound_at
    meaning = statement.meaning
    if meaning is None:
        raise ValueError(f"{statement.contract}: a bound tangent differentiates its meaning")

    def differentiated(*arguments):
        # The value through the bound function, so a second order differentiates the meaning again. Its
        # tangents formed together, a frozen leaf's symbolic zero among them, which the schedule ties to
        # nothing (`with_tangents_formed`: a zero formed beside a moving direction shares a barrier its
        # transpose refuses, a frozen bias's gradient of `precision.biased`); the meaning differentiated over
        # the leaves a tangent reaches alone, each frozen leaf its primal, none moving its value's symbolic
        # zeros (`live_tangent`); a meaning reading the value told it held still (`Statement.reads_value`).
        # A differentiated meaning's value the jvp's own primal, the realization's never beside it.
        *static, primals, tangents = arguments
        jvp = jax.jvp if realization.intercepted else _cache.unintercepted(jax.jvp)
        directions = scheduled(*tangents)
        if realization.differentiated_meaning:
            live, moving = _directions(directions)
            if moving:
                return held_jvp(lambda *leaves: meaning(*_placed(static, leaves, fixed)), tuple(primals),
                                live, moving, jvp=jvp)
        value = bound(*_placed(static, primals, fixed))
        read = {"value": jax.lax.stop_gradient(value)} if statement.reads_value else {}
        return value, live_tangent(lambda *leaves: meaning(*_placed(static, leaves, fixed), **read),
                                   tuple(primals), directions, value, jvp=jvp, kept=statement.kept_zeros)

    bound = contracted("test_a_bound_meaning_holds_every_order")(
        declared_tangent(_tangent_kind(statement, realization), realization.value, differentiated,
                         nondiff_argnums=fixed, symbolic_zeros=True))
    return bound


def _multilinear(law: Multilinear, realization: Realization, fixed: tuple[int, ...],
                 kind: TangentKind) -> Callable:
    """Differentiate each product once per moving factor. Forward mode inserts its direction.
    Transposition groups those same terms by factor and sums over the axes it broadcast along."""
    from dew.nn.kernels import generation

    def tangent(*arguments):
        from dew.nn.sharding import placed_like, varying

        *static, primals, tangents = arguments
        shape, spec, pooled, varies, compensated, exponents = static
        value = bound(*_placed(static, primals, fixed))
        live = [i for i, t in enumerate(tangents) if i not in exponents and not isinstance(t, SymbolicZero)]
        if not live:
            return value, zero_from_primal(value, symbolic_zeros=True)
        typed = jax.typeof(value)
        # The compensated sum carries roundoff in order. Each factor's transpose keeps the primal
        # term order. Forward mode groups the terms by the position of the moving factor.
        places = [(spot, i, at) for i, term in enumerate(shape) for spot, at in enumerate(term) if at in live]

        def products(operands, positions):
            for spot, i, at in positions:
                power = None if exponents[i] is None else operands[exponents[i]]
                yield at, spot, [operands[j] for j in shape[i]], spec[i], power

        def applied(operands, directions):
            moving = dict(zip(live, directions, strict=True))
            terms, laid, powers = [], [], []
            for at, spot, term, (axis, layout), power in products(operands, sorted(places)):
                term[spot] = moving[at]
                terms.append(term)
                laid.append((axis, layout or (typed.shape, typed.shape)))
                powers.append(power)
            return placed_like(law.evaluate(terms, tuple(laid), pooled, varies, powers=powers,
                                            compensated=compensated), typed)

        def pulled(operands, cotangent):
            grouped = {place: [] for place in live}
            for at, spot, term, (axis, layout), power in products(operands, places):
                given = cotangent if layout is None else cotangent.reshape(layout[0])
                grouped[at].append(_transposed_product(term, spot, axis, given, power))
            gradients = []
            for place, parts in grouped.items():
                factor = jax.typeof(operands[place])
                terms, laid, powers = zip(*parts, strict=True)
                # Pool the digits before rounding where a replicated factor met split operands.
                axes = varying(terms, [p for p in powers if p is not None])
                wanted = factor.mat.varying
                summed = law.evaluate(terms, laid, tuple(sorted(axes - wanted)), tuple(sorted(wanted - axes)),
                                      powers=powers, compensated=compensated)
                gradients.append(placed_like(summed.astype(factor.dtype), factor))
            return gradients

        return value, generation.linear_map(applied, pulled, list(primals), [tangents[i] for i in live],
                                            out_aval=typed.to_tangent_aval(), traced_tangent=True)

    bound = contracted("test_an_aligned_sum_holds_every_order")(
        declared_tangent(kind, realization.value, tangent, nondiff_argnums=fixed, symbolic_zeros=True))
    return bound


def _transposed_product(term: Sequence[jax.Array], spot: int, axis, cotangent: jax.Array,
                        power: jax.Array | None) -> tuple:
    """Give each reduced axis its own place beside the value's axis. This keeps a broadcast of the output
    distinct from a broadcast of an operand even for products of different ranks. The sum reduces all
    singleton axes of the factor."""
    rank = max(*(np.ndim(factor) for factor in term), 0 if power is None else np.ndim(power))
    reduced = set(axis or ())
    lead = cotangent.ndim - rank

    def laid(x):
        # A factor in the space: its reduced axes beside the value's, which it is broadcast along.
        x = jnp.reshape(x, (1,) * (rank - np.ndim(x)) + np.shape(x))
        return x.reshape((1,) * lead + tuple(d for k, size in enumerate(x.shape)
                                             for d in ((1, size) if k in reduced else (size,))))

    spread = cotangent.reshape(cotangent.shape[:lead] + tuple(
        d for k, size in enumerate(cotangent.shape[lead:]) for d in ((size, 1) if k in reduced else (size,))))
    products = (spread, *(laid(factor) for other, factor in enumerate(term) if other != spot))
    held = laid(term[spot]).shape
    along = tuple(d for d, size in enumerate(held) if size == 1)
    return products, (along or None, (held, term[spot].shape)), None if power is None else laid(power)


def _staged(law: Staged, realization: Realization, fixed: tuple[int, ...], kind: TangentKind) -> Callable:
    """`realization`'s value bound under a staged `law`: its tangent JAX's of the law's outer stage at the
    middle value its `kept` forms, along JAX's of its inner stage."""
    def tangent(*arguments):
        *static, primals, tangents = arguments
        middle, value = law.kept(*_placed(static, primals, fixed))
        direction = live_tangent(functools.partial(law.inner, *static), primals, tangents, middle)
        return value, live_tangent(functools.partial(law.outer, *static), (middle,), (direction,), value)

    # The law's one site witnesses its arm (the wide MLP's contract).
    return contracted("test_a_wide_mlp_holds_every_order")(
        declared_tangent(kind, realization.value, tangent, nondiff_argnums=fixed, symbolic_zeros=True))


def _stated[Value](meaning: Callable[..., Value], realization: Realization, pulled: Callable,
                   kind: TangentKind) -> Callable[..., Value]:
    """`realization`'s value with its own first-order reverse (`pulled`, `Realization.pulled`, reading what
    its `forward` saves, `pulled(saved, operands, cotangent, live)` the cotangents of the `live` leaves), its
    forward mode and every order above the first `meaning`'s, its spans `kind`, through
    `linear_tangent` without a launch's barriers (`bind`'s, a stated reverse), its forward nested or not as
    the realization's (`Realization.nested`). Where no derivative is taken its value is the realization's
    own (`primal`), its forward's saving only a derivative's."""
    def saving_nothing(*operands):
        return realization.value(*operands), ()

    forward = saving_nothing if realization.forward is None else realization.forward
    return contracted("test_a_stated_reverse_holds_every_order")(linear_tangent(
        forward, pulled, meaning, kind=kind, live_cotangents=True,
        zero_cotangents=realization.zero_cotangents,
        primal=None if realization.forward is None else realization.value, nested=realization.nested))


def _placed(static: Sequence, operands: Sequence, fixed: Sequence[int]) -> list:
    """`operands` with the static arguments `static`, as JAX's custom rule passes them, at their positions
    `fixed` in that order (`_static_places`), as the bound function takes them: every rule's one
    reconstruction of its arguments by place."""
    placed = list(operands)
    for index, value in zip(fixed, static, strict=True):
        placed.insert(index, value)
    return placed


def contracted[Function](test: str, /) -> Callable[[Function], Function]:
    """A custom derivative's contract, declared where the derivative is made: `test`, the name of the one
    test function of tests/test_contracts_*.py that holds every order of it finite against its float64
    truth and an independent plain formula. The function it decorates or wraps is returned unchanged;
    tools/lint_slop.py (SLOP028) resolves the name and refuses a custom derivative without one. Its kind
    is its maker's (`Kind`), declared there alone."""
    return lambda function: function


def surrogate[Value](forward: Callable[..., Value], derivative: Callable[..., Value], *,
                     nondiff_argnums: Sequence[int] = (), symbolic_zeros: bool = False
                     ) -> Callable[..., Value]:
    """The function whose value is `forward(*operands)`, exactly, and whose derivative is the declared rule
    `derivative(primals, tangents, value)`: the output's tangent from the differentiable operands, their
    tangents and the value, linear in the tangents, so reverse mode transposes it and a higher order
    differentiates it. The arguments at `nondiff_argnums` (static, as a dtype) take no tangent; each reaches
    both `forward` and, ahead of the primals in the order of their positions, `derivative`, as JAX's
    `custom_jvp` passes them whatever order `nondiff_argnums` names them in.

    The value a derivative reads is the surrogate's own, so a derivative of a derivative meets the
    declared rule again wherever it differentiates the value (a straight-through rounding's tangent is
    never rounded at a second order). With `symbolic_zeros`, an operand no derivative moves takes a
    `SymbolicZero` tangent, as `jax.custom_jvp.defjvp` passes it."""
    declared = _static_places(nondiff_argnums)
    rule = contracted("test_a_surrogate_holds_every_order")(
        jax.custom_jvp(bound_span(Surrogate(), forward, static=declared), nondiff_argnums=declared))

    def tangent(*arguments):
        *fixed, primals, tangents = arguments
        value = rule(*_placed(fixed, primals, declared))
        return value, derivative(*fixed, primals, tangents, value)

    rule.defjvp(bound_span(Surrogate(), tangent, static=range(len(declared))), symbolic_zeros=symbolic_zeros)
    return rule


def settled_places(leaves: Sequence) -> tuple[int, ...]:
    """The places among `leaves` of those an engine states settled (`templates.bodies.is_settled`, by
    identity, through a differentiated trace's primal): a launch reading one reads it ahead of its wait, so
    a trace keyed by them keys by these."""
    from dew.nn.kernels.templates import bodies

    def settled(leaf) -> bool:
        # A transformation's tracer of a settled value (`jax.jvp`'s, `jax.linearize`'s) carries it as its
        # primal: the value its launch reads is that one.
        while not bodies.is_settled(leaf):
            if not isinstance(leaf, (ad.JVPTracer, ad.LinearizeTracer)):
                return False
            leaf = leaf.primal
        return True

    return tuple(place for place, leaf in enumerate(leaves) if settled(leaf))


@contextlib.contextmanager
def settled_again(leaves: Sequence, places: Sequence[int]) -> Iterator[None]:
    """A block in which the `leaves` at `places`, a trace's fresh tracers of values an engine states
    settled where it was called, are settled too (`templates.bodies.settled`)."""
    if not places:
        yield
        return
    from dew.nn.kernels.templates import bodies

    with bodies.settled(*(leaves[place] for place in places)):
        yield


type Marks = tuple[tuple[int, ...], ...]
"""Each positional argument of a custom rule's call, the places among its leaves of those an engine states
settled (`settled_places`): the rule's leading static argument (`_Provenanced`), which each of its entries
JAX traces reads to state its own arguments' leaves there settled again."""


def _argument_leaves(argument) -> list:
    """`argument`'s leaves, a forward's `CustomVJPPrimal` read as its value."""
    return [leaf.value if isinstance(leaf, CustomVJPPrimal) else leaf
            for leaf in jax.tree.leaves(argument, is_leaf=lambda leaf: isinstance(leaf, CustomVJPPrimal))]


@contextlib.contextmanager
def _marked_settled(arguments: Sequence, marks: Sequence[tuple[int, ...]]) -> Iterator[None]:
    """A block in which each of `arguments`' leaves its `marks` name is settled."""
    with contextlib.ExitStack() as stack:
        for argument, places in zip(arguments, marks, strict=True):
            if places:
                stack.enter_context(settled_again(_argument_leaves(argument), places))
        yield


@dataclasses.dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class _Provenanced:
    """A custom rule (`declared_derivative`'s, `declared_tangent`'s) called with the settled places of each
    argument (`Marks`) its leading static: JAX traces its function, its forward and its tangent each on its
    own arguments, fresh tracers under a jit, each entry stating those settled again
    (`_SettledEntry`, `_SettledTangent`). Arguments by name bound to their places first, as `primal`
    states them. Read through as `primal` (`__wrapped__`: its signature)."""

    rule: Callable
    primal: Callable
    complete: int | None = dataclasses.field(init=False, repr=False)
    """The count of arguments by place that is every one `primal` takes, none a default fills
    (`_complete`): a call of them alone is bound as it is."""

    def __post_init__(self):
        object.__setattr__(self, "complete", _complete(inspect.signature(self.primal)))

    @property
    def __wrapped__(self) -> Callable:
        return self.primal

    def __call__(self, *args, **kwargs):
        if kwargs or len(args) != self.complete:
            # Every argument at its place, each default the call omits too, as JAX binds a custom rule's call
            # (`resolve_kwargs`): each of its entries takes them by place, its forward and its reverse alike.
            bound = inspect.signature(self.primal).bind(*args, **kwargs)
            bound.apply_defaults()
            args, kwargs = bound.args, bound.kwargs
        marks = tuple(settled_places(_argument_leaves(argument)) for argument in args)
        return self.rule(marks, *args, **kwargs)

    def jvp(self, *args):
        """The rule's registered tangent (`jax.custom_jvp.jvp`) as JAX's dispatch calls it: its static
        arguments, then the primals and their tangents, the call's settled places (`Marks`) leading them as at
        a call; a reverse rule's (`declared_derivative`) has none."""
        rule = self.rule
        if not isinstance(rule, jax.custom_jvp) or (tangent := rule.jvp) is None:
            raise AttributeError(f"a declared reverse ({self.primal}) registers no tangent rule")
        *fixed, primals, tangents = args
        # The arguments by place, the rule's leading marks' static dropped (`_marked`).
        arguments = _placed(fixed, primals, [at - 1 for at in rule.nondiff_argnums[1:]])
        marks = tuple(settled_places(_argument_leaves(argument)) for argument in arguments)
        return tangent(marks, *fixed, primals, tangents)


def _complete(signature: inspect.Signature) -> int | None:
    """The count of arguments by place that is every one `signature` takes, none a default fills; None where
    it takes any count (`*args`)."""
    kinds = [parameter.kind for parameter in signature.parameters.values()]
    placed = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return None if inspect.Parameter.VAR_POSITIONAL in kinds else sum(kind in placed for kind in kinds)


def _static_places(nondiff_argnums: Sequence[int]) -> tuple[int, ...]:
    """A custom rule's static positions in their order (`nondiff_argnums` as named, any order): the order JAX
    hands its rule's static arguments in and each entry reads their settled places (`Marks`) in, one for
    every part of the rule, taken once where a rule is made (`bind`, `surrogate`, the declared rules) and
    read by its reconstruction of its arguments (`_placed`)."""
    return tuple(sorted(set(nondiff_argnums)))


def _marked(fixed: tuple[int, ...]) -> tuple[int, ...]:
    """A custom rule's static positions (`fixed`) with its call's `Marks` leading them (`_Provenanced`)."""
    return (0, *(at + 1 for at in fixed))


@dataclasses.dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class _SettledEntry:
    """A custom rule's function or forward (`_Provenanced`): `function` over the call's arguments, each leaf
    its `Marks` name settled there."""

    function: Callable

    def __call__(self, marks: Marks, *args):
        with _marked_settled(args, marks):
            return self.function(*args)


@dataclasses.dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class _SettledTangent:
    """A custom rule's tangent (`_Provenanced`): `tangent` over the arguments at `fixed`, then the primals
    and their tangents, as `jax.custom_jvp` hands them, each primal's leaves and each fixed argument's its
    call's `Marks` name settled there."""

    tangent: Callable
    fixed: tuple[int, ...]

    def __call__(self, marks: Marks, *args):
        *statics, primals, tangents = args
        moving = [place for place in range(len(marks)) if place not in self.fixed]
        with (_marked_settled(statics, [marks[place] for place in self.fixed]),
              _marked_settled(primals, [marks[place] for place in moving])):
            return self.tangent(*statics, primals, tangents)


def declared_derivative[Value](kind: Kind, primal: Callable[..., Value], forward: Callable,
                               backward: Callable, *, nondiff_argnums: Sequence[int] = (),
                               symbolic_zeros: bool = False) -> Callable[..., Value]:
    """`primal` with a declared reverse-mode rule (`forward` saving its residuals, `backward` taking them and
    the cotangent, as `jax.custom_vjp.defvjp` takes them, with `symbolic_zeros` as it takes it), each of the
    three one marked call of `kind` (`bound_span`) within the custom rule: a kernel's glue (`KernelGlue`), a
    rule its numerics need as written (`Protected`), a derivative of Dew's choosing (`Surrogate`) or one
    written to restructure algebra (`Algebra`). The rule outermost, a differentiated call traces its forward
    alone, not its primal too, and each part is traced where it runs, so a value of that trace it closes over
    is its own (`marked`); the backward, which JAX traces at transposition, under the trace context the call
    stood in (`_Saved`: a block's kernel choices, its numerics). Forward mode refuses it as a bare
    `jax.custom_vjp` does."""
    fixed = _static_places(nondiff_argnums)
    # Each settled argument's places (`Marks`) the leading static of every entry.
    rule = contracted("test_a_declared_derivative_holds_every_order")(jax.custom_vjp(
        _SettledEntry(bound_span(kind, primal, static=fixed)), nondiff_argnums=_marked(fixed)))
    rule.defvjp(_SettledEntry(_SavingContext(bound_span(kind, forward, static=fixed, saving=True))),
                _InSavedContext(bound_span(kind, backward, static=range(len(fixed))), len(fixed)),
                symbolic_zeros=symbolic_zeros)
    return _Provenanced(rule, primal)


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True, eq=False)
class _Saved:
    """The trace context a declared reverse's forward ran in (`_cache.carried`), beside its residuals a static
    of their tree, no array, held by its identity (a setting's value need not hash): its backward, which JAX
    traces at transposition, outside the blocks the call stood in (a module's `generation.chosen`) and under
    the settings then, is traced under it (`_InSavedContext`)."""

    context: _cache.Carried


@dataclasses.dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class _SavingContext:
    """`declared_derivative`'s forward: `forward`'s value and residuals, the residuals beside the trace
    context it runs in (`_Saved`). A value of its function, as `_BoundSpan` is (JAX's caches hold it so)."""

    forward: Callable

    @property
    def __wrapped__(self) -> Callable:
        return self.forward

    def __call__(self, *args, **kwargs):
        value, residuals = self.forward(*args, **kwargs)
        return value, (residuals, _Saved(_cache.carried()))


@dataclasses.dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class _InSavedContext:
    """`declared_derivative`'s backward over its `fixed` static arguments, its residuals and its cotangent:
    `backward` traced under the trace context its forward ran in (`_SavingContext`)."""

    backward: Callable
    fixed: int

    @property
    def __wrapped__(self) -> Callable:
        return self.backward

    def __call__(self, marks: Marks, *args):
        # The settled places its forward read (`_Provenanced`): its residuals carry what it read of them.
        del marks
        (residuals, saved), cotangent = args[self.fixed:]
        with saved.context():
            return self.backward(*args[:self.fixed], residuals, cotangent)


def declared_tangent[Value](kind: TangentKind, primal: Callable[..., Value], tangent: Callable, *,
                            nondiff_argnums: Sequence[int] = (), symbolic_zeros: bool = False,
                            rule_kind: TangentKind | None = None) -> Callable[..., Value]:
    """`primal` with a declared tangent rule (`tangent(primals, tangents)` returning the primal's value and
    its tangent, as `jax.custom_jvp.defjvp` takes it, which reverse mode transposes; with `symbolic_zeros`,
    an operand no tangent reaches is a `SymbolicZero` there, as `defjvp` gives it), the primal and the rule
    each one marked call of `kind` (`bound_span`) within the custom rule, as `declared_derivative` declares
    its; a surrogate's tangent is `surrogate`'s, whose rule reads the surrogate's own value, so a second
    order meets the rule again (`TangentKind`). A protected kind that states the operation its primal
    computes (`Protected.computes`) states it of the primal alone, as a launch's declared span (`KernelGlue`)
    states its statement: the rule's span is of the kind stating nothing (`undeclared`), as partial
    evaluation splits it into pieces that compute no such one operation; the statement it is declared with
    is the binder's to state (`bound_kind`). `rule_kind`, where given, is the rule's own kind apart from the
    primal's: an accurate primal kept `Protected` beside a rule the engine derived (`Algebra`,
    `dew.nn.derived.tangents.derived`)."""
    fixed = _static_places(nondiff_argnums)
    # Each settled argument's places (`Marks`) the leading static of every entry.
    rule = contracted("test_a_declared_derivative_holds_every_order")(jax.custom_jvp(
        _SettledEntry(bound_span(kind, primal, static=fixed)), nondiff_argnums=_marked(fixed)))
    ruled = rule_kind if rule_kind is not None else undeclared(kind)
    rule.defjvp(_SettledTangent(bound_span(ruled, tangent, static=range(len(fixed))), fixed),
                symbolic_zeros=symbolic_zeros)
    return _Provenanced(rule, primal)


def custom_rule(value) -> tuple[str, dict] | None:
    """`value`, a function with JAX's own custom derivative, as a trace of it reads it, by name: a custom
    JVP's function, its rule (`defjvps`' a closure over each argument's), the arguments it does not
    differentiate and its zeros' form; a custom VJP's function, its rules (None before `defvjp`, which a call
    refuses) and the options a trace reads. None for any other value. This module names JAX's custom
    derivatives (SLOP026), so the statement of a value (`dew._stated`) reads one of the user's here (row
    10087: an arm holding a test's own rule had no statement and ran unprepared)."""
    if isinstance(value, jax.custom_jvp):
        return "custom jvp", {"function": value.fun, "jvp": value.jvp,
                              "nondiff_argnums": value.nondiff_argnums,
                              "symbolic_zeros": value.symbolic_zeros}
    if isinstance(value, jax.custom_vjp):
        return "custom vjp", {"function": value.fun, "fwd": value.fwd, "bwd": value.bwd,
                              "nondiff_argnums": value.nondiff_argnums,
                              "symbolic_zeros": value.symbolic_zeros, "optimize_remat": value.optimize_remat}
    return None


def bound_span[Result](kind: Kind, function: Callable[..., Result], *,
                       static: Sequence[int] = (), saving: bool = False) -> Callable[..., Result]:
    """`function` as one marked call of `kind` (`marked`) over its arrays, passed by position or by name: its
    other arguments (a static factor, a dtype, a Python number, an option) and those at its `static` positions
    (a custom derivative's `nondiff_argnums`, arrays among them, which its rule takes as constants) bound in,
    so a constant still splits where it is known; a call of no array, `function` itself. A rule `saving`
    residuals is marked so (`marked`). A value of its arguments (`_BoundSpan`), not a closure: a lowering
    keyed by a hook of it holds, and a worker process takes it (`tuning.lowered_once`, `dew-certify`)."""
    return _BoundSpan(kind, function, _static_places(static), saving)


@dataclasses.dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class _BoundSpan:
    """`bound_span`'s call of `function` as one marked call of `kind`, its `fixed` positions static. Equal to
    itself alone and weakly referenced, as the closure it was (JAX's caches hold it so); read through as
    `function` (`__wrapped__`: its signature), as `functools.wraps` stated it."""

    kind: Kind
    function: Callable
    fixed: tuple[int, ...]
    saving: bool

    @property
    def __wrapped__(self) -> Callable:
        return self.function

    def __call__(self, *args, **kwargs):
        function, fixed, kind = self.function, self.fixed, self.kind
        # JAX passes its derivative operands in order. Only a keyword call needs binding.
        # Holding a Signature made this wrapper unkeyable inside the next span.
        values, named = args, kwargs
        if kwargs:
            bound = inspect.signature(function).bind(*args, **kwargs)
            values, named = bound.args, bound.kwargs
        operands = [arg for position, arg in enumerate(values) if position not in fixed]
        leaves, structure = jax.tree.flatten((operands, named),
                                             is_leaf=lambda leaf: isinstance(leaf, CustomVJPPrimal))
        places = tuple(index for index, leaf in enumerate(leaves) if isinstance(_array(leaf), jax.Array))
        if not places:
            return function(*args, **kwargs)
        held = [leaves[index] for index in places]
        statics = tuple((position, arg) for position, arg in enumerate(values) if position in fixed)
        # Only constants and their positions belong in the layout. Holding a caller's arrays
        # prevents the span from being reused across layers.
        for index in places:
            leaves[index] = None
        layout = functools.partial(
            _bound_span, structure, places, tuple(leaves),
            tuple(leaf.perturbed if isinstance(leaf, CustomVJPPrimal) else None for leaf in held), statics)
        declared = kind
        if isinstance(kind, KernelGlue) and kind.declared is not None:
            declared = dataclasses.replace(kind, statics=statics, layout=layout,
                                           operands=tuple(jax.typeof(_array(leaf)) for leaf in held))
        elif isinstance(kind, Protected) and kind.declared is not None:
            plain = not named and len(leaves) == len(places) == len(operands) and all(
                leaf is operand for leaf, operand in zip(held, operands, strict=True))
            declared = _called(kind, statics, plain)
        return marked(declared, functools.partial(layout, function), saving=self.saving)(*map(_array, held))


def _bound_span(structure, places: tuple[int, ...], constants: tuple, perturbed: tuple,
                statics: tuple[tuple[int, object], ...], function: Callable, *arrays):
    """`bound_span`'s span, and with its leading arguments bound, a declared launch's layout
    (`KernelGlue.layout`): `function` over its arguments, those at `places` of the flattened `(operands,
    keywords)` (`structure`) the span's `arrays` (a forward's primal again `CustomVJPPrimal`, its flag
    `perturbed`), every other leaf its constant; its `statics` back at their positions, in order (`_placed`,
    every rule's one reconstruction)."""
    filled = list(constants)
    for index, array, perturbs in zip(places, arrays, perturbed, strict=True):
        filled[index] = array if perturbs is None else CustomVJPPrimal(array, perturbs)
    operands, named = jax.tree.unflatten(structure, filled)
    return function(*_placed([value for _, value in statics], operands, [place for place, _ in statics]),
                    **named)


def _array(leaf):
    """A span's operand of `leaf`: a forward's primal's array (`CustomVJPPrimal.value`), else the leaf."""
    return leaf.value if isinstance(leaf, CustomVJPPrimal) else leaf


@functools.cache
def triton_lowerings() -> None:
    """Register `marked_call_p`'s Pallas Triton lowering lazily (`dew.nn.kernels.launches.pallas_call`,
    row 9794) so importing `derivatives` loads no Pallas Triton machinery."""
    from jax._src.pallas.triton import lowering as triton_lowering

    triton_lowering.register_lowering(marked_call_p)(triton_lowering.lower_fun(
        lambda *args, call_jaxpr, **_: eval_jaxpr(call_jaxpr, (), *args), multiple_results=True))


def _evaluating() -> bool:
    """Whether a call here runs eagerly: the current trace is JAX's own evaluation (`jax.core.eval_context`'s)
    and not a trace that records a program (a jit's, a `make_jaxpr`'s, a transform's), whatever the
    call's arguments are."""
    here = jax_core.find_top_trace(())
    with eval_context():
        return here is jax_core.find_top_trace(())


SPANS_HELD = 4096
"""The most marked spans' programs a process holds (`_SPANS`), the least recently used dropped first."""

class Recorded(NamedTuple):
    """What a trace of Dew's reported as it ran (`recorded`): its routes, its launches (`tuning.Observed`) and
    what it collected for a block around it (`_cache.collected_apart`). A program written from that trace
    reports and collects them again (`replay`), only there; its facts go with its held value."""

    routes: tuple
    launches: Seen
    collected: tuple = ()

    def replay(self) -> None:
        """The trace's routes, launches and collections reported where its program is written."""
        from dew.nn.kernels import generation
        from dew.nn.kernels.tuning import noted

        generation.reported(self.routes)
        noted(self.launches)
        _cache.collect_again(self.collected)


def recorded[Made](make: Callable[[], Made]) -> tuple[Made, Recorded]:
    """`make()`, a trace of Dew's, and what it reported (`Recorded`): the record-and-replay of a held marked
    span's reports (`_traced_span`), held through `_cache.holding`."""
    # Imported where used: the kernels' selectors import this module.
    from dew.nn.kernels import generation
    from dew.nn.kernels.tuning import seen as launched

    with generation.routes(alone=True) as routes, launched() as seen, _cache.collected_apart() as collected:
        made = make()
    return made, Recorded(tuple(routes), seen, tuple(collected))


class _HeldSpan(NamedTuple):
    """A marked span's traced program (`_traced_span`): it, its outputs' structure, its known zeros and what
    its trace reported (`Recorded`)."""

    closed: jax_core.Jaxpr
    structure: object
    zeros: object
    record: Recorded


class _Spans:
    """The marked spans' held programs (`_SPANS`), registered with JAX's caches, so `jax.clear_caches`
    forgets them as it forgets its own (row 10762's review: a user clearing caches to free memory kept
    them)."""

    def __init__(self) -> None:
        self.held: collections.OrderedDict[Hashable, Held[_HeldSpan | None]] = (
            collections.OrderedDict())

    def cache_clear(self) -> None:
        _cache.cleared(self.held)

    def cache_info(self) -> int:
        return len(self.held)

    def cache_keys(self) -> list:
        return list(self.held)


_SPANS = _Spans()
"""Each marked span's program as `marked` traced it, with its outputs' structure and the known zeros among
them, by what a trace of it reads (`_span_key`): a span called again in that state is that program, never
traced again (row 10762: precision's error-free transforms traced afresh at every call, 7.5 percent of a
padded merge's grad of grad)."""

jax_util.register_cache(_SPANS, "dew.nn.derivatives.marked's spans")


SPAN_CONSTANTS_HELD = 1 << 20
"""The most bytes of constants a held span's program may keep (`_holdable`): a span closing over a larger
array (a model's weights) is traced at each call rather than pinning its buffers."""


HELD_EFFECTS = (NamedAxisEffect, InternalMutableArrayEffect)
"""The effects a held span's program may have (`_holdable`), each its trace's alike wherever its key is:
a named axis's (a collective's or an axis index's over a manual or mapped axis, which JAX's axis environment
and abstract mesh in the key's trace context hold, `options.trace_context`) and an array made and consumed
within it (a kernel's scratch). Traced at each call, an expert layer's spans in a manual region were
retraced 328 times a 12-layer frontier step."""


def _holdable(closed) -> bool:
    """Whether a marked span's traced program may be held for its next call (`_SPANS`): none that closes over
    the enclosing trace's values (that trace's alone), none with an effect but those its key holds alike
    (`HELD_EFFECTS`; a callback's function is the one its first trace made), and none whose constants pass
    `SPAN_CONSTANTS_HELD` bytes."""
    if (any(not isinstance(effect, HELD_EFFECTS) for effect in closed.effects)
            or any(isinstance(const, Tracer) for const in closed.consts)):
        return False
    return sum(math.prod(var.aval.shape) * var.aval.dtype.itemsize
               for var in closed.jaxpr.constvars) <= SPAN_CONSTANTS_HELD


def _traced_span(key: Hashable | None, trace: Callable, returned: dict) -> tuple:
    """A marked span's program, its outputs' structure and its known zeros (`returned`, which `trace()` fills
    as it traces): held at `key` (`_SPANS`) with the facts its trace read while each answers alike, those
    read again wherever it is taken (`_cache.holding`, as every held trace of Dew's), its trace's
    routes and launches reported again there (`Recorded.replay`: a held SwiGLU span's route and Pallas launch
    reach the kernel report and the tuner, row 11002); traced afresh, as it is, where no key holds it
    (`_span_key`), and recorded afresh at each call where its program may not be held (`_holdable`, held as
    None)."""
    if key is None:
        # Traced as it is, in the call's own collections: a recording's fresh ones are keys JAX's own caches
        # hold traces by, so a launch within it lowered again at each call (a recurrence's two layers'
        # kernels lowered twice).
        closed = trace()
        return closed, returned["structure"], returned["zeros"]
    fresh: dict[str, _HeldSpan] = {}

    def made() -> _HeldSpan | None:
        closed, record = recorded(trace)
        fresh["traced"] = _HeldSpan(closed, returned["structure"], returned["zeros"], record)
        # A program that may not be held is kept as none (`_holdable`), so no later call takes it.
        if _holdable(closed):
            # The pullbacks its outputs hold, which every call taking it holds alike (`_HELD_PULLBACKS`).
            _HELD_PULLBACKS.update(_pullbacks(returned["structure"]))
            return fresh["traced"]
        records.record_span("unheld")
        return None

    entry = _cache.holding(_SPANS.held, key, made, SPANS_HELD)
    # A trace made here is this call's, held or not; a held one taken is its first trace's. One held as none
    # is recorded again as its first was: traced as it is, in this trace's collections, a jitted function
    # within it called before is JAX's held trace, which reports its routes no more (row 12094).
    if (taken := fresh.get("traced") or entry) is None:
        made()
        taken = fresh["traced"]
    taken.record.replay()
    return taken.closed, taken.structure, taken.zeros


def _span_key(kind: Kind, function: Callable, structure, flat: Sequence,
              settled: tuple[int, ...] = ()) -> Hashable | None:
    """What a trace of `function` as a marked span of `kind` over `flat` (its arguments' leaves, of tree
    `structure`) reads: its function as an identity states it (`dew._stated.stated`: its code and every value
    it reads, a module global, a closure's dict or array, by value), its arguments' types as the trace takes
    them (`jax.typeof`: shape, dtype, weak type, sharding, the manual axes they vary over), the context a
    trace reads (`options.trace_context`: JAX's configuration, meshes, logical axes and environment,
    excluding facts such as the certifying device and launch refusals that `_cache.holding` rechecks
    individually) and NumPy's error policy,
    which a host split reads; each pullback of JAX's the call holds by its program's identity
    (`_pullbacks`); the places among `flat` of the leaves an engine states settled (`settled_places`), whose
    launches read them ahead of their waits. None for a function no statement holds (a value of the
    enclosing trace among its reads) or within a launch's trace, whose span is traced at every call."""
    from dew._stated import Unestablished, stated
    from dew.nn.kernels import options
    from dew.nn.kernels.templates import refusals

    if refusals.launch_tracing() or any(variable.get() is not None for variable in _cache.UNHELD):
        # Within a launch's trace (a Mosaic kernel's body): the launch's own, which its held trace holds
        # (`tuning.lowered_once`); keyed here, its pending launch would miss at every launch and pin its
        # frames (row 11002's review, F4). Asked without the launch's digest, whose identity traces the
        # launch's body, this span within it among its steps (a norm's activation glue recursed without end).
        return None
    # A held span's pullbacks by their identity; any other stated by its content, as any value is: by its
    # identity, a pullback of its own trace alone would key the span afresh at each call, traced in a
    # recording of its own, its launches lowered again (two Mamba layers' scans).
    pullbacks = tuple(program for program in _pullbacks(function, structure) if program in _HELD_PULLBACKS)
    known = {id(program): ["a pullback's program", index] for index, program in enumerate(pullbacks)}
    try:
        statement = json.dumps(stated(function, f"a marked span of {kind!r}", known), sort_keys=True)
    except Unestablished as unstated:
        _log.debug("a marked span no statement holds is traced at each call: %s", str(unstated))
        records.record_span("unkeyed")
        return None
    # Whether a block around it collects what its trace selects or prices, never which collection: a held
    # trace collects again where taken (`_cache.collecting`), each weighing of a region a collection apart.
    with _cache.collecting_as_stated():
        context = options.trace_context(facts_apart=True)
    return (kind, structure, statement, tuple(jax.typeof(leaf) for leaf in flat), context,
            _cache.collectors_key(), tuple(sorted(np.geterr().items())), pullbacks, settled)


def _pullbacks(*held) -> tuple[Callable, ...]:
    """The linearized program (`VJP.fun`, its node data's first) of each pullback of JAX's the trees among
    `held` hold (`jax.vjp`'s: a launch's forward saving one for its stated pullback, `Realization.pulled`),
    each a tree's structure or a bound span's (`bound_span`'s layout, a partial over its call's tree), in the
    order met: what a span's key states of each by its place among them and holds by its identity
    (`_span_key`), so an equal key reads the very same programs. No statement states a program linearized
    through a custom rule (its `bwd`, a callable whose digest is its identity); a held forward's calls hold
    its first trace's structure (`_HeldSpan.structure`, `_HELD_PULLBACKS`), so a pullback of it is held
    across them."""
    found: list[Callable] = []

    def walk(value) -> None:
        if isinstance(value, jax.tree_util.PyTreeDef):
            node = value.node_data()
            if node is None:
                return
            kind, pullback = node
            if kind is VJP and not any(program is pullback[0] for program in found):
                found.append(pullback[0])
            for child in value.children():
                walk(child)
        elif isinstance(value, functools.partial):
            for part in (value.func, *value.args, *value.keywords.values()):
                walk(part)
        elif isinstance(value, tuple):
            for part in value:
                walk(part)

    for value in held:
        walk(value)
    return tuple(found)


_HELD_PULLBACKS: weakref.WeakSet[Callable] = weakref.WeakSet()
"""The linearized programs of JAX's pullbacks a held span's outputs hold (`_HeldSpan.structure`, its first
trace's): the ones a later call taking that span holds alike, so a span over one is keyed by it
(`_span_key`). One no held span holds is its own trace's, which no later call's key holds."""


def marked[Result](kind: Kind, function: Callable[..., Result], *,
                   saving: bool = False) -> Callable[..., Result]:
    """`function` as one marked call of `kind` (`marked_call_p`) over its arguments, a tree of arrays: it
    computes what `function` does, and every transform of it keeps a marked call of `kind`. The call
    returns each value it makes once, an output repeating an earlier one given as that one beside the call,
    and a rule `saving` residuals (`declared_derivative`'s forward) returns each output that is one of its
    operands, a residual its backward reads as given, as that operand beside the call (`_returned`). An
    eager call (`_evaluating`), which no program records, is `function`'s own: traced, every such call traced
    a program a step's steady state paid each step (a decision task's eager scores). A traced call
    takes the program a call in the same state traced (`_SPANS`, `_span_key`)."""
    def call(*arguments):
        if _evaluating():
            return function(*arguments)
        flat, structure = jax.tree.flatten(arguments)
        # A tangent rule's known zero (`SymbolicZero`) among its outputs is no value of the span: it is
        # returned beside the span's outputs, in its place.
        returned = {}
        # The leaves an engine states settled, settled again in the span's trace (`settled_again`), its key
        # theirs (`_span_key`).
        settled = settled_places(flat)

        def span(*leaves):
            with settled_again(leaves, settled):
                made = function(*jax.tree.unflatten(structure, leaves))
            produced, returned["structure"] = jax.tree.flatten(
                made, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))
            returned["zeros"] = {index: leaf for index, leaf in enumerate(produced)
                                 if isinstance(leaf, SymbolicZero)}
            return [leaf for leaf in produced if not isinstance(leaf, SymbolicZero)]

        closed, returned["structure"], returned["zeros"] = _traced_span(
            _span_key(kind, function, structure, flat, settled), lambda: jax.make_jaxpr(span)(*flat),
            returned)
        # A value of the enclosing trace the function closes over (a kernel's mask, a reference's operand) is
        # one of the call's operands, leading its arguments, as a closed-over value is no constant there.
        held = [isinstance(const, Tracer) for const in closed.consts]
        span_kind = kind
        if any(held):
            # A launch's layout calls its meaning over the span's own arrays: a span with lifted operands
            # leading them is no call of its meaning, so it is declared as none.
            if isinstance(kind, KernelGlue) and kind.layout is not None:
                span_kind = undeclared(kind)
            lifted = [const for const, is_held in zip(closed.consts, held, strict=True) if is_held]
            closed = closed.replace(
                constvars=[var for var, is_held in zip(closed.constvars, held, strict=True) if not is_held],
                invars=[*(var for var, is_held in zip(closed.constvars, held, strict=True) if is_held),
                        *closed.invars],
                consts=[const for const, is_held in zip(closed.consts, held, strict=True) if not is_held])
            flat = [*lifted, *flat]
        settled_bound = settled_places(flat) if any(held) else settled
        pruned, forwarded, repeated = _returned(closed, saving) or (closed, {}, {})
        given = forwarded.keys() | repeated.keys()
        if isinstance(span_kind, KernelGlue) and span_kind.declared is not None and given:
            span_kind = dataclasses.replace(span_kind, kept=tuple(
                index for index in range(len(closed.outvars)) if index not in given))
        bind_params: dict[str, object] = {"call_jaxpr": pruned, "kind": span_kind}
        if settled_bound:
            bind_params["settled"] = settled_bound
        made = iter(marked_call_p.bind(*flat, **bind_params))
        # A value the span names at its top level (`checkpoint_name`) is named again as the call's output,
        # which the enclosing remat policy reads: inside the call, no policy sees it. Each is named once, so
        # a value the span returns twice is one residual (a forward's kept output, saved and the hook's).
        names = _named_outputs(closed)
        bound: list = []
        for index in range(len(closed.outvars)):
            if index in forwarded:
                bound.append(flat[forwarded[index]])
            elif index in repeated:
                bound.append(bound[repeated[index]])
            else:
                value = next(made)
                bound.append(checkpoint_name(value, names[index]) if index in names else value)
        outputs = iter(bound)
        zeros = returned["zeros"]
        return jax.tree.unflatten(returned["structure"], [
            zeros[index] if index in zeros else next(outputs)
            for index in range(returned["structure"].num_leaves)])
    return call


@jax_util.weakref_lru_cache
def _named_outputs(closed) -> dict[int, str]:
    """The name of each output of `closed` a top-level `checkpoint_name` makes, by the output's position."""
    named = {eqn.outvars[0]: eqn.params["name"] for eqn in closed.jaxpr.eqns if eqn.primitive is name_p}
    return {index: named[var] for index, var in enumerate(closed.jaxpr.outvars)
            if not isinstance(var, jax_core.Literal) and var in named}


@jax_util.weakref_lru_cache
def _returned(closed: jax_core.Jaxpr, saving: bool
              ) -> tuple[jax_core.Jaxpr, dict[int, int], dict[int, int]] | None:
    """A span's program returning each value it makes once (`marked`), and where each output it no longer
    returns is, by its position: one of its operands' (`forwarded`, a saving rule's span's alone, `saving`),
    or an earlier output's (`repeated`); None where it returns each once already. A saving rule's output
    that is its own operand, a residual it saves as given (a layer's weight its backward reads), is that
    operand, as a call's output is a value it makes, so a scan over layers took it for a step's own and
    stacked a copy of every layer's where it forwards the scanned operand itself (row 14222). An output
    repeating another is that value, as a call's outputs are each one, so an enclosing remat saved a
    forward's kept output once for each place it returned it (its saved values and its output hook's
    input). Held weakly by the span's program, so a span taken again takes the same program and JAX's
    transforms of it hold theirs; no result holds the program it is held by, so a program no held span
    keeps (`_holdable`) goes with its trace."""
    operands = {var: index for index, var in enumerate(closed.invars)} if saving else {}
    forwarded: dict[int, int] = {}
    repeated: dict[int, int] = {}
    first: dict[jax_core.Var, int] = {}
    for index, var in enumerate(closed.outvars):
        if not isinstance(var, jax_core.Var):
            continue
        if var in operands:
            forwarded[index] = operands[var]
        elif var in first:
            repeated[index] = first[var]
        else:
            first[var] = index
    if not (forwarded or repeated):
        # Not `closed` itself: a result holding its key would keep the program it is held by alive.
        return None
    debug = closed.debug_info._replace(result_paths=None) if closed.debug_info is not None else None
    return closed.replace(outvars=[var for index, var in enumerate(closed.outvars)
                                   if index not in forwarded and index not in repeated],
                          debug_info=debug), forwarded, repeated

def _formed_value(value, parameters):
    return value, parameters


formed_together = bind(Statement("test_a_module_reading_its_parameters_formed_together_holds_every_order",
                                 meaning=_formed_value),
                       Realization(_formed_value, kind=Ordered(), schedule=with_tangents_formed))
"""`value` and `parameters` as they are, whose reverse mode returns `value`'s cotangent only with the
`parameters`' cotangents formed (`with_tangents_formed`): identity forward, its reverse mode retaining no
primal. What reads them computes in any way of its own; the layer below, reading `value`'s cotangent, waits
on the parameters' (row 11713: a loop pass's bank cotangent summed over the layers above in one
accumulator, `decoder_stack._scanned_runs`)."""


def formed_together_at(operands: tuple, parameters: Collection[int]) -> tuple:
    """`operands`, those at `parameters` its parameters', through `formed_together`: the rest's cotangents
    leave only with the parameters' formed, every operand back at its position (`_apart`, `_together`)."""
    inputs, held = formed_together(*_apart(operands, parameters))
    return _together(inputs, held, parameters)


def _rounded_value(x, rounded):
    """`rounded` in `x`'s dtype, bit for bit, a negative zero included, which the kernels keep."""
    return rounded.astype(x.dtype)


def rounded_tangent(primals, tangents, value):
    """The straight-through quantizer's tangent, the written input's (`StraightThrough(0)`), as the engine's
    generated surrogate bodies read it (`tools.algebra.format_cases`)."""
    return tangents[0]


straight_through = bind(Statement("test_a_straight_through_rounding_holds_every_order",
                                  law=StraightThrough(0)), Realization(_rounded_value))
"""`rounded` forward, bit for bit in `x`'s dtype (`_rounded_value`), and `x`'s tangent at every order
(`StraightThrough`): `x + (rounded - x)` would re-round wherever `rounded` lies
far from `x` (a quantizer's clamp in bf16, a compensated value beside its plain form,
`dew.diffusion.schedules.karras`), and turn a -0 into +0. A quantizer's estimator is Dew's choice
(`dew.nn.fake_quant`)."""


def _held_still(forward: Callable, portable: Callable, kind: TangentKind) -> Callable:
    """`linear_tangent`'s forward without `nested`: run on its operands held still (`stop_gradient`), its
    output alone taking `portable`'s tangent where an outer order differentiates it, what it saves none:
    held still whole, a second order lost its loss's curvature, `J^T H J` (row 8648)."""
    def tangent(primals, tangents):
        # The output's own tangent is zero: it is computed from operands held still. Its value the attached
        # output again, so a third order takes its tangent too (8573's head review: 32 where 48). An operand
        # no tangent reaches is held still (a symbolic zero, `symbolic_tangent`), as the nested forward's
        # rule holds it: its zero direction never meets an infinite factor (a square root's at zero, of a
        # side an attention's prologue reads).
        output, *operands = primals
        return attached(output, *operands), symbolic_tangent(portable, tuple(operands), tuple(tangents[1:]),
                                                             output)

    def holding(output, *operands):
        del operands
        return output

    attached = contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, holding, tangent, symbolic_zeros=True))

    def run(*operands, **options):
        output, saved = forward(*jax.lax.stop_gradient(operands), **options)
        return attached(output, *operands), saved

    return run


def symbolic_tangent(portable: Callable, operands, tangents, output, *, kept: bool = False):
    """Differentiate a launch's portable implementation along its live directions, an output no direction
    reaches a symbolic zero where `kept` (`held_tangent`)."""
    return live_tangent(portable, operands, tangents, output, kept=kept)


def linear_tangent(forward: Callable, backward: Callable, portable: Callable, *, kind: TangentKind,
                   live_cotangents: bool = False, zero_cotangents: bool = False,
                   primal: Callable | None = None, nested: bool = True,
                   unread: tuple[int, ...] = (), traced: bool = False, live_forward: bool = False,
                   wide_orders: bool = False, pulled_kind: TangentKind | None = None) -> Callable:
    """A fused kernel as one function of its operands, differentiated at every order through
    `portable`, the same arithmetic in XLA, while every level of it runs the kernels.
    `forward(*operands)` gives the kernel's output and what its backward reads (`saved`, a tree of
    arrays); `backward(saved, operands, cotangent)` gives the operands' cotangents, a tuple; and
    `portable(*operands)` gives the output. The output's derivative is one custom JVP whose tangent is
    `portable`'s, evaluated as a linear map that transposes to `backward` (`linear_map`): forward mode
    (`jax.jvp`, `jax.linearize`) takes the portable tangent however a jit or a scan staged the call, and
    reverse mode runs the backward kernel, through a vjp or through a jvp that a shard_map or a scan then
    transposes. The forward and the backward are custom JVPs of their own whose tangents are
    `portable`'s and its pullback's, so a higher order (`jax.jvp` of `jax.grad`, `jax.grad` of
    `jax.jvp`) differentiates through XLA while each level's value comes from the kernels; what
    `saved` holds is a function of the operands, whose tangents carry it. This composes with
    `jax.vmap` of a gradient, the gradient of a `jax.vmap` and forward over reverse. Each is declared as
    the caller's `kind` (`declared_tangent`), which the algebra reads: a kernel's
    glue (`KernelGlue`), a rule its numerics need as written (`Protected`) or algebra's own (`Algebra`).

    With `live_cotangents`, `backward(saved, operands, cotangent, live)` gives the cotangents of the operands
    at the indices `live` alone, those a reverse pass differentiates, so a frozen operand's cotangent is never
    formed; with `live_forward` (not `nested`) `forward(*operands, live=live)` is told that tuple, `saved` may
    depend on it and `backward` reads it with it. With `zero_cotangents`, an output no reverse pass reaches
    (its cotangent a symbolic zero) reaches `backward` as None, so a kernel forms nothing for it (an output
    another product reads in place of its derivative, `gemm`'s `applied`); a higher order's pullback reads
    zeros there. The operands at `unread` positions, which no derivative reads (`portable` and `backward`
    alike: a value only the forward multiplies, `gemm`'s `applied`), are no residual of the derivative: it
    holds each as an empty array of its dtype, so a remat policy that saves the other operands recomputes
    nothing to form it. `primal(*operands)` gives the output where no derivative is taken (a kernel that saves
    nothing), `forward`'s where None. Without `nested`, a derivative's level runs `forward` on its operands
    held still (`_held_still`), not as a custom JVP of its own: a value it names (`checkpoint_name`) is a
    residual a remat policy can keep, and no order differentiates the kernels' forward, whose custom VJP takes
    none (what it saves reaches `pulled` alone, whose tangent reads the operands': a jvp of a gradient through
    a named kernel reached Mosaic GPU's call, row 2655). With `traced`, orders past the first differentiate
    `forward` and `backward` as written (row 8656: the turned rule's crossing form). With `wide_orders` (a
    launch the binder binds, `dew.nn.derivatives._launched`, its cotangents live), the pullback whose tangent
    a higher order takes sums its routes as the launch's first order does, wide where routes meet and typed
    elsewhere (`widening.wide_pullback`, row 13588). `pulled_kind`, where given, is the pullback's span's own
    kind (a launch's declared reverse, `_launched`), `kind` where None."""
    from dew.nn.kernels.generation import linear_map

    def produced_jvp(primals, tangents):
        output, saved = produced(*primals)
        moved = symbolic_tangent(portable, primals, tangents, output)
        # `saved` reaches only `pulled`, whose tangent reads the operands' instead.
        return (output, saved), (moved, zero_from_primal(saved))

    def producing(*operands):
        return forward(*operands)

    if traced:
        level = forward
    elif nested:
        level = produced = contracted("test_an_embedding_lookup_holds_every_order")(
            declared_tangent(kind, producing, produced_jvp, symbolic_zeros=True))
    else:
        level = _held_still(forward, portable, kind)

    def pulled_by(saved, operands, cotangent, live):
        arguments = (saved, operands, cotangent) if live is None else (saved, operands, cotangent, live)
        return backward(*arguments)

    def pulled_jvp(live, primals, tangents):
        saved, operands, cotangent = primals
        _, doperands, dcotangent = tangents
        pullback = functools.partial(_portable_pullback, portable, live=live, wide=wide_orders,
                                     zero_cotangents=zero_cotangents)
        value = pulled(saved, operands, cotangent, live)
        # A cotangent no direction reaches (a linear map's along its operand) keeps its symbolic zero, typed
        # as its value: JAX's jvp hands it back instantiated in device memory (`zeros_like_aval` types no
        # memory space), where a host table's cotangent lies in host memory (row 19525).
        return value, symbolic_tangent(pullback, (operands, cotangent), (doperands, dcotangent), value,
                                       kept=True)

    pulled = pulled_by if traced else contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind if pulled_kind is None else pulled_kind, pulled_by, pulled_jvp,
                         nondiff_argnums=(3,), symbolic_zeros=True))

    def bounded_jvp(primals, tangents):
        # Only the perturbed operands are the linear map's: its transpose takes no known zero.
        mask, moving = _directions(tangents)
        live = tuple(i for i, moves in enumerate(mask) if moves)
        output, saved = level(*primals, live=live) if live_forward else level(*primals)
        if not live:
            return output, zero_from_primal(output)

        def tangent(residuals, moving):
            return held_tangent(portable, residuals[0], mask, moving, None)

        def transposed(residuals, cotangent):
            operands, saved = residuals
            pulled_back = jax.tree.leaves(
                pulled(saved, operands, cotangent, live if live_cotangents else None))
            # Each typed as its operand varies at the map's boundary (`linear_map`'s transpose).
            return pulled_back if live_cotangents else [pulled_back[index] for index in live]

        # The tangent typed as the output it perturbs, its sharding included: traced from `portable`'s
        # tangent, every reverse pass traced the portable math's forward mode for its type alone (a gated
        # delta net layer's training step's trace on an H100's lowering, row 3142).
        typed = jax.tree.map(lambda leaf: jax.typeof(leaf).to_tangent_aval(), output)
        held = tuple(jnp.zeros((0,), operand.dtype) if index in unread and operand is not None else operand
                     for index, operand in enumerate(primals))
        return output, linear_map(tangent, transposed, (held, saved), moving, out_aval=typed,
                                  zero_cotangents=zero_cotangents)

    def bounding(*operands):
        return forward(*operands)[0] if primal is None else primal(*operands)

    return contracted("test_an_embedding_lookup_holds_every_order")(
        declared_tangent(kind, bounding, bounded_jvp, symbolic_zeros=True))


def _portable_pullback(portable: Callable, operands, cotangent, live: tuple[int, ...] | None, *, wide: bool,
                       zero_cotangents: bool):
    """`portable`'s pullback at `operands` of its outputs' `cotangent`, the function whose tangent
    `linear_tangent`'s pulled rule takes (a higher order's): the cotangents of the operands' leaves at `live`
    (as the reverse pass's `backward` takes them), every operand's where None; an output no reverse pass
    reached (None, with `zero_cotangents`) pulled back as zeros of its type, from the outputs the pullback's
    own vjp traced. The cotangent is read by those outputs' tree (`flatten_up_to`): a structural None output
    (a meaning's `(x * x, None)`) holds no cotangent, an array output one, None where no pass reached it
    (row 15871). `wide` (a bound launch's `wide_orders`, its cotangents live) sums its routes as the launch's
    first order does (`widening.wide_pullback`), JAX's own VJP else."""
    if not wide or live is None:
        outputs, pull = jax.vjp(portable, *operands)
        whole = pull(_unreached_zeros(cotangent, outputs) if zero_cotangents else cotangent)
        return whole if live is None else tuple(jax.tree.leaves(whole)[index] for index in live)
    count = len(jax.tree.leaves(operands))
    moving, fill = programs.holes(operands, [index in live for index in range(count)])

    def typed(*values):
        return portable(*fill(values))

    return tuple(widening.wide_pullback(typed, moving, cotangent))


def _unreached_zeros(cotangent, outputs):
    """`cotangent` with zeros where no reverse pass reached an output (None), each of its output's full type
    (its sharding and manual axes, `zeros_like` of the output as the portable program traced it), read by the
    outputs' tree (`flatten_up_to`: a structural None holds none)."""
    flat, structure = jax.tree.flatten(outputs)
    arrived = structure.flatten_up_to(cotangent)
    return structure.unflatten([jnp.zeros_like(output) if each is None else each
                                for each, output in zip(arrived, flat, strict=True)])


class Tiling(Protocol):
    """How a value runs on tiles of its operands (`Realization.tile`): `evaluate(function, *tiles)` runs a
    function of whole operands (their logical types) on the tiles given, each value it derives from a
    shape the logical one's; `doubled()` the tiling of those operands followed by their tangents, each
    tangent tiled as its operand is (a meaning's derivative's operands). Hashable: a tiled meaning is
    traced once a tiling."""

    def evaluate(self, function: Callable, *tiles): ...

    def doubled(self) -> Tiling: ...


@dataclasses.dataclass(frozen=True)
class LogicalShape:
    """Operands that share one logical `shape`, each tile any shape (`programs.on_tile`: a parameter
    stating the logical shape the tile's): a row kernel's epilogue on a tile of a row's columns. Traced at
    operands of that shape in the tiles' dtypes, once a function and dtypes."""

    shape: tuple[int, ...]

    def evaluate(self, function: Callable, *tiles):
        program, shapes = _traced_at(function, self.shape, tuple(jnp.dtype(tile.dtype) for tile in tiles))
        made = programs.on_tile(program, program.consts, self.shape, tiles[0].shape, *tiles)
        return jax.tree.unflatten(jax.tree.structure(shapes), made)

    def doubled(self) -> LogicalShape:
        return self


@functools.lru_cache(maxsize=256)
def _traced_at(function: Callable, shape: tuple[int, ...], dtypes: tuple[np.dtype, ...]):
    """`function`'s program and output types at operands of `shape` (`LogicalShape`'s) in `dtypes`."""
    operands = (jax.ShapeDtypeStruct(shape, dtype) for dtype in dtypes)
    return jax.make_jaxpr(function, return_shape=True)(*operands)


@functools.lru_cache(maxsize=256)
def _tiled(meaning: Callable, tiling: Tiling, kind: TangentKind) -> Callable:
    """`meaning` as a kernel's stage runs it on tiles of its operands (`Realization.tile`): evaluated on
    the tiles by `tiling` at its operands' logical types; its tangent the meaning's forward derivative's
    tangent evaluated alike over the operands and their tangents (`Tiling.doubled`), a tiled meaning again
    (`_tangent_of`), so every order is the meaning's, each value derived from a shape the logical one's (a
    row's width, not a padded tile's)."""
    def value(*tiles):
        return tiling.evaluate(meaning, *tiles)

    def tangent(primals, tangents):
        # The value from the primals alone beside the tangent's stage: a tiling whose evaluation a
        # linearization cannot see into (a producer's prologue tile) leaves a
        # primal formed with the tangents unknown to reverse mode.
        return value(*primals), _tiled(_tangent_of(meaning, len(primals)), tiling.doubled(), kind)(
            *primals, *tangents)

    return contracted("test_the_fused_norms_and_products_hold_every_order")(
        declared_tangent(kind, value, tangent))


@functools.lru_cache(maxsize=256)
def _tangent_of(meaning: Callable, count: int) -> Callable:
    """`meaning`'s forward derivative's tangent as a function of its `count` operands and then their
    tangents: one function a meaning and arity, so a tiled meaning's orders share it."""
    def derived(*arrays):
        return jax.jvp(meaning, arrays[:count], arrays[count:])[1]

    return derived
