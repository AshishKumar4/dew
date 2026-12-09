"""Declared derivatives: a function whose derivative is not its value's own.

A surrogate (`surrogate`) evaluates one function and differentiates as a declared rule: a straight-through
rounding, a quantized product differentiated as its float one, an estimate of a gradient no autodiff of
the value gives (node perturbation), or a gradient a learning rule supplies (`Objective.with_gradients`).
Each is a derivative of Dew's choosing, not of the value's, so it is one declaration here, which the seam
registry reads as a surrogate (tests/test_derivative_seams.py) and no rewrite of the program's algebra
replaces with the value's own derivative.

A marked span (`marked`) is a computation carried as one call of its kind (`Kind`), which every transform
keeps a call of that kind, its tangent and cotangent too (docs/design/algebra.md §6.10). The algebra pass
reads its kind (`dew.algebra.program`): a protected span (`Protected`, an error-free transform's) is kept as
it is, a surrogate's bodies (`Surrogate`) and a kernel derivative's glue (`KernelGlue`) are rewritten within
their call, and a derivative written to restructure algebra (`Algebra`) opens into the region around it.

A custom derivative is declared with its kind, which makes its primal and each of its rules one marked call
of that kind within the custom rule:
`declared_derivative` (a reverse-mode rule, as `jax.custom_vjp` takes one) and `declared_tangent` (a tangent
rule, as `jax.custom_jvp` takes one), each of any kind, and `surrogate` (a value and its declared derivative).
Each lane moves its sites onto them (rows 4026 to 4030); then the slop check refuses `jax.custom_vjp` and
`jax.custom_jvp` outside this module.
"""

from __future__ import annotations

import collections
import contextvars
import copy
import dataclasses
import functools
import inspect
import json
import logging
import math
from collections.abc import Callable, Collection, Hashable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import util as jax_util
from jax._src.ad_checkpoint import name_p
from jax.ad_checkpoint import checkpoint_name
from jax.core import ShapedArray, Tracer, eval_context, eval_jaxpr
from jax.custom_derivatives import CustomVJPPrimal, SymbolicZero
from jax.extend import core as jax_core

from dew import _cache
from dew._facts import Held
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
    from dew.algebra.fusion import Recorded

_log = logging.getLogger(__name__)

programs.register_call(marked_call_p)

__all__ = [
    "Realization",
    "Reverse",
    "Statement",
    "StraightThrough",
    "bind",
    "bound_span",
    "contracted",
    "declared_derivative",
    "declared_tangent",
    "formed_together",
    "held_together",
    "live_tangent",
    "marked",
    "straight_through",
    "surrogate",
    "with_gradients_formed",
    "with_gradients_formed_at",
    "with_tangents_formed",
    "with_tangents_formed_at",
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
    registered mixer, tests/test_step_memory_*.py), which a reverse mode forming a parameter gradient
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
    from jax.custom_derivatives import SymbolicZero

    return jax.tree.leaves(tree, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))


def _floating(leaf) -> bool:
    """Whether `leaf` is an array of a floating dtype, which the rule's barrier holds: no symbolic zero (a
    tangent no derivative moves, `jax.custom_jvp`'s `SymbolicZero`), which carries no value to hold."""
    from jax.custom_derivatives import SymbolicZero

    dtype = getattr(leaf, "dtype", None)
    return not isinstance(leaf, SymbolicZero) and dtype is not None and jnp.issubdtype(dtype, jnp.inexact)


def live_tangent(fn: Callable, operands, tangents, output, *, jvp: Callable = jax.jvp):
    """`fn(*operands)`'s tangent along `tangents`, for a tangent rule declared with symbolic zeros: `operands`
    a tree (a call's arguments) and `tangents` its leaves' directions (a tree like it, or its leaves), whose
    `SymbolicZero` leaves hold their operands still (`held_tangent`); with none moving, `output`'s symbolic
    zeros. A bound meaning's tangent (`bind`'s) and a kernel's portable one
    (`dew.nn.kernels.generation.symbolic_tangent`) alike (row 15819)."""
    directions = _leaves(tangents)
    live = [not isinstance(direction, SymbolicZero) for direction in directions]
    moving = [direction for direction, moves in zip(directions, live, strict=True) if moves]
    return held_tangent(fn, operands, live, moving, output, jvp=jvp)


def held_tangent(fn: Callable, operands, live: Sequence[bool], moving, output, *, jvp: Callable = jax.jvp):
    """`fn`'s tangent at `operands` along `moving`, the directions of the leaves `live` masks alone, the
    others held as constants (`programs.holes`): a zero direction would meet an infinite factor (inf * 0, NaN,
    where a bias's own tangent was 1: rows 8757, 6740). With none live, `output`'s symbolic zeros in its
    dtypes (`zero_from_primal`): an instantiated zero met the next infinite factor past the rule (a held
    group of `dew.algebra.scan._portable_pairs`, its pairs zero, through a `sqrt`: 0 * (0.5 / 0), NaN; train
    1484's K-F2). Where some are live, an output of several the directions do not reach keeps its symbolic
    zero beside the others' tangents, as a rule taking each output's tangent apart did (a held group of
    several the meaning computes at once): the tangent traced once, as JAX's own rules state it, and each of
    its outputs no direction reaches through it (`_reached`: one a rule drops, a `stop_gradient`'s, an
    instantiated zero) a symbolic zero. `jvp` is the derivative it takes (an unintercepted one,
    `_cache.unintercepted`, where its caller's interceptions must not reach the meaning)."""
    from jax.custom_derivatives import zero_from_primal

    zeros = zero_from_primal(output, symbolic_zeros=True)
    if not any(live):
        return zeros
    perturbed, fill = programs.holes(operands, live)

    def at(*values):
        return fn(*fill(values))

    if len(jax.tree.leaves(output)) < 2:
        return jvp(at, tuple(perturbed), tuple(moving))[1]
    given = (tuple(perturbed), tuple(moving))
    closed, shape = jax.make_jaxpr(lambda primals, directions: jvp(at, primals, directions)[1],
                                   return_shape=True)(*given)
    return _reaching(closed, shape, jax_core.jaxpr_as_fun(closed)(*jax.tree.leaves(given)), zeros,
                     len(jax.tree.leaves(moving)))


def _reaching(closed, shape, flat: Sequence, zeros, directions: int):
    """`flat`, the outputs of a tangent whose program is `closed` (its outputs' types `shape`, its last
    `directions` inputs its directions), each output that program reaches from none of them (`_reached`) its
    symbolic zero of `zeros`: one a rule drops, a `stop_gradient`'s, an instantiated zero."""
    structure = jax.tree.structure(shape)
    reached = _reached(closed.jaxpr, directions)
    return structure.unflatten([each if reaches else zero for each, reaches, zero
                                in zip(flat, reached, structure.flatten_up_to(zeros), strict=True)])


def _reached(jaxpr: jax_core.Jaxpr, directions: int) -> list[bool]:
    """Whether each output of a tangent's `jaxpr` reads one of its last `directions` inputs (its
    directions) through its equations, each equation reached where any of its operands is: every output,
    where the program anywhere has an effect (an ordered callback a rule saves a direction to and reads it
    back from, operands and results arrays alone) or holds a value no array is (a Ref a rule writes a
    direction into and later reads back by its binder, a token), which values alone do not carry."""
    if jaxpr.effects or any(
            equation.effects or any(programs.computed(atom) and not isinstance(atom.aval, ShapedArray)
                                    for atom in (*equation.invars, *equation.outvars))
            for equation in programs.equations(jaxpr)):
        return [True] * len(jaxpr.outvars)
    seen = set(jaxpr.invars[len(jaxpr.invars) - directions:])
    for equation in jaxpr.eqns:
        if any(programs.computed(atom) and atom in seen for atom in equation.invars):
            seen.update(equation.outvars)
    return [programs.computed(atom) and atom in seen for atom in jaxpr.outvars]


def _launched[Value](meaning: Callable[..., Value], realization: Realization, kind: KernelGlue
                     ) -> Callable[..., Value]:
    """`realization`'s value, a launch of `meaning`, an XLA program whose last operand is a parameter, or a
    tree of them (a projection's kernel and its bias, a norm's weight, an attention's sinks), its every
    derivative XLA's of `meaning` through `generation.linear_tangent`, under the launch's policy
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
    from dew.nn.kernels.generation import linear_tangent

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

    # The launch's value, and its primal where it states one, each a span declared with its statement: the
    # spans a reader replays as the meaning, called as the meaning is. The rule's own spans (its forward's
    # residuals, its pullback, its tangents) are undeclared glue, their calls none of the meaning's.
    value = bound_span(kind, realization.value)
    primal = None if (stated := _primal(realization)) is None else bound_span(kind, stated)

    def saving_nothing(*operands):
        return value(*operands), ()

    forward = saving_nothing if realization.forward is None else realization.forward
    reverse = backward if realization.pulled is None else realization.pulled
    return contracted("test_a_bound_launch_holds_every_order")(linear_tangent(
        forward, reverse, meaning, kind=KernelGlue(), live_cotangents=True,
        zero_cotangents=realization.zero_cotangents, primal=primal, nested=realization.nested,
        unread=realization.unread, live_forward=realization.live_forward, traced=realization.traced,
        wide_orders=True))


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


type Law = StraightThrough | Reverse


@dataclasses.dataclass(frozen=True)
class Statement:
    """What a site's derivatives are, and the contract that holds them: exactly one of `meaning` (its
    derivatives JAX's of the meaning, a value computed otherwise), `derived` (the engine's generated
    tangent, `dew.algebra.tangent_cases`' declaration of that name, or a function of the static arguments
    naming one) or `law` (a stated law replacing the meaning's derivative); `contract` the one test function
    of tests/test_contracts_*.py holding every order of it (tools/lint_derivatives.py reads it here);
    `nondiff_argnums` its static arguments, as `jax.custom_jvp` takes them."""

    contract: str
    meaning: Callable | None = None
    derived: str | Callable[..., str] | None = None
    law: Law | None = None
    nondiff_argnums: tuple[int, ...] = ()

    def __post_init__(self):
        if sum(part is not None for part in (self.meaning, self.derived, self.law)) != 1:
            raise ValueError(f"{self.contract}: a statement states exactly one of a meaning, a derived "
                             "tangent or a law")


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
    at every order, `linear_tangent`'s nested derivative taking no structural selection of them), and its
    `unread` operands (positions no derivative reads), `nested` levels, `primal` value, `live_forward`
    (its forward told the live leaves, `forward(*operands, live=live)`: a leaf no derivative reaches runs its
    kernel statically) and `traced` orders (past the first, its forward and pullback differentiated as
    written), all as `generation.linear_tangent` takes them; `placed` its parameters' placements, a
    PartitionSpec (or None) for each leaf of its last operand in its leaves' order, each gradient its
    backward forms constrained to its own (`dew.nn.sharding.constrained`), so the partitioner reduce-scatters
    it to the parameter's placement rather than summing it whole (row 15877), a launch stating its own
    pullback placing its own; without `launch`, a meaning's own first-order reverse beside its value,
    `pulled` and `forward` as a launch's (a stated reverse: an inverse's transpose, a spread's compensated
    sum), its forward mode and every order above the first the meaning's, its span its realization's kind
    (`Protected` where None), no launch's barriers; `tangent` its forward mode's realization beside a
    meaning's (`_realized`);
    `layout` its operands' layout (`dew.algebra.tangents.tangent`), a rows layout reducing `axes(*static)`
    (every axis where None); `schedule(*tangents)` the operands' tangents as the derivative takes them,
    values unchanged, its reverse mode the dual's (a formation barrier, `with_tangents_formed`);
    `intercepted` whether a model's interception takes its derivative."""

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
    tangent: Callable | None = None
    """How a meaning's tangent computes: `tangent(operands, live, directions)` its value along the directions
    of the leaves at `live` alone (the static operands in their positions), the meaning's own tangent its
    meaning (`_realized`: a bilinear contraction's two terms in one contraction, where summed apart they
    cancelled); None, JAX's of the meaning."""

    def __post_init__(self):
        policy = (self.unread, not self.nested, self.primal, self.live_forward, self.traced, self.placed)
        if not self.launch and any(policy):
            raise ValueError("a launch's policy (unread, nested, primal, live_forward, traced, placed) is a "
                             "launch's")
        if self.launch and self.tangent is not None:
            raise ValueError("a launch's forward mode is its portable's: it realizes no tangent of its own")
        if self.live_forward and (self.nested or self.forward is None):
            raise ValueError("a forward told its live leaves is its own (forward), never nested: a nested "
                             "level's forward, or the value saving nothing, is called without them")
        if self.placed and self.pulled is not None:
            raise ValueError("a launch stating its own pullback (pulled) places its own gradients")
        if self.pulled is None and (self.forward is not None or self.zero_cotangents):
            raise ValueError("a reverse's saved values and dropped outputs are its own pullback's (pulled)")


def bound_kind(statement: Statement, realization: Realization) -> Kind:
    """The kind of the span `bind` binds `realization`'s value in, as its arm binds it, stated once here: a
    launch's `KernelGlue` and a straight-through law's `Surrogate` (its value exact), each its arm's alone; a
    reverse law's its realization's, else `Surrogate`; a meaning's or a derived tangent's its realization's,
    else `Protected`, a tangent's span (`Protected`, `KernelGlue`, `Algebra`). A kind an arm does not bind
    is refused (`ValueError`), never dropped. A protected span that states its operation
    (`Protected.computes`) is declared with `statement`, so a reader that takes the span for that operation
    takes its derivative only where it is this statement's (`dew.algebra.recognize`,
    `dew.nn.activations.LOGISTIC`)."""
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
        _log.debug("a protected span's statics no statement holds: its statement left out: %s", unheld)
        return undeclared
    return dataclasses.replace(kind, statics=held)


def bind(statement: Statement, realization: Realization) -> Callable:
    """The one maker of a custom derivative (docs/design/algebra.md §1.3): `realization`'s value with
    `statement`'s derivatives, every order. A meaning's are JAX's of it (a launch's through its launch
    rule, `_launched`); a derived tangent's the engine's generated form
    (`dew.algebra.tangents.derived_rule`); a straight-through law's its operand's tangent; a reverse law's
    its reverse program, forward mode refused."""
    fixed, law = statement.nondiff_argnums, statement.law
    kind = bound_kind(statement, realization)
    if realization.tangent is not None and statement.meaning is None:
        raise ValueError(f"{statement.contract}: a realized tangent is a meaning's (`Realization.tangent`)")
    if realization.launch and isinstance(law, Reverse):
        raise ValueError(f"{statement.contract}: a launch's reverse mode is its rule's, not a reverse law's")
    if isinstance(law, Reverse):
        return contracted("test_a_declared_derivative_holds_every_order")(declared_derivative(
            kind, realization.value, law.forward, law.backward, nondiff_argnums=fixed,
            symbolic_zeros=law.symbolic_zeros))
    if realization.launch:
        if fixed or statement.meaning is None:
            raise ValueError(f"{statement.contract}: a launch binds a meaning of its operands alone")
        return _launched(statement.meaning, realization, _launch_kind(statement, realization))
    if (pulled := realization.pulled) is not None:
        if fixed or statement.meaning is None:
            raise ValueError(f"{statement.contract}: a stated reverse binds a meaning of its operands alone")
        # Its forward mode its portable's tangent (`generation.linear_tangent`): the meaning's, realized
        # where the realization states how (`_realized`), and transposed through the meaning either way.
        portable = statement.meaning if realization.tangent is None else bind(
            Statement("test_a_bound_meaning_holds_every_order", meaning=statement.meaning),
            Realization(statement.meaning, kind=realization.kind, tangent=realization.tangent,
                        intercepted=realization.intercepted))
        return _stated(portable, realization, pulled, _stated_kind(statement, realization))
    scheduled = realization.schedule or (lambda *tangents: tangents)
    if isinstance(law, StraightThrough):
        return contracted("test_a_surrogate_holds_every_order")(surrogate(
            realization.value, lambda *arguments: scheduled(*arguments[-2])[law.operand],
            nondiff_argnums=fixed))
    if statement.derived is not None:
        from dew.algebra.tangents import derived_rule, numerics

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

        declared = contracted("test_every_derived_tangent_holds_every_order")(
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
        # zeros (`live_tangent`).
        *static, primals, tangents = arguments
        value = bound(*_placed(static, primals, fixed))
        jvp = jax.jvp if realization.intercepted else _cache.unintercepted(jax.jvp)
        if realization.tangent is not None:
            return value, _realized(statement, realization, meaning, realization.tangent, static,
                                   tuple(primals), scheduled(*tangents), value, jvp=jvp)
        return value, live_tangent(lambda *leaves: meaning(*_placed(static, leaves, fixed)), tuple(primals),
                                   scheduled(*tangents), value, jvp=jvp)

    bound = contracted("test_a_bound_meaning_holds_every_order")(
        declared_tangent(_tangent_kind(statement, realization), realization.value, differentiated,
                         nondiff_argnums=fixed, symbolic_zeros=True))
    return bound


def _realized(statement: Statement, realization: Realization, meaning: Callable, realize: Callable,
              static: Sequence, operands: tuple, tangents, output, *, jvp: Callable = jax.jvp):
    """`meaning`'s tangent at `operands` along `tangents` as its realization computes it (`realize`,
    `Realization.tangent`, told the indices `live` of the operands' leaves a tangent reaches, among the
    non-static ones, and their directions alone; `output`'s symbolic zeros where none does, and each output
    the meaning's tangent reaches from no direction its own, as `live_tangent`'s, `_reaching`): bound with
    the meaning's own tangent as its meaning, so every order above it differentiates the meaning, and
    transposed through the meaning (its pullback along those leaves), never the realization's arithmetic
    transposed."""
    from jax.custom_derivatives import SymbolicZero, zero_from_primal

    from dew.nn.kernels.generation import linear_map

    fixed = statement.nondiff_argnums
    directions = _leaves(tangents)
    mask = [not isinstance(direction, SymbolicZero) for direction in directions]
    if not any(mask):
        return zero_from_primal(output, symbolic_zeros=True)
    live = tuple(index for index, moves in enumerate(mask) if moves)
    moving = tuple(direction for direction, moves in zip(directions, mask, strict=True) if moves)

    def at(held):
        """The live leaves of `held` and the meaning of them alone, every other leaf held."""
        perturbed, fill = programs.holes(held, mask)
        return tuple(perturbed), lambda *values: meaning(*_placed(static, fill(values), fixed))

    def tangent_meaning(held, along):
        perturbed, of = at(held)
        return jvp(of, perturbed, tuple(along))[1]

    def realized(held, along):
        return realize(_placed(static, held, fixed), live, along)

    # The pullback taken as the tangent is (a realization of Dew's own arithmetic no model's interception
    # takes, `Realization.intercepted`).
    vjp = jax.vjp if realization.intercepted else _cache.unintercepted(jax.vjp)

    def pulled(held, cotangent):
        perturbed, of = at(held)
        return tuple(vjp(of, *perturbed)[1](cotangent))

    applied = bind(Statement("test_a_bound_meaning_holds_every_order", meaning=tangent_meaning),
                   Realization(realized, kind=realization.kind, intercepted=realization.intercepted))
    tangent = linear_map(applied, pulled, operands, moving)
    if len(jax.tree.leaves(output)) < 2:
        return tangent
    # An output the meaning's tangent reaches from no direction its symbolic zero, as `held_tangent`'s
    # (a realization's instantiated zero met the next infinite factor past the rule: 0 * inf).
    perturbed, of = at(operands)
    closed, shape = jax.make_jaxpr(lambda primals, along: jvp(of, primals, along)[1],
                                   return_shape=True)(perturbed, moving)
    return _reaching(closed, shape, jax.tree.leaves(tangent), zero_from_primal(output, symbolic_zeros=True),
                     len(moving))


def _stated[Value](meaning: Callable[..., Value], realization: Realization, pulled: Callable,
                   kind: TangentKind) -> Callable[..., Value]:
    """`realization`'s value with its own first-order reverse (`pulled`, `Realization.pulled`, reading what
    its `forward` saves, `pulled(saved, operands, cotangent, live)` the cotangents of the `live` leaves), its
    forward mode and every order above the first `meaning`'s, its spans `kind`, through
    `generation.linear_tangent` without a launch's barriers (`bind`'s, a stated reverse). Where no
    derivative is taken its value is the realization's own (`primal`), its forward's saving only a
    derivative's."""
    from dew.nn.kernels.generation import linear_tangent

    def saving_nothing(*operands):
        return realization.value(*operands), ()

    forward = saving_nothing if realization.forward is None else realization.forward
    return contracted("test_a_stated_reverse_holds_every_order")(linear_tangent(
        forward, pulled, meaning, kind=kind, live_cotangents=True,
        zero_cotangents=realization.zero_cotangents,
        primal=None if realization.forward is None else realization.value))


def _placed(static: Sequence, operands: Sequence, fixed: Sequence[int]) -> list:
    """`operands` with the static arguments `static`, in the order of their positions as JAX's custom rule
    passes them, at their positions `fixed` (named in any order), as the bound function takes them."""
    placed = list(operands)
    for index, value in zip(sorted(fixed), static, strict=True):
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
    declared = tuple(nondiff_argnums)
    rule = contracted("test_a_surrogate_holds_every_order")(
        jax.custom_jvp(bound_span(Surrogate(), forward, static=declared), nondiff_argnums=declared))

    def tangent(*arguments):
        *fixed, primals, tangents = arguments
        operands = list(primals)
        for index, value in zip(sorted(declared), fixed, strict=True):
            operands.insert(index, value)
        value = rule(*operands)
        return value, derivative(*fixed, primals, tangents, value)

    rule.defjvp(bound_span(Surrogate(), tangent, static=range(len(declared))), symbolic_zeros=symbolic_zeros)
    return rule


def declared_derivative[Value](kind: Kind, primal: Callable[..., Value], forward: Callable,
                               backward: Callable, *, nondiff_argnums: Sequence[int] = (),
                               symbolic_zeros: bool = False) -> Callable[..., Value]:
    """`primal` with a declared reverse-mode rule (`forward` saving its residuals, `backward` taking them and
    the cotangent, as `jax.custom_vjp.defvjp` takes them, with `symbolic_zeros` as it takes it), each of the
    three one marked call of `kind` (`bound_span`) within the custom rule: a kernel's glue (`KernelGlue`), a
    rule its numerics need as written (`Protected`), a derivative of Dew's choosing (`Surrogate`) or one
    written to restructure algebra (`Algebra`). The rule outermost, a differentiated call traces its forward
    alone, not its primal too, and each part is traced where it runs, so a value of that trace it closes over
    is its own (`marked`). Forward mode refuses it as a bare `jax.custom_vjp` does."""
    fixed = tuple(nondiff_argnums)
    rule = contracted("test_a_declared_derivative_holds_every_order")(
        jax.custom_vjp(bound_span(kind, primal, static=fixed), nondiff_argnums=fixed))
    rule.defvjp(bound_span(kind, forward, static=fixed, saving=True),
                bound_span(kind, backward, static=range(len(fixed))), symbolic_zeros=symbolic_zeros)
    return rule


def declared_tangent[Value](kind: TangentKind, primal: Callable[..., Value], tangent: Callable, *,
                            nondiff_argnums: Sequence[int] = (), symbolic_zeros: bool = False,
                            rule_kind: TangentKind | None = None) -> Callable[..., Value]:
    """`primal` with a declared tangent rule (`tangent(primals, tangents)` returning the primal's value and
    its tangent, as `jax.custom_jvp.defjvp` takes it, which reverse mode transposes; with `symbolic_zeros`,
    an operand no tangent reaches is a `SymbolicZero` there, as `defjvp` gives it), the primal and the rule
    each one marked call of `kind` (`bound_span`) within the custom rule, as `declared_derivative` declares
    its; a surrogate's tangent is `surrogate`'s, whose rule reads the surrogate's own value, so a second
    order meets the rule again (`TangentKind`). A protected kind that states the operation its primal
    computes (`Protected.computes`) states it of the primal alone: the rule's span is protected stating
    nothing, as partial evaluation splits it into pieces that compute no such one operation; the statement
    it is declared with is the binder's to state (`bound_kind`). `rule_kind`, where given, is the rule's own
    kind apart from the primal's: an accurate primal kept `Protected` beside a rule the engine derived
    (`Algebra`, `dew.algebra.tangents.derived`)."""
    fixed = tuple(nondiff_argnums)
    rule = contracted("test_a_declared_derivative_holds_every_order")(
        jax.custom_jvp(bound_span(kind, primal, static=fixed), nondiff_argnums=fixed))
    ruled = rule_kind if rule_kind is not None else Protected() if isinstance(kind, Protected) else kind
    rule.defjvp(bound_span(ruled, tangent, static=range(len(fixed))), symbolic_zeros=symbolic_zeros)
    return rule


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
    residuals is marked so (`marked`)."""
    signature = inspect.signature(function)
    fixed = frozenset(static)

    @functools.wraps(function)
    def call(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        operands = [arg for position, arg in enumerate(bound.args) if position not in fixed]
        # A forward's primal under `symbolic_zeros` (`CustomVJPPrimal`) is its array, its flag bound in.
        leaves, structure = jax.tree.flatten((operands, bound.kwargs),
                                             is_leaf=lambda leaf: isinstance(leaf, CustomVJPPrimal))
        places = tuple(index for index, leaf in enumerate(leaves) if isinstance(_array(leaf), jax.Array))
        if not places:
            return function(*args, **kwargs)
        held = [leaves[index] for index in places]
        statics = tuple((position, arg) for position, arg in enumerate(bound.args) if position in fixed)
        # The span closes over its constants and their places alone, each a value an identity states
        # (`_span_key`), never the call's arrays (row 11003: a closure over the bound arguments, no
        # statement holding it, traced every error-free transform afresh): its layout, of any function.
        layout = functools.partial(
            _bound_span, structure, places,
            tuple(None if index in places else leaf for index, leaf in enumerate(leaves)),
            tuple(leaf.perturbed if isinstance(leaf, CustomVJPPrimal) else None for leaf in held),
            statics, len(bound.args))
        span = functools.partial(layout, function)
        if isinstance(kind, KernelGlue) and kind.declared is not None:
            # A launch's span states its call's layout beside its statement, so a reader calls the meaning
            # as the span calls its own, a call of tuples and keywords too (`KernelGlue.layout`).
            declared = dataclasses.replace(kind, statics=statics, layout=layout)
            return marked(declared, span, saving=saving)(*map(_array, held))
        # A protected span states its call's statics beside its statement, so a reader tracing the
        # statement's meaning places them as the binder does (`Protected.statics`).
        if isinstance(kind, Protected) and kind.declared is not None:
            plain = not bound.kwargs and len(leaves) == len(places) == len(operands) and all(
                leaf is operand for leaf, operand in zip(leaves, operands, strict=True))
            return marked(_called(kind, statics, plain), span, saving=saving)(*map(_array, held))
        return marked(kind, span, saving=saving)(*map(_array, held))
    return call


def _bound_span(structure, places: tuple[int, ...], constants: tuple, perturbed: tuple,
                statics: tuple[tuple[int, object], ...], count: int, function: Callable, *arrays):
    """`bound_span`'s span, and with its leading arguments bound, a declared launch's layout
    (`KernelGlue.layout`): `function` over its arguments, those at `places` of the flattened `(operands,
    keywords)` (`structure`) the span's `arrays` (a forward's primal again `CustomVJPPrimal`, its flag
    `perturbed`), every other leaf its constant, and its first `count` positions those operands with the
    `statics` (each position and value) among them."""
    filled = list(constants)
    for index, array, perturbs in zip(places, arrays, perturbed, strict=True):
        filled[index] = array if perturbs is None else CustomVJPPrimal(array, perturbs)
    operands, named = jax.tree.unflatten(structure, filled)
    fixed, rest = dict(statics), iter(operands)
    return function(*(fixed[position] if position in fixed else next(rest) for position in range(count)),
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

class _HeldSpan(NamedTuple):
    """A marked span's traced program (`_traced_span`): it, its outputs' structure, its known zeros and what
    its trace reported (`fusion.Recorded`)."""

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


def _holdable(closed) -> bool:
    """Whether a marked span's traced program may be held for its next call (`_SPANS`): none that closes over
    the enclosing trace's values (that trace's alone), none with effects (a callback's function is the one
    its first trace made), and none whose constants pass `SPAN_CONSTANTS_HELD` bytes."""
    if closed.effects or any(isinstance(const, Tracer) for const in closed.consts):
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
    from dew.algebra.fusion import recorded

    fresh: dict[str, _HeldSpan] = {}

    def made() -> _HeldSpan | None:
        closed, record = recorded(trace)
        fresh["traced"] = _HeldSpan(closed, returned["structure"], returned["zeros"], record)
        # A program that may not be held is kept as none (`_holdable`), so no later call takes it.
        return fresh["traced"] if _holdable(closed) else None

    entry = _cache.holding(_SPANS.held, key, made, SPANS_HELD)
    # A trace made here is this call's, held or not; a held one taken is its first trace's. One held as none
    # is recorded again as its first was: traced as it is, in this trace's collections, a jitted function
    # within it called before is JAX's held trace, which reports its routes no more (row 12094).
    if (taken := fresh.get("traced") or entry) is None:
        made()
        taken = fresh["traced"]
    taken.record.replay()
    return taken.closed, taken.structure, taken.zeros


def _span_key(kind: Kind, function: Callable, structure, flat: Sequence) -> Hashable | None:
    """What a trace of `function` as a marked span of `kind` over `flat` (its arguments' leaves, of tree
    `structure`) reads: its function as an identity states it (`dew._stated.stated`: its code and every value
    it reads, a module global, a closure's dict or array, by value), its arguments' types as the trace takes
    them (`jax.typeof`: shape, dtype, weak type, sharding, the manual axes they vary over), the context a
    trace reads (`options.held_context`: JAX's traced configuration, its compute_on and XLA metadata among
    it, the meshes, Dew's contexts, the logical axis rules, Dew's environment and the compiles' refused
    launches, the key every held trace of Dew's is kept by) and NumPy's error policy,
    which a host split reads. None for a function no statement holds (a value of the enclosing trace among its
    reads) or within a launch's trace, whose span is traced at every call."""
    from dew._stated import Unestablished, stated
    from dew.nn.kernels import options
    from dew.nn.kernels.templates import report

    if report.launch_tracing() or any(variable.get() is not None for variable in _UNHELD_WHILE):
        # Within a launch's trace (a Mosaic kernel's body): the launch's own, which its held trace holds
        # (`tuning.lowered_once`); keyed here, its pending launch would miss at every launch and pin its
        # frames (row 11002's review, F4). Asked without the launch's digest, whose identity traces the
        # launch's body, this span within it among its steps (a norm's activation glue recursed without end).
        return None
    try:
        statement = json.dumps(stated(function, f"a marked span of {kind!r}"), sort_keys=True)
    except Unestablished as unstated:
        _log.debug("a marked span no statement holds is traced at each call: %s", unstated)
        return None
    return (kind, structure, statement, tuple(jax.typeof(leaf) for leaf in flat), options.held_context(),
            tuple(sorted(np.geterr().items())))


_UNHELD_WHILE: list[contextvars.ContextVar] = []
"""The contexts within which no marked span is held (`unheld_while`)."""


def unheld_while(variable: contextvars.ContextVar) -> contextvars.ContextVar:
    """`variable`, a context a trace reads that no trace's key states (`dew._cache.untraced`), registered so
    that no marked span traced while it holds a value is held or taken from `_SPANS` (`_span_key`): a span
    held there would carry what the context made it trace into every later trace of the same key, the
    context set or not, a span enclosing one that reads it among them, whose key states only its own kind
    (`dew.nn.in_backward`'s plan and gates, row 12980's review)."""
    _UNHELD_WHILE.append(variable)
    return variable


def marked[Result](kind: Kind, function: Callable[..., Result], *,
                   saving: bool = False) -> Callable[..., Result]:
    """`function` as one marked call of `kind` (`marked_call_p`) over its arguments, a tree of arrays: it
    computes what `function` does, and every transform of it keeps a marked call of `kind`. A rule `saving`
    residuals (`declared_derivative`'s forward) returns each output that is one of its operands, a residual
    its backward reads as given, as that operand beside the call (`_forwarded`). An eager call
    (`_evaluating`), which no program records, is `function`'s own: traced, every such call traced a program
    a step's steady state paid each step (a decision task's eager scores, train 586). A traced call takes
    the program a call in the same state traced (`_SPANS`, `_span_key`)."""
    def call(*arguments):
        if _evaluating():
            return function(*arguments)
        flat, structure = jax.tree.flatten(arguments)
        # A tangent rule's known zero (`SymbolicZero`) among its outputs is no value of the span: it is
        # returned beside the span's outputs, in its place.
        returned = {}

        def span(*leaves):
            produced, returned["structure"] = jax.tree.flatten(
                function(*jax.tree.unflatten(structure, leaves)),
                is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))
            returned["zeros"] = {index: leaf for index, leaf in enumerate(produced)
                                 if isinstance(leaf, SymbolicZero)}
            return [leaf for leaf in produced if not isinstance(leaf, SymbolicZero)]

        closed, returned["structure"], returned["zeros"] = _traced_span(
            _span_key(kind, function, structure, flat), lambda: jax.make_jaxpr(span)(*flat), returned)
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
        plan = _forwarded(closed) if saving else None
        if plan is None:
            bound = list(marked_call_p.bind(*flat, call_jaxpr=closed, kind=span_kind))
        else:
            pruned, forwarded = plan
            made = iter(marked_call_p.bind(*flat, call_jaxpr=pruned, kind=span_kind))
            bound = [flat[forwarded[index]] if index in forwarded else next(made)
                     for index in range(len(closed.outvars))]
        # A value the span names at its top level (`checkpoint_name`) is named again as the call's output,
        # which the enclosing remat policy reads: inside the call, no policy sees it.
        names = _named_outputs(closed)
        outputs = iter([checkpoint_name(value, names[index]) if index in names else value
                        for index, value in enumerate(bound)] if names else bound)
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
def _forwarded(closed: jax_core.Jaxpr) -> tuple[jax_core.Jaxpr, dict[int, int]] | None:
    """A saving rule's span (`marked`'s `saving`) without the outputs that are its own operands, and where
    each was (its output's position, its operand's), None where none is: such an output, a residual the rule
    saves as given (a layer's weight its backward reads), is that operand, as a call's output is a value it
    makes, so a scan over layers took it for a step's own and stacked a copy of every layer's where it
    forwards the scanned operand itself (row 14222). Held weakly by the span's program, so a span taken
    again takes the same program and JAX's transforms of it hold theirs; no result holds the program it is
    held by, so a program no held span keeps (`_holdable`) goes with its trace."""
    operands = {var: index for index, var in enumerate(closed.invars)}
    forwarded = {index: operands[var] for index, var in enumerate(closed.outvars)
                 if isinstance(var, jax_core.Var) and var in operands}
    if not forwarded:
        return None
    debug = closed.debug_info._replace(result_paths=None) if closed.debug_info is not None else None
    return closed.replace(outvars=[var for index, var in enumerate(closed.outvars) if index not in forwarded],
                          debug_info=debug), forwarded

def _formed_value(value, parameters):
    return value, parameters


def _formed_tangent(primals: tuple, tangents: tuple) -> tuple:
    return tuple(primals), with_tangents_formed(*tangents)


formed_together = contracted("test_a_module_reading_its_parameters_formed_together_holds_every_order")(
    declared_tangent(Ordered(), _formed_value, _formed_tangent, symbolic_zeros=True))
"""`value` and `parameters` as they are, whose reverse mode returns `value`'s cotangent only with the
`parameters`' cotangents formed (`with_tangents_formed`): identity forward, its reverse mode retaining no
primal. What reads them computes in any way of its own; the layer below, reading `value`'s cotangent, waits
on the parameters' (row 11713: a loop pass's bank cotangent summed over the layers above in one
accumulator, `decoder_stack._scanned_runs`)."""


def forms_together(equation: jax_core.JaxprEqn) -> bool:
    """Whether `equation` is a call `formed_together` binds, its primal a span of its own kind (`Ordered`):
    each operand returned as it is, its cotangent the result's, the tangents ordered alone, so a reader
    follows a value through it as through a call of the identity (`dew.training.narrow`: a weight a stack ties
    at a layer's boundary keeps its one cast past it)."""
    body = programs.called(equation) if programs.own_derivative(equation.primitive) else None
    return body is not None and any(
        inner.primitive is marked_call_p and isinstance(inner.params["kind"], Ordered) for inner in body.eqns)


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
    generated surrogate bodies read it (`dew.algebra.format_cases`)."""
    return tangents[0]


straight_through = bind(Statement("test_a_straight_through_rounding_holds_every_order",
                                  law=StraightThrough(0)), Realization(_rounded_value))
"""`rounded` forward, bit for bit in `x`'s dtype (`_rounded_value`), and `x`'s tangent at every order
(`StraightThrough`): `x + (rounded - x)` would re-round wherever `rounded` lies
far from `x` (a quantizer's clamp in bf16, a compensated value beside its plain form,
`dew.diffusion.schedules.karras`), and turn a -0 into +0. A quantizer's estimator is Dew's choice
(`dew.nn.fake_quant`)."""
