"""A linear map's batch (`generation.linear_map`'s batch rule): its pullback's lanes mapped as JAX maps its
apply, under the batch's name, each lane's cotangents summed over the mesh to their operands' types before a
shared operand's lanes add (`batched_pullback`); under a name a manual mesh axis in scope also bears, mapped
unnamed, so the map's own sums read the mesh, and run only where that program computes as the named one does
(`_shadowed`, `ShadowedBatchRefused`: rows 14278 and 14342)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Hashable

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters import partial_eval
from jax.core import Tracer, eval_jaxpr
from jax.extend import core as jex_core
from jax.extend.core import jaxprs_in_params

from dew.nn import programs
from dew.nn.sharding import summed_to


def _unmapped(*axes) -> bool:
    """Whether a batch rule's operands' batch axes (trees of axes, None where unbatched) map none of them."""
    return all(axis is None for axis in jax.tree.leaves(axes, is_leaf=lambda axis: axis is None))


def _batch_summed(leaf):
    """A cotangent leaf's batch (its first axis) summed in its own type (`lax.reduce_sum`, as JAX's own
    transpose of a broadcast sums it), whatever x64 scope a pullback runs in: a float64 cotangent an exact
    widening's pullback forms, summed outside x64, is never asked for as float32 first (two of 2^127 an
    infinity; row 14083's review); a `float0` leaf's zeros."""
    if leaf.dtype == jax.dtypes.float0:
        return np.zeros(leaf.shape[1:], jax.dtypes.float0)
    return jax.lax.reduce_sum(leaf, (0,))


class ShadowedBatchRefused(ValueError):
    """A batched linear map's pullback refused under a batch named as a manual mesh axis in scope
    (`_shadowed`): its lanes, mapped unnamed so that the mesh's sums read the mesh, would compute otherwise
    than under the batch's name, as the map's apply runs (row 14278)."""


def batched_pullback(pullback: Callable, types: list, residual_axes, moving_axes, mapped: dict, *,
                     summed_first: bool) -> Callable:
    """A batched linear map's pullback (`linear_map`'s batch rule) of its lane's `pullback`, the moving
    operands' types `types` as the batch holds them, its lanes together (a batch split over a mesh axis,
    `spmd_axis_name`, types each lane without the axis: summed to a lane's type, each device's own lanes were
    summed across the mesh and the accumulator refused them, batch 23's head review), and their batch axes
    (`moving_axes`, None where unbatched): each lane's
    cotangents summed to their operand's type (`sharding.summed_to`) before a shared operand's lanes add, as
    the map's transpose sums an unbatched pullback's, so each lane cancels across devices before the lanes
    sum (a lane's partials `2^127` and `-2^127` read 0, not `inf - inf`). Its lanes mapped under the batch's
    name (`mapped`'s `axis_name`), as JAX maps the map's apply; under a name a manual mesh axis in scope
    holds, mapped unnamed, so the sums to the operand's type the map takes after them read the mesh's axes
    (train 1511's reviews), and run only where that mapping computes as the named one does (`_shadowed`, rows
    14278 and 14342). With `summed_first`, a batch reaching the map through its cotangent alone pulled back
    once, its cotangent summed (`linear_map`)."""
    def lanes(held: Callable, residuals, cotangent, *, named: bool = True, summed: bool = True):
        # The lanes of `held` mapped (`named`: under the batch's name), each lane's cotangents summed to their
        # operands' types (`summed`), then a shared operand's lanes added and a batched one's moved.
        if summed_first and _unmapped(residual_axes, moving_axes):
            return held(residuals, jax.tree.map(_batch_summed, cotangent))
        options = mapped if named else {key: value for key, value in mapped.items() if key != "axis_name"}
        leaves, tree = jax.tree.flatten(jax.vmap(held, in_axes=(residual_axes, 0), **options)(residuals,
                                                                                          cotangent))
        axes = jax.tree.leaves(moving_axes, is_leaf=lambda axis: axis is None)
        if summed:
            leaves = [summed_to(leaf, aval) for leaf, aval in zip(leaves, types, strict=True)]
        return jax.tree.unflatten(tree, [
            _batch_summed(leaf) if axis is None else jnp.moveaxis(leaf, 0, axis)
            for leaf, axis in zip(leaves, axes, strict=True)])

    bare = _Lanes.bare_of(pullback)

    def whole(residuals, cotangent):
        name = mapped.get("axis_name")
        if name not in jax.sharding.get_abstract_mesh().manual_axes:
            return lanes(pullback, residuals, cotangent)
        compared = (functools.partial(lanes, bare, summed=False),
                    functools.partial(lanes, bare, named=False, summed=False))
        return _shadowed(functools.partial(lanes, pullback, named=False), compared, (residuals, cotangent),
                         name)

    return _Lanes(whole, functools.partial(lanes, bare, summed=False))


@dataclasses.dataclass(frozen=True)
class _Lanes:
    """A batched linear map's pullback (`batched_pullback`): `whole`, as the map takes it, its lanes'
    cotangents summed over the mesh to their operands' types; and `bare`, its lanes alone, under every
    level's name, summing over no mesh axis, which an outer batch named as a manual mesh axis compares under
    its name and without it (`_shadowed`): an inner level's own sums over the mesh are the map's, not its
    pullback's reads (an anonymous batch within one named as the mesh, train 1511's third review)."""

    whole: Callable
    bare: Callable

    def __call__(self, residuals, cotangent):
        return self.whole(residuals, cotangent)

    @staticmethod
    def bare_of(pullback: Callable) -> Callable:
        """`pullback`'s lanes alone: a batched one's (`bare`), else the pullback itself."""
        return pullback.bare if isinstance(pullback, _Lanes) else pullback


def _shadowed(unnamed: Callable, compared: tuple[Callable, Callable], operands: tuple, name: Hashable):
    """`unnamed(*operands)`, a batched pullback whose lanes are mapped unnamed where the batch's `name` is a
    manual mesh axis's in scope (`batched_pullback`), traced once and run as traced, where its lanes compute
    as under the name, as the map's apply runs: `compared`, its lanes alone (`_Lanes.bare`, no sum over the
    mesh, the map's own) mapped under the name and unnamed, their programs alike (`_Alike`), every
    high-level operation in them expanded as JAX lowers it (`partial_eval.lower_jaxpr2`: a nested linear
    map's apply, a shard map's within it), and no Pallas kernel in it naming the axis, which Mosaic GPU
    reads as the device's place under either mapping. Refused otherwise
    (`ShadowedBatchRefused`): a pullback that reads the name (`lax.axis_index`, `lax.axis_size`, which folds
    to the lanes' count named and the devices' unnamed, a collective over it) or sums over the mesh's axis of
    that name itself (`sharding.summed_to`), which named reads the lanes (Train 1536's review, row 14342: a
    map scaled by `lax.axis_size` scaled its lanes by 3 forward and 2 in reverse). Where its named trace
    raises (a checked map refusing a lane's sum typed as the mesh's), the refusal is chained to it. Under
    JAX, a vmap named as a mesh axis binds a collective over the name to the lanes and a typing over it
    (`pvary`) to the mesh, so no other mapping holds both."""
    def refused(why: str) -> ShadowedBatchRefused:
        return ShadowedBatchRefused(
            f"a linear map batched under {name!r}, a manual mesh axis's name in scope, pulls back {why}, so "
            "its lanes mapped unnamed (where the map's sums over the mesh read the mesh) compute otherwise "
            "than under the name, as its apply runs (`lanes.batched_pullback`): name the vmap's axis "
            "apart from the mesh's, or sum over the mesh outside the map")

    def lowered(traced):
        return partial_eval.lower_jaxpr2(traced) if traced.is_high else traced

    def kernel_named(jaxpr, within: bool = False) -> str | None:
        for equation in jaxpr.eqns:
            held = equation.params.get("axis_name")
            if within and name in (held if isinstance(held, tuple) else (held,)):
                return equation.primitive.name
            inside = within or equation.primitive in programs.NATIVE_KERNELS
            for inner in jaxprs_in_params(equation.params):
                if (found := kernel_named(inner, inside)) is not None:
                    return found
        return None

    named, apart = compared
    traced, shapes = jax.make_jaxpr(unnamed, return_shape=True)(*operands)
    if (found := kernel_named(lowered(traced).jaxpr)) is not None:
        raise refused(f"through a kernel's {found} over {name!r}, the device's place under either mapping")
    try:
        under_name = jax.make_jaxpr(named)(*operands)
    except Exception as error:
        # The named trace's failure is its read of the name: refused, chained to it.
        raise refused("through a program its lanes under the name cannot run") from error
    if not _Alike().programs(lowered(jax.make_jaxpr(apart)(*operands)), lowered(under_name)):
        raise refused(f"through a program reading {name!r}")
    return jax.tree.unflatten(jax.tree.structure(shapes),
                              eval_jaxpr(traced.jaxpr, traced.consts, *jax.tree.leaves(operands)))


@dataclasses.dataclass
class _Alike:
    """Whether two programs, two traces of one function, compute alike (`_shadowed`): their equations'
    primitives, contexts, wiring (each value's place, bound once, one to one), types and effects; their
    literals and constants one value (`_same_value`); their parameters alike, a nested
    program's read so, a dataclass's fields, and an object no value of which compares (a function: a custom
    derivative's rule, a callback) the same object (Train 1536's review: a key erasing a constant's identity
    accepted a pullback scaling by a captured array chosen by `lax.axis_size`). Two traces whose rules each
    trace makes anew are not alike, a sound refusal."""

    places: dict = dataclasses.field(default_factory=dict)
    images: dict = dataclasses.field(default_factory=dict)

    def programs(self, first, second) -> bool:
        """`first` and `second`, programs (`jax.extend.core.Jaxpr`), alike."""
        return (len(first.consts) == len(second.consts) and len(first.eqns) == len(second.eqns)
                and first.effects == second.effects
                and all(_same_value(a, b) for a, b in zip(first.consts, second.consts, strict=True))
                and self.atoms(first.all_invars, second.all_invars)
                and all(self.equations(a, b) for a, b in zip(first.eqns, second.eqns, strict=True))
                and self.atoms(first.outvars, second.outvars))

    def equations(self, first, second) -> bool:
        params = sorted(key for key in first.params if key != "debug_info")
        # An equation's context (its compute type, its PRNG's partitioning, its mesh: interned, one object
        # alike) is lowered with it: two calls of one primitive in two contexts are two programs.
        return (first.primitive is second.primitive and first.ctx is second.ctx
                and first.effects == second.effects
                and params == sorted(key for key in second.params if key != "debug_info")
                and self.atoms(first.invars, second.invars)
                and all(self.values(first.params[key], second.params[key]) for key in params)
                and self.atoms(first.outvars, second.outvars))

    def atoms(self, first, second) -> bool:
        return len(first) == len(second) and all(map(self.atom, first, second))

    def atom(self, first, second) -> bool:
        if first.aval != second.aval:
            return False
        if isinstance(first, jex_core.Literal) or isinstance(second, jex_core.Literal):
            return (isinstance(first, jex_core.Literal) and isinstance(second, jex_core.Literal)
                    and _same_value(first.val, second.val))
        return (self.places.setdefault(first, second) is second
                and self.images.setdefault(second, first) is first)

    def values(self, first, second) -> bool:
        if type(first) is not type(second):
            return False
        if isinstance(first, jex_core.Jaxpr):
            return self.programs(first, second)
        if isinstance(first, tuple | list):
            return len(first) == len(second) and all(map(self.values, first, second))
        if isinstance(first, dict):
            return (first.keys() == second.keys()
                    and all(self.values(first[key], second[key]) for key in first))
        if dataclasses.is_dataclass(first) and not isinstance(first, type):
            return all(self.values(getattr(first, field.name), getattr(second, field.name))
                       for field in dataclasses.fields(first))
        if isinstance(first, np.ndarray | jax.Array | np.generic):
            return _same_value(first, second)
        if callable(first):
            return first is second
        return first is second or bool(first == second)


def _same_value(first, second) -> bool:
    """Whether two literals or constants hold one value: the same object, or two host values (a Python or
    NumPy one) bit for bit; two distinct device arrays or tracers are taken as two values, their equality
    no host read establishes (one may be another process's, or transfers disallowed)."""
    if first is second:
        return True
    if isinstance(first, Tracer | jax.Array) or isinstance(second, Tracer | jax.Array):
        return False
    first, second = np.asarray(first), np.asarray(second)
    return (first.dtype == second.dtype and first.shape == second.shape
            and first.tobytes() == second.tobytes())
