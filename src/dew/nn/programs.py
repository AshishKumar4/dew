"""Reading a traced program (a jaxpr) as the platform it is lowered for runs it.

`dew.nn.flops` counts a program's work as an accelerator runs it, and `dew.interop.sequence_causality`
walks a source's program for what each position reads; each meets the platform choices
(`jax.lax.platform_dependent`) a model's numerics make (`dew.nn.precision`) and the programs an equation
runs within it, and this is where they agree on which branch a platform runs and which bodies XLA sees.
"""

from __future__ import annotations

import contextlib
import enum
import functools
import importlib
import io
import itertools
import math
import pickle
import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from types import ModuleType, NotImplementedType
from typing import NamedTuple, TypeGuard

import jax
import jax.extend.core as jcore
import jax.extend.core.primitives as jax_primitives
import jax.numpy as jnp
import numpy as np
from jax._src import (
    ad_checkpoint as jax_ad_checkpoint,
    config as jax_config,
    core as jax_core,
    dtypes,
    effects as jax_effects,
    flattree,
    mesh as mesh_lib,
    source_info_util,
    util as jax_util,
    xla_metadata as jax_xla_metadata,
)
from jax._src.callback import io_callback_p, pure_callback_p
from jax._src.debugging import debug_callback_p
from jax._src.interpreters import partial_eval
from jax._src.lax import lax as jax_lax_internal
from jax._src.literals import TypedNdArray
from jax._src.pallas.mpmd import mpmd_map_p
from jax._src.pallas.pallas_call import pallas_call_p
from jax.core import ShapedArray, Tracer
from jax.extend.backend import backends

from dew._devices import _lowering_target
from dew.nn.derivative_kinds import Ordered, RowWeights, marked_call_p


def holes[Tree, Leaf](tree: Tree, selected: Callable[[Leaf], bool] | Sequence[bool],
                      is_leaf: Callable[[Leaf], bool] | None = None
                      ) -> tuple[list[Leaf], Callable[[Sequence[Leaf]], Tree]]:
    """The leaves of `tree` (a call's arguments, `(args, kwargs)`) that `selected` keeps, in order, and
    `fill(values)`, `tree` with those leaves replaced by `values` in their order and every other as it is:
    what a trace of a function of some of its arguments (its arrays) binds and what it rebuilds.

    A callable `selected` is a predicate of each leaf. Any other is a mask: one bool per leaf, in JAX's
    flatten order under `is_leaf`, for a choice no leaf alone states (whose paired tangent is live). A
    mask of another length raises `ValueError`."""
    leaves, structure = jax.tree.flatten(tree, is_leaf=is_leaf)
    kept = map(selected, leaves) if callable(selected) else selected
    places = [index for index, keep in zip(range(len(leaves)), kept, strict=True) if keep]

    def fill(values: Sequence[Leaf]) -> Tree:
        filled = list(leaves)
        for index, value in zip(places, values, strict=True):
            filled[index] = value
        return jax.tree.unflatten(structure, filled)

    return [leaves[index] for index in places], fill


def platform_branch(platforms: Sequence[Sequence[str] | None], lowering: str) -> int:
    """The index of the branch of a platform choice that a program lowered for `lowering` runs: of a
    `cond` whose `branches_platforms` name each branch's platforms (None for its default), the first
    whose platforms hold `lowering`, or the default. JAX keeps that branch for each platform it lowers for
    (`_cond_lowering`, jax/_src/lax/control_flow/conditionals.py)."""
    return next(index for index, names in enumerate(platforms) if names is None or lowering in names)


NATIVE_KERNELS = (pallas_call_p, mpmd_map_p)
"""The primitives a Pallas kernel binds: a grid's call (`pallas_call`), and a core map's (`pallas.core_map`,
which a Mosaic GPU kernel, `plgpu.kernel`, runs through), each one custom call where it runs natively
(`pallas_call_lowering`, jax/_src/pallas/triton/pallas_call_registration.py; `_mpmd_map_lowering`,
jax/_src/pallas/mpmd.py)."""


def lowering_platform(device) -> str | None:
    """The platform JAX lowers a program on `device` for, its lowering rules' name: a GPU's `rocm`,
    `oneapi` or `cuda` as its client's platform version names it (`PjRtClient::platform_version`), else
    its architecture (a numeric CUDA capability or ROCm gfx), including on an abstract device without a
    client, else None; any other device's own platform."""
    return _lowering_target(device)[0]


def is_rime_composite(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` is a `stablehlo.composite` lowered by `librime_xla.a` (`rime.*`)."""
    return equation.primitive.name == "composite" and str(equation.params.get("name", "")).startswith("rime.")


def opaque(equation: jcore.JaxprEqn) -> bool:
    """Whether XLA sees nothing of `equation`'s body: a native Pallas kernel's (`NATIVE_KERNELS`), a
    `rime.*` StableHLO composite, or one custom call whose results are its outputs alone. An interpreted
    core map is no native kernel: JAX lowers it through its interpreter (`_mpmd_map_fallback_lowering`),
    so its body is read as XLA runs it."""
    if equation.primitive is mpmd_map_p:
        return not equation.params["interpret"]
    return equation.primitive is pallas_call_p or is_rime_composite(equation)


def bodies(equation: jcore.JaxprEqn) -> list[jcore.Jaxpr]:
    """The programs `equation` runs within it (JAX's own finder, `jax.extend.core.jaxprs_in_params`): a
    call's, a loop's, a branch's or a checkpoint's. A native Pallas kernel runs none XLA sees (`opaque`)."""
    if opaque(equation):
        return []
    return list(jcore.jaxprs_in_params(equation.params))


def with_bodies(params: Mapping, rebuilt: Callable[[jcore.Jaxpr], jcore.Jaxpr]) -> dict:
    """`params` with each program within them (`bodies`' finder's: a parameter that is a program, or a tuple
    holding them, a branch's) replaced by `rebuilt(program)`, every other parameter as it is, and a tuple
    itself where `rebuilt` returns each of its programs as it was: what a program's equation retraced at
    other shapes binds, and what a pass that rewrites bodies keeps where it changes none (a program's
    identity is what JAX shares its lowering by)."""
    def replaced(value):
        if isinstance(value, jcore.Jaxpr):
            return rebuilt(value)
        if isinstance(value, tuple) and any(isinstance(each, jcore.Jaxpr) for each in value):
            made = tuple(rebuilt(each) if isinstance(each, jcore.Jaxpr) else each for each in value)
            return value if all(new is old for new, old in zip(made, value, strict=True)) else made
        return value

    return {key: replaced(value) for key, value in params.items()}


def outer_effects(effects: jax_core.Effects) -> jax_core.Effects:
    """`effects` less those that name one of their jaxpr's inputs (`JaxprInputEffect`), which mean an input
    of the jaxpr that holds them, never of the program around it."""
    return {effect for effect in effects if not isinstance(effect, jax_effects.JaxprInputEffect)}


def with_equations(jaxpr: jcore.Jaxpr, eqns: list[jcore.JaxprEqn], **changes) -> jcore.Jaxpr:
    """`jaxpr` holding `eqns` (and `changes`, `Jaxpr.replace`'s), its effects its own and every equation's
    it now holds: a pass that writes an equation in (a region's call, a kernel's launch: an interpreted
    one's ordered IO) states its effect on the program that runs it, whose lowering threads that effect's
    token (row 12217: a call lowered inside a branch that stated none raised `KeyError: OrderedIOEffect`)."""
    return jaxpr.replace(eqns=eqns, effects=jax_core.join_effects(
        jaxpr.effects, *(outer_effects(equation.effects) for equation in eqns)), **changes)


def with_bodies_of(equation: jcore.JaxprEqn, params: dict) -> jcore.JaxprEqn:
    """`equation` binding `params` (`with_bodies`' rewrite of its bodies), its effects its own and every
    effect its bodies now hold (`with_equations`)."""
    return equation.replace(params=params, effects=jax_core.join_effects(
        equation.effects, *(outer_effects(body.effects) for body in jax_core.jaxprs_in_params(params))))


def equations(jaxpr: jcore.Jaxpr, *, distinct: bool = False) -> Iterator[jcore.JaxprEqn]:
    """Every equation of `jaxpr` and of every program within it, at any depth (`jax.extend.core.subjaxprs`):
    a call's, a loop's, a branch's, a custom derivative's, a kernel's; each program at every equation that
    calls it, or once where `distinct` (a body calling one jitted body twice at each of 12 levels holds it
    4096 times over, once by identity)."""
    yield from _equations(jaxpr, set() if distinct else None)


def _equations(jaxpr: jcore.Jaxpr, seen: set[int] | None) -> Iterator[jcore.JaxprEqn]:
    """`equations`' walk, each program once by its identity where `seen` holds those walked."""
    if seen is not None:
        if id(jaxpr) in seen:
            return
        seen.add(id(jaxpr))
    yield from jaxpr.eqns
    for inner in jcore.subjaxprs(jaxpr):
        yield from _equations(inner, seen)


HOST_CALLS = frozenset({pure_callback_p, io_callback_p, debug_callback_p})
"""JAX's host callback primitives (`jax.pure_callback`'s, `jax.experimental.io_callback`'s,
`jax.debug.callback`'s): each binds a function the backend it runs on lowers, which may hold an array."""


def calls_the_host(jaxpr: jcore.Jaxpr) -> bool:
    """Whether `jaxpr` calls back to the host anywhere within it (`HOST_CALLS`, `equations`), a branch another
    platform takes among them (`jax.lax.platform_dependent`), which a lowering for this one holds none of."""
    return any(equation.primitive in HOST_CALLS for equation in equations(jaxpr))


def computed(value) -> TypeGuard[jcore.Var]:
    """Whether `value` is a program's variable, not a literal it reads."""
    return isinstance(value, jcore.Var) and not isinstance(value, jcore.Literal)


def reached(jaxpr: jcore.Jaxpr, directions: int) -> list[bool]:
    """Whether each output of a tangent's `jaxpr` reads one of its last `directions` inputs (its
    directions) through its equations, each equation reached where any of its operands is: every output,
    where the program anywhere has an effect (an ordered callback a rule saves a direction to and reads it
    back from, operands and results arrays alone) or holds a value no array is (a Ref a rule writes a
    direction into and later reads back by its binder, a token), which values alone do not carry. An output
    it reaches none of is one its rules state a symbolic zero, which a traced `jax.jvp` hands back as an
    array of zeros (`dew.nn.derivatives.held_tangent`, `generation.linear_map`'s tangent)."""
    if jaxpr.effects or any(
            equation.effects or any(computed(atom) and not isinstance(atom.aval, ShapedArray)
                                    for atom in (*equation.invars, *equation.outvars))
            for equation in equations(jaxpr)):
        return [True] * len(jaxpr.outvars)
    seen = set(jaxpr.invars[len(jaxpr.invars) - directions:])
    for equation in jaxpr.eqns:
        if any(computed(atom) and atom in seen for atom in equation.invars):
            seen.update(equation.outvars)
    return [computed(atom) and atom in seen for atom in jaxpr.outvars]


def reached_tangent(tangent: Callable, primals: Sequence, directions: Iterable, zeros):
    """`tangent(primals, directions)` traced once and run, each output no direction reaches through it
    (`reached`) the leaf of `zeros` (a tree like its output) in its place: the caller's symbolic zero, which a
    traced `jax.jvp` hands back as an array of zeros (`dew.nn.derivatives.held_tangent`,
    `generation.linear_map`'s tangent)."""
    found, held = reached_outputs(tangent, primals, directions)
    return jax.tree.map(lambda live, each, zero: each if live else zero, held, found, zeros)


def reached_outputs(function: Callable, primals: Sequence, directions: Iterable):
    """Execute one trace and identify the outputs reached by the directions in its input tree."""
    given = (tuple(primals), tuple(directions))
    closed, shape = jax.make_jaxpr(function, return_shape=True)(*given)
    structure = jax.tree.structure(shape)
    found = jcore.jaxpr_as_fun(closed)(*jax.tree.leaves(given))
    held = reached(closed.jaxpr, len(jax.tree.leaves(given[1])))
    return structure.unflatten(found), structure.unflatten(held)


def shape_of(atom) -> tuple[int, ...]:
    """A program's value's shape, as its abstract value states it (an array's, a kernel's ref's); () where it
    states none (a token's)."""
    return tuple(getattr(atom.aval, "shape", ()))


def ordered_reshape(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` is a reshape reading its operand in its own row-major order (`lax.reshape` with no
    `dimensions`, which would transpose it first): every entry where a flat read of its result finds it, so
    a reader may take the operand for the result laid flat."""
    return equation.primitive is jax.lax.reshape_p and equation.params.get("dimensions") is None


def dtype_of(atom) -> np.dtype | None:
    """A program's value's dtype, as its abstract value states it; None where it states none (a token's)."""
    return getattr(atom.aval, "dtype", None)


class RaggedLayout(enum.Enum):
    """A grouped product's layout as `jax.lax.ragged_dot_general` states it (`ragged_layout`)."""

    ROWS = "rows"
    """Rows grouped and their depth contracted: `[rows, depth]` by `[groups, depth, width]`."""
    ROWS_TRANSPOSED = "rows transposed"
    """The same over matrices held `[groups, width, depth]`."""
    GROUPS = "groups"
    """Each group's rows contracted: `[rows, depth]` by `[rows, width]` into `[groups, depth, width]`, a
    grouped matrix's gradient."""


class DotArithmetic(NamedTuple):
    """What a dot algorithm states of its arithmetic, as JAX lowers it (`dot_arithmetic`): each operand's
    precision in bits, its significand's digits (the implicit one counted) and its largest finite value,
    whether those are TF32's, its accumulation's bits, the primitive products it sums (an X3's three) and
    whether its accumulation may be imprecise."""

    operand_bits: tuple[int, int]
    significands: tuple[int, int]
    largest: tuple[float, float]
    tf32: bool
    accumulation_bits: int
    operations: int
    imprecise: bool

    @property
    def parts(self) -> int:
        """The operand split count stated by this algorithm's primitive products (`_PARTS`); refused for any
        unsupported operation count."""
        parts = _PARTS.get(self.operations)
        if parts is None:
            raise ValueError(f"a dot algorithm of {self.operations} primitive products states no split of "
                             "its operands into parts")
        return parts

    @property
    def digits(self) -> int:
        """The significand digits a product in this algorithm keeps of each operand: the narrower side's
        once per part it splits an operand into (`parts`)."""
        return self.parts * min(self.significands)

# The parts a split dot algorithm takes each operand in, by its primitive products: one product of one
# part; three of two parts' four, the low parts' product dropped (TF32x3, BF16x3); all four of two parts
# (an X4); six of three parts' nine, the three lowest dropped (BF16x6); all nine (BF16x9).
_PARTS = {1: 1, 3: 2, 4: 2, 6: 3, 9: 3}

TRITON_ALGORITHMS = tuple(preset for preset in jax.lax.DotAlgorithmPreset
                          if preset.supported_lhs_types is not None
                          and preset is not jax.lax.DotAlgorithmPreset.F64_F64_F64)
"""The dot algorithms Pallas's Triton lowering runs as named (`_dot_general_lowering`): TF32's one and three
passes and IEEE fp32 as `tt.dot`'s input precisions, each 16-bit one as its operands' own product, and a bf16
split of fp32 operands (X3, X6, X9) as its parts' bf16 products; of those naming their operand types, it
refuses fp64's (the default and the FP8 ones name none)."""

MOSAIC_TPU_ALGORITHMS = {jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3: jax.lax.Precision.HIGH,
                         jax.lax.DotAlgorithmPreset.F32_F32_F32: jax.lax.Precision.HIGHEST}
"""The dot algorithms Pallas's Mosaic TPU lowering runs, each by the precision that names it
(`_dot_general_lowering_rule`: `HIGH` its `contract_precision<bf16x3>`, `HIGHEST` its `<fp32>`); it takes
no algorithm itself, and the default precision names none."""


@functools.cache
def _preset_arithmetic(preset: jax.lax.DotAlgorithmPreset, lhs, rhs) -> DotArithmetic | None:
    """`preset`'s arithmetic over operands of dtypes `lhs` and `rhs`, read from the attribute JAX's own
    conversion lowers it to (`DotAlgorithmPreset._convert_to_hlo_attr`, the one account of a preset's
    precision types, its component counts and its operations); None for the default preset, which names no
    algorithm."""
    from jax.interpreters import mlir

    with mlir.make_ir_context():
        lowered = preset._convert_to_hlo_attr(lhs, rhs)
        return None if lowered is None else algorithm_arithmetic(lowered)


def algorithm_arithmetic(algorithm) -> DotArithmetic:
    """The arithmetic a lowered dot algorithm attribute states (a `stablehlo.DotAlgorithm`, as JAX lowers a
    preset or a `jax.lax.DotAlgorithm`, and as a lowered program's dots carry it): its precision types,
    their component counts and its operations, read where the attribute's context is current."""
    from jax.extend.mlir import ir

    sides = (algorithm.lhs_precision_type, algorithm.rhs_precision_type)
    # Each a float type of the bindings (`ir.FloatType`'s cast holds it to one), whose width is its bits.
    left, right = (ir.FloatType(side).width for side in sides)
    (left_digits, left_largest), (right_digits, right_largest) = map(_format, sides)
    return DotArithmetic(operand_bits=(left, right), significands=(left_digits, right_digits),
                         largest=(left_largest, right_largest),
                         tf32=all(isinstance(side, ir.FloatTF32Type) for side in sides),
                         accumulation_bits=ir.FloatType(algorithm.accumulation_type).width,
                         operations=algorithm.num_primitive_operations,
                         imprecise=algorithm.allow_imprecise_accumulation)


def canonical_precision(precision: jax.lax.PrecisionLike):
    """`precision` as JAX reads it (its own canonicalization: a name, an enum, a pair of them, a dot
    algorithm or a preset), the one place Dew reads it so."""
    from jax._src.lax import lax as lax_internal

    return lax_internal.canonicalize_precision(precision)


def dot_arithmetic(precision: jax.lax.PrecisionLike, lhs_dtype, rhs_dtype) -> DotArithmetic | None:
    """The arithmetic the dot algorithm `precision` names runs a product of operands of those dtypes in, as
    JAX lowers it: a preset's by JAX's own conversion of it (`_preset_arithmetic`), a `jax.lax.DotAlgorithm`'s
    by its fields; None where `precision` names no algorithm (none stated, a `jax.lax.Precision` or a pair of
    them, the default preset), the backend's choice by the operands. The one reading of a preset: the
    algebra's cost prices a product's mode by it (`dew.algebra.cost`) and its rounding bound admits a
    contraction by it (`dew.algebra.terms`), no list of preset names beside JAX's."""
    named = canonical_precision(precision)
    if isinstance(named, jax.lax.DotAlgorithm):
        sides = (named.lhs_precision_type, named.rhs_precision_type)
        return DotArithmetic(operand_bits=(_bits(sides[0]), _bits(sides[1])),
                             significands=(_digits(sides[0]), _digits(sides[1])),
                             largest=(_largest(sides[0]), _largest(sides[1])), tf32=False,
                             accumulation_bits=_bits(named.accumulation_type),
                             operations=named.num_primitive_operations,
                             imprecise=named.allow_imprecise_accumulation)
    if isinstance(named, jax.lax.DotAlgorithmPreset):
        return _preset_arithmetic(named, jnp.dtype(lhs_dtype), jnp.dtype(rhs_dtype))
    return None


def dot_algorithms(dtype) -> tuple[jax.lax.DotAlgorithmPreset, ...]:
    """The dot algorithm presets JAX runs a product of `dtype` operands in as they are stored: those whose
    compute types JAX leaves the operands' own (`get_algorithm_compute_types`, which converts an operand a
    preset does not take) and whose lowering JAX's conversion accepts for them (`dot_arithmetic`: an FP8
    preset names no operand types and refuses any but FP8 ones there). The default preset names no
    algorithm and is none of them."""
    from jax._src.lax import lax as lax_internal

    stored = jnp.dtype(dtype)
    found = []
    for preset in jax.lax.DotAlgorithmPreset:
        left, right, _ = lax_internal.get_algorithm_compute_types(preset, stored, stored, stored)
        if (jnp.dtype(left), jnp.dtype(right)) != (stored, stored):
            continue
        try:
            named = dot_arithmetic(preset, stored, stored) is not None
        except ValueError:  # JAX's own refusal of these operand types for the preset
            continue
        if named:
            found.append(preset)
    return tuple(found)


def own_preset(dtype) -> jax.lax.DotAlgorithmPreset | None:
    """A 16-bit float's own dot algorithm, its products exact and summed once in float32: of the presets
    JAX runs its operands in as they are stored (`dot_algorithms`), the one of one primitive product of its
    own width with float32 sums (BF16_BF16_F32, F16_F16_F32); None for any other dtype. The one statement
    of it, which attention's jax.nn form, a product's precision (`dew.nn.precision`) and the normal form
    read (row 10808)."""
    return _own_preset(jnp.dtype(dtype))


@functools.cache
def _own_preset(dtype: jnp.dtype) -> jax.lax.DotAlgorithmPreset | None:
    """`own_preset` of a dtype."""
    if dtype.itemsize != 2 or not jnp.issubdtype(dtype, jnp.floating):
        return None
    width = _bits(dtype)

    def own(preset: jax.lax.DotAlgorithmPreset) -> bool:
        arithmetic = dot_arithmetic(preset, dtype, dtype)
        return (arithmetic is not None and arithmetic.operand_bits == (width, width)
                and arithmetic.operations == 1 and arithmetic.accumulation_bits == 32
                and not arithmetic.imprecise)

    (found,) = (preset for preset in dot_algorithms(dtype) if own(preset))
    return found


def _bits(dtype) -> int:
    """A dtype's width in bits."""
    return 8 * jnp.dtype(dtype).itemsize


def _digits(dtype) -> int:
    """A float dtype's significand digits, its implicit one counted."""
    return jnp.finfo(dtype).nmant + 1


def _largest(dtype) -> float:
    """A float dtype's largest finite value."""
    return float(jnp.finfo(dtype).max)


def _format(side) -> tuple[int, float]:
    """The significand digits (its implicit one counted) and the largest finite value of a lowered dot
    algorithm's precision type `side`: TF32's ten stored digits and its one over float32's exponents, the
    one such type no dtype lowers to; any other's by the float dtype JAX lowers to it
    (`mlir.dtype_to_ir_type`), no list of types' formats beside the dtypes' own. JAX's float dtypes are read
    from its internal `jax._src.dtypes._float_types`, which a bump of JAX's pin checks."""
    from jax.extend.mlir import ir
    from jax.interpreters import mlir

    if isinstance(side, ir.FloatTF32Type):
        return 11, float(np.ldexp(2 - 2.0 ** -10, jnp.finfo(jnp.float32).maxexp - 1))
    # In the type's own context: a compile's checks read a program's dots outside any of theirs
    # (`compiling.triton_wrong`, a GPU target's compile).
    with side.context:
        for dtype in map(np.dtype, dtypes._float_types):
            if mlir.dtype_to_ir_type(dtype) == side:
                return _digits(dtype), _largest(dtype)
    raise ValueError(f"no float dtype lowers to the dot algorithm's precision type {side}")


def ragged_layout(lhs_rank: int, rhs_rank: int, numbers) -> RaggedLayout | None:
    """Which grouped product a `ragged_dot_general` of operands of those ranks under `numbers` (its
    `RaggedDotDimensionNumbers`) is, its left operand's rows ragged and no batch axes; None for any other.
    The one reading of those dimensions: the algebra's fusion takes a product's form from it
    (`dew.algebra.fusion`)."""
    (contracted, against), batch = (tuple(map(tuple, pair)) for pair in numbers.dot_dimension_numbers)
    grouped = tuple(numbers.rhs_group_dimensions)
    if batch != ((), ()) or lhs_rank != 2 or tuple(numbers.lhs_ragged_dimensions) != (0,):
        return None
    if grouped == (0,) and rhs_rank == 3 and contracted == (1,) and against in ((1,), (2,)):
        return RaggedLayout.ROWS if against == (1,) else RaggedLayout.ROWS_TRANSPOSED
    if grouped == () and rhs_rank == 2 and contracted == (0,) and against == (0,):
        return RaggedLayout.GROUPS
    return None


def read_by(jaxpr: jcore.Jaxpr, sinks: Iterable) -> set[jcore.Var]:
    """The variables of `jaxpr` that `sinks` read, themselves included: each sink's own, and every operand of
    an equation one of whose results is read. A literal among `sinks` reads nothing. Effects are not
    followed: what a value depends on, not what a program must still run (`live`)."""
    read = {value for value in sinks if computed(value)}
    for equation in reversed(jaxpr.eqns):
        if any(var in read for var in equation.outvars):
            read.update(value for value in equation.invars if computed(value))
    return read


def live(equations: Sequence[jcore.JaxprEqn], outvars: Sequence) -> list[jcore.JaxprEqn]:
    """`equations`, in order, without those nothing reads: the ones `outvars` read (`read_by`'s walk) and
    every equation with an effect, kept whatever reads it."""
    wanted = {value for value in outvars if computed(value)}
    kept: list[jcore.JaxprEqn] = []
    for equation in reversed(equations):
        if equation.effects or any(var in wanted for var in equation.outvars):
            kept.append(equation)
            wanted.update(value for value in equation.invars if computed(value))
    return kept[::-1]


LEAST_HELD_ROOTS = 4
"""The most outputs' producers `least_held` tries every order of; past them, their order and its reverse."""


def least_held(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """`jaxpr` without its dead equations (`live`), each equation then placed just before its first reader:
    of its post-orders from its outputs (each order of its outputs' producers, up to `LEAST_HELD_ROOTS` of
    them, else theirs as they lie and reversed; each equation's operands' producers as they lie or reversed),
    the one holding the fewest bytes live at once (`held_bytes`), its own order where none holds fewer. A
    kernel's body is emitted in its program's order, which the register allocator past it largely keeps:
    a pullback's values a forward made early (a sigmoid's `s(1 - s)`, a linearization's residual) held
    across the other output's work raised a GEMM epilogue's live fp32 tiles from six to seven. A program
    with an effect keeps its order whole, its dead equations too."""
    if any(equation.effects for equation in jaxpr.eqns):
        return jaxpr
    kept = live(jaxpr.eqns, jaxpr.outvars)
    producer = {var: equation for equation in kept for var in equation.outvars}
    roots = list({id(producer[var]): producer[var] for var in jaxpr.outvars
                  if computed(var) and var in producer}.values())
    orders = (itertools.permutations(roots) if len(roots) <= LEAST_HELD_ROOTS
              else (roots, roots[::-1]))
    best, least = kept, held_bytes(jaxpr, kept)
    for ordered in orders:
        for reverse in (False, True):
            placed = _post_order(ordered, producer, reverse)
            if (held := held_bytes(jaxpr, placed)) < least:
                best, least = placed, held
    return with_equations(jaxpr, best)


def _post_order(roots: Iterable[jcore.JaxprEqn], producer: Mapping[jcore.Var, jcore.JaxprEqn],
                reverse: bool) -> list[jcore.JaxprEqn]:
    """The equations `roots` read, each after the producers of its operands (`producer`), taken as its
    operands lie or `reverse`d, each once: a depth-first post-order."""
    placed: list[jcore.JaxprEqn] = []
    seen: set[int] = set()
    for root in roots:
        stack = [(root, False)]
        while stack:
            equation, expanded = stack.pop()
            if expanded:
                placed.append(equation)
                continue
            if id(equation) in seen:
                continue
            seen.add(id(equation))
            stack.append((equation, True))
            operands = [producer[value] for value in equation.invars if computed(value) and value in producer]
            # Popped last-in first: the producer read first is pushed last.
            stack.extend((operand, False) for operand in (operands if reverse else operands[::-1]))
    return placed


def _nbytes(var: jcore.Var) -> int:
    """`var`'s bytes, an array's; none for a value of no shape and dtype (a token)."""
    aval = var.aval
    return int(aval.size) * aval.dtype.itemsize if isinstance(aval, ShapedArray) else 0


def held_bytes(jaxpr: jcore.Jaxpr, eqns: Sequence[jcore.JaxprEqn], *, delayed: Collection[jcore.Var] = (),
               weight: Callable[[jcore.Var], int] = _nbytes) -> int:
    """The most bytes of arrays `eqns`, run in order over `jaxpr`'s inputs into its outputs, hold live at
    once: each value from its making (an input or a value it captures, a hook's tile its launch made, from
    the start) to its last reader (an output to the end), an equation's operands and results both held while
    it runs. `delayed`, inputs made where first read (a launch's tile loaded at its first use,
    `on_first_read`): each held from its first reader's equation, counted in that equation's peak; one no
    equation reads held where the outputs are read if it is one of them (returned as it is), else never.
    `weight`, each value's size in place of its bytes (a count of a prologue's tiles, `hooks.held_tiles`)."""
    last: dict[jcore.Var, int] = {}
    first: dict[jcore.Var, int] = {}
    for at, equation in enumerate(eqns):
        for value in equation.invars:
            if computed(value):
                last[value] = at
                first.setdefault(value, at)
    last.update((value, len(eqns)) for value in jaxpr.outvars if computed(value))
    late = frozenset(delayed)
    held = {var: weight(var) for var in (*jaxpr.constvars, *jaxpr.invars) if var in last and var not in late}
    peak = sum(held.values())
    for at, equation in enumerate(eqns):
        held.update((value, weight(value)) for value in equation.invars
                    if computed(value) and value in late and first[value] == at)
        made = {var: weight(var) for var in equation.outvars if var in last}
        peak = max(peak, sum(held.values()) + sum(made.values()))
        for value in equation.invars:
            if computed(value) and last.get(value) == at:
                held.pop(value, None)
        held.update(made)
    # A delayed input returned as it is, read by no equation: loaded where the outputs are read, beside them.
    returned = {var for var in jaxpr.outvars if computed(var) and var in late and var not in first}
    return max(peak, sum(held.values()) + sum(map(weight, returned)))


def flattened(jaxpr: jcore.Jaxpr, opened: Callable | None = None
              ) -> tuple[jcore.Jaxpr, tuple[tuple[int, ...], ...], tuple]:
    """`jaxpr` with each call `opened` opens run in its caller, its calls' too, each value of a body its own
    (`inlined`: one helper called twice two producers, not one), each equation's frames (the opened calls it
    was within, by number, outermost first) and each frame's tag. `opened(equation)` gives the body an
    equation runs as, its constants, the operands it reads and its frame's tag, None for a leaf; where None,
    every call (`called`), as XLA runs it and a kernel's body reads it (`fused_gemm._inlined`), whose work a
    reader counts across what the calls held apart (a product added outside the call that made it, one
    multiply-add). `templates.layers.flattened` opens its own."""
    opening = _called_opening if opened is None else opened
    equations: list[jcore.JaxprEqn] = []
    within: list[tuple[int, ...]] = []
    tags: list = []
    # Each opened call's results by what made them, one map for every level: inlined, every value is its own.
    renamed: dict[jcore.Var, jcore.Var | jcore.Literal] = {}

    def value(atom):
        while isinstance(atom, jcore.Var) and atom in renamed:
            atom = renamed[atom]
        return atom

    def walk(body: Sequence[jcore.JaxprEqn], frames: tuple[int, ...]) -> None:
        for equation in body:
            equation = equation.replace(invars=[value(atom) for atom in equation.invars])
            if (opens := opening(equation)) is None:
                equations.append(equation)
                within.append(frames)
                continue
            inner, consts, operands, tag = opens
            tags.append(tag)
            made, returned = inlined(inner, operands, consts)
            walk(made, (*frames, len(tags) - 1))
            renamed.update(zip(equation.outvars, returned, strict=True))

    walk(jaxpr.eqns, ())
    flat = jaxpr.replace(eqns=equations, outvars=[value(atom) for atom in jaxpr.outvars])
    return flat, tuple(within), tuple(tags)


def _called_opening(equation: jcore.JaxprEqn) -> tuple | None:
    """`flattened`'s default opening: every call (`called`), its program's constants its own, no tag."""
    inner = called(equation)
    return None if inner is None else (inner, tuple(inner.consts), list(equation.invars), None)


def inlined(body: jcore.Jaxpr, operands: Sequence[jcore.Var | jcore.Literal],
            consts: Sequence = ()) -> tuple[list[jcore.JaxprEqn], list[jcore.Var | jcore.Literal]]:
    """`body`'s equations, each value its own fresh variable, read over `operands` and its constants over
    `consts`, and its results: a program run in its caller as one of its own, as one body traced once may
    be run more than once. A constant is the caller's variable or literal where `consts` gives one (a
    constant the caller holds among its own, `dew.algebra.program`'s span opened), else a literal of the
    value given (a program compiled whole)."""
    local: dict[jcore.Var, jcore.Var | jcore.Literal] = dict(zip(body.invars, operands, strict=True))
    for var, value in zip(body.constvars, consts, strict=True):
        local[var] = value if isinstance(value, jcore.Var | jcore.Literal) else jcore.Literal(value, var.aval)

    def read(value):
        return local.get(value, value) if computed(value) else value

    equations = []
    for equation in body.eqns:
        fresh = [out if isinstance(out, jcore.DropVar) else jcore.Var(out.aval) for out in equation.outvars]
        equations.append(equation.replace(invars=[read(value) for value in equation.invars], outvars=fresh))
        local.update(zip(equation.outvars, fresh, strict=True))
    return equations, [read(value) for value in body.outvars]


def pickled(program: jcore.Jaxpr) -> bytes:
    """`program`, a closed jaxpr, as a pickle carries it to another process (a lowering worker's,
    `dew.nn.kernels.templates.lowering_workers`), which `unpickled` reads back: each variable one object
    however often the program reads it, each equation's primitive by the module attribute binding it, its
    parameters, literals and constants as a pickle carries them, its nested programs alike, its equations'
    names and contexts kept and their tracebacks left behind (no pickle carries one). A program of effects or
    of a primitive no module of JAX's or Dew's binds raises `pickle.PicklingError`, and one of a part no
    pickle carries (a custom derivative's rule, a function of the process that traced it) what pickling that
    part raises, as a closure's does."""
    held = io.BytesIO()
    _ProgramPickler(held, protocol=pickle.HIGHEST_PROTOCOL).dump(program)
    return held.getvalue()


def unpickled(carried: bytes) -> jcore.Jaxpr:
    """The program `pickled` carried, its primitives the ones this process's modules bind."""
    return pickle.loads(carried)


def _program_part(part) -> tuple | NotImplementedType:
    """`part` of a program as `pickled` carries it: by what rebuilds it, NotImplemented for any other value,
    which pickle takes as it is."""
    if isinstance(part, jcore.Jaxpr):
        if part.effects:
            raise pickle.PicklingError(f"a program of effects is carried by no pickle: {part.effects}")
        return _rebuilt_program, (part.constvars, part.invars, part.outvars, part.eqns, part.consts,
                                  part.debug_info.resolve_result_paths(), part.is_high)
    if isinstance(part, jcore.JaxprEqn):
        return jax_core.new_jaxpr_eqn, (
            part.invars, part.outvars, part.primitive, part.params, part.effects,
            source_info_util.SourceInfo(None, part.source_info.name_stack), part.ctx)
    if isinstance(part, jcore.DropVar):
        return jcore.DropVar, (part.aval,)
    if isinstance(part, jcore.Var):
        return jcore.Var, (part.aval,)
    if isinstance(part, jcore.Literal):
        return jcore.Literal, (part.val, part.aval)
    if isinstance(part, TypedNdArray):
        # A literal's value by its array and its weak type (`_typed_array`), as JAX's own pickle means to
        # carry it: its reduce passes the weak type where its constructor takes a type, so the value came
        # back typed `True`. Its type's mesh is the tracing context's (a manual map's), which the process
        # reading it states: a worker's kernel bound the parent's manual mesh beside its own automatic one.
        return _typed_array, (np.asarray(part), part.aval.weak_type)
    if isinstance(part, jcore.Primitive):
        return _bound_primitive, (part.name, *_primitive_place(part))
    return NotImplemented


class _ProgramPickler(pickle.Pickler):
    """`pickled`'s pickler: a program's parts by what rebuilds them (`_program_part`), every other value as
    pickle takes it."""

    reducer_override = staticmethod(_program_part)


def _typed_array(array: np.ndarray, weak_type: bool) -> TypedNdArray:
    """A literal's value `pickled` carried: `array`, weakly typed where `weak_type`, of no mesh."""
    return TypedNdArray(array, ShapedArray(array.shape, array.dtype, weak_type=weak_type))


def _rebuilt_program(constvars: list, invars: list, outvars: list, eqns: list, consts: list,
                     debug_info: jcore.DebugInfo, is_high: bool) -> jcore.Jaxpr:
    """A program `pickled` carried, of no effects."""
    return jax_core.Jaxpr(constvars, invars, outvars, eqns, jax_core.no_effects, debug_info, is_high,
                          consts=consts)


_PRIMITIVE_PACKAGES = frozenset({"jax", "jaxlib", "dew"})
"""The packages whose modules bind the primitives a carried program names (`_primitive_place`)."""


@functools.cache
def _primitive_places() -> dict[int, tuple[str, str, jcore.Primitive]]:
    """Each primitive a module of `_PRIMITIVE_PACKAGES` this process imported binds, by its identity: the
    module and attribute binding it, and itself (so no freed primitive lends its identity)."""
    places: dict[int, tuple[str, str, jcore.Primitive]] = {}
    for name, module in list(sys.modules.items()):
        if module is None or name.partition(".")[0] not in _PRIMITIVE_PACKAGES:
            continue
        for attribute, value in list(vars(module).items()):
            if isinstance(value, jcore.Primitive):
                places.setdefault(id(value), (name, attribute, value))
    return places


def _primitive_place(primitive: jcore.Primitive) -> tuple[str, str]:
    """The module and attribute binding `primitive` (`_primitive_places`, read again once where a module
    imported since binds it); `pickle.PicklingError` where none does."""
    held = _primitive_places().get(id(primitive))
    if held is None or held[2] is not primitive:
        _primitive_places.cache_clear()
        held = _primitive_places().get(id(primitive))
    if held is not None and held[2] is primitive:
        return held[0], held[1]
    raise pickle.PicklingError(f"no module of {sorted(_PRIMITIVE_PACKAGES)} binds the primitive "
                               f"{primitive.name}")


def _bound_primitive(name: str, module: str, attribute: str) -> jcore.Primitive:
    """The primitive `module.attribute` binds, which a carried program names `name`."""
    primitive = getattr(importlib.import_module(module), attribute)
    if not isinstance(primitive, jcore.Primitive) or primitive.name != name:
        raise pickle.UnpicklingError(f"{module}.{attribute} binds no primitive {name}")
    return primitive


_LAX = jax.lax
_EXTENDED = jax_primitives
_XLA_METADATA = jax_xla_metadata
_AD_CHECKPOINT = jax_ad_checkpoint
_LAX_INTERNAL = jax_lax_internal

_KINDS: dict[str, tuple[tuple[ModuleType, tuple[str, ...]], ...]] = {
    # A call JAX lowers to its program in the caller (`called`): a `jit`'s, an evaluated jaxpr's, a
    # checkpoint's, a custom derivative's primal and a custom batching rule's.
    "call": ((_EXTENDED, ("jit_p", "call_p", "remat_p", "custom_jvp_call_p", "custom_vjp_call_p",
                          "custom_vmap_p")),),
    # A call that does nothing but its program (`purely_called`): a `jit`'s and an evaluated jaxpr's.
    "pure call": ((_EXTENDED, ("jit_p", "call_p")),),
    "entrywise": (
        (_LAX, ("abs_p", "acos_p", "acosh_p", "add_p", "and_p", "asin_p", "asinh_p", "atan2_p", "atan_p",
                "atanh_p", "bessel_i0e_p", "bessel_i1e_p", "cbrt_p", "ceil_p", "clamp_p", "clz_p",
                "complex_p",
                "conj_p", "convert_element_type_p", "copy_p", "cos_p", "cosh_p", "digamma_p", "div_p", "eq_p",
                "eq_to_p", "erf_inv_p", "erf_p", "erfc_p", "exp2_p", "exp_p", "expm1_p", "floor_p",
                "ge_p",
                "gt_p", "igamma_grad_a_p", "igamma_p", "igammac_p", "imag_p", "integer_pow_p", "is_finite_p",
                "le_p", "le_to_p", "lgamma_p", "log1p_p", "log2_p", "log_p", "logistic_p", "lt_p", "lt_to_p",
                "max_p", "min_p", "mul_p", "mulhi_p", "ne_p", "neg_p", "nextafter_p", "not_p",
                "one_minus_square_p", "or_p", "polygamma_p", "population_count_p", "pow_p", "real_p",
                "reduce_precision_p", "regularized_incomplete_beta_p", "rem_p", "round_p", "rsqrt_p",
                "select_n_p", "shift_left_p", "shift_right_arithmetic_p", "shift_right_logical_p", "sign_p",
                "sin_p", "sinh_p", "sqrt_p", "square_p", "stop_gradient_p", "sub_p", "tan_p", "tanh_p",
                "xor_p", "zeta_p")),
        # The sum a derivative adds its terms with, and the counter-based hash a key's bits are drawn by.
        (_EXTENDED, ("add_jaxvals_p", "threefry2x32_p"))),
    # Mapped over positions but not entrywise over a value's: a key's operations (a key's data extends its
    # shape), a bitcast between widths, a polynomial over its coefficients, a staged value.
    "positionwise": (
        (_LAX, ("bitcast_convert_type_p", "polynomial_p", "stage_p")),
        (_EXTENDED, ("random_bits_p", "random_clone_p", "random_fold_in_p", "random_gamma_p", "random_seed_p",
                     "random_split_p", "random_unwrap_p", "random_wrap_p")),
        # The identity `jax.experimental.xla_metadata.set_xla_metadata` tags a value with, which JAX
        # defines in its private module alone and batches as a vectorized operation (train 1368's review),
        # and the one `jax.ad_checkpoint.checkpoint_name` names a value by for a remat policy, likewise.
        (_XLA_METADATA, ("xla_metadata_value_p",)), (_AD_CHECKPOINT, ("name_p",))),
    "rearranges": ((_LAX, ("broadcast_in_dim_p", "concatenate_p", "copy_p", "dynamic_slice_p",
                           "dynamic_update_slice_p", "gather_p", "optimization_barrier_p", "pad_p",
                           "reshape_p", "rev_p", "select_n_p", "slice_p", "sort_p", "split_p", "squeeze_p",
                           "stack_p", "transpose_p", "unstack_p")),),
    "reduction": ((_LAX, ("argmax_p", "argmin_p", "reduce_and_p", "reduce_max_p", "reduce_min_p",
                          "reduce_or_p", "reduce_prod_p", "reduce_sum_p", "reduce_xor_p")),),
    "cumulative": ((_LAX, ("cumlogsumexp_p", "cummax_p", "cummin_p", "cumprod_p", "cumsum_p")),),
    "scatter": ((_LAX, ("scatter_add_p", "scatter_max_p", "scatter_min_p", "scatter_mul_p", "scatter_p",
                        "scatter_sub_p")),),
    # A value made from no operand: a counting sequence, a device's place along a mesh axis, an ordering
    # token, the index of the platform a program is lowered for (`platform_dependent`'s choice), and an
    # unwritten buffer, which JAX defines in its private module alone.
    "generated": ((_LAX, ("axis_index_p", "create_token_p", "iota_p")), (_EXTENDED, ("platform_index_p",)),
                  (_LAX_INTERNAL, ("empty_p",))),
}
"""Each kind of operation the analyses of a program read, by the JAX primitives of it, named where JAX's
public modules export them (`jax.lax`, `jax.extend.core.primitives`), or where JAX defines one it exports
nowhere (`set_xla_metadata`'s tag, `jax._src.xla_metadata`), each module imported statically: the one
statement of what each of JAX's operations is, which no attribute of JAX's own `Primitive` states. A name a
release does not define is none of its primitives (`_kind`). A primitive of Dew's own is added where it is
defined (`register_entrywise`, `register_positionwise`, `register_call`); one of another library's or a
user's is no kind, whatever its name."""

_OWN: dict[str, set[jcore.Primitive]] = {"call": set(), "entrywise": set(), "positionwise": set()}
"""Dew's own primitives of a kind (`register_entrywise`, `register_positionwise`, `register_call`), stated
where each is defined."""


@functools.cache
def _kind(kind: str) -> frozenset[jcore.Primitive]:
    """JAX's primitives of `kind` (`_KINDS`) this release exports, read off each module's own namespace."""
    return frozenset(primitive for module, names in _KINDS[kind] for name in names
                     if isinstance(primitive := vars(module).get(name), jcore.Primitive))


def _is(kind: str, primitive: jcore.Primitive) -> bool:
    return primitive in _kind(kind) or primitive in _OWN.get(kind, ())


def register_entrywise(primitive: jcore.Primitive) -> jcore.Primitive:
    """State `primitive`, one of Dew's own, entrywise (`entrywise`) where it is defined; returns it."""
    _OWN["entrywise"].add(primitive)
    return primitive


def register_positionwise(primitive: jcore.Primitive) -> jcore.Primitive:
    """State `primitive`, one of Dew's own, positionwise (`positionwise`: JAX batches it by leaving the
    mapped axis where it found it, `batching.defvectorized`) where it is defined; returns it."""
    _OWN["positionwise"].add(primitive)
    return primitive


def register_call(primitive: jcore.Primitive) -> jcore.Primitive:
    """State `primitive`, one of Dew's own, a call JAX lowers to its program in the caller (`called`), and
    none that does nothing but its program (`purely_called`), where it is defined; returns it."""
    _OWN["call"].add(primitive)
    return primitive


def is_inlined_call(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` is a call JAX lowers to its program in the caller (`called`)."""
    return _is("call", primitive)


def is_transparent_call(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` is a call that does nothing but its program (`purely_called`)."""
    return _is("pure call", primitive)


def called(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """The program `equation` runs on its operands one for one, returning its results, else None: every
    reader of a call through its program reads it here (`dew.training.transaction.gradients_read`, the
    kernel split's `_inlined`, the float64 terms, the algebra's normal forms). A call is a primitive JAX
    lowers to its program in the caller (`is_inlined_call`): a `jit`'s, which XLA's `CallInliner` inlines
    (`_pjit_lowering`, jax/_src/pjit.py; `GpuCompiler::RunPreSPMDPartitionerPasses`,
    xla/service/gpu/gpu_compiler.cc), an evaluated jaxpr's, a checkpoint's (`_remat_lowering`,
    jax/_src/ad_checkpoint.py), a custom derivative's primal (`_custom_jvp_vjp_call_lowering`,
    jax/_src/custom_derivatives.py), a custom batching rule's (`custom_vmap_p`'s lowering,
    jax/_src/custom_batching.py) and a marked span
    (`dew.nn.derivative_kinds.marked_call_p`). XLA sees no call: a result that is the program's own parameter
    is its operand's buffer, and one that is a cheap value of another is recomputed where it is read, as it
    would be without the call. Its constants are its own (`consts`); a custom rule's leading constants
    (`num_consts`) are among the operands its program reads, one for one. A loop's body runs as many times as
    it steps and a branch's only where it is taken, so neither is a call."""
    body = _program(equation.primitive, equation.params)
    if body is not None and (len(body.invars), len(body.outvars)) == (
            len(equation.invars), len(equation.outvars)):
        return body
    return None


def _program(primitive: jcore.Primitive, params: Mapping) -> jcore.Jaxpr | None:
    """The one program a call's primitive (`is_inlined_call`) holds in `params`, None for any other
    primitive."""
    if not is_inlined_call(primitive):
        return None
    found = list(jcore.jaxprs_in_params(params))
    return found[0] if len(found) == 1 else None


def purely_called(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """The program `equation` runs (`called`) where its call does nothing else, else None: what a reader that
    runs a call in its caller reads (staging's `flattened`, a template layout's `_call`, torchax's evaluator).
    The pure calls are a `jit`'s and an evaluated jaxpr's (`is_transparent_call`; an optax helper's `jit`
    over a whole tree, `jnp.einsum`'s). A checkpoint's, a custom
    derivative's and a custom batching rule's call do more than their program, a rule of their own, and a
    marked span is a boundary the algebra pass reads (`dew.nn.derivatives.marked`: a protected span's inside
    no rule touches), so each keeps its rule only as a call."""
    return called(equation) if is_transparent_call(equation.primitive) else None


UNROUNDED: dict[jcore.Primitive, Callable] = {}
"""Each primitive whose implementation rounds to a format of its own whatever its operands' dtype, to the
operation it rounds: a function of its operands that computes at their width. JAX's own primitives compute at
the dtype they are given, so none is here; one of Dew's that fixes a format states its operation where it is
defined, as it states its derivative there (`dew.nn.division_primitive.correctly_rounded_divide_p`: the
quotient). What evaluates a traced program wider than it was traced reads this in place of the primitive (a
float64 replay, the rounding model's tapped run): bound on wider operands, the primitive itself would still
round to its format."""


def own_derivative(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` is a call whose derivative is a rule of its own (`jax.custom_jvp`'s,
    `jax.custom_vjp`'s): its cotangents and tangents are the rule's, not its program's."""
    return primitive in (jcore.primitives.custom_jvp_call_p, jcore.primitives.custom_vjp_call_p)


MOVES = frozenset({"name", "sharding_constraint", "mesh_cast", "reshard", "device_put", "pvary"})
"""The primitives, beside the rearrangements (`_KINDS`' "rearranges", a sort apart), that hand their operand
on as it is: a name a checkpoint saves it by, a placement."""


def narrow_reads(jaxpr: jcore.Jaxpr, invars: Sequence[jcore.Var], *,
                 taken: Callable[[jcore.JaxprEqn], bool] | None = None) -> list[np.dtype | None]:
    """For each of `invars`, the one float dtype narrower than its own that every read of it converts it to
    before it computes with it, so a copy of it rounded to that dtype reads alike bit for bit (a gathered
    block's matrix, `dew.nn.backbones.looping`): `narrowed_reads`' `dtype`."""
    return [narrowed.dtype for narrowed in narrowed_reads(jaxpr, invars, taken=taken)]


class NarrowRead(NamedTuple):
    """How a program reads one of its values (`narrowed_reads`)."""

    dtype: np.dtype | None
    """The one float dtype narrower than its own that every read converts it to before it computes with it,
    so a copy rounded to that dtype reads alike bit for bit (a trainer's compute copies,
    `dew.training.narrow`); where `taken` is given, the one dtype the conversions it takes convert it to,
    whatever its other reads. None where a read computes with it as it is, converts it to another dtype or
    returns it, or nothing reads it; with `taken`, where it takes none or they convert to two."""
    once: bool
    """Whether each of its elements is read once, through a conversion to a narrower float dtype (`taken`'s,
    where given): that one read's cotangent, in the narrower dtype, is the whole of its derivative, no sum of
    several (`dew.training.narrow`, a gradient taken at a compute copy). A branch's reads are the most one
    branch makes (one runs), a scan's input each iteration's own slice (a layer of a stack), its constant
    each of its iterations'; a loop's carry or stacked output, a while loop's operand, the program's own
    result and any other read are no one narrowing read, nor two reads of one value."""


class _Walked(NamedTuple):
    """One walk's account of a value's reads in a program (`narrowed_reads`)."""

    found: frozenset
    """The narrower dtypes its reads convert it to, None for any other read, `_Returned(k)` where the
    program returns it as its `k`th result (its caller's)."""
    counted: _Reads | None
    """How often it is read through a narrowing conversion and the results it is returned as, None where a
    read is no one narrowing read."""


def narrowed_reads(jaxpr: jcore.Jaxpr, invars: Sequence[jcore.Var], *,
                   taken: Callable[[jcore.JaxprEqn], bool] | None = None) -> list[NarrowRead]:
    """For each of `invars`, how `jaxpr` reads it (`NarrowRead`): the dtype every read narrows it to and
    whether it is read once, through that narrowing, from one walk of its reads (row 16980: two walks of
    one read graph). Its reads are followed through what moves its elements unchanged (a rearrangement, a
    placement, a name: `MOVES`) and into the programs `jaxpr` runs: a call's, a loop's constants and inputs,
    a branch's operands, a per-shard map's, and out of what a call, a branch or a map returns into what
    reads its result. A custom derivative's operand is read as its primal reads it (`called`): its rule
    differentiates what its primal computes, so handed the rounded copy its primal reads it differentiates
    that (a Dew product's declared tangent). Each program's reads are indexed once and each value's
    followed once, however many inputs reach it (an unrolled block's layers)."""
    @functools.cache
    def walk(body: jcore.Jaxpr, var: jcore.Var) -> _Walked:
        found: set = set()
        total, returned, counted = 0, frozenset(), True
        for equation, positions in readers(body).get(var, ()):
            if equation is None:
                held = [index for index, out in enumerate(body.outvars) if out is var]
                found |= {_Returned(index) for index in held}
                returned |= frozenset(held)
                continue
            if equation.primitive is jax.lax.convert_element_type_p:
                wide, narrow = dtype_of(var), np.dtype(equation.params["new_dtype"])
                if narrow == wide:
                    within = walk(body, equation.outvars[0])
                    found |= within.found
                    part = within.counted
                elif wide is not None and narrower(narrow, wide) and (taken is None or taken(equation)):
                    found.add(narrow)
                    part = _Reads(1, frozenset())
                else:
                    found.add(None)
                    part = None
            elif (_is("rearranges", equation.primitive) and equation.primitive is not jax.lax.sort_p) or (
                    equation.primitive.name in MOVES):
                moved = ([equation.outvars[index] for index in positions]
                         if len(equation.outvars) == len(equation.invars) else equation.outvars)
                within = [walk(body, out) for out in moved]
                found = found.union(*(each.found for each in within))
                part = _joined([each.counted for each in within])
            elif (inner := _within(equation, positions)) is None:
                found.add(None)
                part = None
            else:
                # A call's, a branch's or a per-shard map's result is its equation's own, which the program
                # reads on; a loop's is its carry or its stacked output, read whole, but a carry it holds
                # as given (`invariant`), which it returns unchanged.
                looping = equation.primitive in (jax.lax.scan_p, jax.lax.while_p)
                within = [walk(program, value) for program, value in inner]
                for each in within:
                    for read in each.found:
                        if not isinstance(read, _Returned):
                            found.add(read)
                        elif looping and not invariant(equation, read.result):
                            found.add(None)
                        else:
                            found |= walk(body, equation.outvars[read.result]).found
                part = _read_within(equation, positions, [each.counted for each in within])
                if part is not None:
                    # What the programs return of it their equation's own results, which this one reads on.
                    part = _joined([_Reads(part.reads, frozenset()), *(
                        walk(body, equation.outvars[index]).counted for index in sorted(part.returned))])
            if part is None:
                counted = False
            else:
                total, returned = total + part.reads, returned | part.returned
        return _Walked(frozenset(found), _Reads(total, returned) if counted else None)

    def narrowed(var: jcore.Var) -> NarrowRead:
        walked = walk(jaxpr, var)
        if taken is None:
            dtype = _narrowest(walked.found)
        else:
            held = {read for read in walked.found if isinstance(read, np.dtype)}
            dtype = next(iter(held)) if len(held) == 1 else None
        counted = walked.counted
        return NarrowRead(dtype, counted is not None and counted.reads == 1 and not counted.returned)

    return [narrowed(var) for var in invars]


def _read_within(equation: jcore.JaxprEqn, positions: Sequence[int], inner: Sequence[_Reads | None]
                 ) -> _Reads | None:
    """The reads `equation`'s programs make of its operands at `positions` (`narrowed_reads`), each program's
    `inner` (`_within`'s order), and the results they return them as: a branch's the most one branch makes,
    a scan's input once (each iteration its slice) and its constant or a carry it holds as given
    (`invariant`) once an iteration; None where any read is none, a scan returns it but as such a carry (its
    carry or its stacked output, read whole), or a while loop reads it (as many times as it iterates, which
    no program states)."""
    found = [read for read in inner if read is not None]
    if (len(found) != len(inner) or equation.primitive is jax.lax.while_p
            or (equation.primitive is jax.lax.scan_p
                and any(not invariant(equation, slot) for read in found for slot in read.returned))):
        return None
    reads = [read.reads for read in found]
    if equation.primitive is jax.lax.cond_p:
        taking = len(positions)
        made = max(sum(reads[at:at + taking]) for at in range(0, len(reads), taking))
    elif equation.primitive is jax.lax.scan_p:
        (consts, carry), length = scan_counts(equation), equation.params["length"]
        # A constant and a carry held as given read each iteration; an input's slice once.
        made = sum(read * (length if index < consts + carry else 1)
                   for read, index in zip(reads, positions, strict=True))
    else:
        made = sum(reads)
    return _Reads(made, frozenset().union(*(read.returned for read in found)))


class _Reads(NamedTuple):
    """How often a program reads a value through a narrowing conversion (`narrowed_reads`), and the results
    it returns it as, which its caller reads on."""

    reads: int
    returned: frozenset[int]


def _joined(reads: Sequence[_Reads | None]) -> _Reads | None:
    """`reads` together, None where any is (`narrowed_reads`: a read that is no one narrowing read)."""
    found = [read for read in reads if read is not None]
    if len(found) != len(reads):
        return None
    return _Reads(sum(read.reads for read in found), frozenset().union(*(read.returned for read in found)))


def formed_outputs(equation: jcore.JaxprEqn) -> dict[int, int]:
    """The outputs tied to each operand, empty for an ordinary call."""
    body = called(equation) if own_derivative(equation.primitive) else None
    return {} if body is None else _formed_outputs(body)


@jax_util.weakref_lru_cache
def _formed_outputs(body: jcore.Jaxpr) -> dict[int, int]:
    """Map a layer tie's operands to the surviving results of its custom derivative.

    JAX keeps every input to a custom JVP for its tangent rule. Dead-code elimination can drop
    arbitrary primal results and the corresponding inputs of the inner ordered span.
    """
    if len(body.eqns) != 1:
        return {}
    span, = body.eqns
    if span.primitive is not marked_call_p or not isinstance(span.params["kind"], Ordered):
        return {}
    inner = called(span)
    if inner is None:
        return {}
    inputs = dict(zip(inner.invars, span.invars, strict=True))
    returned = {out: inputs[value] for out, value in zip(span.outvars, inner.outvars, strict=True)
                if isinstance(value, jcore.Var) and value in inputs}
    positions = {returned[value]: index for index, value in enumerate(body.outvars)
                 if isinstance(value, jcore.Var) and value in returned}
    return {index: positions[var] for index, var in enumerate(body.invars) if var in positions}


CONTRACTIONS = frozenset({jax.lax.dot_general_p, jax.lax.conv_general_dilated_p,
                          jcore.primitives.ragged_dot_general_p})
"""The primitives that contract their operands: a product's and a convolution's, whose transpose sums what
each operand's partial products leave."""


def mixed_reads(jaxpr: jcore.Jaxpr, matrices: Sequence[jcore.Var], activations: Sequence[jcore.Var]
                ) -> list[bool]:
    """For each of `matrices`, whether a value computed from it alone meets one computed from `activations`
    in any operation but a contraction (`CONTRACTIONS`) or a native kernel (`opaque`): a gathered block's
    matrix whose copy, typed reduced over the axes the stream's rows are split over
    (`sharding.gathered_over`), an elementwise read beside those rows would type varying and reduced over
    one axis, which JAX refuses (a Mamba layer's `A_log` decaying each step, a two-dimensional bias added to
    a product). Followed into the programs `jaxpr` runs (`_handed`) and out of what they return, each
    result computed as its program computes it (a layer boundary's tie hands its parameters on as they are),
    a while loop's carry after any number of iterations (`_looped`); an operation whose programs are no such
    call's, computed from everything it was handed. A row operation's weight (`_row_weights`: a norm's scale,
    which its every implementation reads whole beside each device's rows, `weighed_rows.rows_weighed_first`)
    mixes nothing within its call: its map takes it typed reduced, each device's partial gradient left
    unreduced (row 19914)."""
    found: set[int] = set()

    def walk(body: jcore.Jaxpr, held: dict, active: set) -> tuple[dict, set]:
        for equation in body.eqns:
            operands = [(index, atom) for index, atom in enumerate(equation.invars)
                        if isinstance(atom, jcore.Var)]
            read = frozenset().union(*(held.get(atom, frozenset()) for _, atom in operands))
            acting = any(atom in active for _, atom in operands)
            handed = [(_handed(equation, index), index, atom) for index, atom in operands]
            if equation.primitive in CONTRACTIONS or opaque(equation):
                read = frozenset()
            elif equation.primitive is jax.lax.while_p:
                _looped(equation, held, active, walk)
                continue
            elif operands and all(inner is not None for inner, _, _ in handed):
                whole = _row_weights(equation)
                programs: dict[int, tuple[jcore.Jaxpr, dict, set]] = {}
                for inner, index, atom in handed:
                    for program, var in inner or ():
                        _, reads, acts = programs.setdefault(id(program), (program, {}, set()))
                        if atom in held and index not in whole:
                            reads[var] = held[atom]
                        if atom in active:
                            acts.add(var)
                returned = [(*walk(program, reads, acts), program)
                            for program, reads, acts in programs.values()]
                if all(len(program.outvars) == len(equation.outvars) for *_, program in returned):
                    # Each result as its programs compute it: a branch's, any branch's.
                    for position, out in enumerate(equation.outvars):
                        inner = [(var, reads, acts) for reads, acts, program in returned
                                 if isinstance(var := program.outvars[position], jcore.Var)]
                        _joined_into(out, [reads.get(var, frozenset()) for var, reads, _ in inner],
                                     [var in acts for var, _, acts in inner], held, active)
                    continue
            # A weight's value beside an activation's: a mix, its result an activation's. One value either
            # (a loop's or a branch's result, `_joined_into`) read alone, moved or laid out, mixes nothing:
            # its result either still.
            mixes = bool(read) and _co_read([atom for _, atom in operands], held, active)
            if mixes:
                found.update(read)
            if acting:
                active.update(equation.outvars)
            if read and not mixes:
                held.update(dict.fromkeys(equation.outvars, read))
        return held, active

    walk(jaxpr, {var: frozenset({index}) for index, var in enumerate(matrices)}, set(activations))
    return [index in found for index in range(len(matrices))]


def _row_weights(equation: jcore.JaxprEqn) -> frozenset[int]:
    """The operands a row operation's call reads as its weights, by position (`derivative_kinds.RowWeights`,
    as a reads analysis traces it: `dew.nn.weighed_rows.rows_weighed_first`); none for any other operation."""
    if equation.primitive is not marked_call_p or not isinstance(equation.params["kind"], RowWeights):
        return frozenset()
    return frozenset(equation.params["kind"].weights)


def _looped(equation: jcore.JaxprEqn, held: dict, active: set,
            walk: Callable[[jcore.Jaxpr, dict, set], tuple[dict, set]]) -> None:
    """`mixed_reads`' walk (`walk`) of a while loop (`jax.lax.while_p`), its results' reads and activity set
    in `held` and `active`: its carry after none, one or many iterations, each carried value what it enters
    with joined with what the body returns of it, to a fixed point (the sets only grow), the predicate read
    at each; the body alone makes its results."""
    (predicate, body), (tested, stepped) = loop_programs(equation), loop_counts(equation)
    given, carried = equation.invars[:tested + stepped], equation.invars[tested + stepped:]
    reads = [held.get(atom, frozenset()) if isinstance(atom, jcore.Var) else frozenset() for atom in carried]
    acts = [isinstance(atom, jcore.Var) and atom in active for atom in carried]

    def entered(program: jcore.Jaxpr, consts) -> tuple[dict, set]:
        pairs = [*zip(program.invars[:len(consts)], consts, strict=True)]
        inner = {var: held[atom] for var, atom in pairs if isinstance(atom, jcore.Var) and atom in held}
        acting = {var for var, atom in pairs if isinstance(atom, jcore.Var) and atom in active}
        for var, read, act in zip(program.invars[len(consts):], reads, acts, strict=True):
            if read:
                inner[var] = read
            if act:
                acting.add(var)
        return inner, acting

    while True:
        walk(predicate.jaxpr, *entered(predicate.jaxpr, given[:tested]))
        made, making = walk(body.jaxpr, *entered(body.jaxpr, given[tested:]))
        more = [read | made.get(out, frozenset()) if isinstance(out, jcore.Var) else read
                for read, out in zip(reads, body.jaxpr.outvars, strict=True)]
        acting = [act or (isinstance(out, jcore.Var) and out in making)
                  for act, out in zip(acts, body.jaxpr.outvars, strict=True)]
        if (more, acting) == (reads, acts):
            break
        reads, acts = more, acting
    for out, read, act in zip(equation.outvars, reads, acts, strict=True):
        _joined_into(out, [read], [act], held, active)


def _co_read(atoms: Sequence[jcore.Var], held: dict, active: set) -> bool:
    """Whether an operation reads a weight's value (`held`) beside another value an activation's (`active`):
    two of its operands, never one value read twice or alone."""
    # One value either alone mixes nothing; any second value one or the other pairs with it: one pass.
    first, weighs, acts, paired = None, False, False, False
    for atom in atoms:
        weight, act = atom in held, atom in active
        if weight or act:
            weighs, acts = weighs or weight, acts or act
            paired = paired or (first is not None and atom is not first)
            first = atom if first is None else first
    return weighs and acts and paired


def _joined_into(out: jcore.Var, reads: Sequence[frozenset], acts: Sequence[bool], held: dict,
                 active: set) -> None:
    """`out`, a result some program may make each of several ways (a branch's, a loop's after none, one or
    many iterations), as `mixed_reads` holds it: the weights any way reads (`held`) and whether any way acts
    (`active`), both facts, neither dropped for the other (a loop's carry a weight where it runs no
    iteration and an activation where it runs one)."""
    if any(acts):
        active.add(out)
    if taken := frozenset().union(*reads):
        held[out] = taken


def _handed(equation: jcore.JaxprEqn, index: int) -> list[tuple[jcore.Jaxpr, jcore.Var]] | None:
    """The values `equation`'s operand `index` is within the programs it runs (`_within`), a loop's carry
    its body's entering one; none for a branch's index; None for any other operation."""
    if (inner := _within(equation, [index])) is not None:
        return inner
    if equation.primitive is jax.lax.scan_p:
        body = scan_body(equation).jaxpr
        return [(body, body.invars[index])]
    return [] if equation.primitive is jax.lax.cond_p and index == 0 else None


class _Returned(NamedTuple):
    """A program's read of a value that it returns as its `result`th result (`narrowed_reads`)."""

    result: int


def _narrowest(found: frozenset) -> np.dtype | None:
    """The one narrower dtype every read takes, None where a read takes none or the program returns it."""
    held = {None if isinstance(read, _Returned) else read for read in found}
    return next(iter(held)) if len(held) == 1 and None not in held else None


@jax_util.weakref_lru_cache
def readers(jaxpr: jcore.Jaxpr) -> dict[jcore.Var, list[tuple[jcore.JaxprEqn | None, tuple[int, ...]]]]:
    """Each variable `jaxpr` reads, with each equation reading it and the operand positions it takes it at,
    and a None reader where `jaxpr` returns it (`narrowed_reads`), once a program: the keys every value it
    reads at all (`dew.training.narrow.program_reads`' `read`). Read, never written."""
    readers: dict = {}
    for out in jaxpr.outvars:
        if isinstance(out, jcore.Var):
            readers.setdefault(out, []).append((None, ()))
    for equation in jaxpr.eqns:
        positions: dict = {}
        for index, atom in enumerate(equation.invars):
            if isinstance(atom, jcore.Var):
                positions.setdefault(atom, []).append(index)
        for var, held in positions.items():
            readers.setdefault(var, []).append((equation, tuple(held)))
    return readers


def narrower(narrow: np.dtype, wide: np.dtype) -> bool:
    """Whether `narrow` is a float dtype narrower than the float dtype `wide`."""
    return (jnp.issubdtype(narrow, jnp.floating) and jnp.issubdtype(wide, jnp.floating)
            and narrow.itemsize < wide.itemsize)


def _within(equation: jcore.JaxprEqn, positions: Sequence[int]) -> list[tuple[jcore.Jaxpr, jcore.Var]] | None:
    """The values each of `equation`'s operands at `positions` is within the programs it runs, each with its
    program, where each is read there as it is given: a call's operand, a loop's constant or input (each
    iteration's slice of it; a while loop's predicate's constant or its body's), a branch's operand, a
    per-shard map's (each shard's part); None for a loop's carry, a branch's index or any other operation."""
    if (body := called(equation)) is not None:
        return [(body, body.invars[index]) for index in positions]
    if equation.primitive is jax.lax.scan_p:
        body, (consts, carry) = scan_body(equation).jaxpr, scan_counts(equation)
        if any(consts <= index < consts + carry and not invariant(equation, index - consts)
               for index in positions):
            return None
        return [(body, body.invars[index]) for index in positions]
    if equation.primitive is jax.lax.while_p:
        (predicate, body), (tested, stepped) = loop_programs(equation), loop_counts(equation)
        if any(index >= tested + stepped and not invariant(equation, index - tested - stepped)
               for index in positions):
            return None
        return [read for index in positions for read in (
            [(predicate.jaxpr, predicate.jaxpr.invars[index])] if index < tested
            else [(body.jaxpr, body.jaxpr.invars[index - tested])] if index < tested + stepped
            else [(predicate.jaxpr, predicate.jaxpr.invars[index - stepped]),
                  (body.jaxpr, body.jaxpr.invars[index - tested])])]
    if equation.primitive is jax.lax.cond_p:
        if 0 in positions:
            return None
        return [(branch.jaxpr, branch.jaxpr.invars[index - 1]) for branch in branches(equation)
                for index in positions]
    if equation.primitive.name == "shard_map":
        body = equation.params["jaxpr"]
        return [(body, body.invars[index]) for index in positions]
    return None


def _of(equation: jcore.JaxprEqn, primitive: jcore.Primitive) -> Mapping:
    """`equation`'s parameters, where it binds `primitive`: a reader of one control-flow operation's programs
    is asked of that operation alone, and another's equation is refused by its name."""
    if equation.primitive is not primitive:
        raise TypeError(f"{equation.primitive.name} is not {primitive.name}, whose programs were asked of it")
    return equation.params


def high_expansion(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """The program a high-level operation (`jax.experimental.hijax.HiPrim`, bound as JAX's
    `call_hi_primitive`) runs as it lowers, its expansion (`HiPrim.expand`, JAX's `to_lojax`) traced as JAX's
    own lowering expands it (`partial_eval.lower_jaxpr`): in the context its equation was staged in
    (`equation.ctx`: its mesh, its metadata), a literal operand its value and every other its type; None for
    any other equation. Its own derivatives and transpose are the operation's rules, not its expansion's: a
    reader of the work it does reads this (`flops.traced_flops`)."""
    from jax._src import hijax

    if equation.primitive is not hijax.call_hi_primitive_p:
        return None
    literals = {index: operand.val for index, operand in enumerate(equation.invars)
                if isinstance(operand, jcore.Literal)}

    def expansion(*traced):
        given = iter(traced)
        operands = [literals[index] if index in literals else next(given)
                    for index in range(len(equation.invars))]
        return equation.primitive.to_lojax(*operands, **equation.params)

    avals = [operand.aval for index, operand in enumerate(equation.invars) if index not in literals]
    with equation.ctx.manager:
        return jax.make_jaxpr(expansion)(*avals).jaxpr


def scan_body(equation: jcore.JaxprEqn) -> jcore.Jaxpr:
    """The program a scan's equation (`jax.lax.scan_p`) runs each step."""
    return _of(equation, jax.lax.scan_p)["jaxpr"]


def scan_counts(equation: jcore.JaxprEqn) -> tuple[int, int]:
    """A scan's (`jax.lax.scan_p`) count of constants and of carried values among its operands, as JAX's own
    declaration of its operands splits them (`ft_in`)."""
    declared = _of(equation, jax.lax.scan_p)["ft_in"]
    constants, carries, _ = declared.update(range(len(equation.invars))).unpack()
    return len(constants), len(carries)


def hoisted(equation: jcore.JaxprEqn, operands: Sequence) -> list:
    """`equation` bound over `operands`, a scan (`jax.lax.scan_p`) with what no iteration changes computed
    once before the loop and read in it as a constant: each of its body's equations that has no effect and
    reads its constants, or the results of such equations, alone. A value of more bytes than the loop carries
    for each of its iterations (a layer's share of a decode's cache) the loop still makes for itself where it
    reads it, or it would be held where the loop may never have written it out (a mask its reader forms as it
    reads), and one made of nothing the program is given (a fill, a range), which its reader folds. A carried
    value the body leaves such a result in is that result past the loop, so a loop that reads it no more
    carries it no more (`partial_eval.dce_jaxpr`). XLA moves no such work out of a GPU's loops (its
    `WhileLoopInvariantCodeMotion` runs on a CPU's alone)."""
    if equation.primitive is not jax.lax.scan_p or equation.params["length"] == 0:
        return bound(equation, operands)
    body, (constants, carries) = scan_body(equation), scan_counts(equation)
    held = dict(zip(body.constvars, body.consts, strict=True))
    held.update(zip(body.invars[:constants], operands[:constants], strict=True))
    given, filled, wide, kept = set(held), set(), set(), []
    most = sum(map(_nbytes, body.invars[constants:constants + carries])) // equation.params["length"]

    def read(atom):
        return atom.val if isinstance(atom, jcore.Literal) else held[atom]

    for each in body.eqns:
        reads = [atom for atom in each.invars if computed(atom)]
        if not each.effects and all(atom in held for atom in reads):
            held.update(zip(each.outvars, bound(each, list(map(read, each.invars))), strict=True))
            if all(atom in filled for atom in reads):
                filled.update(each.outvars)
            elif any(_nbytes(var) > most for var in each.outvars):
                wide.update(each.outvars)
            else:
                continue
        kept.append(each)
    kept = live(kept, body.outvars)
    wanted = {atom for atom in (*(atom for each in kept for atom in each.invars), *body.outvars)
              if computed(atom)}
    moved = [var for var in held if var in wanted and var not in given | filled | wide]
    _, carried, scanned = equation.params["ft_in"].unpack()
    made = with_equations(body, kept, invars=[*body.invars[:constants], *moved, *body.invars[constants:]])
    returned = bound(equation, [*operands[:constants], *map(read, moved), *operands[constants:]], {
        **equation.params, "jaxpr": made,
        "ft_in": flattree.pack((flattree.nones(constants + len(moved)), carried, scanned))})
    return [read(atom) if slot < carries and computed(atom) and atom in held else value
            for slot, (atom, value) in enumerate(zip(body.outvars, returned, strict=True))]


def rebound(function: Callable, bind: Callable[[jcore.JaxprEqn, list], Sequence]) -> Callable:
    """`function` staged before any transformation reads it, and its program replayed with each of its own
    equations bound by `bind` (`interpreted`), its loops' among them (`hoisted`)."""
    def replayed(*args):
        closed, shapes = jax.make_jaxpr(function, return_shape=True)(*args)
        return jax.tree.unflatten(jax.tree.structure(shapes), interpreted(
            closed.jaxpr, closed.consts, jax.tree.leaves(args), bind))
    return replayed


def loop_programs(equation: jcore.JaxprEqn) -> tuple[jcore.Jaxpr, jcore.Jaxpr]:
    """A while loop's equation's (`jax.lax.while_p`) predicate and body."""
    params = _of(equation, jax.lax.while_p)
    return params["cond_jaxpr"], params["body_jaxpr"]


def invariant(equation: jcore.JaxprEqn, slot: int) -> bool:
    """Whether a loop's (`jax.lax.scan_p`, `jax.lax.while_p`) carried value at `slot` is the same at every
    iteration: its body returns it in its own place as it entered, so the loop holds it as given, each
    iteration reading it as a constant is read, and returns it unchanged."""
    if equation.primitive is jax.lax.scan_p:
        body, (consts, carry) = scan_body(equation).jaxpr, scan_counts(equation)
        # A result past the carry is a stacked output, never carried.
        return slot < carry and body.outvars[slot] is body.invars[consts + slot]
    body, (_, stepped) = loop_programs(equation)[1].jaxpr, loop_counts(equation)
    return slot < len(body.outvars) and body.outvars[slot] is body.invars[stepped + slot]


def loop_counts(equation: jcore.JaxprEqn) -> tuple[int, int]:
    """A while loop's (`jax.lax.while_p`) count of its predicate's constants and of its body's among its
    operands, which lead them, its carried values after them."""
    params = _of(equation, jax.lax.while_p)
    return params["cond_nconsts"], params["body_nconsts"]


def branches(equation: jcore.JaxprEqn) -> tuple[jcore.Jaxpr, ...]:
    """A conditional's equation's (`jax.lax.cond_p`: `cond`, `switch`, a platform choice) branches, in the
    order its index picks them."""
    return tuple(_of(equation, jax.lax.cond_p)["branches"])


def control_flow(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` is JAX's control flow (a scan, a while loop, a conditional): its programs run a
    step at a time or where they are taken (`scan_body`, `loop_programs`, `branches`), never as a call's."""
    return primitive in (jax.lax.scan_p, jax.lax.while_p, jax.lax.cond_p)


def entrywise(primitive: jcore.Primitive) -> bool:
    """Whether `primitive`'s every output entry reads its operands' entries at its own index (each operand of
    the output's shape, or a scalar) and nothing else (`_KINDS`: JAX's unary and n-ary operations, a cast,
    a selection, a clamp, the sum its derivatives add with; Dew's own `register_entrywise`). The one
    vocabulary the analyses of a program's entries read (`templates.layout`,
    `dew.interop.sequence_causality`, the algebra's fusion). A primitive of another library's or a user's
    states nothing and is none, whatever its name."""
    return _is("entrywise", primitive)


def positionwise(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` maps over its operands' positions, each output position reading its operands' at
    that position and nothing else, whatever it does within one: an entrywise operation (`entrywise`), and
    one JAX batches by leaving the mapped axis where it found it (`_KINDS`), so an added axis anywhere changes
    nothing of it. The operations on PRNG
    keys are such (a key's data extends its shape, and `random_bits` takes the shape it fills past the
    keys'), which are entrywise over a key array's positions and not over a value's."""
    return entrywise(primitive) or _is("positionwise", primitive)


def rearranges(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` only moves entries, each output entry one operand's entry or a fill, with no
    arithmetic and no rounding (a reshape, a squeeze, a broadcast, a transpose, a reversal, a slice, a
    gather, a concatenation, a padding, a split; `_KINDS`)."""
    return _is("rearranges", primitive)


def reduction(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` reduces the axes its `axes` parameter names (a sum, a product, an extremum or its
    place, a bitwise fold; `_KINDS`)."""
    return _is("reduction", primitive)


def scatter(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` writes updates into its first operand at indices, replacing or combining (a
    scatter, and its add, subtract, multiply, minimum and maximum; `_KINDS`)."""
    return _is("scatter", primitive)


def generated(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` makes its value from no operand and nothing outside the program (an `iota`, a
    device's `axis_index`, an ordering token, an unwritten buffer, a lowering's platform index; `_KINDS`): a
    host callback reading no operand is none."""
    return _is("generated", primitive)


def cumulative(primitive: jcore.Primitive) -> bool:
    """Whether `primitive` scans along the axis its `axis` parameter names (a cumulative sum, product,
    extremum or log-sum-exp; `_KINDS`)."""
    return _is("cumulative", primitive)


def host_evaluated(primitive, operands: Sequence, params: Mapping) -> list | None:
    """`primitive`'s outputs over concrete `operands`, computed as this host computes a constant: at compile
    time, on its CPU, outside any mesh a program traces under and without the outputs' stated shardings
    (`on_host`); None where an operand is an array this process cannot read whole (one laid across another
    process's devices), or an operand or output is of an extended dtype (a PRNG key, which no host array
    holds), or the primitive runs per device of a mesh it names (a shard_map's body sees one shard, and the
    host holds no mesh to run it over), none a constant of this host. A call is its program, interpreted
    (`called`'s): a constant has no derivative, and a custom derivative's bind takes its rules as functions,
    not the equation's jaxprs. The one evaluator of a program's constants, the compile point's and a compiled
    program's plan alike."""
    if "mesh" in params or any((isinstance(value, jax.Array) and not value.is_fully_addressable)
                               or _extended(value) for value in operands):
        return None
    params = {name: None if name in ("sharding", "out_sharding") else value for name, value in params.items()}
    folded = _host_folded(primitive, operands, params)
    if folded is not None:
        return [folded]
    body = _program(primitive, params)
    with on_host():
        if body is not None:
            made = jcore.jaxpr_as_fun(body)(*operands)
        else:
            made = primitive.bind(*operands, **params)
    made = list(made) if primitive.multiple_results else [made]
    return None if any(map(_extended, made)) else made


FOLDED_ELEMENTS = 1 << 14
"""The most entries an integer or boolean array `_host_folded` folds entry by entry, each by the scalars'
exact rule: an attention mask's plane over a validation's rows and keys (its iota, comparisons, selections
and conjunctions, `dew.algebra.normal_form`'s fold, row 15369) folds here, and a larger one is bound as
before."""


def _host_folded(primitive: jcore.Primitive, operands: Sequence[jax.typing.ArrayLike],
                 params: Mapping[str, object]) -> TypedNdArray | jax.Array | None:
    """`scalar_folded` of `operands` as this host's bind takes them, host literals alone (a device array is
    bound): each canonicalized as the bind canonicalizes it (JAX's own, `dtypes.canonicalize_value`: a NumPy
    integer wider than the process's width narrowed, a Python integer at that width), admitted at its type
    (`admitted`), and cast to a stated output dtype first as XLA casts an operand before its operation, the
    output a literal of the type the primitive's abstract rule gives it (its dtype and weak type), under no
    mesh as `host_evaluated` binds a constant (its placement none), which a program's next equation binds as
    the bind's own output. An integer or boolean array is folded too (`_array_folded`). Nothing is
    traced."""
    canonical = [dtypes.canonicalize_value(value) for value in operands]
    # Each at the type JAX's canonical aval states, not NumPy's dispatch on the operand as given.
    types = [jax.typeof(value) for value in canonical]
    if primitive is jax.lax.iota_p or any(kind.shape for kind in types):
        return _array_folded(primitive, canonical, types, params)
    # A host literal alone: a device array's value is no constant this host reads without a transfer.
    if primitive not in SCALAR_FOLDED or any(isinstance(value, jax.Array) for value in operands):
        return None
    if (held := admitted(canonical, [kind.dtype for kind in types])) is None:
        return None
    with meshless():
        out, _ = primitive.abstract_eval(*types, **params)
    if params.get("out_dtype") is not None:
        # A stated output dtype is the output's (`out`), each operand cast to it first; a float one declined
        # before any cast.
        if not _integral(out.dtype):
            return None
        held = [_converted(value, out.dtype) for value in held]
    folded = scalar_folded(primitive, held, params, out.dtype)
    return None if folded is None else TypedNdArray(np.asarray(folded, out.dtype), out)


def _array_folded(primitive: jcore.Primitive, operands: Sequence[jax.typing.ArrayLike],
                  types: Sequence[ShapedArray], params: Mapping[str, object]) -> jax.Array | None:
    """An integer or boolean array of at most FOLDED_ELEMENTS entries as its bind on this host makes it, no
    program compiled: an `iota`'s counts along its dimension, a selection's cases by a predicate, or an
    elementwise primitive's (`SCALAR_FOLDED`) entries each by the scalars' exact rule (`scalar_folded`)
    over its operands' broadcast entries, at once where NumPy's ufunc computes that rule (`_whole`), each
    operand a host value or an array on the device
    `host_evaluated` binds on (`on_host`, read back where it is a GPU's), canonicalized as the bind takes it
    (`types`, its canonical avals), cast to a stated output dtype first as JAX folds a constant's conversion
    (`_cast`). The output is placed as the bind places it, an uncommitted array on that device, so a program
    reading it reads what the bind gave (an attention mask's constants the algebra's normal form folds, row
    15369); a kernel's scalar fold keeps its own table (`SCALAR_FOLDED`, `emission`). None for a primitive
    or dtype outside the rules, a weak output, a larger array or an operand of another device, which
    `host_evaluated` binds: decided from the operands' types and the output's before any operand is read,
    so an array the fold refuses is never copied to the host (the 06:00 audit's #14: on a GPU-only host,
    `on_host`'s device a GPU, a float or oversized operand was read back and synchronized, then refused)."""
    host = _host_device()
    if any(isinstance(value, Tracer) or (isinstance(value, jax.Array) and value.devices() != {host})
           for value in operands):
        return None
    if primitive is jax.lax.iota_p:
        with meshless():
            out = jax.lax.iota_p.abstract_eval(**params)[0]
    elif primitive in SCALAR_FOLDED or (primitive is jax.lax.select_n_p and types[0].dtype == np.bool_):
        with meshless():
            out, _ = primitive.abstract_eval(*types, **params)
    else:
        return None
    if (not _integral(out.dtype) or out.weak_type or math.prod(out.shape) > FOLDED_ELEMENTS
            or not all(_integral(kind.dtype) for kind in types)):
        return None
    held = [] if primitive is jax.lax.iota_p else [np.asarray(value, kind.dtype)
                                                    for value, kind in zip(operands, types, strict=True)]
    if primitive is jax.lax.iota_p:
        dimension = params["dimension"]
        made = np.broadcast_to(_cast(np.arange(out.shape[dimension]).reshape(
            [-1 if axis == dimension else 1 for axis in range(len(out.shape))]), out.dtype), out.shape)
    elif primitive is jax.lax.select_n_p:
        # A selection by a predicate: its second case where it holds, its first elsewhere.
        which, otherwise, chosen = held
        made = np.where(which, chosen, otherwise).astype(out.dtype)
    else:
        if params.get("out_dtype") is not None:
            held = [_cast(value, out.dtype) for value in held]
        if (made := _whole(primitive, held, params, out.dtype)) is not None:
            made = np.broadcast_to(made, out.shape)
        else:
            entries = []
            for scalars in zip(*(np.broadcast_to(value, out.shape).ravel() for value in held), strict=True):
                if (folded := scalar_folded(primitive, scalars, params, out.dtype)) is None:
                    return None
                entries.append(folded)
            made = np.asarray(entries, out.dtype).reshape(out.shape)
    with on_host():
        return jax.device_put(made)


def _whole(primitive: jcore.Primitive, held: Sequence[np.ndarray], params: Mapping[str, object],
           dtype: jax.typing.DTypeLike) -> np.ndarray | None:
    """`primitive` over its operands' arrays at once, `dtype` its output's, each entry what `scalar_folded`
    computes of it: a conversion as JAX folds a constant's (`_cast`), and a primitive of `_WHOLE` over
    operands of one dtype it takes so; None for any other, a parameter `scalar_folded` does not read among
    them, which `_array_folded` folds entry by entry (an attention mask's plane by its scalars was 93 of
    test_algebra_recognize's 588 s)."""
    if any(value is not None for name, value in params.items() if name not in _READ):
        return None
    if primitive is jax.lax.convert_element_type_p:
        return _cast(held[0], dtype)
    kinds = {value.dtype for value in held}
    if primitive not in _WHOLE or len(kinds) != 1:
        return None
    (kind,) = kinds
    if (primitive in (jax.lax.sub_p, jax.lax.neg_p)) if kind == np.bool_ else jnp.iinfo(kind).bits < 8:
        return None
    # A width's wrap is the rule's: NumPy's warning of it, a scalar's, is none of the fold's.
    with np.errstate(over="ignore"):
        return np.asarray(_WHOLE[primitive](*held)).astype(dtype)


def _cast(array: np.ndarray, dtype: jax.typing.DTypeLike) -> np.ndarray:
    """`array` at `dtype` as JAX folds a constant's conversion: its rule's cast (NumPy's `astype`, an integer
    wrapped at its width), which the rule itself applies to a scalar alone (`_converted`)."""
    return np.asarray(array).astype(np.dtype(dtype))


def admitted(values: Sequence, dtypes: Sequence[jax.typing.DTypeLike]) -> list[np.generic] | None:
    """`values` as the concrete integer and boolean scalars `scalar_folded` computes over, each at its
    caller's canonical dtype in `dtypes` (a bind's operand's, a kernel's atom's), one held at another dtype
    converted as JAX folds a constant's conversion (`_converted`); None where one is not such a scalar (a
    traced value or an array of a device, one with axes, a float, a complex value) or its dtype is neither
    integer nor boolean. The one admission of a host fold's operands, a bind's (`_host_folded`) and a
    kernel's emission's (`dew.nn.kernels.templates.emission`)."""
    if not (all(map(integral_scalar, values)) and all(map(_integral, dtypes))):
        return None
    return [_converted(value, dtype) for value, dtype in zip(values, dtypes, strict=True)]


def integral_scalar(value) -> bool:
    """Whether `value` is a concrete integer or boolean scalar on this host: a Python integer or boolean, or
    a NumPy one of an integer or boolean dtype (JAX's 4-bit integers among them), a scalar or an array of no
    axes. A float is none, nor is a JAX array, whose value no host holds without a transfer."""
    if isinstance(value, jax.Array) or not isinstance(value, (int, np.generic, np.ndarray)):
        return False
    return np.ndim(value) == 0 and _integral(np.result_type(value))


def _converted(value, dtype: jax.typing.DTypeLike) -> np.generic:
    """`value` as `dtype` holds it, a scalar: as it is where it is held at `dtype`, else converted as JAX
    folds a constant's conversion (`convert_element_type`'s constant-folding rule,
    `partial_eval.const_fold_rules`: NumPy's cast, an integer wrapped at its width), no program traced."""
    held = np.dtype(dtype)
    if np.result_type(value) == held:
        return np.asarray(value).reshape(-1)[0]
    kind = ShapedArray((), held)
    folded = partial_eval.const_fold_rules[jax.lax.convert_element_type_p](
        [np.asarray(value)], {"new_dtype": kind.dtype, "weak_type": False, "sharding": None}, [kind])
    # JAX's rule folds every host value of a numeric dtype, none of an extended one, which none admits.
    if folded is None:
        raise TypeError(f"JAX folds no conversion of {value!r} to {kind.dtype}")
    return np.asarray(folded[0]).reshape(-1)[0]


def scalar_folded(primitive: jcore.Primitive, operands: Sequence[np.generic],
                  params: Mapping[str, object], dtype: jax.typing.DTypeLike) -> np.generic | None:
    """An elementwise `primitive`'s output, of `dtype`, over its operands, concrete integer and boolean
    scalars each at its own dtype (`admitted`: a program's own, a kernel's index held at int64 under its
    body's x64 scope stays int64), as binding it computes it, exactly, in this host's own integers
    (`_SCALAR`), with no program traced, lowered or compiled: a width's wrap, a quotient truncated and a
    remainder of its dividend's sign (by zero, and of the least integer by -1, as XLA defines them), a shift
    past the width at its first operand's width, and the result wrapped to `dtype`, the type its caller's
    backend gives it: XLA's, a stated output dtype's, its operands cast to it first (`_host_folded`); Mosaic
    GPU's Lane lowering, its first operand's, reading no stated dtype (`kernel_folds.folded`); a conversion as
    JAX folds a constant's (`_converted`). A quotient by zero is every bit set and a remainder by zero its
    dividend, and a signed least integer's quotient by -1 is itself and its remainder 0, as XLA's elemental
    emitter guards them; a caller lowering otherwise (a Mosaic kernel's native division, which leaves them
    undefined) refuses them first (`kernel_folds`'). None for a primitive outside the arithmetic folded
    (`SCALAR_FOLDED`), a parameter it does not read (`_READ`), and a floating or complex output."""
    if (primitive not in SCALAR_FOLDED or not _integral(dtype)
            or any(value is not None for name, value in params.items() if name not in _READ)):
        return None
    if primitive is jax.lax.convert_element_type_p:
        return _converted(operands[0], dtype)
    values = [int(value) for value in operands]
    return np.dtype(dtype).type(_wrapped(_SCALAR[primitive](operands[0].dtype, *values), dtype))


def _wrapped(value: int, dtype) -> int | bool:
    """`value` as `dtype` holds it: a boolean's truth, an integer's two's complement at its width."""
    dtype = np.dtype(dtype)
    if dtype == np.bool_:
        return value != 0
    limits = jnp.iinfo(dtype)
    value &= (1 << limits.bits) - 1
    return value - (1 << limits.bits) if value > limits.max else value


def _quotient(dividend: int, divisor: int) -> int:
    """An integer quotient truncated toward zero, unwrapped, by zero -1 (every bit set once `_wrapped`: an
    unsigned width's largest), as XLA defines it."""
    if divisor == 0:
        return -1
    quotient = abs(dividend) // abs(divisor)
    return quotient if (dividend < 0) == (divisor < 0) else -quotient


def _remainder(dividend: int, divisor: int) -> int:
    """An integer remainder of its dividend's sign, by zero the dividend, as XLA defines it."""
    return dividend if divisor == 0 else dividend - divisor * _quotient(dividend, divisor)


def _shifted(primitive, held, value: int, amount: int) -> int:
    """`value`, of `held`'s width, shifted by `amount`, read unsigned: past the width a left or logical
    shift leaves nothing and an arithmetic one its sign, which it reads of the value as signed (an
    unsigned value's too)."""
    bits = jnp.iinfo(held).bits
    amount &= (1 << bits) - 1
    signed = value & ((1 << bits) - 1)
    signed -= (1 << bits) if signed >> (bits - 1) else 0
    if primitive is jax.lax.shift_right_arithmetic_p:
        return signed >> min(amount, bits - 1)
    if amount >= bits:
        return 0
    if primitive is jax.lax.shift_left_p:
        return value << amount
    return (value & ((1 << bits) - 1)) >> amount


_SCALAR: dict[jcore.Primitive, Callable[..., int | bool]] = {
    jax.lax.add_p: lambda held, a, b: a + b,
    jax.lax.sub_p: lambda held, a, b: a - b,
    jax.lax.mul_p: lambda held, a, b: a * b,
    jax.lax.neg_p: lambda held, a: -a,
    jax.lax.div_p: lambda held, a, b: _quotient(a, b),
    jax.lax.rem_p: lambda held, a, b: _remainder(a, b),
    jax.lax.max_p: lambda held, a, b: max(a, b),
    jax.lax.min_p: lambda held, a, b: min(a, b),
    jax.lax.clamp_p: lambda held, low, a, high: min(max(a, low), high),
    jax.lax.lt_p: lambda held, a, b: a < b,
    jax.lax.le_p: lambda held, a, b: a <= b,
    jax.lax.gt_p: lambda held, a, b: a > b,
    jax.lax.ge_p: lambda held, a, b: a >= b,
    jax.lax.eq_p: lambda held, a, b: a == b,
    jax.lax.ne_p: lambda held, a, b: a != b,
    jax.lax.and_p: lambda held, a, b: a & b,
    jax.lax.or_p: lambda held, a, b: a | b,
    jax.lax.xor_p: lambda held, a, b: a ^ b,
    jax.lax.not_p: lambda held, a: not a if held == np.bool_ else ~a,
    jax.lax.shift_left_p: functools.partial(_shifted, jax.lax.shift_left_p),
    jax.lax.shift_right_arithmetic_p: functools.partial(_shifted, jax.lax.shift_right_arithmetic_p),
    jax.lax.shift_right_logical_p: functools.partial(_shifted, jax.lax.shift_right_logical_p),
}
"""Each of `SCALAR_FOLDED`'s primitives over its operands as Python's integers (a boolean's 0 or 1), the
dtype they are held at first: its result before `scalar_folded` wraps it to the output's dtype."""

_WHOLE: dict[jcore.Primitive, Callable[..., np.ndarray]] = {
    jax.lax.add_p: np.add, jax.lax.sub_p: np.subtract, jax.lax.mul_p: np.multiply, jax.lax.neg_p: np.negative,
    jax.lax.max_p: np.maximum, jax.lax.min_p: np.minimum,
    jax.lax.clamp_p: lambda low, a, high: np.minimum(np.maximum(a, low), high),
    jax.lax.lt_p: np.less, jax.lax.le_p: np.less_equal, jax.lax.gt_p: np.greater,
    jax.lax.ge_p: np.greater_equal, jax.lax.eq_p: np.equal, jax.lax.ne_p: np.not_equal,
    jax.lax.and_p: np.bitwise_and, jax.lax.or_p: np.bitwise_or, jax.lax.xor_p: np.bitwise_xor,
    jax.lax.not_p: np.invert,
}
"""The primitives of `_SCALAR` whose NumPy ufunc, over arrays of one integer dtype of 8 bits or more or of
booleans, computes `_SCALAR`'s rule wrapped as `scalar_folded` wraps it, at every entry: an integer's sum,
difference, product and negation wrapped at its width, a boolean's sum its or, its product its and. A
quotient, a remainder and a shift (XLA's own rules by zero, by -1 and past the width), a boolean's
difference or negation, which NumPy refuses, and a 4-bit width fold entry by entry (`_whole`)."""

SCALAR_FOLDED = frozenset({*_SCALAR, jax.lax.convert_element_type_p})
"""The elementwise primitives `scalar_folded` computes over concrete integer and boolean scalars: a
kernel's index arithmetic's and a program's integer constants', a conversion as JAX folds one
(`_converted`)."""

_READ = frozenset({"new_dtype", "out_dtype", "weak_type", "sharding", "out_sharding"})
"""The parameters `scalar_folded` folds with: a conversion's target and weak type, a result's stated dtype
(its caller's `dtype`), and a placement, which states nothing of a scalar's value; a primitive given any
other one set is folded by none."""

@functools.cache
def _integral(dtype) -> bool:
    """Whether `dtype` is an integer or boolean one (JAX's 4-bit integers among them), each dtype asked once,
    as a kernel's count asks it of every scalar it folds (`admitted`): keyed as given, a PRNG key's extended
    dtype among them, which no NumPy dtype is."""
    return jnp.issubdtype(dtype, jnp.integer) or jnp.issubdtype(dtype, jnp.bool_)


def _extended(value) -> bool:
    """Whether `value` is of an extended dtype (a PRNG key's)."""
    return jnp.issubdtype(getattr(value, "dtype", None) or jnp.result_type(value), jax.dtypes.extended)


def manual_spec(shape: Sequence[int], dtype, manual: jax_core.ManualAxisType,
                held: jax.sharding.AbstractMesh, *, weak_type: bool) -> jax.ShapeDtypeStruct:
    """An operand's spec of `shape`, `dtype` and `weak_type`, which a kernel's name reads
    (`tuning.lowered_once`), as a map's body types it: of the manual axis type `manual`
    (the manual axes of the map's mesh `held` it varies over, is reduced or unreduced along, which its type
    names); the plain spec where it is of none. The one construction of an operand a certification types as
    its call's map did (`report.lowered_launch`; `tuning.KernelOp.lowering`, `lowering_workers._Array`)."""
    if manual.empty:
        return jax.ShapeDtypeStruct(shape, dtype, weak_type=weak_type)
    return jax.ShapeDtypeStruct(shape, dtype, weak_type=weak_type, sharding=jax.sharding.NamedSharding(
        held, jax.sharding.PartitionSpec()), manual_axis_type=manual)


@contextlib.contextmanager
def within_map(mesh, manual: Collection[str], *, check_vma: bool) -> Iterator[None]:
    """The context a manual mesh's body is traced in (`jax.shard_map`'s staging, jax/_src/shard_map.py): its
    `manual` axes of `mesh` bound, its abstract mesh with them manual, and its variance checked as the map
    checks it (`check_vma`). The one convention by which a program a map holds is traced again in it: a
    body the algebra rewrites in place (`dew.algebra.program`), a launch's identity a lowering reads before
    wrapping the launch in its map (`templates.report.lowered_launch`)."""
    from jax._src import shard_map

    newly = frozenset(manual)
    with (shard_map._extend_axis_env(mesh, newly),
          jax.sharding.use_abstract_mesh(shard_map._as_manual_mesh(mesh, newly)),
          jax_config._check_vma(check_vma)):
        yield


@contextlib.contextmanager
def on_each_device() -> Iterator[None]:
    """Within a map over every axis of the mesh traced under that none holds yet, as a product whose rows
    split alone runs in (`dew.nn.kernels.projections.mapped_shards`), so a selector decides for one device's
    operands; the context as it is where every axis is held."""
    mesh = jax.sharding.get_abstract_mesh()
    if not (left := (*mesh.auto_axes, *mesh.explicit_axes)):
        yield
        return
    with within_map(mesh, left, check_vma=False):
        yield


@contextlib.contextmanager
def meshless(mesh: jax.sharding.Mesh | None = None) -> Iterator[None]:
    """No mesh in context, abstract or concrete, but `mesh` where given, nor its axes bound or checked, under
    a trace too: a program begun within another's trace (a shard_map's body, whose mesh JAX refuses to
    resize, `jax.sharding.use_abstract_mesh`, and whose manual axes a checked shard_map binds and asks its
    values to state their variance over, `check_vma`) takes none of its mesh, `mesh` as a program set on it
    takes it (`jax.set_mesh`: its jits record it as theirs). `jax.set_mesh` does the mesh's swaps but refuses
    to run under a trace."""
    abstract = mesh_lib.abstract_mesh_context_manager.swap_local(
        mesh_lib.empty_abstract_mesh if mesh is None else mesh.abstract_mesh)
    concrete = mesh_lib.device_context.swap_local(mesh_lib.empty_concrete_mesh if mesh is None else mesh)
    axes = jax_core.axis_env_state.swap_local(jax_core.top_axis_env)
    try:
        with jax_config._check_vma(new_val=False):
            yield
    finally:
        jax_core.axis_env_state.set_local(axes)
        mesh_lib.device_context.set_local(concrete)
        mesh_lib.abstract_mesh_context_manager.set_local(abstract)


@contextlib.contextmanager
def on_host() -> Iterator[None]:
    """Compile-time evaluation on this host, no mesh in context (`meshless`): a step traced under its
    devices' mesh (`jax.set_mesh`, a compile-only TPU topology's, a multi-process one's) would place an eager
    primitive's operands on devices that run nothing here."""
    with meshless(), jax.ensure_compile_time_eval(), jax.default_device(_host_device()):
        yield


def _host_device():
    """The device a host's compile-time evaluation runs on (`on_host`): this process's own CPU, or, where it
    runs no CPU backend (`JAX_PLATFORMS=cuda`), its first. Its own: the pool's first device may be another
    process's, which this one cannot read back."""
    return jax.local_devices(backend="cpu" if "cpu" in backends() else None)[0]


def on_first_read(jaxpr: jcore.Jaxpr, consts, given: Sequence, loads: Sequence[Callable[[], jax.Array]]
                  ) -> list:
    """`jaxpr` evaluated as `jax.core.eval_jaxpr` evaluates it on its leading inputs `given`, each further
    input made by its `loads` entry where an equation first reads it: a kernel's program that holds a
    parameter from its first use, not from the program's start (an attention prologue's rotation angles,
    loaded after its norm, `attention_mosaic_forward._prologued`)."""
    return interpreted(jaxpr, consts, given, bound, loads=loads)


def interpreted(jaxpr: jcore.Jaxpr, consts: Sequence, given: Sequence,
                bind: Callable[[jcore.JaxprEqn, list], Sequence], *,
                loads: Sequence[Callable[[], jax.Array]] = ()) -> list:
    """Replay equations with a custom binding. Trailing inputs are loaded once on first use."""
    values = dict(zip(jaxpr.constvars, consts, strict=True))
    values.update(zip(jaxpr.invars[:len(given)], given, strict=True))
    pending = dict(zip(jaxpr.invars[len(given):], loads, strict=True))

    def read(atom):
        if isinstance(atom, jcore.Literal):
            return atom.val
        if atom in pending:
            values[atom] = pending.pop(atom)()
        return values[atom]

    for equation in jaxpr.eqns:
        values.update(zip(equation.outvars, bind(equation, [read(atom) for atom in equation.invars]),
                          strict=True))
    return [read(atom) for atom in jaxpr.outvars]


def bound(equation: jcore.JaxprEqn, operands: Sequence, params: Mapping | None = None, *,
          mesh: mesh_lib.AbstractMesh | None = None) -> list:
    """`equation` bound over `operands` as JAX evaluates one (`jax.core.eval_jaxpr`): its parameters as its
    primitive binds them (`get_bind_params`: a staged custom rule's functions rebuilt from its programs) under
    its own context; `params` in place of its own where given. Under the abstract mesh `mesh` where given (a
    launch's tiles, which hold no placement of the program it was traced in), else under a manual map's
    where one holds the operands and the equation was traced under another (a region a map runs on each
    device's rows, its program traced outside the map: `dew.algebra.shards`, `fused_gemm`'s inliner), its
    other configs and metadata its own (`meshed_context`). Its results as a list: each evaluator of a
    program's equations binds them here (`on_first_read`, `on_tile`, `dew.nn.widening`,
    `dew.algebra.forms`, `dew.algebra.fusion.stages_bound`)."""
    primitive = equation.primitive
    stated = primitive.get_bind_params(equation.params if params is None else params)
    if mesh is None:
        held = jax.sharding.get_abstract_mesh()
        mesh = held if held.manual_axes and held != equation_mesh(equation.ctx) else None
    context = equation.ctx if mesh is None else meshed_context(equation.ctx, mesh)
    with context.manager, typed_widths(equation):
        made = primitive.bind(*operands, **stated)
    return list(made) if primitive.multiple_results else [made]


@functools.cache
def _config_place(name: str) -> int:
    """Where config `name` lies in every equation context's `configs` (a process's one order, which configs
    registered later only extend)."""
    return jax_config.jaxpr_eqn_ctx_names().index(name)


def equation_mesh(ctx: jax_core.JaxprEqnContext):
    """The abstract mesh an equation was traced under (its context's `abstract_mesh_context_manager`)."""
    return ctx.configs[_config_place("abstract_mesh_context_manager")]


def meshed_context(ctx: jax_core.JaxprEqnContext, mesh) -> jax_core.JaxprEqnContext:
    """`ctx` with `mesh` the abstract mesh its equation binds under (`equation_mesh`), its other configs
    and its metadata its own (`bound`'s `mesh`)."""
    configs = list(ctx.configs)
    configs[_config_place("abstract_mesh_context_manager")] = mesh
    # JAX makes a context from its metadata's items (a held key), which it holds as a dict.
    held = ctx.xla_metadata
    return jax_core.JaxprEqnContext._create(None if not held else tuple(sorted(held.items())), tuple(configs))


_X64_ONLY = frozenset(map(np.dtype, (np.float64, np.int64, np.uint64, np.complex128)))
"""The dtypes JAX keeps only under x64 (`jax_enable_x64`), narrowing each to its 32-bit kind outside it."""


def typed_widths(equation: jcore.JaxprEqn) -> contextlib.AbstractContextManager:
    """The x64 setting `equation`'s own types need where it is bound again (`bound`, an evaluator's work
    around it): on where any of its values is of a type only x64 keeps (`_X64_ONLY`: a region its program
    traced under `jax.enable_x64`), else as the process holds it. Off, JAX narrows a numpy operand, a
    literal's value and a dtype it is given to 32 bits, so a program evaluated again made values of other
    types than it states (a float64 literal's zeros float32, beside the float64 values they are selected
    with)."""
    wide = not jax.config.jax_enable_x64 and any(
        isinstance(var.aval, ShapedArray) and var.aval.dtype in _X64_ONLY
        for var in (*equation.invars, *equation.outvars))
    return jax.enable_x64(new_val=True) if wide else contextlib.nullcontext()


def on_tile(jaxpr: jcore.Jaxpr, consts, logical: tuple, tile: tuple, *args) -> list:
    """`jaxpr`, traced at the `logical` shape, evaluated on `args` of the `tile` shape as
    `jax.core.eval_jaxpr` evaluates it: each equation bound by its primitive (`get_bind_params`), a shape
    parameter that is the logical shape the tile's, and a program a parameter holds (a jit's, a custom
    derivative's primal) retraced at the tile's shapes, the equation kept. Its values alone: a caller states
    the derivative (`dew.nn.kernels.norm_swiglu`'s `_Logical`, a row kernel's epilogue on a tile of a row's
    columns; `attention_mosaic_program.BlockPlan.sliced`, an output hook's program on a block of its tile's
    columns)."""
    def shaped(value):
        return tuple(tile) if isinstance(value, tuple) and tuple(value) == logical else value

    def retraced(program: jcore.Jaxpr):
        avals = [jax.ShapeDtypeStruct(tile if aval.shape == logical else aval.shape, aval.dtype)
                 for aval in program.in_avals if isinstance(aval, ShapedArray)]
        return jax.make_jaxpr(
            lambda *operands: on_tile(program, program.consts, logical, tile, *operands))(*avals)

    def tiled(equation, given):
        if equation.primitive is jax.lax.cond_p and not isinstance(given[0], Tracer):
            # A conditional whose index is known (a predicate the activation closes over, a constant in its
            # graph) is the branch it names, run on the tile: Pallas's Triton lowering takes a traced index
            # alone (its rule reads the index's MLIR type; a constant has none).
            branch = equation.params["branches"][int(np.asarray(given[0]))]
            return on_tile(branch.jaxpr, branch.consts, logical, tile, *given[1:])
        params = with_bodies({key: shaped(value) for key, value in equation.params.items()}, retraced)
        return bound(equation, given, params)

    return interpreted(jaxpr, consts, args, tiled)
