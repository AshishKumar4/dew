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
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import ModuleType
from typing import NamedTuple, TypeGuard

import jax
import jax.extend.core as jcore
import jax.extend.core.primitives as jax_primitives
import jax.numpy as jnp
import numpy as np
from jax._src import (
    config as jax_config,
    core as jax_core,
    dtypes,
    effects as jax_effects,
    mesh as mesh_lib,
    xla_metadata as jax_xla_metadata,
)
from jax._src.interpreters import partial_eval
from jax._src.lax import lax as jax_lax_internal, parallel as jax_parallel
from jax._src.literals import TypedNdArray
from jax._src.pallas.mpmd import mpmd_map_p
from jax._src.pallas.pallas_call import pallas_call_p
from jax.core import ShapedArray, Tracer
from jax.extend.backend import backends

from dew._devices import _lowering_target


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


def opaque(equation: jcore.JaxprEqn) -> bool:
    """Whether XLA sees nothing of `equation`'s body: a native Pallas kernel's (`NATIVE_KERNELS`), one
    custom call whose results are its outputs alone, its body's values in registers and shared memory,
    its products Triton's or Mosaic GPU's. An interpreted core map is no native kernel: JAX lowers it
    through its interpreter (`_mpmd_map_fallback_lowering`), so its body is read as XLA runs it."""
    if equation.primitive is mpmd_map_p:
        return not equation.params["interpret"]
    return equation.primitive is pallas_call_p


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


def equations(jaxpr: jcore.Jaxpr) -> Iterator[jcore.JaxprEqn]:
    """Every equation of `jaxpr` and of every program within it, at any depth (`jax.extend.core.subjaxprs`):
    a call's, a loop's, a branch's, a custom derivative's, a kernel's."""
    yield from jaxpr.eqns
    for inner in jcore.subjaxprs(jaxpr):
        yield from equations(inner)


def computed(value) -> TypeGuard[jcore.Var]:
    """Whether `value` is a program's variable, not a literal it reads."""
    return isinstance(value, jcore.Var) and not isinstance(value, jcore.Literal)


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


NARROW = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
"""The dtypes whose exact upcasts a product reads narrow (`narrowed_products`): each value of either is a
float32 exactly, and so is a product of two of them."""

LAYOUT = (jax.lax.reshape_p, jax.lax.transpose_p, jax.lax.broadcast_in_dim_p, jax.lax.squeeze_p,
          jax.lax.rev_p, jax.lax.slice_p, jax.lax.dynamic_slice_p)
"""The primitives whose result holds only its first operand's values, moved: an exact upcast's stay exact."""


class _Upcast(NamedTuple):
    """A float32 value exact in a narrow dtype (`narrowed_products`): `dtype`; the upcast that made it, or
    the value it moved (`LAYOUT`); `source`, the narrow value it upcasts where the upcast made it directly
    and placed it as its source lies, None where a product reads it rounded back from where it lies."""

    dtype: np.dtype
    upcast: jcore.JaxprEqn
    source: jcore.Var | None


def narrowed[**Given, Made](fn: Callable[Given, Made]) -> Callable[Given, Made]:
    """`fn` run as its traced program with its products narrowed (`narrowed_products`): where it is traced,
    under any jit, so a derivative's program holds them as it is derived (row 15786: a launch's wide
    pullback, `wide_pullback`, `dew.nn.derivatives._launched`)."""
    @functools.wraps(fn)
    def run(*args: Given.args, **kwargs: Given.kwargs) -> Made:
        closed, made = jax.make_jaxpr(functools.partial(fn, **kwargs), return_shape=True)(*args)
        program = narrowed_products(closed.jaxpr)
        if program is not closed.jaxpr:
            closed = closed.replace(jaxpr=program)
        flat = jcore.jaxpr_as_fun(closed)(*jax.tree.leaves(args))
        return jax.tree.unflatten(jax.tree.structure(made), flat)

    return run


def wide_pullback(fn: Callable[..., list], primals: Sequence, cotangents: Sequence) -> list:
    """The cotangents of `primals` under `fn` (a list of arrays of them) at its outputs' `cotangents`: JAX's
    reverse program of `fn` (`jax.vjp`), its forward run as typed and its residuals the ones it keeps, each
    in its own dtype (every coefficient the forward's own value, each rounding the forward states taken),
    every sum of its cotangents' routes (a row gathered twice, a value two products read) summed in float32
    from routes no rounding reached, and rounded once after it (`_widened`), as a kernel's pullback sums its
    routes (row 12396; row 15786: Dew's launches' reverse precision policy, `dew.nn.derivatives._launched`);
    the work no sum reads (a dense product's routes, a checkpoint's forward recomputed within it, a Gemma
    norm's rounded normalized rows among it) as typed. Its residuals are the typed reverse program's alone.
    A marked span is entered as a checkpoint is (`_entered`): a declared tangent's rule rounds a route's
    cotangent to its operand's type within its span (a protected projection's, row 13588). Outside the
    policy, their routes rounded as the program states them: an equation the widening does not enter (a
    loop's, a custom VJP's backward (`custom_lin`) or a custom rule's primal, a custom batching rule:
    `_typed_bound`) and a collective (`COLLECTIVES`: a psum across devices among them), a typed boundary whose
    operands, communication and rounding stay its program's, a local sum its value reaches upcasting it."""
    _, pull = jax.vjp(fn, *primals)
    closed = jax.make_jaxpr(pull)(list(cotangents))
    pulled = _widened(closed.jaxpr, closed.consts, list(cotangents), [True] * len(cotangents),
                      [False] * len(closed.jaxpr.outvars), {})
    return [cotangent.astype(primal.dtype) for cotangent, primal in zip(pulled, primals, strict=True)]


def _wide_dtype(dtype) -> np.dtype:
    """`dtype` as a wide linear program carries it (`_widened`): a float narrower than float32 float32, any
    other itself."""
    dtype = np.dtype(dtype)
    return np.dtype(np.float32) if jnp.issubdtype(dtype, jnp.floating) and dtype.itemsize < 4 else dtype


def _wide_value(value):
    """`value` upcast exactly to its wide dtype (`_wide_dtype`), as it is where that is its own."""
    dtype = _wide_dtype(value.dtype)
    return value if dtype == value.dtype else jnp.asarray(value).astype(dtype)


SUMS = (jax.lax.add_p, jax.lax.sub_p, jax.lax.scatter_add_p, jax.lax.reduce_sum_p, jax.lax.cumsum_p,
        jax.lax.select_and_scatter_add_p)
"""The primitives whose result sums its cotangent's routes (`_widened`): beside the AD's own sum of a value's
uses (`add_any`), a scatter of rows (a gathered row's routes), a reduction (a broadcast's), a running sum and
a windowed maximum's scatter (overlapping windows' routes into one input); a sum of two values two
cotangents."""

COLLECTIVES = frozenset(value for value in vars(jax_parallel).values() if isinstance(value, jcore.Primitive))
"""The collectives (every primitive JAX's parallel module defines: a psum, a gather, a permutation, a scatter
of sums): a typed boundary of the wide pullback (`_summed`, `_widened`), its operands and its arithmetic in
the program's own types, what it communicates and how it rounds unchanged; a local sum its value reaches
upcasts it at that use."""

WIDENED_CALLS = (jcore.primitives.remat_p, jcore.primitives.jit_p)
"""JAX's calls whose bodies the widening enters (`_widened_call`), each bound again as the call it was with
its own parameters (a checkpoint's barrier, a jit's shardings and layouts), as Dew's own calls are
(`_entered`); any other call is bound typed."""


def _sums(equation: jcore.JaxprEqn, tangents: Sequence[bool]) -> bool:
    """Whether a linear program's `equation` sums its cotangents' routes (`SUMS`, `add_any`): an addition of
    two of them, any other of the sums of one."""
    if equation.primitive.name == "add_any":
        return True
    if equation.primitive in (jax.lax.add_p, jax.lax.sub_p):
        return sum(tangents) >= 2
    return equation.primitive in SUMS


def _tangency(jaxpr: jcore.Jaxpr, tangent: Sequence[bool]) -> set:
    """The variables of a linear program `jaxpr` that read a tangent (`tangent`, by input)."""
    carried = {var for var, moves in zip(jaxpr.invars, tangent, strict=True) if moves}
    for equation in jaxpr.eqns:
        if any(computed(atom) and atom in carried for atom in equation.invars):
            carried.update(equation.outvars)
    return carried


def _summed(jaxpr: jcore.Jaxpr, tangent: Sequence[bool], needed: Sequence[bool], memo: dict) -> set:
    """The cotangents of a linear program `jaxpr` (its variables a tangent reaches, `tangent` by input) whose
    routes reach a sum (`_sums`) or an output `needed` wide before any rounding the program keeps: each a
    sum's operand, or an operand of an equation whose result is one; an entered call's (`_entered`) and
    a branch's by their bodies', any other call's by none (it runs typed). Each body planned once per
    tangency and need (`memo`, one pullback's)."""
    key = (id(jaxpr), tuple(tangent), tuple(needed))
    if (held := memo.get(key)) is not None:
        return held[1]
    carried = _tangency(jaxpr, tangent)
    summed = {var for var, wide in zip(jaxpr.outvars, needed, strict=True) if wide and computed(var)}
    for equation in reversed(jaxpr.eqns):
        tangents = [computed(atom) and atom in carried for atom in equation.invars]
        if not any(tangents) or equation.primitive in COLLECTIVES:
            # A collective is a typed boundary: no route passes it wide.
            continue
        wanted = [var in summed for var in equation.outvars]
        reached = [False] * len(tangents)
        if (body := called(equation)) is not None:
            if _entered(equation.primitive):
                inner = _summed(body, tangents, wanted, memo)
                reached = [var in inner for var in body.invars]
        elif equation.primitive is jax.lax.cond_p:
            for branch in equation.params["branches"]:
                inner = _summed(branch, tangents[1:], wanted, memo)
                reached = [was or (index > 0 and branch.invars[index - 1] in inner)
                           for index, was in enumerate(reached)]
        elif _sums(equation, tangents) or any(wanted):
            reached = tangents
        summed.update(atom for atom, reach, moves in zip(equation.invars, reached, tangents, strict=True)
                      if reach and moves and isinstance(atom, jcore.Var))
    memo[key] = (jaxpr, summed)  # The program held beside its plan: no id taken again while it is.
    return summed


def _widened(jaxpr: jcore.Jaxpr, consts: Sequence, operands: Sequence, tangent: Sequence[bool],
             needed: Sequence[bool], memo: dict) -> list:
    """`jaxpr`, a linear program over `consts` (its coefficients, the forward's residuals) and `operands`
    (each a tangent where `tangent` says so, else a coefficient), its cotangents' routes summed in float32
    and each rounded once, after its sum: each cotangent on a route to a sum (`_summed`, an output `needed`
    wide among them) carried wide, its roundings dropped, each sum and every equation reading a wide value
    run wide (`_widened_equation`), the next rounding the program states kept; every other equation bound as
    typed (`_bound`), its roundings its own: a route no sum reads (a dense product's), and the forward's work
    a checkpoint recomputes within the program (a Gemma norm's rounded normalized rows). A coefficient is
    held in its own dtype, each use of it in a wide equation widening within that equation; an entered call
    whose body a sum or a wide value reaches widened as the call it was (`_widened_call`), any other bound
    typed, and a branch's bodies widened under its own `cond`, their operands' tangency and their results'
    need passed on."""
    carried = _tangency(jaxpr, tangent)
    summed = _summed(jaxpr, tangent, needed, memo)
    values: dict = {}

    def read(atom):
        if not isinstance(atom, jcore.Literal):
            return values[atom]
        typed = _typed(atom)
        return atom.val if typed is None else np.asarray(atom.val, typed.dtype)

    def wide(value, var) -> bool:
        # A value carried wider than its program types it.
        typed = _typed(var)
        return typed is not None and hasattr(value, "dtype") and value.dtype != typed.dtype

    values.update(zip(jaxpr.constvars, consts, strict=True))
    values.update(zip(jaxpr.invars, operands, strict=True))
    for equation in jaxpr.eqns:
        given = [read(atom) for atom in equation.invars]
        tangents = [computed(atom) and atom in carried for atom in equation.invars]
        wanted = [var in summed for var in equation.outvars]
        widening = any(wide(value, atom) for value, atom in zip(given, equation.invars, strict=True))
        if not any(tangents):
            made = _bound(equation, given)
        elif equation.primitive in COLLECTIVES:
            made = _typed_bound(equation, given)
        elif (body := called(equation)) is not None:
            entered = _entered(equation.primitive) and (widening or _summed(body, tangents, wanted, memo))
            made = (_widened_call(equation, body, given, tangents, wanted, memo) if entered
                    else _typed_bound(equation, given))
        elif equation.primitive is jax.lax.cond_p:
            entered = widening or any(_summed(branch, tangents[1:], wanted, memo)
                                      for branch in equation.params["branches"])
            made = (_widened_cond(equation, given, tangents, wanted, memo) if entered
                    else _bound(equation, given))
        elif any(wanted) or _sums(equation, tangents) or (widening and not _rounding(equation, wanted)):
            made = [_wide_value(value) for value in _widened_equation(equation, given)]
        else:
            # Typed: a route no sum reads, or a rounding the program keeps.
            made = _bound(equation, given)
        values.update(zip(equation.outvars, made, strict=True))
    return [read(atom) for atom in jaxpr.outvars]


def _bound(equation: jcore.JaxprEqn, operands: Sequence, params: Mapping | None = None) -> list:
    """`equation` bound over `operands` as JAX evaluates one (`jax.core.eval_jaxpr`): its parameters as its
    primitive binds them (`get_bind_params`: a staged custom rule's functions rebuilt from its programs) under
    its own context; `params` in place of its own where given. Its results as a list."""
    primitive = equation.primitive
    stated = primitive.get_bind_params(equation.params if params is None else params)
    with equation.ctx.manager:
        made = primitive.bind(*operands, **stated)
    return list(made) if primitive.multiple_results else [made]


def _typed_bound(equation: jcore.JaxprEqn, operands: Sequence) -> list:
    """`equation` of a linear program the widening does not enter (`wide_pullback`), bound in its own types
    (`_bound`): each wide operand rounded to its operand's type first."""
    typed = [operand if (aval := _typed(var)) is None else jnp.asarray(operand, aval.dtype)
             for operand, var in zip(operands, equation.invars, strict=True)]
    return _bound(equation, typed)


def _entered(primitive: jcore.Primitive) -> bool:
    """Whether the widening enters a call of `primitive` (`_widened_call`): JAX's checkpoint and jit
    (`WIDENED_CALLS`), and each of Dew's own calls (`register_call`: a marked span, a declared tangent's rule
    among them), which a pass reads by its kind, never by its arithmetic."""
    return primitive in WIDENED_CALLS or primitive in _OWN["call"]


def _widened_call(equation: jcore.JaxprEqn, body: jcore.Jaxpr, given: list, tangents: list[bool],
                  wanted: list[bool], memo: dict) -> list:
    """An entered call of a linear program (`_entered`) whose body sums its cotangents' routes or reads a
    wide value: bound again as the call it was, with its own parameters, over its body widened (`_widened`),
    so a checkpoint keeps its rematerialization and the barrier its lowering holds where it is
    `differentiated` (`jax.checkpoint` would bind a fresh one without it), a jit its operands' and results'
    shardings and layouts, and a marked span its kind (its program its `call_jaxpr`, as
    `dew.nn.derivatives.marked` binds one). A checkpoint's new constants lead its operands, each held too."""
    def widened(*operands):
        return _widened(body, body.consts, operands, tangents, wanted, memo)

    closed = jax.make_jaxpr(widened)(*given)
    params = equation.params
    if equation.primitive is jcore.primitives.jit_p:
        return _bound(equation, given, {**params, "jaxpr": closed})
    if equation.primitive in _OWN["call"]:
        return _bound(equation, given, {**params, "call_jaxpr": closed})
    held = params["prevent_cse"]
    held = (True,) * len(closed.consts) + held if isinstance(held, tuple) else held
    return _bound(equation, [*closed.consts, *given], {
        **params, "prevent_cse": held, "jaxpr": partial_eval.convert_constvars_jaxpr(closed.jaxpr)})


def _widened_cond(equation: jcore.JaxprEqn, given: list, tangents: list[bool], wanted: list[bool],
                  memo: dict) -> list:
    """A `cond` of a linear program (a platform's choice of a bias's sum among its branches) bound again with
    its own parameters (its branches' platforms among them, by which its lowering prunes the arms it never
    takes) over its branches widened (`_widened_branch`), each traced over the operands as given; typed
    (`_typed_bound`) where a widened branch holds constants of its own, which a `cond` takes as operands."""
    _, *rest = given
    branches = tuple(jax.make_jaxpr(functools.partial(_widened_branch, branch, tangents[1:], wanted, memo))(
        *rest) for branch in equation.params["branches"])
    if any(branch.consts for branch in branches):
        return _typed_bound(equation, given)
    return _bound(equation, given, {**equation.params, "branches": branches})


def _rounding(equation: jcore.JaxprEqn, wanted: Sequence[bool]) -> bool:
    """Whether a linear program's `equation` is a rounding of a value to a float it keeps: a conversion
    between floats whose result no sum needs wide (`_summed`)."""
    return (equation.primitive is jax.lax.convert_element_type_p and not any(wanted)
            and jnp.issubdtype(equation.params["new_dtype"], jnp.floating))


def _widened_equation(equation: jcore.JaxprEqn, given: list) -> list:
    """`equation` of a linear program run wide (`_widened`) over its `given` operands, each upcast here, at
    its use: a rounding of a tangent to a narrow float its operand itself (one placing its value too places
    it, in the wide dtype), a product summed and returned in float32 at least, a scatter of rows traced again
    over its wide operands (its combiner a program of its operands' dtype), a windowed maximum's scatter over
    its wide cotangent and its operand upcast exactly, which its selection compares as it did; one holding
    any other body (a loop's) or a custom rule's linear part (`custom_lin`, its reverse the rule's own) in
    its own types (`_typed_bound`)."""
    primitive, params = equation.primitive, equation.params
    operands = list(map(_wide_value, given))
    if primitive is jax.lax.scatter_add_p:
        # Its combiner is a body of its operands' dtype: traced again here, ahead of the bodies run typed
        # (a gathered row's routes, 256 and -255.5, summed in bf16 to 0).
        operand, indices, updates = operands
        return [jax.lax.scatter_add(operand, indices, updates, params["dimension_numbers"],
                                    indices_are_sorted=params["indices_are_sorted"],
                                    unique_indices=params["unique_indices"], mode=params["mode"])]
    if bodies(equation) or primitive is jcore.primitives.custom_lin_p:
        return _typed_bound(equation, given)
    if (primitive is jax.lax.convert_element_type_p and jnp.issubdtype(operands[0].dtype, jnp.floating)
            and jnp.issubdtype(params["new_dtype"], jnp.floating)):
        target = _wide_dtype(params["new_dtype"])
        if params.get("sharding") is None:
            return [operands[0].astype(target)]
        return _bound(equation, operands[:1], {**params, "new_dtype": target})
    if primitive in (jax.lax.dot_general_p, jcore.primitives.ragged_dot_general_p):
        preferred = params.get("preferred_element_type")
        params = params if preferred is None else {**params, "preferred_element_type": _wide_dtype(preferred)}
    return _bound(equation, operands, params)


def _widened_branch(branch: jcore.Jaxpr, tangent: list[bool], needed: list[bool], memo: dict,
                    *operands) -> list:
    """A branch of a linear program's `cond` carried wide where its sums need (`_widened`), its constants its
    own, every result widened, as each branch's must be one type."""
    return [_wide_value(value) for value in _widened(branch, branch.consts, operands, tangent, needed, memo)]


def narrowed_products(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """`jaxpr` with each product (`dot_general`) whose float32 operands are exact upcasts of one narrow
    dtype's values (`NARROW`), and whose others are that dtype's, reading those operands in that dtype, its
    result dtype its own (`preferred_element_type`): the same products, each exact, summed in float32, at the
    narrow inputs' rate on a tensor core rather than float32's. An operand the upcast made directly is read
    as the value it upcast; one an upcast's value moved to (`LAYOUT`), or one an upcast placed apart from
    its source (its `sharding`), is rounded back where it lies, exactly, its placement kept. A product
    reading any float32 value no upcast made, or stating its algorithm (a `DotAlgorithmPreset` names its
    inputs' dtypes), is left as it is; `jaxpr` itself where none changes. Its own equations alone: a
    product within a nested body reads its body's binders."""
    exact: dict[jcore.Var, _Upcast] = {}
    equations, changed = [], False
    for equation in jaxpr.eqns:
        first = equation.invars[0] if equation.invars else None
        given = first if computed(first) else None
        held = None if given is None else exact.get(given)
        source = None if given is None else _typed(given)
        made = _typed(equation.outvars[0]) if equation.outvars else None
        if (equation.primitive is jax.lax.convert_element_type_p and source is not None and made is not None
                and source.dtype in NARROW and made.dtype == jnp.float32):
            # An upcast that places its value too (`sharding`) is read past only by rounding back its placed
            # value: its source lies where the product would take another placement from.
            placed = equation.params.get("sharding") is not None
            exact[equation.outvars[0]] = _Upcast(jnp.dtype(source.dtype), equation, None if placed else given)
        elif equation.primitive in LAYOUT and held is not None:
            exact[equation.outvars[0]] = held._replace(source=None)
        elif (equation.primitive is jax.lax.dot_general_p and made is not None
              and _states_no_algorithm(equation)):
            operands = equation.invars[:2]
            upcasts = [exact.get(atom) if computed(atom) else None for atom in operands]
            types = [_typed(atom) for atom in operands]
            dtypes = {None if typed is None else jnp.dtype(typed.dtype) if found is None else found.dtype
                      for typed, found in zip(types, upcasts, strict=True)}
            if len(dtypes) == 1 and dtypes <= set(NARROW) and any(upcasts):
                read = []
                for atom, typed, found in zip(operands, types, upcasts, strict=True):
                    if found is None or found.source is not None or typed is None:
                        read.append(atom if found is None or found.source is None else found.source)
                        continue
                    rounded = jcore.Var(typed.update(dtype=found.dtype))
                    params = {**found.upcast.params, "new_dtype": found.dtype}
                    if "sharding" in params:
                        params["sharding"] = None
                    equations.append(found.upcast.replace(invars=[atom], outvars=[rounded], params=params))
                    read.append(rounded)
                params = {**equation.params, "preferred_element_type": made.dtype}
                equation = equation.replace(invars=[*read, *equation.invars[2:]], params=params)
                changed = True
        equations.append(equation)
    return jaxpr.replace(eqns=equations) if changed else jaxpr


def _typed(atom) -> ShapedArray | None:
    """`atom`'s array type (`narrowed_products`); None for a value of no array's type (a token's)."""
    aval = atom.aval
    return aval if isinstance(aval, ShapedArray) else None


def _states_no_algorithm(equation: jcore.JaxprEqn) -> bool:
    """Whether a product's `precision` is none or JAX's precisions alone, no algorithm naming its inputs'
    dtypes (`narrowed_products`)."""
    precision = equation.params.get("precision")
    return precision is None or (isinstance(precision, tuple) and all(
        each is None or isinstance(each, jax.lax.Precision) for each in precision))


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


_LAX = jax.lax
_EXTENDED = jax_primitives
_XLA_METADATA = jax_xla_metadata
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
        # defines in its private module alone and batches as a vectorized operation (train 1368's review).
        (_XLA_METADATA, ("xla_metadata_value_p",))),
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


def loop_programs(equation: jcore.JaxprEqn) -> tuple[jcore.Jaxpr, jcore.Jaxpr]:
    """A while loop's equation's (`jax.lax.while_p`) predicate and body."""
    params = _of(equation, jax.lax.while_p)
    return params["cond_jaxpr"], params["body_jaxpr"]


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
    kind = ShapedArray((), np.dtype(dtype))
    if np.result_type(value) == kind.dtype:
        return np.asarray(value).reshape(-1)[0]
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
    GPU's Lane lowering, its first operand's, reading no stated dtype (`emission._folded`); a conversion as
    JAX folds a constant's (`_converted`). A quotient by zero is every bit set and a remainder by zero its
    dividend, and a signed least integer's quotient by -1 is itself and its remainder 0, as XLA's elemental
    emitter guards them; a caller lowering otherwise (a Mosaic kernel's native division, which leaves them
    undefined) refuses them first (`emission`'s). None for a primitive outside the arithmetic folded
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

def _integral(dtype) -> bool:
    """Whether `dtype` is an integer or boolean one (JAX's 4-bit integers among them)."""
    return jnp.issubdtype(dtype, jnp.integer) or jnp.issubdtype(dtype, jnp.bool_)


def _extended(value) -> bool:
    """Whether `value` is of an extended dtype (a PRNG key's)."""
    return jnp.issubdtype(getattr(value, "dtype", None) or jnp.result_type(value), jax.dtypes.extended)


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
    values = dict(zip(jaxpr.constvars, consts, strict=True)) | dict(zip(jaxpr.invars, given, strict=False))
    pending = dict(zip(jaxpr.invars[len(given):], loads, strict=True))

    def read(atom):
        if isinstance(atom, jcore.Literal):
            return atom.val
        if atom in pending:
            values[atom] = pending.pop(atom)()
        return values[atom]

    for equation in jaxpr.eqns:
        operands = [read(atom) for atom in equation.invars]
        with equation.ctx.manager:
            made = equation.primitive.bind(*operands, **equation.primitive.get_bind_params(equation.params))
        outputs = made if equation.primitive.multiple_results else [made]
        values.update(zip(equation.outvars, outputs, strict=True))
    return [read(atom) for atom in jaxpr.outvars]


def on_tile(jaxpr: jcore.Jaxpr, consts, logical: tuple, tile: tuple, *args) -> list:
    """`jaxpr`, traced at the `logical` shape, evaluated on `args` of the `tile` shape as
    `jax.core.eval_jaxpr` evaluates it: each equation bound by its primitive (`get_bind_params`), a shape
    parameter that is the logical shape the tile's, and a program a parameter holds (a jit's, a custom
    derivative's primal) retraced at the tile's shapes, the equation kept. Its values alone: a caller states
    the derivative (`dew.nn.kernels.norm_swiglu`'s `_Logical`, a row kernel's epilogue on a tile of a row's
    columns; `attention_mosaic_program.BlockPlan.sliced`, an output hook's program on a block of its tile's
    columns)."""
    values = dict(zip(jaxpr.constvars, consts, strict=True)) | dict(zip(jaxpr.invars, args, strict=True))

    def read(atom):
        return atom.val if isinstance(atom, jcore.Literal) else values[atom]

    def shaped(value):
        return tuple(tile) if isinstance(value, tuple) and tuple(value) == logical else value

    def retraced(program: jcore.Jaxpr):
        avals = [jax.ShapeDtypeStruct(tile if aval.shape == logical else aval.shape, aval.dtype)
                 for aval in program.in_avals if isinstance(aval, ShapedArray)]
        return jax.make_jaxpr(
            lambda *operands: on_tile(program, program.consts, logical, tile, *operands))(*avals)

    for equation in jaxpr.eqns:
        given = [read(atom) for atom in equation.invars]
        if equation.primitive is jax.lax.cond_p and not isinstance(given[0], Tracer):
            # A conditional whose index is known (a predicate the activation closes over, a constant in its
            # graph) is the branch it names, run on the tile: Pallas's Triton lowering takes a traced index
            # alone (its rule reads the index's MLIR type; a constant has none).
            branch = equation.params["branches"][int(np.asarray(given[0]))]
            values.update(zip(equation.outvars, on_tile(branch.jaxpr, branch.consts, logical, tile,
                                                        *given[1:]), strict=True))
            continue
        # Each program it runs within it, a call's or each branch's (`programs.with_bodies`), retraced.
        params = with_bodies({key: shaped(value) for key, value in equation.params.items()}, retraced)
        with equation.ctx.manager:
            made = equation.primitive.bind(*given, **equation.primitive.get_bind_params(params))
        outputs = made if equation.primitive.multiple_results else [made]
        values.update(zip(equation.outvars, outputs, strict=True))
    return [read(atom) for atom in jaxpr.outvars]
