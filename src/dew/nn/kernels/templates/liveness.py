"""A kernel body's values as its registers hold them, which its count's live set reads
(`emission._Counting.run`, row 14187): the 32-bit registers a thread holds a value in (`words`), the
slices that are tiles of a living value's registers (`Views`, `viewed`), and the outputs a scope or a call
returns as it was given, its operands' own registers (`passed`)."""

import collections
import functools
import math
from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
from jax import lax
from jax._src import core as jax_core
from jax._src.pallas import primitives as pallas
from jax._src.pallas.mosaic_gpu import core as gpu_core, primitives as gpu
from jax.experimental.mosaic.gpu import fragmented_array as fragments

from dew.nn import programs

_LAYOUT_TYPES = (fragments.TiledLayout, fragments.WGStridedFragLayout, fragments.WGSplatFragLayout)


@functools.cache
def _shaped_words(shape: tuple[int, ...], dtype,
                  layout: (fragments.TiledLayout | fragments.WGStridedFragLayout
                           | fragments.WGSplatFragLayout | None),
                  threads: int) -> int:
    """32-bit registers a thread of `threads` holds an array of `shape`, `dtype`, and `layout` in, cached
    across `_Counting` runs."""
    if jnp.issubdtype(dtype, jax.dtypes.extended):
        return 0
    itemsize = jnp.dtype(dtype).itemsize
    if not shape:
        return max(1, itemsize // 4)
    if dtype == jnp.bool_:
        return math.ceil(math.prod(shape) / (32 * threads))
    if isinstance(layout, fragments.TiledLayout | fragments.WGStridedFragLayout) and lays(layout, shape):
        vectors = math.prod(layout.registers_shape(shape))
        length = layout.vector_length if isinstance(layout, fragments.TiledLayout) else layout.vec_size
        return vectors * math.ceil(length * itemsize / 4)
    if isinstance(layout, fragments.WGSplatFragLayout):
        return max(1, itemsize // 4)
    return math.ceil(math.prod(shape) * itemsize / (4 * threads))


def words(variable, laid: Mapping, threads: int, indexed: frozenset = frozenset()) -> int:
    """The 32-bit registers a thread of `threads` holds `variable` in: a warpgroup accumulator's fp32 share;
    an array its threads' places and constants alone decide (`indexed`) one, each register's value a
    constant beside its lane's term; a predicate array a bit an element; an array's vector registers at its
    layout (`laid`), each its vector's words, else its elements spread over the threads; a floating scalar's
    its words; an integer or predicate scalar (a walk's index, a carry, a slot's parity) none, as the
    register model states none for them (`mosaic.Family.scalar_registers`: addresses alone, row 7095); a
    ref in memory, a barrier or a token none."""
    aval = variable.aval
    if variable in indexed:
        return 1
    if isinstance(aval, gpu_core.WGMMAAbstractAccumulatorRef):
        return _shaped_words(tuple(aval.shape), aval.dtype, None, threads)
    if not isinstance(aval, jax_core.ShapedArray):
        return 0
    if not aval.shape and not jnp.issubdtype(aval.dtype, jnp.floating):
        return 0
    raw = laid.get(variable)
    # A layout its shape does not take (a 16-row decode tile read as WGMMA's 64-row one) is not the one its
    # lowering infers: its elements spread over the threads inside `_shaped_words`.
    layout = raw if isinstance(raw, _LAYOUT_TYPES) else None
    return _shaped_words(tuple(aval.shape), aval.dtype, layout, threads)


def lays(layout: fragments.TiledLayout | fragments.WGStridedFragLayout, shape: tuple[int, ...]) -> bool:
    """Whether `layout` lays out an array of `shape` in registers: a tiled layout whose first tile divides its
    trailing dimensions (`Tiling.tile_shape`'s rule), a strided one of that shape."""
    if isinstance(layout, fragments.WGStridedFragLayout):
        return tuple(layout.shape) == shape
    first = layout.tiling.tiles[0]
    return len(shape) >= len(first) and all(dim % tile == 0 for dim, tile in zip(shape[-len(first):], first,
                                                                                  strict=True))


class Views:
    """A body's slices that are tiles of a value's registers while that value lives (`viewed`), holding none
    of their own until it dies (`released`; row 14187: a dQ and its 32-column slices read as both held): by
    the value backing each (a slice of a view backed by the view's value), and the views of each."""

    def __init__(self):
        self.backed: dict = {}
        self.of: collections.defaultdict = collections.defaultdict(list)

    def __contains__(self, variable) -> bool:
        return variable in self.backed

    def taken(self, equation, owner: Callable) -> None:
        """`equation`'s output a view where it is a slice of tiles (`viewed`) of a value."""
        if not viewed(equation):
            return
        operand = equation.invars[0]
        backing = self.backed.get(operand, owner(operand))
        # One its value's last reader takes is its own from here (`released`, at once).
        self.backed[equation.outvars[0]] = backing
        self.of[backing].append(equation.outvars[0])

    def backing(self, dying: set, last: Mapping, at: int) -> set:
        """The values dying at `at` whose views are read past it."""
        return {value for value in dying & self.of.keys() if any(last.get(view, -1) > at
                                                                  for view in self.of[value])}

    def released(self, dying: set, last: Mapping, at: int) -> set:
        """The views of the values dying at `at` read past it, each its own registers from here."""
        found = set()
        for value in dying & self.of.keys():
            for view in self.of.pop(value):
                del self.backed[view]
                if last.get(view, -1) > at:
                    found.add(view)
        return found


def viewed(equation) -> bool:
    """Whether `equation` is a slice its lowering takes as whole tiles of its operand's registers (Mosaic
    GPU's `FragmentedArray.__getitem__`, no copy): of a variable, keeping every dimension wider than one (a
    single row or column of a wider one, which the warpgroup lowering and Triton's compute by a mask and a
    reduction, is a value of its own)."""
    if equation.primitive is not lax.slice_p or not isinstance(operand := equation.invars[0], jax_core.Var):
        return False
    sliced, whole = equation.outvars[0].aval, operand.aval
    if not isinstance(sliced, jax_core.ShapedArray) or not isinstance(whole, jax_core.ShapedArray):
        return False
    return all(size > 1 or full == 1 for size, full in zip(sliced.shape, whole.shape, strict=True))


def passed(equation) -> list[tuple[jax_core.Var, jax_core.Var]]:
    """Each output of a scope (`run_scoped`) or a call (`programs.called`) that its body returns as one of the
    operands it takes, beside that operand: the operand's own registers, as a call's result that is its
    program's own parameter is its operand's buffer (row 14187: a fused backward's dV accumulator returned
    through its scores' scope, read as a second accumulator, an sm90 d128 dK/dV 278 registers a thread
    against ptxas's 240); a warpgroup accumulator's store's, the accumulator's own."""
    if equation.primitive is gpu.wgmma_accumulator_store_p:
        return [(variable, equation.invars[0]) for variable in equation.outvars
                if not isinstance(variable, jax_core.DropVar)]
    if equation.primitive is pallas.run_scoped_p:
        body = equation.params["jaxpr"]
        inputs = body.constvars if captured_as_constants(equation) else body.invars[:len(equation.invars)]
    elif (body := programs.called(equation)) is not None:
        inputs = body.invars
    else:
        return []
    operands = dict(zip(inputs, equation.invars, strict=True))
    return [(variable, operand) for variable, returned in zip(equation.outvars, body.outvars, strict=True)
            if isinstance(returned, jax_core.Var) and not isinstance(variable, jax_core.DropVar)
            and isinstance(operand := operands.get(returned), jax_core.Var)]


def captured_as_constants(equation) -> bool:
    """Whether a scope's (`run_scoped`'s) operands are its body's constants, else its leading inputs
    (`emission._Counting.scoped`, `passed`)."""
    return bool(equation.invars) and len(equation.params["jaxpr"].constvars) == len(equation.invars)


def read(equation) -> list:
    """`equation`'s operands whose registers it reads: not a warpgroup accumulator its store writes over (a
    value read out of it, `wgmma_accumulator_deref`, holds its registers, its last read)."""
    return equation.invars[1:] if equation.primitive is gpu.wgmma_accumulator_store_p else equation.invars


def first_stored(equations, own: set) -> dict[int, list]:
    """The warpgroup accumulators among `own` (a scope's allocations) each of `equations` writes first, by its
    place, where a store does (`wgmma_accumulator_store`): its scope allocates it unwritten, so it holds no
    registers before then, and its store's value's after (an attention forward's initial accumulator and its
    scope's both counted from the scope's entry, 271 registers a thread where ptxas holds 168)."""
    first: dict[int, list] = collections.defaultdict(list)
    seen: set = set()
    for at, equation in enumerate(equations):
        for atom in equation.invars:
            if isinstance(atom, jax_core.Var) and atom in own and atom not in seen:
                seen.add(atom)
                if equation.primitive is gpu.wgmma_accumulator_store_p and atom is equation.invars[0]:
                    first[at].append(atom)
    return first
