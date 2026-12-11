"""A launch's work by emission: its kernel body's jaxpr, each equation priced in `cost.Work` per warpgroup,
roles' branches resolved by warpgroup index, an equation its lowering drops (`_emitted_equations`) none. A
stated-trip loop counts each trip; the outermost data-decided loop stepping its walk one step
(`Emitted.stepped`), which the launch's stated steps multiply; any other such loop its body once. A
primitive no rule here prices raises (`Unpriced`): the count states every instruction."""

import collections
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import functools
import itertools
import logging
import math
import operator
import threading
import weakref
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import core as jax_core, pjit
from jax._src.lax import control_flow
from jax._src.pallas import core as pallas_core, mpmd, primitives as pallas
from jax._src.pallas.mosaic import primitives as tpu
from jax._src.pallas.mosaic_gpu import core as gpu_core, primitives as gpu
from jax._src.pallas.triton import core as triton_core
from jax._src.state import indexing, primitives as state, types as state_types
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as fragments
from jax.experimental.xla_metadata import set_xla_metadata

from dew.nn import derivative_kinds, programs
from dew.nn.division_primitive import correctly_rounded_divide_p
from dew.nn.kernels import generation, launches, multiprocessor, targets
from dew.nn.kernels.templates import (
    inline_work,
    liveness,
    provenance,
    ranges,
    report,
    resources,
    transfer_work,
)
from dew.nn.kernels.templates.cost import (
    ISSUED_UNITS,
    Chain,
    Stated,
    Work,
    by_buffer,
    issued as issue_slots,
    most,
    rates as unit_rates,
    repeated,
    stored,
    stored_bytes,
    units as unit_seconds,
)
from dew.nn.kernels.templates.count_refs import Arrivals, Barrier, Buffer, Groups, barrier_of, buffer_of
from dew.nn.kernels.templates.emitted import Choice, Emitted, Ending, Role, mean, merged_walk
from dew.nn.kernels.templates.operation_work import (
    ACCURATE_FORMS,
    APPROXIMATE_FORMS,
    APPROXIMATED,
    FREE,
    IEEE_DIVISION,
    KERNEL_FORMS,
    OPERATIONS,
    REDUCTIONS,
    SPECIAL_FUNCTIONS,
    elements_of,
    operation_work,
)
from dew.telemetry.instrumentation import BOUNDED, UNSIZED

_log = logging.getLogger(__name__)


class Unpriced(ValueError):
    """A primitive in a kernel's body no rule of `emitted` prices."""


def priced(jaxpr: jax_core.Jaxpr, forms: Mapping | None) -> bool:
    """Whether `emitted` prices every operation of `jaxpr`, a hook's as its launch's body runs it, its
    special functions in the launch's `forms` (`forms_of` its family's compiler parameters): what admits a
    hook to a launch whose cost its body's count states (`hooks.lowers`), so no launch admits an operation
    its count then refuses or leaves unpriced."""
    try:
        counted = emitted(jaxpr, 1, None, forms=forms)
    except Unpriced:
        return False
    held = (counted.fixed, counted.tiled, counted.ends, counted.only,
            *(step for step in counted.stepped if step is not None))
    return not any(work.unpriced_operations for work in held)


def emitted(body: jax_core.Jaxpr, warpgroups: int, axis: str | None, *, device: Sequence[int] = (),
            forms: Mapping | None = None, issued: float = 1.0,
            cluster: Mapping[str, int] = MappingProxyType({}),
            segments: tuple[float, ...] | None = None, threads: int = resources.THREADS,
            alike: Sequence[Sequence[int]] | None = None) -> Emitted:
    """`body`, a kernel's jaxpr, as each of a program's `warpgroups` warpgroups along `axis` runs it
    (`Emitted`). Operands at indices `device` are device-memory refs, each read and write its bytes' device
    traffic; special functions in `forms` where given (`forms_of`), else one MUFU an element each. A barrier
    wait no landing of its own answers waits for another warpgroup's or an earlier loop trip's landing, its
    roles recounted where a first count found any. Work a consumer's share issues only where it meets its
    group's rows (`derivative_kinds.Issued`) counts at `issued`, the share of its steps whose share does
    (`Stated.issued`). A `cluster` program (CTAs along each axis) counts each CTA's warpgroups at its place
    in it, its roles the cluster's (`Emitted.ctas`): what one CTA alone issues counted once, what each issues
    each's. A walking warpgroup's loops step at its stated `segments` of its walk's steps (`Stated.segments`,
    an equal run of its loops a segment), their mean where None; segments its loops do not divide into raise
    `ValueError`. A role's body runs over `threads` threads: a warpgroup's, a Triton program's warps'. Places
    in a class of `alike` (`Stated.alike`, which must partition them) are counted once, at the class's first,
    each other its role."""
    values = [_DEVICE if at in device else barrier_of(var) or buffer_of(var, at)
              for at, var in enumerate(body.invars)]
    kernel = forms in KERNEL_FORMS.values()
    architecture = generation.lowering_architecture() if kernel else None
    root = layouts(body) if kernel else provenance.Layouts()
    shared = _Shared(forms, Arrivals(), issued, cluster,
                     congruent=provenance.congruences(body) if kernel else {},
                     indexed=provenance.indexed(body, _ELEMENTWISE) if kernel else frozenset(),
                     control=None if architecture is None else architecture.control, threads=threads)
    # Each warpgroup's place: its CTA's index along each cluster axis, its own along `axis`.
    places: list[dict[Hashable, int]] = [
        {**dict(zip(cluster, cta, strict=True)), **({} if axis is None else {axis: index})}
        for cta in itertools.product(*map(range, cluster.values())) for index in range(warpgroups)]

    # Each place's class's first place (`alike`), itself where none is stated.
    first = list(range(len(places)))
    if alike is not None:
        if sorted(at for group in alike for at in group) != first or not all(alike):
            raise ValueError(f"classes {alike} of a launch's places partition none of its {len(places)}")
        first = [min(group) for at in first for group in alike if at in group]

    def counted() -> list[Role]:
        roles: list[Role] = []
        for at, place in enumerate(places):
            if first[at] != at:
                roles.append(roles[first[at]])
                continue
            counting = _Counting(place, shared, root)
            counting.run(body, values)
            roles.append(Role(counting.held(), tuple(counting.walks), counting.tiled, tuple(counting.endings),
                              counting.peak, streamed=counting.streamed, proven=tuple(counting.proven),
                              ordered=counting.ordered, points=tuple(counting.points)))
        return roles

    roles = counted()
    if segments is not None and any(role.walks and len(role.walks) % len(segments) for role in roles):
        raise ValueError(f"a launch states {len(segments)} segments of its walk where its warpgroups walk "
                         f"{sorted({len(role.walks) for role in roles if role.walks})} loops")
    return Emitted(tuple(counted() if shared.arrivals.collected() else roles), frozenset(shared.touched),
                   math.prod(cluster.values()), segments)


_DEVICE = object()
"""A ref in device memory, as `emitted`'s walk holds it (`_Counting.equation` prices its reads and writes)."""


@dataclasses.dataclass(frozen=True)
class _Shared:
    """What every count of one body (`emitted`, each warpgroup's and region's within it) shares: its special
    functions' forms (`forms_of`), barrier arrivals (`Arrivals`), integer residues (`congruent`), the share
    of a walk's steps whose consumer's share issues its products (`Stated.issued`'s, `_Counting.cond`), each
    expanded equation's first-traced expansion (`_Counting.expanded`), accessed buffers (`Emitted.touched`),
    and `emitted`'s cluster (each axis's CTAs: a multicast load's sharers, `transfer_work.multicast`)."""

    forms: Mapping | None
    arrivals: Arrivals
    issued: float = 1.0
    cluster: Mapping[str, int] = MappingProxyType({})
    congruent: Mapping = MappingProxyType({})
    """Its integer scalars' residues (`congruences`): a store's origin within a sector (`_view`)."""
    indexed: frozenset = frozenset()
    """Its arrays its threads' places and constants alone decide (`provenance.indexed`): no registers'
    array (`liveness.words`)."""
    control: multiprocessor.Control | None = None
    """Its control primitives' instructions a warp as its kernel's architecture lowers them
    (`Architecture.control`, `_Counting.controlled`); None where unmeasured, or for no Mosaic GPU kernel."""
    threads: int = resources.THREADS
    """The threads a role's body runs over (`_Counting.threads`): a warpgroup's, or a Pallas Triton program's
    warps' (`triton_warps`), which a value's registers a thread spread over (`liveness.words`)."""
    expansions: dict[int, tuple] = dataclasses.field(default_factory=dict)
    touched: set[int] = dataclasses.field(default_factory=set)
    numbering: "_Numbering" = dataclasses.field(default_factory=lambda: _Numbering())
    """Its static values' numbers (`_Counting.number`), every count of it numbering alike."""


class _Numbering:
    """The value numbers of a body's static values (`_Counting.number`), interned: each a small integer from
    1, a key of integers and its operation's own data alone (`operation`: an operation, its parameters, its
    operands' numbers), so a key is shallow however deep the value it numbers; which numbers are constants
    (of literals alone), whose work the compile folds."""

    def __init__(self) -> None:
        self.ids: dict[Hashable, int] = {}
        self.constants: set[int] = set()

    def of(self, key: Hashable, *, constant: bool) -> int:
        """`key`'s number, a new one the first time it is asked for."""
        if (number := self.ids.get(key)) is None:
            number = self.ids[key] = len(self.ids) + 1
            if constant:
                self.constants.add(number)
        return number

    def literal(self, value) -> int:
        """A literal's number: its value's."""
        held = np.asarray(value)
        return self.of(("literal", str(held.dtype), held.shape, held.tobytes()), constant=True)

    def fresh(self) -> int:
        """A number of its own: a static value its binder names none of (`_Counting.mark`)."""
        return self.of(("bound", len(self.ids)), constant=False)

    def operation(self, equation, given: Sequence["Number"]) -> int:
        """A static equation's number: its primitive, its parameters' structural key (`terms.parameter_key`)
        and its operands' numbers, as the compile's CSE keys it; a constant where its operands are, which
        the compile folds."""
        # The algebra reads this module's counts as it is imported (`expanded`).
        from dew.algebra import terms

        constant = bool(given) and all(number in self.constants for number in given)
        return self.of((equation.primitive, terms.parameter_key(dict(equation.params)), tuple(given)),
                       constant=constant)


_ISSUED = object()
"""Whether a consumer's share issues its products, as a count holds the predicate (`derivative_kinds.Issued`'s
mark, `mosaic.Issuer.issued_unless`) and the branch index a conditional on it converts it to: the
conditional's arms each taken at their share of the walk's steps (`_Counting.cond`)."""


_ELEMENTWISE = OPERATIONS | SPECIAL_FUNCTIONS | {lax.convert_element_type_p, lax.select_n_p,
                                                   lax.integer_pow_p}
"""The operations whose output an array's one layout its operands' holds (`provenance.layouts`)."""


TRITON_FORMS: Mapping = {**{function: Work(exponentials=1) for function in APPROXIMATED},
                         correctly_rounded_divide_p: IEEE_DIVISION}
"""A Pallas Triton kernel's forms (`forms_of`): each special function one exponential an element, as a
kernel of no measured forms; a correctly rounded fp32 division its native `div.rn.f32`
(`division.triton_lowerings`, `IEEE_DIVISION`)."""
_FORMS_BY_KIND: Mapping = {**KERNEL_FORMS, "triton": TRITON_FORMS}
"""Each kernel forms table by its kind (`forms_of`'s), the name a count's key reads it by (`_count_key`)."""


_PRODUCTS = frozenset({gpu.wgmma_ref_p, gpu.tcgen05_mma_p})
"""Tensor-core products whose operands' shapes their transforms state (`_product`)."""

_COPIES = frozenset({gpu.copy_gmem_to_smem_p, gpu.copy_smem_to_gmem_p})
"""Copies between device and shared memory (`_copied`)."""

_ALIASES = frozenset({pjit.reshard_p, jax_core.pvary_p, jax_core.reduced_vary_cast_p,
                      lax.optimization_barrier_p})
"""Primitives that hand back their operands' own registers, each output its operand's: a live set holds one
array for both (`_Counting.run`)."""

_CONTROLS = frozenset({gpu.barrier_wait_p, gpu.barrier_arrive_p, gpu.barrier_arrive_and_wait_p,
                       gpu.wgmma_wait_p, gpu.wgmma_accumulator_deref_p, gpu.wgmma_accumulator_store_p,
                       gpu.commit_smem_p, gpu.commit_group_p, gpu.wait_smem_to_gmem_p})
"""Synchronization that moves and computes nothing whose lowering issues instructions its architecture states
(`Control`, `_Counting.controlled`): its waits, arrivals, product waits and accumulator reads and stores, and
fences of shared memory."""

_TO_TENSOR_MEMORY = frozenset({gpu.async_copy_smem_to_tmem_p, gpu.async_copy_scales_to_tmem_p})
"""Copies from shared into tensor memory, a block-scaled product's scales among them
(`_smem_to_tmem_bytes`)."""


def _unread(work: Work) -> Work:
    """`work` with no copies' reads counted (`Work.device_reads`): a trip's that no bound every trip makes
    holds (`_Counting.loop`)."""
    return dataclasses.replace(work, device_reads=())


def _folded(equation, operands: list) -> list:
    """`equation` over its concrete integer and boolean scalar operands, each admitted at its atom's dtype
    (`programs.admitted`), as its primitive computes it on the GPU (`programs.scalar_folded`): a width's wrap,
    a quotient's truncation and a remainder's sign the program's own; unknown where it computes none, for a
    quotient or remainder by zero or of the least integer by -1, undefined in LLVM's `sdiv` and `srem`
    (Mosaic GPU's integer division), and where Mosaic GPU types it otherwise than XLA (`_typed_alike`)."""
    if not _typed_alike(equation):
        return [None]
    if equation.primitive in (lax.div_p, lax.rem_p) and _undefined(*operands):
        return [None]
    if equation.primitive in _SHIFTS and not 0 <= int(operands[1]) < jnp.iinfo(operands[0].dtype).bits:
        # Poison where Mosaic GPU computes it (MLIR's `shli`, `shrsi`, `shrui`), XLA's saturating fold apart.
        return [None]
    (out,) = equation.outvars
    return [programs.scalar_folded(equation.primitive, operands, equation.params, out.aval.dtype)]


_SHIFTS = frozenset({lax.shift_left_p, lax.shift_right_logical_p, lax.shift_right_arithmetic_p})
"""The shifts, which Mosaic GPU lowers to MLIR's own (`shli`, `shrsi`, `shrui`): poison by an amount past the
operand's width (base review bb25f261d F1)."""


def _typed_alike(equation) -> bool:
    """Whether `equation`'s operands hold one type and it states no output dtype apart from it: where Mosaic
    GPU's lowerings compute it as XLA does. Mosaic GPU types any other by rules of its own, which the fold
    declines rather than restates."""
    types = {np.dtype(atom.aval.dtype) for atom in equation.invars}
    stated = equation.params.get("out_dtype")
    return len(types) <= 1 and (stated is None or {np.dtype(stated)} == types)


def _undefined(dividend: np.generic | np.ndarray, divisor: np.generic | np.ndarray) -> bool:
    """Whether an integer quotient or remainder is undefined in a Mosaic GPU kernel, whose division
    lowers to MLIR's `divsi` and `remsi` (LLVM's `sdiv` and `srem`) or `divui` and `remui`: by zero, or a
    signed least integer by -1. The host's XLA guards and defines both (`programs.scalar_folded` folds them
    its way), so a kernel's fold refuses them here."""
    if divisor == 0:
        return True
    return divisor == -1 and dividend == jnp.iinfo(dividend.dtype).min


_TRANSFORMS = ("acc_transforms_tree", "a_transforms_tree", "b_transforms_tree", "barrier_transforms_tree",
               "a_scale_transforms_tree", "b_scale_transforms_tree", "a_sparse_metadata_transforms_tree")
"""A product's operands' transforms, in the order its trailing operands hold their leaves."""

_EIGHT_BIT = frozenset({jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2)})


def _bytes(aval) -> int:
    return elements_of(aval) * jnp.dtype(aval.dtype).itemsize


def _holding(around: tuple, described: Callable, held: Iterable, handed: Iterable = (),
             outputs: Sequence = (), last: Mapping = MappingProxyType({})) -> tuple:
    """What a count holds where asked (`live_points`): `around`, its enclosing bodies' values, beside its own
    `held` but those `handed` to the body running (`_Counting.handed`), and the `outputs` of an equation read
    past it (`last`), as `described` describes them (`liveness.described`)."""
    handed = set(handed)
    return (*around, *described(value for value in held if value not in handed),
            *described(value for value in outputs if value in last))


def _in_place(equation, dying: set, words: Callable, laid: Mapping) -> int:
    """The registers `equation`'s outputs take of operands it last reads (`dying`), written in place by its
    lowering: an element-wise output an operand's of its shape (fragmented arrays compute it a register at a
    time, each read before its own is written); an mma.sync product its accumulator's; a layout cast's where
    its operand already holds the layout (`laid`: `to_layout` returns its fragments; a relayout holds both);
    a warpgroup accumulator's read its ref's own (`wgmma_accumulator_deref`), a value stored into it its."""
    primitive = equation.primitive
    last = [atom for atom in equation.invars if isinstance(atom, jax_core.Var) and atom in dying]
    if primitive in (gpu.wgmma_accumulator_deref_p, gpu.wgmma_accumulator_store_p):
        return sum(map(words, last))
    if primitive is gpu.mma_p:
        # An mma.sync product's sum written over its accumulator (`D = A B + C`, its first operand), where
        # it reads that accumulator last.
        accumulator = equation.invars[0]
        return words(accumulator) if accumulator in last else 0
    if primitive is gpu_core.layout_cast_p:
        # A cast to the layout its operand already holds is the operand (`to_layout` returns its fragments);
        # a relayout holds both while it moves them.
        (operand,), (output,) = equation.invars, equation.outvars
        layout = laid.get(output)
        same = layout is not None and isinstance(operand, jax_core.Var) and laid.get(operand) == layout
        return words(operand) if same and operand in last else 0
    if primitive not in _ELEMENTWISE or len(equation.outvars) != 1:
        return 0
    shape = getattr(equation.outvars[0].aval, "shape", ())
    if not shape:
        return 0
    reused = max((words(atom) for atom in last if getattr(atom.aval, "shape", ()) == shape), default=0)
    return min(reused, words(equation.outvars[0]))


class _View(NamedTuple):
    """A view of a device buffer as a store into it lays out its elements: its `shape` and element
    `strides`, and the byte offsets within an L2 sector its origin may take (`origins`)."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    origins: frozenset[int]


def _view(ref: state_types.AbstractRef, transforms, residue: Callable) -> _View | None:
    """The view `transforms` (their leaves atoms) take of a device buffer `ref` (its own shape row-major):
    each index a slice keeps its axis (its size, its stride the buffer's times its step) and a scalar drops
    it; its origin each index's start times its stride, whose residues each start's (`residue`: an atom's
    `(offset, step)`, `congruences`) give its byte offsets within a sector. None for any other transform,
    whose lanes' places no rule here reads."""
    inner = ref.inner_aval
    assert isinstance(inner, jax_core.ShapedArray), inner
    shape = tuple(inner.shape)
    strides = tuple(math.prod(shape[axis + 1:]) for axis in range(len(shape)))
    offset, step = 0, 0
    for transform in transforms or ():
        if not isinstance(transform, indexing.NDIndexer) or transform.int_indexer_shape:
            return None
        kept = []
        for index, stride in zip(transform.indices, strides, strict=True):
            start = index.start if isinstance(index, pl.Slice) else index
            held = (int(start), 0) if isinstance(start, int | np.integer) else residue(start)
            if held is None:
                held = (0, 1)
            offset, step = offset + held[0] * stride, math.gcd(step, held[1] * stride)
            if isinstance(index, pl.Slice):
                kept.append((index.size, stride * index.stride))
        shape, strides = tuple(size for size, _ in kept), tuple(each for _, each in kept)
    itemsize = jnp.dtype(inner.dtype).itemsize
    sector = inline_work.SECTOR
    unit = math.gcd(step * itemsize, sector) or sector
    origins = frozenset((offset * itemsize + unit * k) % sector for k in range(sector // unit))
    return _View(shape, strides, origins)


def _tensor(dtype, flops: float) -> Work:
    """A product's `flops` in the tensor cores' mode its operands' `dtype` takes."""
    dtype = jnp.dtype(dtype)
    if dtype in _EIGHT_BIT:
        return Work(fp8_flops=flops)
    if dtype == jnp.float32:
        return Work(tf32_flops=flops)
    return Work(flops=flops)


def _unreffed(aval) -> jax_core.ShapedArray:
    """A ref's value's aval (`AbstractRef.inner_aval`), a value's its own: an array's, shaped."""
    found = aval.inner_aval if isinstance(aval, state_types.AbstractRef) else aval
    if not isinstance(found, jax_core.ShapedArray):
        raise Unpriced(f"a product or copy of no array: {found}")
    return found


def _transformed(aval, tree, leaves: Sequence) -> jax_core.ShapedArray:
    """A ref's aval through its transforms (`tree` of `leaves`), applied in order by JAX's own walk of a
    transform sequence (`state_types.transform_type`, Mosaic GPU's); a member of a ref union (whose own
    value is none) taken from the union first (`ExtractAliasedRef`)."""
    transforms = () if tree is None else tuple(jax.tree.unflatten(tree, leaves))
    if transforms and isinstance(transforms[0], pallas_core.ExtractAliasedRef):
        aval, transforms = transforms[0].transform_type(aval), transforms[1:]
    shaped = _unreffed(aval)
    return _unreffed(state_types.transform_type(transforms, shaped)) if transforms else shaped


def _logical(aval, tree, leaves: Sequence) -> tuple[int, ...]:
    """A ref's shape as a product reads it: its aval through its transforms (`_transformed`)."""
    return tuple(_transformed(aval, tree, leaves).shape)


def _product(equation) -> Work:
    """A tensor-core product's work, `2 m n k` in its operands' mode (`_shape`), and a warpgroup product's
    instructions (`wgmma`: 64 rows, at most 256 columns and 32 bytes of its depth each, PTX ISA's
    `wgmma.mma_async` shapes), each of its warpgroup's warps issuing each (`Work.control`);
    a `tcgen05.mma`'s, one thread's."""
    m, n, k = _shape(equation)
    dtype = _left_dtype(equation)
    work = _tensor(dtype, 2 * m * n * k)
    if equation.primitive is not gpu.wgmma_ref_p:
        return work
    instructions = -(-m // 64) * -(-n // 256) * -(-k * jnp.dtype(dtype).itemsize // 32)
    return dataclasses.replace(work, control=instructions * resources.THREADS)


def _mma(acc, lhs, rows: int | None) -> Work:
    """An mma.sync product's work (`plgpu.mma`), `2 m n k` in its operands' mode, and its warps' instructions
    (`Work.control`): an `mma.sync` per 16 by 8 tile per 32 bytes of its depth (8 of fp64's; Mosaic GPU's
    `k_tile`), each issued by a warp's 32 threads; where bounded by `rows`, only its 16-row blocks before
    them, every one where the bound is unknown."""
    (m, n), k, dtype = acc.shape, lhs.shape[1], jnp.dtype(lhs.dtype)
    if rows is not None:
        m = min(m, max(0, -(-int(rows) // 16) * 16))
    depth = 8 if dtype == jnp.float64 else 32 // dtype.itemsize
    instructions = m // 16 * (n // 8) * (k // depth)
    return dataclasses.replace(_tensor(dtype, 2 * m * n * k), control=instructions * inline_work.WARP)


def _columns(equation) -> float:
    """A product's columns as a waited one's latency counts them (`cost.Chain.columns`): its `n` columns, each
    a step of 128 bytes of its depth (a 16-bit operand 64 deep)."""
    _, n, k = _shape(equation)
    return n * k * jnp.dtype(_left_dtype(equation)).itemsize / 128


def _shape(equation) -> tuple[int, int, int]:
    """A tensor-core product's `m, n, k`: its accumulator `[m, n]` and its left operand `[m, k]` as their
    transforms read them (the trailing `*_transforms_tree` leaves of its operands, `_transforms`)."""
    trees, split = _transforms(equation)
    avals = [variable.aval for variable in equation.invars]

    def leaves(name: str) -> list:
        return [atom.aval for atom in split.get(name, ())]

    m, n = _logical(avals[0], trees.get("acc_transforms_tree"), leaves("acc_transforms_tree"))[-2:]
    k = _logical(avals[1], trees.get("a_transforms_tree"), leaves("a_transforms_tree"))[-1]
    return m, n, k


def _left_dtype(equation):
    """A tensor-core product's left operand's dtype as its transforms read it (a ref union's member's)."""
    trees, split = _transforms(equation)
    left = [atom.aval for atom in split.get("a_transforms_tree", ())]
    return _transformed(equation.invars[1].aval, trees.get("a_transforms_tree"), left).dtype


def _transforms(equation) -> tuple[dict, dict]:
    """A tensor-core product's operands' transforms: each `*_transforms_tree` by its name, and its leaves (the
    equation's trailing operands, in `_TRANSFORMS`' order) by the same name."""
    names = sorted(name for name in equation.params if name.endswith("_transforms_tree"))
    trees = {name: equation.params[name] for name in names}
    held = sum(tree.num_leaves for tree in trees.values() if tree is not None)
    leaves = equation.invars[len(equation.invars) - held:]
    split, at = {}, 0
    order = [name for name in _TRANSFORMS if name in trees]
    if set(order) != set(names):
        raise Unpriced(f"{equation.primitive} names transforms {names} no rule reads")
    for name in order:
        count = 0 if trees[name] is None else trees[name].num_leaves
        split[name], at = leaves[at:at + count], at + count
    return trees, split


def _called(equation, control: multiprocessor.Control, picked: Callable[[Sequence], bool]) -> float:
    """A warpgroup product's call's instructions a warp past its own (`Control.product`) and its tensor
    instructions (`_product`): each shared-memory operand (a ref) its step to each of the call's further
    instructions (`Control.advance`) and, where a ring's slot a walk's counter picks holds it (`picked`
    of its transforms' leaves), its descriptor formed (`Control.descriptor`; one a walk holds whole is
    formed once, outside its loop); a call 256 columns wide its assembler's no-ops (`Control.wide`)."""
    _, n, k = _shape(equation)
    _, split = _transforms(equation)
    dtype = _left_dtype(equation)
    instructions = -(-n // 256) * -(-k * jnp.dtype(dtype).itemsize // 32)
    issued = control.wide * -(-n // 256) if n >= 256 else 0.0
    operands = ((equation.invars[1], "a_transforms_tree"), (equation.invars[2], "b_transforms_tree"))
    for operand, name in operands:
        if isinstance(operand.aval, state_types.AbstractRef):
            issued += (instructions - 1) * control.advance
            issued += control.descriptor if picked(split.get(name, ())) else 0.0
    return issued


def _copied(equation) -> int:
    """A copy's bytes between memories: its shared-memory side's, as its transforms slice it; the operands
    after its source and destination are its barrier (`has_barrier`), then its source's and its destination's
    transforms' leaves."""
    params, avals = equation.params, [variable.aval for variable in equation.invars]
    at = 2 + bool(params.get("has_barrier"))
    sources = params["src_transforms_treedef"].num_leaves
    leaves = {"src": avals[at:at + sources],
              "dst": avals[at + sources:at + sources + params["dst_transforms_treedef"].num_leaves]}
    side = "dst" if equation.primitive is gpu.copy_gmem_to_smem_p else "src"
    shaped = _transformed(avals[0 if side == "src" else 1], params[f"{side}_transforms_treedef"],
                          leaves[side])
    return stored_bytes(shaped.shape, shaped.dtype)


def _smem_to_tmem_bytes(equation) -> int:
    """A copy into tensor memory's shared-memory read bytes (`_TO_TENSOR_MEMORY`): its SMEM source's, as its
    transforms slice it (`smem_tree` leaves after `(smem_ref, tmem_ref)`, rows 9106, 9476)."""
    params, avals = equation.params, [variable.aval for variable in equation.invars]
    smem_tree = params["smem_tree"]
    shaped = _transformed(avals[0], smem_tree, avals[2:2 + smem_tree.num_leaves])
    return stored_bytes(shaped.shape, shaped.dtype)


@dataclasses.dataclass
class _Loop:
    """A loop being counted (`_Counting.loop`): its body's work a trip, and the walk steps a trip runs (its
    marks, `derivative_kinds.WalkStep`, along the branches its warpgroup takes)."""

    work: Work = dataclasses.field(default_factory=Work)
    marks: float = 0
    tiles: float = 0
    streams: float = 0
    exact: bool = True
    """Whether `marks` are the steps every trip marks, not an estimate: no loop within it whose trips the
    count does not run one by one (a while's, one trip counted), no arms or warps marking apart (the most
    taken)."""


def _rewalked(ending: Ending | Choice, walk: Callable[[int], int | None]) -> Ending | Choice:
    """`ending` (a conditional's arms' `Choice`, each of theirs) at the walk `walk` names for its own index
    among its count's walks (`Ending.walk`), one of every step of the walk where it names none."""
    if isinstance(ending, Choice):
        arms = tuple(tuple(_rewalked(each, walk) for each in arm) for arm in ending.arms)
        return ending._replace(arms=arms)
    return ending._replace(walk=None if ending.walk is None else walk(ending.walk))


def _walked_at(walk: int | None, at: int) -> int | None:
    """A walk's index among its caller's (`None` where unaligned), whichever of its own (`at`) an ending
    names."""
    del at
    return walk


def _past(work: Work, base: Work) -> Work:
    """`work`'s units past `base`'s, its paths none (a walk's ends' corrections, `Role.ends`)."""
    return dataclasses.replace(work + repeated(base, -1), chains=())


Number = int | bool
"""A value's number where the program's constants alone decide it (`_Numbering`, `_Counting.number`), else
False; True a binder's static value it names no number of (`_Counting.mark`)."""


class _Counting:
    """A walk of a jaxpr as a warpgroup at `places` runs it (its concrete index along each axis it holds
    one on: its own along its warpgroups' axis, its CTA's along a cluster's, its warp's among its
    warpgroup's where it is one's, `warps`): its work outside its walks (`fixed`) and a step of each walk
    (`walks`), each scalar its indices' arithmetic decides held concretely; within `loops` loops where it
    starts (a conditional's branch, `cond`); what every count of its body shares `shared`'s (`_Shared`)."""

    def __init__(self, places: Mapping[Hashable, int], shared: _Shared, scope: provenance.Layouts, *,
                 loops: int = 0,
                 lanes: int | None = None, hoisted: dict[tuple, Work] | None = None, sites: Sequence = (),
                 guaranteed: bool = True, issuing: bool | None = None, around: int = 0,
                 around_held: tuple = (), leaving: jax_core.Jaxpr | None = None,
                 numbered: set[int] | None = None):
        self.places, self.shared, self.scope = places, shared, scope
        # The body of the innermost loop it counts a trip of, whose landings its waits read first.
        self.leaving = leaving
        # The registers a thread holds around the equation being counted: its enclosing bodies' values live
        # at it, its operands among them, held through the bodies it runs (`run`); the most it held at once
        # (`peak`); and how many of the next body's last inputs it allocates (`allocated`, a scope's refs),
        # the only inputs a body counts as its own.
        self.around, self.peak, self.allocated = around, around, 0
        # The values those registers hold where asked (`live_points`): around it, and at each program point
        # it passes (`rose`).
        self.around_held, self.points = around_held, []
        # The inputs its next run is handed to free (`run`'s `handed`): a call's operands it reads last;
        # a scope's where they are its body's constants (`scoped`).
        self.handing: tuple[tuple[int, ...], ...] = ()
        self.handed_constants: tuple[tuple[int, ...], ...] = ()
        # Whether its consumer's share issues its products, where an arm of a conditional on it holds it
        # (`cond`, `_ISSUED`): a predicate of the same share within the arm its known value (`marked`).
        self.issuing = issuing
        # Whether every path its data may take runs it: none within an arm of a conditional its data decides,
        # whose copies' reads count none (`Work.device_reads`, a bound on a launch's rereads).
        self.guaranteed = guaranteed
        # Static work inside a loop, by its site: computed once outside every loop, as the compiler hoists
        # it, whichever trip or arm of whichever trial reaches it (`hoist`), so every count within that loop
        # shares it; a conditional's arm outside every loop hoists into its own, its arm's. A site is its
        # call path, the equations being counted within (`sites`) and its own, so a cached body's two calls
        # are two sites.
        self.hoisted = {} if hoisted is None else hoisted
        # Value numbers of the static work it counted (`hoist`): an equation computing one again (the same
        # operation of the same static values) counts once, as the compile computes it once (row 15676);
        # every count it dominates shares it (a loop's trips, a call's body; a conditional's arm outside
        # every loop its own).
        self.numbered = set() if numbered is None else numbered
        self.sites = list(sites)
        # The warp of its warpgroup whose 32 lanes run its body where a warp mesh's role runs it
        # (`plgpu.warp_map`), None where its warpgroup's 128 do.
        self.lanes = lanes
        # Whether its target's assembler fuses a multiply into the add that alone reads it (`fused`): a
        # CUDA multiprocessor's ptxas; a TPU's VPU runs them as two operations.
        self.fuses = generation.gpu_target().architecture.multiprocessor is not None
        self.fixed = Work()
        self.walks: list[Work] = []
        self.ordered = True
        # The steps a program walks each walk where the count proves them (`_proven`), else None.
        self.proven: list[float | None] = []
        self.tiled = Work()
        # Its stream's step's work (`Role.streamed`), a producer's.
        self.streamed = Work()
        # Its walks' loops' end trips' work past steady ones' and how their trips follow from their steps
        # (`Role.endings`).
        self.endings: list[Ending | Choice] = []
        self.loops = [_Loop() for _ in range(loops)]
        # The variables the program's constants alone decide (`run`, `_static`) by their value numbers
        # (`number`), and the provenance of the last body's outputs it ran (their numbers, False where none).
        self.numbers: dict[jax_core.Var, int] = {}
        self.returned: list[Number] | None = None
        self.used: tuple[bool, ...] = ()
        # The products it issued and has not waited on (each one's columns, `_columns`), and what lands on
        # each barrier it will wait on: products committed to it, copies arriving on it (`waited`), by the
        # barrier's allocation where the count holds it (`Barrier`).
        self.issued: list[float] = []
        self.landing: dict[Barrier | Groups | jax_core.Var, Chain] = {}
        # Its work since each one-slot cp.async group in flight was committed, which its copy runs under.
        self.tails: dict[Groups, Work] = {}
        # The slots of each barrier its copies landed on, as their transforms name them (`_slot`): a wait on
        # one of them waits for a copy it issued at once, which no stage of the ring hides (row 12369).
        self.slots: dict[Barrier | jax_core.Var, set[tuple]] = {}

    def add(self, work: Work) -> None:
        # The warpgroup's work in its order: its paths followed one by the next (`Work.then`).
        if self.loops:
            self.loops[-1].work = self.loops[-1].work.then(work)
        else:
            self.fixed = self.fixed.then(work)
        self.tailed(work)

    def tailed(self, work: Work) -> None:
        # Issued past each one-slot cp.async group in flight (`tails`): an equation's, a loop's.
        self.tails = {groups: tail.then(work) for groups, tail in self.tails.items()}

    @property
    def groups(self) -> Groups:
        return Groups(tuple(sorted(self.places.items(), key=repr)))

    def waited(self, equation, values: list) -> None:
        """A wait the warpgroup's path runs through: products drained (`wgmma_wait`, the oldest past the `n`
        it lets fly), or a barrier's phase (its committed products and copies; else what another warpgroup
        or an earlier trip lands on it, `Arrivals`; else another warpgroup's arrival, a round trip). What
        lands on a barrier is recorded at commit or copy, by its allocation (`Barrier`, `values`'s). A
        product waited a trip after it issued waits no path here: its trip's work hid it."""

        def barrier(at: int):
            return values[at] if isinstance(values[at], Barrier) else equation.invars[at]

        primitive = equation.primitive
        if primitive in _PRODUCTS:
            self.issued.append(_columns(equation))
        elif primitive is gpu.wgmma_wait_p:
            drained = self.issued[:max(0, len(self.issued) - equation.params["n"])]
            self.issued = self.issued[len(drained):]
            if drained:
                self.add(Work(chains=(Chain(products=len(drained), columns=sum(drained)),)))
        elif primitive is gpu.tcgen05_commit_arrive_p:
            committed = Chain(products=len(self.issued), columns=sum(self.issued))
            self.landing[barrier(0)] = self.landing.get(barrier(0), Chain()).then(committed)
            self.issued = []
        elif primitive is gpu.barrier_arrive_and_wait_p:
            # A named hardware barrier's rendezvous (`plgpu.CtaBarrier`): every arriving warpgroup's work
            # before it, one barrier in the chain.
            self.add(Work(chains=(Chain(barriers=1),)))
        elif primitive is gpu.barrier_wait_p:
            landed = self.landing.pop(barrier(0), None)
            leaves = equation.params["transforms_treedef"].num_leaves
            waited = transfer_work.slot(equation.invars[1:1 + leaves])
            if landed is not None and waited in self.slots.pop(barrier(0), set()):
                # Waited on the slot it was just copied into: no turn of the ring between, nothing hidden.
                landed = landed.whole()
            arrived = () if landed is not None else self.shared.arrivals.arriving(barrier(0), self.leaving)
            self.add(Work(chains=(landed,) if landed is not None else arrived or (Chain(barriers=1),)))
        elif primitive is gpu.wait_gmem_to_smem_p:
            self.drained(equation.params["n"])

    def grouped(self, depth: int, copied: float) -> None:
        """A cp.async group committed (a copy into shared memory with no barrier, or an inlined body's copies
        committed as one, `gathered.BlockCopies`) into a ring of `depth` slots, in flight until a wait drains
        it (`drained`): the groups a wait drains together, issued one after another, wait one copy's latency
        and their bytes; a one-slot ring's whole, past what the warpgroup issues before the wait
        (`exposed`)."""
        groups = self.groups
        self.landing[groups] = landed = transfer_work.joined_groups(self.landing.get(groups), depth, copied)
        if landed.whole_copies:
            self.tails[groups] = Work()
        else:
            self.tails.pop(groups, None)

    def committed(self, committed: list[tuple[Chain, Work | None]], tails: list[dict] | None,
                  taken: Callable) -> None:
        """A conditional's arms' cp.async groups (`committed`: each committing arm's, with its work since its
        commit) its warpgroup's past it, so a wait after it drains them: one arm's with its work past it,
        several arms' the most bytes through the shallowest ring with none. Each group in flight before it
        credited its arms' work only where they are a share's (`_ISSUED`, `tails` each arm's), its walk's
        expected work (`taken`); where its data decides, none, as an arm a copy outlasts may have run."""
        groups = self.groups
        if tails is not None:
            self.tails = {held: taken([each.get(held, work) for each in tails])
                          for held, work in self.tails.items()}
        if committed:
            self.landing[groups] = landed = transfer_work.joined_groups(
                self.landing.get(groups), min(group.stages for group, _ in committed),
                max(group.copy_bytes + group.whole_copy_bytes for group, _ in committed))
            tail = committed[0][1] if len(committed) == 1 and landed.whole_copies else None
            self.tails.pop(groups, None) if tail is None else self.tails.update({groups: tail})

    def in_flight(self) -> dict:
        """What its trip leaves in flight (`landing`), its cp.async groups' copies past its work since their
        commit (`exposed`)."""
        return {held: self.exposed(held, chain) if isinstance(held, Groups) else chain
                for held, chain in self.landing.items()}

    def exposed(self, groups: Groups, landed: Chain) -> Chain:
        """`landed` (copies of `groups` in flight) waited past the work issued since their commit (`tails`):
        a one-slot ring's copies run under its products, adds and issue (its slot refilled before the step's
        last products, `rings.ReleasedSlots`), so they wait out only their latency's excess over that work's
        tensor and issue seconds (`Chain.exposed`; one warpgroup's work plus its block's others' adds). Whole
        where nothing was issued since or the part measured no copy's latency; a ring's as they are."""
        tail, target = self.tails.pop(groups, None), generation.gpu_target()
        if tail is None or not landed.whole_copies or target.copy_latency is None:
            return landed
        ran, (fixed, per_byte) = unit_seconds(tail, unit_rates(target, device=False))[0], target.copy_latency
        if not (hidden := ran.tensor + ran.issue):
            return landed
        latency = landed.whole_copies * fixed + landed.whole_copy_bytes * per_byte
        return dataclasses.replace(landed, whole_copies=0.0, whole_copy_bytes=0.0,
                                   exposed=landed.exposed + max(0.0, latency - hidden))

    def drained(self, pending: int) -> None:
        """A wait for the thread's cp.async groups but the latest `pending` (`plgpu.wait_gmem_to_smem`, or
        `gathered.WaitGroup` where a walk's consumers meet past it): where none stays pending, every group
        this count committed, else what an earlier trip of its walk left in flight, none where nothing is.
        Where some stay, none priced and the ledger cleared: one merged landing tells a prefetching walk's
        `pending` newest groups from the rest by nothing."""
        groups = self.groups
        landed = self.landing.pop(groups, None)
        if pending:
            self.tails.pop(groups, None)
            return
        if landed is not None:
            landed = self.exposed(groups, landed)
        arrived = () if landed is not None else self.shared.arrivals.arriving(groups, self.leaving)
        if landed is not None or arrived:
            self.add(Work(chains=(landed,) if landed is not None else arrived))

    def inlined_groups(self, params: Mapping, invars: Sequence) -> None:
        """An inlined body's cp.async groups: a block's copies committed as one (`gathered.BlockCopies`, over
        `(source, slot)`, the slot's bytes into its ring, `transfer_work.slot_ring`), a wait for all but the
        latest few (`gathered.WaitGroup`); any other's none."""
        from dew.nn.kernels.templates import gathered  # it builds on the rings whose walks this counts

        body = params["mgpu_fn"]
        if isinstance(body, gathered.WaitGroup):
            self.drained(body.pending)
        elif isinstance(body, gathered.BlockCopies):
            # Its slot viewed as `_inlined` views it, its transforms applied.
            leading = params["pytree_args"].num_leaves
            _, transforms = params["pytree_ref_transforms"].unflatten(
                [variable.aval for variable in invars[leading:]])
            slot = invars[1].aval
            viewed = functools.reduce(lambda aval, transform: transform.transform_type(aval),
                                      transforms or (), slot)
            if isinstance(viewed, state_types.AbstractRef):
                viewed = viewed.inner_aval
            self.grouped(transfer_work.slot_ring(slot, transforms or ()), _bytes(viewed))

    def rose(self, words: int, held: Callable[[], tuple]) -> None:
        """A program point holding `words`: its `peak` past them where it is less, and the point, what it
        holds there (`held()`), where asked (`live_points`)."""
        self.peak = max(self.peak, words)
        if _LIVE_POINTS.get():
            self.points.append(liveness.Point(words, held()))

    def took(self, count: "_Counting") -> None:
        """The count of a body it runs (a trip's, a warp's, an arm's): its peak (`rose`) and its points."""
        self.peak = max(self.peak, count.peak)
        self.points.extend(count.points)

    def run(self, jaxpr: jax_core.Jaxpr, values: list, constants: Sequence = (),
            static: Sequence[Number] = (), constant_static: Sequence[Number] = (),
            used: Sequence[bool] | None = None) -> list:
        """Count `jaxpr` given its inputs' concrete `values` (None where unknown), which are `static` (none
        where not given), and its constants' (`constvars`) where its caller binds them (a scoped body's,
        `run_scoped`'s operands, `constant_static` theirs); its outputs' concrete values and which are static
        (`returned`). A value is static where the program's own constants alone decide it (`_static`),
        whatever the count holds of it: a trip's place the count holds concretely is none (`ranges.Place`).
        Only outputs `used` (each where None) are read past it: its lowering drops what reaches none."""
        held = dict(zip(jaxpr.invars, values, strict=True))
        if constants:
            held.update(zip(jaxpr.constvars, constants, strict=True))
        self.bind(jaxpr, static, constant_static)

        def read(atom):
            if isinstance(atom, jax_core.Literal):
                # A literal's value is a host array (`literals.TypedNdArray`), 0-d for a scalar,
                # held at its own dtype as the program computes with it.
                return np.asarray(atom.val)[()] if np.ndim(atom.val) == 0 else atom.val
            return held.get(atom)

        equations, live, own, root, last = self.lifetimes(jaxpr, used)

        def owner(atom):
            return root.get(atom, atom)

        words = functools.cache(functools.partial(liveness.words, laid=self.scope, threads=self.threads,
                                                  indexed=self.shared.indexed))
        around, enclosing, around_held = self.around, self.scope, self.around_held
        held_values = functools.partial(liveness.described, laid=self.scope, threads=self.threads,
                                        indexed=self.shared.indexed,
                                        defining=functools.cache(functools.partial(liveness.definitions,
                                                                                   equations)))
        # The values it holds itself (its own refs, its equations' outputs, the inputs its caller hands it,
        # `owned`): its other inputs are its caller's, held there, which no reading of them here frees. An
        # accumulator its scope allocates holds registers from its first store (`liveness.first_stored`).
        stored = liveness.first_stored(equations, set(own))
        unwritten = {ref for refs in stored.values() for ref in refs}
        kept = {variable for variable in own if variable in last and variable not in unwritten}
        holding = sum(map(words, kept))
        self.rose(around + holding, functools.partial(_holding, around_held, held_values, kept))
        products: set = set()
        views = liveness.Views()
        # Each reduction's outputs by what it computes (`_computes`): one repeating it computes nothing, as
        # the lowering's CSE merges it (Mosaic GPU's `canonicalize,cse`).
        computed: dict = {}
        for at, equation in enumerate(equations):
            computes = _computes(equation)
            if computes is not None and (first := computed.get(computes)) is not None:
                held.update(zip(equation.outvars, (held.get(variable) for variable in first), strict=True))
                for variable, original in zip(equation.outvars, first, strict=True):
                    self.mark(variable, self.number(original))
                continue
            if computes is not None:
                computed[computes] = equation.outvars
            values = [read(atom) for atom in equation.invars]
            # Its operands' value numbers (`number`), and which outputs past it read (`expansion`).
            given = [self.number(atom) for atom in equation.invars]
            self.used = tuple(live.get(variable, 0) > 0 for variable in equation.outvars)
            self.returned = None
            self.sites.append(id(equation))
            # Everything live here, its operands among them, held around a body it runs.
            operands = {atom for atom in equation.invars if isinstance(atom, jax_core.Var)}
            dying = {owner(atom) for atom in operands if last.get(owner(atom)) == at} & kept
            views.taken(equation, owner)
            # A value its views outlive held here, none of it handed to a body or written over in place.
            freed = dying - views.backing(dying, last, at)
            self.handing, handed = self.handed(equation, freed, owner)
            handed_words = sum(map(words, handed))
            self.around = around + holding - handed_words
            if _LIVE_POINTS.get():
                self.around_held = _holding(around_held, held_values, kept, handed)
            if enclosing.regions:
                self.scope = enclosing.regions.get(id(equation), enclosing)
            try:
                outputs = self.moved(equation, values, live) or self.equation(equation, values, given)
            finally:
                self.scope = enclosing
                self.sites.pop()
                self.around, self.handing, self.handed_constants = around, (), ()
                self.around_held = around_held
            # Its outputs but aliases' and a store's old value no equation reads (a ref's `swap`), whose
            # load the lowering drops.
            made = sum(words(variable) for variable in (*equation.outvars, *stored.get(at, ()))
                       if not isinstance(variable, jax_core.DropVar) and variable not in root
                       and variable not in views
                       and (equation.primitive is not state.swap_p or variable in last))
            # Its outputs in the registers of operands it reads for the last time where its lowering writes
            # them in place (`_in_place`).
            self.rose(around + holding + made - handed_words
                      - _in_place(equation, {atom for atom in operands if owner(atom) in freed}, words,
                                  self.scope),
                      functools.partial(_holding, around_held, held_values, kept, handed, equation.outvars,
                                        last))
            made_here = {variable for variable in (*equation.outvars, *stored.get(at, ()))
                         if last.get(variable, -1) > at and variable not in root and variable not in views}
            made_here |= views.released(dying, last, at)
            holding += sum(map(words, made_here)) - sum(map(words, dying))
            kept = (kept | made_here) - dying
            held.update(zip(equation.outvars, outputs, strict=True))
            # A body it ran here states its outputs' provenance; else the operation's own (`numbered`).
            for variable, known in zip(equation.outvars, self.numbered_outputs(equation, given), strict=True):
                self.mark(variable, known)
            self.fused(equation, outputs, live, products)
        self.returned = [self.number(atom) for atom in jaxpr.outvars]
        return [read(atom) for atom in jaxpr.outvars]

    def lifetimes(self, jaxpr: jax_core.Jaxpr, used: Sequence[bool] | None) -> tuple:
        """`run`'s reading of `jaxpr`'s values' lifetimes: the equations its lowering emits for the outputs
        read past it (`used`), how often each variable is read, the values it owns and the names one value
        goes by (`owned`), and each value's last reader, the reductions the lowering merges reading none."""
        # The equations the lowering emits (`_emitted_equations`), and how often a later one of them or the
        # jaxpr's outputs read each variable: a swap's old value is live where read, and a multiply an add
        # alone reads fuses with it (`fused`).
        returned = tuple(atom for at, atom in enumerate(jaxpr.outvars) if used is None or used[at])
        equations = _emitted_equations(jaxpr, returned)
        live = collections.Counter(atom for atoms in (*(equation.invars for equation in equations),
                                                      returned)
                                   for atom in atoms if isinstance(atom, jax_core.Var))
        # Each value whose registers are another's (`root`: an alias's output its operand's, `_ALIASES`; a
        # scope's or call's that its body returns as it was given, `liveness.passed`; a reduction repeating
        # an earlier one's outputs the earlier one's, merged by the lowering's CSE, `_computes`) resolved
        # before any lifetime is read, so a value lives to the last reader of any name it goes by and is
        # released once. Its inputs its caller's operands, held there through it (`around`), but the refs
        # it allocates and those its caller hands it (`owned`), one value where the caller hands one value
        # at several names.
        allocated, self.allocated = self.allocated, 0
        own, root = self.owned(jaxpr, allocated)
        # The repeated reductions the lowering merges, which read nothing of their own.
        merged = _rooted(equations, root)

        def owner(atom):
            return root.get(atom, atom)

        # Each value's last reader (the outputs' after every equation), and the registers a thread holds its
        # live values in: its inputs (a loop trip's constants to the end) and constants it reads, each
        # equation's outputs from it to their last reader.
        last = {owner(atom): at for at, equation in enumerate(equations) if at not in merged
                for atom in liveness.read(equation) if isinstance(atom, jax_core.Var)}
        last.update((owner(atom), len(equations)) for atom in returned if isinstance(atom, jax_core.Var))
        return equations, live, own, root, last

    def bind(self, jaxpr: jax_core.Jaxpr, static: Sequence[Number],
             constant_static: Sequence[Number]) -> None:
        """`jaxpr`'s inputs and constants static as their binder numbers them (`mark`), each binding
        rewritten as it is bound, so a jaxpr run again (a call's, shared by its callers) holds none of an
        earlier run's."""
        for variables, flags in ((jaxpr.invars, static), (jaxpr.constvars, constant_static)):
            for at, variable in enumerate(variables):
                self.mark(variable, flags[at] if at < len(flags) else False)

    def numbered_outputs(self, equation, given: Sequence[Number]) -> list[Number]:
        """`equation`'s outputs' numbers: as a body it ran states them (a call's, a scope's, a branch's,
        `returned`), else the operation's own where static (`_static`), each by the operation's number
        (`_Numbering.operation`) and its place among the outputs."""
        count = len(equation.outvars)
        if self.returned is not None and len(self.returned) == count:
            return self.returned
        if not _static(equation, given):
            return [False] * count
        numbering = self.shared.numbering
        operation = numbering.operation(equation, given)
        return [numbering.of((operation, index), constant=operation in numbering.constants)
                for index in range(count)]

    def number(self, atom) -> Number:
        """`atom`'s value number where the program's constants alone decide it (`_static`): a literal's its
        value's, a variable's the one bound to it (`mark`); False where they do not."""
        if isinstance(atom, jax_core.Literal):
            return self.shared.numbering.literal(atom.val)
        return self.numbers.get(atom, False)

    def mark(self, variable, number: Number) -> None:
        """`variable` static under `number` (True: under a number of its own, its binder naming none), else
        not static."""
        if number is True:
            self.numbers[variable] = self.shared.numbering.fresh()
        elif number:
            self.numbers[variable] = number
        else:
            self.numbers.pop(variable, None)

    def fused(self, equation, outputs: list, live: collections.Counter, products: set) -> None:
        """A counted floating multiply (not a constant) whose output one equation alone reads (`live`)
        is kept in `products`; a counted add or subtract reading one of its own shape, an element each, fuses
        with it into one FFMA an element: its counted operations become `Work.fused_multiply_adds` in the
        same count, however many operands are products. A scalar product added to a row's every element
        fuses none; a target whose assembler fuses none (`fuses`) counts both."""
        primitive = equation.primitive
        if not self.fuses or primitive not in (lax.mul_p, lax.add_p, lax.sub_p):
            return
        (output,) = equation.outvars
        if (not jnp.issubdtype(output.aval.dtype, jnp.floating) or outputs[0] is not None
                or output in self.numbers):
            return
        if primitive is lax.mul_p:
            if live[output] == 1:
                products.add(output)
        elif any(isinstance(atom, jax_core.Var) and atom in products
                 and getattr(atom.aval, "shape", ()) == getattr(output.aval, "shape", ())
                 for atom in equation.invars):
            added = elements_of(output.aval)
            self.add(Work(operations=-added, fused_multiply_adds=added))

    def computed(self, equation) -> Work:
        """An arithmetic equation's work (`operation_work`), a reduction's beside it its exchange across the
        lanes its operand's layout spreads it over where its provenance names that layout (`_butterfly`)."""
        layout = self.scope.get(equation.invars[0]) if equation.primitive in REDUCTIONS else None
        if isinstance(layout, fragments.TiledLayout):
            reduced = _laid_reduction(layout, equation.invars[0].aval, equation.params["axes"], self.threads,
                                      equation.primitive, generation.lowering_capability())
            if reduced is not None:
                return reduced
        return operation_work(equation.primitive, [variable.aval for variable in equation.invars],
                              [variable.aval for variable in equation.outvars], equation.params,
                              generation.gpu_target(), forms=self.shared.forms)

    def moved(self, equation, values: list, live: collections.Counter) -> list | None:
        """A read or write of a ref in device memory (`emitted`'s `device`) counted as the bytes it moves,
        its outputs unknown; None for any other equation. A read and a swap read the old value where it is
        `live` (a later equation or the jaxpr's outputs read it: a swap a load and a store, as Triton lowers
        it), a swap a store alone where it is dropped."""
        primitive = equation.primitive
        if primitive not in (state.get_p, state.swap_p) or not values or values[0] is not _DEVICE:
            return None
        old = equation.outvars[0]
        read = _bytes(old.aval) if old in live else 0
        written = _bytes(equation.invars[1].aval) if primitive is state.swap_p else 0
        self.add(Work(device_bytes=read + written))
        return [None] * len(equation.outvars)

    def held_values(self, equation, values: list) -> list | None:
        """The outputs of an equation whose values the count holds (each one, else None for any other): a
        warpgroup's or a warp's index (`place`), a share's predicate as the index its conditional branches
        on (`_ISSUED`), a fold of known scalars (`_folded`, a conversion's work counted), a trip's place
        (`_placed`), a platform's branch, a divisibility hint's operand, and a known choice among known
        values."""
        primitive, params = equation.primitive, equation.params
        if primitive is lax.axis_index_p:
            return [self.place(params["axis_name"])]
        if primitive is lax.convert_element_type_p and values[0] is _ISSUED:
            return [_ISSUED]
        if primitive is lax.convert_element_type_p and equation.invars[0].aval.dtype == params["new_dtype"]:
            # Its own dtype (a weak type made strong, which computes nothing): its operand's place or bound
            # as it holds it, so a guard on a weak counter (`index + 1 < trips`) is read at the trip's place.
            operand = values[0]
            if isinstance(operand, ranges.Place | ranges.Same):
                return [operand]
        if (primitive in programs.SCALAR_FOLDED and values and (operands := programs.admitted(
                values, [atom.aval.dtype for atom in equation.invars])) is not None):
            if primitive is lax.convert_element_type_p:
                self.add(operation_work(primitive, [atom.aval for atom in equation.invars],
                                        [atom.aval for atom in equation.outvars], params,
                                        generation.gpu_target(), forms=self.shared.forms))
            return _folded(equation, operands)
        if (placed := _placed(primitive, values)) is not None:
            return [placed]
        if primitive is control_flow.platform_index_p:
            # The platform a program lowers for, its compile's choice: the priced target's, so a platform's
            # branch (`lax.platform_dependent`) counts as its own runs.
            return [_platform_branch(params["platforms"])]
        if primitive is pallas.multiple_of_p:
            # A divisibility hint: its operand's value, nothing computed.
            return [values[0]]
        if (primitive is lax.select_n_p and programs.integral_scalar(values[0])
                and all(value is not None for value in values[1:])):
            return [values[1 + int(values[0])]]
        return None

    def equation(self, equation, values: list, given: list[Number]) -> list:
        primitive, params = equation.primitive, equation.params
        unknown = [None] * len(equation.outvars)
        self.waited(equation, values)
        if (held := self.held_values(equation, values)) is not None:
            return held
        if _static(equation, given):
            # Of the program's constants alone: hoisted out of every loop it lies in, computed once (`hoist`),
            # else where its path runs it. A call of them runs on, its body's folds the values a later guard
            # reads.
            # Of literals alone the compile folds it, nested or inline: none.
            numbering = self.shared.numbering
            number = numbering.operation(equation, given)
            if primitive in _ARITHMETIC and number not in numbering.constants:
                self.hoist(operation_work(primitive, [variable.aval for variable in equation.invars],
                                          [variable.aval for variable in equation.outvars], params,
                                          generation.gpu_target(), forms=self.shared.forms), number)
            return unknown
        if primitive in _ARITHMETIC:
            self.add(self.computed(equation))
        elif primitive in _PRODUCTS:
            self.add(_product(equation) + self.controlled(equation))
        elif primitive is gpu.mma_p:
            bound = values[3] if len(values) > 3 and programs.integral_scalar(values[3]) else None
            self.add(_mma(equation.invars[0].aval, equation.invars[1].aval, bound))
        elif primitive in _COPIES:
            self.add(self.copy(equation, values))
        elif primitive in _TO_TENSOR_MEMORY:
            self.add(Work(shared_bytes=_smem_to_tmem_bytes(equation)))
        elif primitive in (tpu.dma_start_p, tpu.dma_wait_p):
            # A TPU core's copy between HBM and VMEM: bytes at start, guaranteed HBM->VMEM reads at wait.
            copied = _bytes(params["tree"].unflatten([variable.aval for variable in equation.invars])[1])
            if primitive is tpu.dma_start_p:
                self.add(Work(device_bytes=copied, shared_bytes=copied))
            elif not params.get("is_wait_send") and self.guaranteed and isinstance(values[0], Buffer):
                self.add(Work(device_reads=(0.0,) * values[0].at + (copied,)))
        elif primitive is gpu.atomic_store_p:
            self.add(self.atomic(equation, values))
        elif primitive in transfer_work.ACCESSES and transfer_work.staged(equation.invars[0]):
            self.add(transfer_work.accessed(equation, self.threads, self.used))
        elif primitive is lax.dot_general_p:
            # A TPU core's MXU product: `2 m n k` (output elements over contracted ones), one pass in its
            # operands' mode, not `product_mode`'s passes: Mosaic TPU (`_dot_general_lowering_rule`) lowers
            # a default precision as its own default (no contract precision), HIGH as `bf16x3`, HIGHEST as
            # `fp32`; the passes its default and fp32 take are unmeasured, unlike XLA's (`TPU_PASSES`).
            (contracted, _), _ = params["dimension_numbers"]
            lhs = equation.invars[0].aval
            self.add(_tensor(lhs.dtype, 2 * elements_of(equation.outvars[0].aval)
                             * math.prod(lhs.shape[dimension] for dimension in contracted)))
        elif primitive is gpu.inline_mgpu_p:
            self.add(_inlined(params, equation.invars, values, self.lanes, self.residue))
            self.inlined_groups(params, equation.invars)
        elif primitive is lax.cond_p:
            return self.cond(params["branches"], values, given)
        elif (region := _REGIONS.get(primitive)) is not None:
            return region(self, equation, values, given) or unknown
        elif primitive is derivative_kinds.marked_call_p and isinstance(params["kind"], _MARKS):
            return self.marked(params, values, given)
        elif (expanded := self.expanded(equation)) is not None:
            return self.expansion(*expanded, values, given)
        elif primitive in _CONTROLS:
            self.add(self.controlled(equation))
        elif primitive not in FREE:
            raise Unpriced(f"no rule prices {primitive} in a kernel's body")
        # An access of the launch's buffers by its own operations or a region run within it: a copy (either
        # way), load, store, ref read or swap, atomic update or TPU copy.
        self.shared.touched.update(value.at for value in values if isinstance(value, Buffer))
        return unknown

    def controlled(self, equation) -> Work:
        """A control primitive's instructions as its kernel's architecture lowers them (`Control`,
        `_Shared.control`), issued by every warp of the role (`Work.control`): a barrier wait's, with its ring
        slot's turn where a walk's counter picks it (`picked`); an arrival's; a warpgroup product's wait's
        or accumulator read's; a call's (`_called`) or accumulator store's; a store group's commit or wait; a
        shared-memory write fence. None for another primitive or where the architecture states no lowering."""
        control, primitive = self.shared.control, equation.primitive
        if control is None:
            return Work()
        if primitive is gpu.barrier_wait_p:
            issued = control.wait + (control.turn if self.picked(equation.invars[1:]) else 0.0)
        elif primitive in (gpu.barrier_arrive_p, gpu.barrier_arrive_and_wait_p):
            issued = control.arrival
        elif primitive in (gpu.wgmma_wait_p, gpu.wgmma_accumulator_deref_p):
            issued = control.retire
        elif primitive is gpu.wgmma_accumulator_store_p:
            issued = control.product
        elif primitive is gpu.wgmma_ref_p:
            issued = control.product + _called(equation, control, self.picked)
        elif primitive is gpu.commit_group_p:
            issued = 1  # One UTMACMDFLUSH for the outstanding group, independent of its stores.
        elif primitive is gpu.wait_smem_to_gmem_p:
            issued = 2  # await_async_copy: wait_group (DEPBAR), then the issuing role's sync.
        elif primitive is gpu.commit_smem_p:
            issued = control.commit
        else:
            return Work()
        return Work(control=issued * self.threads)

    @property
    def threads(self) -> int:
        """The threads of its role: a warp's lanes in a warp's body (`lanes`), else its body's (`_Shared`: a
        warpgroup's, a Triton program's)."""
        return inline_work.WARP if self.lanes is not None else self.shared.threads

    def picked(self, atoms: Sequence) -> bool:
        """Whether `atoms`, a ref's transforms' leaves, pick its place by a value the program does not hold
        constant (`static`): a ring's slot a walk's counter turns."""
        return any(isinstance(atom, jax_core.Var) and atom not in self.numbers for atom in atoms)

    def atomic(self, equation, values: list) -> Work:
        """An atomic update: into shared memory (`red.shared::cta`) its value's bytes; into device memory what
        Mosaic GPU's store emits (`inline_work.atomic_store_work`: L2 requests by width, bytes, instructions)
        of its value in its provenance's layout (`layouts`) stored to its destination's view (`_view`) at each
        sector byte offset its origin may take, their envelope where they count apart (`most`: a bound).
        Unpriced if no provenance names the layout, the view is no strided slice of its buffer, or the store
        emits what no rule counts."""
        params = equation.params
        ref, transforms, value = params["args_tree"].unflatten([atom.aval for atom in equation.invars])
        if not isinstance(ref, state_types.AbstractRef):
            raise Unpriced(f"an atomic update of a {value.str_short()} into no ref: {ref}")
        if ref.memory_space == gpu_core.SMEM:
            return Work(shared_bytes=_bytes(value))
        _, atoms, _ = params["args_tree"].unflatten(list(zip(equation.invars, values, strict=True)))
        layout = self.scope.get(equation.invars[-1])
        view = _view(ref, atoms, self.residue)
        if layout is None or view is None:
            raise Unpriced(f"an atomic update of a {value.str_short()} into a view {transforms} of a "
                           f"{ref.str_short()} the count lays no lane of")
        try:
            each = [inline_work.atomic_store_work(layout, value.shape, value.dtype, view.shape,
                                                  view.strides, origin, params["atomic_type"],
                                                  optimized=params["optimized"], warp=self.lanes)
                    for origin in sorted(view.origins)]
            counts = set(each)
        except inline_work.Uncounted as error:
            raise Unpriced(f"an atomic update of a {value.str_short()} emits what no rule counts: {error}") \
                from error
        # Its origins' counts alike, or their envelope: which origins its programs' starts take, and how
        # often, its residues do not say (a bound).
        return counts.pop() if len(counts) == 1 else most(each)

    def residue(self, held) -> tuple[int, int] | None:
        """An index's residues (`congruences`), `held` its atom and the value the count holds of it: the
        value where held, else its provenance's."""
        atom, value = held
        # A value the count holds concretely: an integer, not a placeholder of its own (a trip's
        # `ranges.Place`).
        if isinstance(value, int | np.integer) or (isinstance(value, np.ndarray) and value.ndim == 0
                                                   and np.issubdtype(value.dtype, np.integer)):
            return int(value), 0
        return self.shared.congruent.get(atom) if isinstance(atom, jax_core.Var) else None

    def copy(self, equation, values: list) -> Work:
        """A copy between device and shared memory: its bytes each memory's (`_copied`), and those it reads
        into shared memory where every path its data may take reads them, as its source's
        (`Work.device_reads`): a copy its own predicate guards reads where the predicate holds, surely where
        it is known true."""
        skipped = bool(equation.params.get("has_user_predicate") and programs.integral_scalar(values[-1])
                       and not values[-1])
        sharers = transfer_work.multicast(equation, self.shared.cluster)
        control = self.shared.control
        issue = (transfer_work.issued(equation, control, sharers, skipped=skipped) * self.threads
                 if control is not None else 0.0)
        if skipped:
            # A copy its predicate is known to skip moves nothing; an implicitly committed store still closes
            # its group.
            return Work(control=issue)
        copied = _copied(equation)
        params = equation.params
        if equation.primitive is gpu.copy_gmem_to_smem_p and params["has_barrier"]:
            depth = transfer_work.ring_depth(equation.invars[2])
            landed = (Chain(copies=1, copy_bytes=copied, stages=depth) if depth > 1
                      else Chain(whole_copies=1, whole_copy_bytes=copied))
            barrier = values[2] if isinstance(values[2], Barrier) else equation.invars[2]
            self.landing[barrier] = self.landing.get(barrier, Chain()).then(landed)
            start = (3 + params["src_transforms_treedef"].num_leaves
                     + params["dst_transforms_treedef"].num_leaves)
            named = transfer_work.slot(
                equation.invars[start:start + params["barrier_transforms_treedef"].num_leaves])
            self.slots.setdefault(barrier, set()).add(named)
        elif equation.primitive is gpu.copy_gmem_to_smem_p:
            # A cp.async copy, a group of its own (an sm80 walk's step, every stream's block one).
            self.grouped(transfer_work.ring_slots(equation), copied)
        moved = copied / sharers
        predicate = values[-1]
        surely = (not equation.params.get("has_user_predicate")
                  or (programs.integral_scalar(predicate) and bool(predicate)))
        # A read counts only from a buffer the count names, its own whole the bytes its rereads pass.
        named = isinstance(values[0], Buffer)
        reads = equation.primitive is gpu.copy_gmem_to_smem_p and self.guaranteed and surely and named
        # A store reducing into its destination (a TMA reduction) takes L2's reduction input whole sectors
        # at a time (`Work.bulk_reductions`, row 14290).
        reduced = copied if equation.params.get("reduction_op") is not None else 0.0
        return Work(control=issue, device_bytes=moved, shared_bytes=copied, bulk_reductions=reduced,
                    device_reads=(0.0,) * values[0].at + (moved,) if reads else ())

    def marked(self, params, values: list, given: list[Number]) -> list:
        """A marked span a count reads by its kind: a rare span's verdict as its common value, False
        (`derivative_kinds.Rare`), a walk's step counted by its loop and run (`derivative_kinds.WalkStep`), a
        tile's visit likewise (`derivative_kinds.TileVisit`), and whether a consumer's share issues its
        products as that predicate (`derivative_kinds.Issued`, `_ISSUED`), its own arithmetic counted where
        it runs."""
        if isinstance(params["kind"], derivative_kinds.Rare):
            return [np.False_]
        if isinstance(params["kind"], derivative_kinds.Issued):
            # Its value where the count holds it (a share its warpgroup's index decides), or the arm it lies
            # in states it; else the predicate its launch states the share of.
            (known,) = self.run(params["call_jaxpr"], values, static=given)
            if programs.integral_scalar(known):
                return [known]
            self.returned = None
            return [_ISSUED if self.issuing is None else np.bool_(self.issuing)]
        if isinstance(params["kind"], derivative_kinds.TileVisit):
            if self.loops:
                self.loops[-1].tiles += 1
        elif isinstance(params["kind"], derivative_kinds.Streamed):
            if self.loops:
                self.loops[-1].streams += 1
        elif self.loops:
            self.loops[-1].marks += 1
        return self.run(params["call_jaxpr"], values, static=given)

    def place(self, name) -> int | None:
        """The concrete index along axis `name` (or a tuple of it alone) where the count holds one
        (`places`); None along any other."""
        held = name[0] if isinstance(name, tuple) and len(name) == 1 else name
        return self.places.get(held) if not isinstance(held, tuple) else None

    def scoped(self, equation, values: list, given: list[Number]) -> list:
        """A scope (`run_scoped`): its operands the refs its body closes over, its constants where it holds
        them so, else its leading inputs; the rest of its inputs the refs it allocates."""
        body = equation.params["jaxpr"]
        if liveness.captured_as_constants(equation):
            self.allocated = len(body.invars)
            # Its operands its constants: those its caller hands it (`handed`) are its constants to free.
            self.handed_constants, self.handing = self.handing, ()
            return self.run(body, list(map(barrier_of, body.invars)), values, (), given)
        allocated = body.invars[len(values):]
        self.allocated = len(allocated)
        return self.run(body, [*values, *map(barrier_of, allocated)], static=given)

    def loop(self, equation, values: list, given: list[Number]) -> None:
        """A data-decided (while) loop: the outermost one running walk steps (`derivative_kinds.WalkStep`
        marks on branches its warpgroup takes) is a walk, its steady trip's work over its marks one step
        (`walks`), times the launch's stated steps; any other counts its trip once in place, its marks its
        enclosing loop's. A range walk (`fori_loop`'s, `_ranged`) whose steps guard on place (`ranges.Place`)
        counts at its steady trip, its first and last trips' difference from it once in place."""
        params = equation.params
        held = [value if value is not None else ranges.Same(atom)
                for atom, value in zip(equation.invars, values, strict=True)]
        body, consts = params["body_jaxpr"], held[params["cond_nconsts"]:][:params["body_nconsts"]]
        carry = len(body.invars) - len(consts)
        # Its constants keep their provenance in every trip; a carried value is none past the first.
        static = [*given[params["cond_nconsts"]:][:params["body_nconsts"]], *([False] * carry)]
        ranged = _ranged(params, held)
        consulted: set[str] = set()
        # Its carry its own registers every trip (`handed`): at the body's carry inputs.
        handing = tuple(tuple(at - params["cond_nconsts"] for at in group) for group in self.handing)
        self.handing = ()

        def trip(at: str, parity: int, *, landing: bool = True) -> "_Counting":
            # A carried value is unknown past the first trip, but a range's counter and stop (`_ranged`); what
            # it lands on its barriers left for the next count's waits where its work counts (`landing`).
            inputs = [*consts, *([None] * carry)]
            if ranged is not None:
                counter, start, stop, bound = ranged
                inputs[len(consts) + counter] = ranges.Place(at, start, stop, parity, consulted=consulted)
                inputs[len(consts) + bound] = stop
            trial = _Counting(self.places, self.shared, self.scope, loops=len(self.loops) + 1,
                              lanes=self.lanes, hoisted=self.hoisted, sites=self.sites,
                              guaranteed=self.guaranteed,
                              issuing=self.issuing, around=self.around, around_held=self.around_held,
                              leaving=body, numbered=self.numbered)
            trial.handing = handing
            trial.run(body, inputs, static=static)
            if (control := self.shared.control) is not None:
                # Its back edge, a trip's branch (`Control.trip`).
                trial.add(Work(control=control.trip * trial.threads))
            self.took(trial)
            if landing:
                self.shared.arrivals.left(trial.in_flight(), body)
            return trial

        # Its condition's accesses (a condition reading a buffer, `Emitted.touched`), its work none of a
        # trip's counted.
        _Counting(self.places, self.shared, self.scope, lanes=self.lanes, sites=self.sites,
                  issuing=self.issuing, leaving=self.leaving).run(params["cond_jaxpr"],
                                            [*held[:params["cond_nconsts"]], *([None] * carry)])
        # A trip whose count read nothing of its place (`ranges.Place.consulted`) is every trip: its count
        # holds the same values and shared state (layouts fixed before the count, a landing kept once), so one
        # at another place or parity retraces it to the bit; where it read its parity alone, so does one at
        # the other trips' places.
        steady = trip("steady", 0)
        odd = trip("steady", 1) if "parity" in consulted else steady
        marked = steady.loops[-1].marks > 0 or steady.loops[-1].tiles > 0 or steady.loops[-1].streams > 0
        # The first and last trips of a walk each take their own work in place of a steady one's, where a
        # guard read which trip it is (`corrected`, their landings left for the next count's waits).
        corrected = ranged is not None and steady.loops[-1].marks > 0 and not self.loops
        # Each end's trips (`ranges.ENDS`: its first, its last and its one, each at the parities it may
        # take), where a guard read which trip it is: their accesses touch, which no count of its work takes.
        ends, bounds = {}, (ranged[1:3] if "at" in consulted and ranged is not None else ())
        for at in ranges.ENDS if bounds else ():
            # Its other parity's trip its first's where no trip read the parity (as `odd` is `steady`'s).
            for parity in ranges.parities(at, *bounds) if ranges.takes(at, *bounds) else ():
                taken = ends.setdefault(at, [])
                taken.append(taken[0] if taken and "parity" not in consulted
                             else trip(at, parity, landing=corrected and at != "only"))
        # Its reads a bound every run makes (`Work.device_reads`): each buffer's least over every trip it may
        # take, its place's and parity's as they decide (one trip may be every place at once); none where it
        # may never run (a loop no walk marks counts its one trip where it stands, which may run none where
        # its data decides its trips). A walk nested in a trip that read its place reads none (such a trip's
        # every read counted none). Each trip's reads over the steps it marks (or tiles it visits),
        # as `ended` divides the steady trip's by its own: a trip marking more steps bounds a step at its
        # share; one marking none bounds none.
        runs = marked or (ranged is not None and ranges.runs(*ranged[1:3]))
        unit = next((name for name in ("marks", "tiles", "streams") if getattr(steady.loops[-1], name)), None)

        def units(trial: "_Counting") -> float:
            return 1 if unit is None else getattr(trial.loops[-1], unit)

        reads = ()
        if runs:
            trials = [each for each in (steady, odd, *(each for taken in ends.values() for each in taken))
                      if units(each) > 0]
            least = by_buffer(min, *(tuple(read / units(each) for read in each.loops[-1].work.device_reads)
                                     for each in trials))
            reads = tuple(units(steady) * read for read in least)
        self.fixed = self.fixed + steady.fixed
        self.ordered &= steady.ordered
        self.walks.extend(_unread(walk) if consulted or not runs else walk for walk in steady.walks)
        self.proven.extend([None] * len(steady.walks))
        work = dataclasses.replace(mean([steady.loops[-1].work, odd.loops[-1].work]), device_reads=reads)
        found = _Loop(work, steady.loops[-1].marks, steady.loops[-1].tiles, steady.loops[-1].streams)
        # Its steps a program where every trip is its steady one, marking alike (`_proven`).
        uniform = ("at" not in consulted and steady.loops[-1].exact and odd.loops[-1].exact
                   and odd.loops[-1].marks == steady.loops[-1].marks)
        proven = _proven(params, ranged, steady.loops[-1].marks) if uniform else None
        # Issued past the groups in flight before it, a trip's work at the least (`tailed`).
        self.tailed(found.work)
        self.ended(found, walks=True, proven=proven)
        if corrected:
            # Each end's trip in place of a steady one's, apart from the work outside its walks: a program's
            # walk of two trips or more takes its first and last trips' (`ends`), one of one its one trip's
            # (`only`), as many as its program walks (`Emitted.ended`), its trips following from its steps by
            # the steps each trip marks (`Ending.trips`: a drain trip marking none); their paths its work's
            # (`fixed`). An end's reads none past every trip's bound: each trip's counted at the least.
            def marks_at(at: str) -> float:
                taken = ends.get(at)
                return (sum(each.loops[-1].marks for each in taken) / len(taken) if taken
                        else steady.loops[-1].marks)

            per = steady.loops[-1].marks
            corrections = {}
            for at in (*ranges.PLACES[1:], "only"):
                taken = mean([each.loops[-1].work for each in ends[at]]) if ends.get(at) else found.work
                corrections[at] = _unread(taken) + repeated(_unread(found.work), -1)
            both = corrections["first"] + corrections["last"]
            self.fixed = self.fixed + Work(chains=both.chains)
            trips = (marks_at("first") + marks_at("last") - 2 * per, per)
            self.joined(_past(both, Work()), _past(corrections["only"], Work()), trips, len(self.walks) - 1)

    def joined(self, ends: Work, only: Work, trips: tuple[float, float] | None, walk: int | None) -> None:
        """A walk's loop's end trips (`Ending`) its trips' mapping `trips` holds, the loop it ends at `walk`
        among the count's walks (None, every step of the walk); none where it holds no mapping."""
        if trips is not None:
            self.endings.append(Ending(ends, only, trips, walk))

    def warps(self, equation, values: list, given: list[Number]) -> None:
        """A warpgroup's warps each running its role (`plgpu.warp_map`'s `mpmd_map`): each warp's body
        counted with its warp's index concrete, so it takes its role's branch; the warpgroup's work theirs
        together, a step of its walk each warp's step summed, its enclosing loop's steps the most any warp
        marks; the barriers its body takes are allocations every warp's count holds alike (`Barrier`)."""
        del given
        (mesh,), (inner,) = equation.params["meshes"], equation.params["jaxprs"]
        ((name, count),) = mesh.shape.items()
        steps, marks, tiles, streams, exact, marked = [], 0.0, 0.0, 0.0, True, set()
        # Its body's refs the ones it captures (a device buffer its copies read, `Buffer`), its barriers
        # each warp's alike.
        captured = values if len(values) == len(inner.invars) else [None] * len(inner.invars)
        barriers = [held if held is not None else barrier_of(var)
                    for var, held in zip(inner.invars, captured, strict=True)]
        for warp in range(count):
            # Each warp's static work its own (its instructions), its sites marked by its warp.
            counted = _Counting({**self.places, name: warp}, self.shared, self.scope, loops=len(self.loops),
                                lanes=warp if isinstance(mesh, gpu_core.WarpMesh) else self.lanes,
                                hoisted=self.hoisted, sites=[*self.sites, (name, warp)],
                                guaranteed=self.guaranteed, issuing=self.issuing, around=self.around,
                                around_held=self.around_held, leaving=self.leaving,
                                numbered=set(self.numbered))
            counted.run(inner, barriers)
            self.took(counted)
            if self.loops:
                self.shared.arrivals.left(counted.landing, self.leaving)
            self.fixed = self.fixed + counted.fixed
            self.tiled = self.tiled + counted.tiled
            self.streamed = self.streamed + counted.streamed
            # Its warps' loops' ends its walk's, every warp's (summed as its step is).
            walk = functools.partial(_walked_at, len(self.walks) if counted.walks else None)
            self.endings.extend(_rewalked(ending, walk) for ending in counted.endings)
            if counted.walks:
                self.ordered &= counted.ordered and len(counted.walks) == 1
                steps.append(merged_walk(counted.walks))
            if self.loops:
                self.loops[-1].work = self.loops[-1].work + counted.loops[-1].work
                marks = max(marks, counted.loops[-1].marks)
                exact = exact and counted.loops[-1].exact
                marked.add(counted.loops[-1].marks)
                tiles = max(tiles, counted.loops[-1].tiles)
                streams = max(streams, counted.loops[-1].streams)
        if steps:
            self.walks.append(sum(steps, Work()))
            self.proven.append(None)
        if self.loops:
            self.loops[-1].marks += marks
            self.loops[-1].tiles += tiles
            self.loops[-1].streams += streams
            # Its warps marking apart (the most taken) or one of theirs inexact: an estimate.
            self.loops[-1].exact &= exact and len(marked - {0}) <= 1

    def scanned(self, equation, values: list, given: list[Number]) -> list:
        """A scan's loop of the trips its jaxpr states, each trip counted as it runs, its carry's concrete
        values carried to the next (so a step's guard on a walk's step index takes its branch): its work
        where it stands, its marks its enclosing loop's; its outputs' concrete carry."""
        params = equation.params
        body, length = params["jaxpr"], params["length"]
        consts, carried, xs = map(list, params["ft_in"].update(values).unpack())
        # Its constants keep their provenance; its carry, which the count holds concretely trip by trip, has
        # none.
        static = [*given[:len(consts)], *([False] * (len(carried) + len(xs)))]
        self.loops.append(_Loop())
        # Its carry its own registers every trip (`handed`).
        handing = self.handing
        scope = self.scope
        trips = scope.trips
        for at in range(length):
            if trips:
                self.scope = trips[min(at, len(trips) - 1)]
            self.handing = handing
            carried = self.run(body, [*consts, *carried, *([None] * len(xs))], static=static)[:len(carried)]
        self.scope = scope
        if (control := self.shared.control) is not None and not provenance.unrolled(params):
            # Its back edges, a trip's branch each of its rolled trips (`Control.trip`): `unroll` trips a
            # rolled one, none where it unrolls whole.
            rolled = -(-length // max(int(params["unroll"]), 1))
            self.loops[-1].work = self.loops[-1].work + Work(control=control.trip * rolled * self.threads)
        self.ended(self.loops.pop(), walks=False)
        return [*carried, *([None] * (len(body.outvars) - len(carried)))]

    def ended(self, found: _Loop, *, walks: bool, proven: float | None = None) -> None:
        """A loop counted (`found`): its work and marks its enclosing loop's, else a walk where it `walks`
        steps (the steps a program walks it where `proven`), a tile's where it visits tiles, a stream's step
        where it streams, else the program's own work."""
        if self.loops:
            self.loops[-1].work = self.loops[-1].work + found.work
            self.loops[-1].marks += found.marks
            self.loops[-1].tiles += found.tiles
            self.loops[-1].streams += found.streams
            # A while's marks one trip's (`walks`), not its every trip's.
            self.loops[-1].exact &= found.exact and not (walks and found.marks)
        elif walks and found.marks:
            self.walks.append(repeated(found.work, 1 / found.marks))
            self.proven.append(proven)
        elif walks and found.tiles:
            self.tiled = self.tiled + repeated(found.work, 1 / found.tiles)
        elif walks and found.streams:
            self.streamed = self.streamed + repeated(found.work, 1 / found.streams)
        else:
            self.fixed = self.fixed + found.work

    def held(self) -> Work:
        """Its work outside its walks and what it hoisted out of its loops (`hoisted`), together."""
        return sum(self.hoisted.values(), self.fixed)

    def expanded(self, equation) -> tuple[jax_core.Jaxpr, Sequence, Sequence[int] | None] | None:
        """`equation`'s expansion (`_expanded`), traced once for the count: a loop's trips and trials
        visit one, so its equations' sites (`hoist`) are one across them. The equation is held beside it, so
        its identity names it for the count's length."""
        expansions = self.shared.expansions
        if id(equation) not in expansions:
            expansions[id(equation)] = (equation, _expanded(equation))
        return expansions[id(equation)][1]

    def owned(self, jaxpr: jax_core.Jaxpr, allocated: int) -> tuple[list, dict]:
        """A body's inputs it holds itself (`run`'s): the refs its scope allocates (its last `allocated`
        inputs) and those its caller hands it to free (`handing`, taken here, `handed`), and each handed
        input its caller handed as one value under another name, by that name (one value, live to the last
        reading of either, `run`'s `root`)."""
        handed, self.handing = self.handing, ()
        constants, self.handed_constants = self.handed_constants, ()
        names = [*((jaxpr.invars[at] for at in group) for group in handed),
                 *((jaxpr.constvars[at] for at in group) for group in constants)]
        root: dict = {}
        own = list(jaxpr.invars[len(jaxpr.invars) - allocated:] if allocated else [])
        for group in map(list, names):
            own.append(group[0])
            root.update((name, group[0]) for name in group[1:])
        return own, root

    def handed(self, equation, dying: set, owner: Callable) -> tuple[tuple, list]:
        """The operands an equation whose body runs in its caller's registers reads for the last time
        (`dying`, by their owners), its body's to free, each dying at its last reading inside, out of what
        its caller holds around it (row 14187): a call's (`expanded`), a scope's leading inputs
        (`run_scoped`), a loop's initial carry (`while`, `scan`), whose registers its carry takes; their
        positions (`handing`) and the values. None for another equation."""
        scope = equation.primitive is pallas.run_scoped_p
        carries = _carried(equation)
        if self.expanded(equation) is None and not scope and carries is None:
            return (), []
        # Each dying owner handed once, at its first position: an operand and its alias (`x` and a barrier
        # of it) are one value's registers, which the body holds once.
        positions: dict = collections.defaultdict(list)
        for position, atom in enumerate(equation.invars):
            if isinstance(atom, jax_core.Var):
                positions[owner(atom)].append(position)
        if carries is not None:
            # A loop's carry its own registers every trip, each slot its body's; its caller frees an initial
            # carry it reads last that is no constant of the loop too (a constant every trip reads).
            freed = [held for held, at in positions.items()
                     if held in dying and all(position in carries for position in at)]
            return tuple((at,) for at in carries), freed
        # Each dying owner handed once, at all its names: an operand and its alias (`x` and a barrier of it)
        # are one value's registers, which the body holds once, live to the last reading of either.
        groups = tuple(tuple(at) for held, at in positions.items() if held in dying)
        return groups, [owner(equation.invars[group[0]]) for group in groups]

    def expansion(self, inner: jax_core.Jaxpr, constants: Sequence, taken: Sequence[int] | None, values: list,
                  given: list[Number]) -> list:
        """An equation's expansion (`expanded`) run over the operands it `taken` (each where None), its
        constants its trace's own, the operands its caller hands it to free its inputs' (`handing`), toward
        the outputs its caller reads (`used`)."""
        used = self.used
        if taken is not None:
            values, given = [values[at] for at in taken], [given[at] for at in taken]
            self.handing = tuple(group for group in (tuple(taken.index(at) for at in group if at in taken)
                                                     for group in self.handing) if group)
        return self.run(inner, values, constants, given, [True] * len(constants),
                        used=used if len(used) == len(inner.outvars) else None)

    def hoist(self, work: Work, number: int) -> None:
        """Static work (of the program's constants alone) at the equation being counted: inside a loop, its
        site's once (`hoisted`; the compiler hoists it out of every loop, however often any trip or arm
        reaches it); outside every loop, its path's own (under a conditional's arms' envelope); none where
        a count it shares already computed the same operation of the same values (`number`, `numbered`),
        as the compile computes it once."""
        if number in self.numbered:
            return
        self.numbered.add(number)
        if not self.loops:
            self.fixed = self.fixed.then(work)
        else:
            self.hoisted.setdefault(tuple(self.sites), work)

    def cond(self, branches, values: list, given: list[Number]) -> list:
        """A conditional: its branch at a concrete index, else every branch's envelope per unit (the most any
        branch issues), its steps' marks likewise; its branches' walks hold their loops one by one where
        every branch walks as many, else one walk stepping per unit the most of any branch's walks' mean step
        (`_mean`). On whether a consumer's share issues its products (`_ISSUED`), its arms take their shares
        of the walk's steps instead (`_shared`; a share past its group's rows issues none)."""
        index, operands = values[0], values[1:]
        if programs.integral_scalar(index):
            taken = self.run(branches[int(index)], operands, static=given[1:])
            if not given[0]:
                # Its selector a value of a trip or a thread: which branch runs varies, so its outputs do.
                self.returned = None
            return taken
        trials, tails, committed = [], self.tails, []
        for arm, branch in enumerate(branches):
            # Inside a loop its arms' hoisted work leaves the loop with every trip's (shared); outside every
            # loop an arm's stays in the arm (its own), under the arms' envelope with the arm's other work.
            # An arm of a share's issue holds whether it issues (the idle arm first).
            trial = _Counting(self.places, self.shared, self.scope, loops=len(self.loops), lanes=self.lanes,
                              hoisted=self.hoisted if self.loops else {}, sites=self.sites, guaranteed=False,
                              issuing=bool(arm) if index is _ISSUED else self.issuing, around=self.around,
                              around_held=self.around_held, leaving=self.leaving,
                              numbered=self.numbered if self.loops else set(self.numbered))
            trial.tails = dict(tails)
            trial.run(branch, operands, static=given[1:])
            self.took(trial)
            if (group := trial.landing.pop(self.groups, None)) is not None:
                committed.append((group, trial.tails.get(self.groups)))
            if self.loops:
                self.shared.arrivals.left(trial.landing, self.leaving)
            trials.append(trial)
        taken = most if index is not _ISSUED else functools.partial(_shared, issued=self.shared.issued)
        self.committed(committed, [trial.tails for trial in trials] if index is _ISSUED else None, taken)
        walked = {len(trial.walks) for trial in trials}
        count = walked.pop() if len(walked) == 1 else 0
        aligned = bool(count) and all(ending.walk is not None for trial in trials for ending in trial.endings)
        if self.loops:
            self.fixed = self.fixed + taken([trial.fixed for trial in trials])
        else:
            # Outside every loop the arms' work outside their walks enveloped (`taken`), and their walks' ends
            # each arm's apart beside its own work (`Choice`), priced at its own loops' shares and trips and
            # combined as the arms are (one arm's work with another's ends, and two arms' ends added, priced
            # wrong).
            held = [trial.held() for trial in trials]
            self.fixed = self.fixed + taken(held)
            if any(trial.endings for trial in trials):
                walk = (functools.partial(operator.add, len(self.walks)) if aligned
                        else functools.partial(_walked_at, None))
                arms = tuple(tuple(_rewalked(ending, walk) for ending in trial.endings) for trial in trials)
                issued = self.shared.issued
                self.endings.append(Choice(arms, tuple(held),
                                           None if index is not _ISSUED else (1 - issued, issued)))
        # Arms walking as many loops each: their walk loop by loop, a segment each where their launch
        # states its walk's segments; else their loops' mean, one walk.
        self.ordered &= all(trial.ordered for trial in trials)
        if aligned:
            self.walks.extend(taken([trial.walks[at] for trial in trials]) for at in range(count))
            # A walk its arms prove alike proven so.
            self.proven.extend(trials[0].proven[at] if len({trial.proven[at] for trial in trials}) == 1
                               else None for at in range(count))
        elif any(trial.walks for trial in trials):
            self.ordered = False
            arms = [merged_walk(trial.walks) for trial in trials]
            least = by_buffer(min, *(arm.device_reads for arm in arms))
            self.walks.append(dataclasses.replace(taken(arms), device_reads=least))
            self.proven.append(None)
        self.tiled = self.tiled + taken([trial.tiled for trial in trials])
        self.streamed = self.streamed + taken([trial.streamed for trial in trials])
        if self.loops:
            self.loops[-1].work = self.loops[-1].work + taken([trial.loops[-1].work for trial in trials])
            self.loops[-1].marks += max(trial.loops[-1].marks for trial in trials)
            self.loops[-1].exact &= (len({trial.loops[-1].marks for trial in trials}) == 1
                                     and all(trial.loops[-1].exact for trial in trials))
            self.loops[-1].tiles += max(trial.loops[-1].tiles for trial in trials)
            self.loops[-1].streams += max(trial.loops[-1].streams for trial in trials)
        return [None] * len(branches[0].outvars)


def _inlined(params: Mapping, invars: Sequence, values: Sequence, warp: int | None,
             residue: Callable) -> Work:
    """An inlined Mosaic GPU body's work: what the code it emits issues (`inline_work.body_work`), its
    arguments its operands' leading ones, their refs' transforms' leaves after them, its scalars' values
    where the count holds them; a device buffer's view its strides (`_view`), unknown where no rule reads
    its transforms."""
    leading = params["pytree_args"].num_leaves
    # Each ref argument viewed as its body takes it: its view's transforms applied, as the lowering
    # applies them (`_inline_mgpu_flat_transformed_args`).
    tree = params["pytree_ref_transforms"]
    viewed = tree.unflatten([variable.aval for variable in invars[leading:]])
    atoms = tree.unflatten(list(zip(invars[leading:], values[leading:], strict=True)))
    avals, views = [], []
    for variable, transforms, held in zip(invars[:leading], viewed, atoms, strict=True):
        avals.append(functools.reduce(lambda aval, transform: transform.transform_type(aval),
                                      transforms or (), variable.aval))
        # A device buffer of words (a semaphore's are an extended dtype's, no view's).
        aval, device = variable.aval, False
        shared = (gpu_core.SMEM, gpu_core.TMEM)
        if isinstance(aval, state_types.AbstractRef) and aval.memory_space not in shared:
            inner = aval.inner_aval
            device = isinstance(inner, jax_core.ShapedArray) and not jnp.issubdtype(inner.dtype,
                                                                                    jax.dtypes.extended)
        view = _view(variable.aval, held, residue) if device else None
        views.append(None if not device else () if view is None else view.strides)
    try:
        return inline_work.body_work(params["mgpu_fn"], avals, params["flat_arg_types"], values[:leading],
                                     warp, tuple(views))
    except inline_work.Uncounted as error:
        raise Unpriced(f"an inlined Mosaic GPU body ({params['mgpu_fn']}) emits what no rule counts: "
                       f"{error}") from error


def _ranged(params, values: list) -> tuple[int, ranges.Bound, ranges.Bound, int] | None:
    """A while loop over a range (`fori_loop`'s: condition `counter < stop` of two carried integers, the
    stop carried through unchanged): its counter's place in its carry, its range's start and stop as the
    count holds them (`ranges.Bound`), and its stop's place; None for any other loop (one over booleans
    among them: no range is)."""
    condition = params["cond_jaxpr"]
    if len(condition.eqns) != 1 or condition.eqns[0].primitive is not lax.lt_p:
        return None
    carry = condition.invars[params["cond_nconsts"]:]
    counter, stop = condition.eqns[0].invars
    if counter not in carry or stop not in carry or not jnp.issubdtype(counter.aval.dtype, jnp.integer):
        return None
    carried = values[params["cond_nconsts"] + params["body_nconsts"]:]
    return carry.index(counter), carried[carry.index(counter)], carried[carry.index(stop)], carry.index(stop)


def _proven(params, ranged, marks: float) -> float | None:
    """The steps a program walks a loop over a range (`_ranged`) whose every trip marks `marks` steps exactly
    (`_Loop.exact`): its trips times `marks` when the range has concrete bounds from zero stepped by one with
    its stop carried unchanged (`fori_loop`'s); None otherwise."""
    if ranged is None:
        return None
    counter, start, stop, bound = ranged
    lo, hi = ranges.known(start), ranges.known(stop)
    body, consts = params["body_jaxpr"], params["body_nconsts"]
    # From zero up, where a trip's remainder by two is its parity (`ranges.Place.compared`).
    if lo is None or hi is None or lo < 0 or body.outvars[bound] is not body.invars[consts + bound]:
        return None
    # Its counter's next value its own plus a literal one.
    stepped = [equation for equation in body.eqns
               if equation.primitive is lax.add_p and body.outvars[counter] in equation.outvars]
    operands = stepped[0].invars if stepped else ()
    ones = [atom for atom in operands if isinstance(atom, jax_core.Literal) and atom.val == 1]
    if len(ones) != 1 or body.invars[consts + counter] not in operands:
        return None
    return max(0, hi - lo) * marks


def _placed(primitive, values: list):
    """A step's place read where `primitive` reads it (`ranges.Place`): one past it (`counter + 1`), or a
    guard its place decides; None where it reads none."""
    if len(values) != 2 or not any(isinstance(value, ranges.Place) for value in values):
        return None
    place, other = values if isinstance(values[0], ranges.Place) else values[::-1]
    if not (programs.integral_scalar(other) or isinstance(other, ranges.Same)):
        return None
    if primitive is lax.add_p and other == 1:
        return dataclasses.replace(place, plus=place.plus + 1)
    return place.compared(primitive, other) if place is values[0] else None


_MARKS = (derivative_kinds.Rare, derivative_kinds.WalkStep, derivative_kinds.Streamed,
derivative_kinds.TileVisit,
          derivative_kinds.Issued)
"""The marked spans a count reads by their kind (`_Counting.marked`)."""

_REGIONS = {pallas.run_scoped_p: _Counting.scoped, lax.while_p: _Counting.loop, lax.scan_p: _Counting.scanned,
            mpmd.mpmd_map_p: _Counting.warps}
"""The regions a kernel's body counts within it, each by its method: its outputs' concrete values, or none
where it leaves them unknown."""


def _rooted(equations: Sequence, root: dict) -> set[int]:
    """`root` (each value by the value whose registers it is, `_Counting.run`'s) taking `equations`' aliases'
    outputs (`_ALIASES`: each its operand's), the outputs a scope or a call returns as its operands
    (`liveness.passed`) and the outputs of a reduction repeating an earlier one's (the earlier's, as the
    lowering's CSE merges them, `_computes`); the positions of those repeats, which read nothing of their
    own."""
    first_computed: dict = {}
    merged: set[int] = set()
    for at, equation in enumerate(equations):
        if equation.primitive in _ALIASES:
            for variable, operand in zip(equation.outvars, equation.invars, strict=False):
                if isinstance(operand, jax_core.Var) and not isinstance(variable, jax_core.DropVar):
                    root[variable] = root.get(operand, operand)
        for variable, operand in liveness.passed(equation):
            root[variable] = root.get(operand, operand)
        computes = _computes(equation)
        first = None if computes is None else first_computed.setdefault(computes, equation.outvars)
        if first is not None and first is not equation.outvars:
            merged.add(at)
            root.update((variable, root.get(original, original))
                        for variable, original in zip(equation.outvars, first, strict=True))
    return merged


def _carried(equation) -> range | None:
    """A loop's operands its carry starts from (`while`'s after its condition's and body's constants;
    `scan`'s after its constants, before its scanned inputs), None for another equation."""
    params = equation.params
    if equation.primitive is lax.while_p:
        return range(params["cond_nconsts"] + params["body_nconsts"], len(equation.invars))
    if equation.primitive is lax.scan_p:
        consts, carried, _ = params["ft_in"].update(range(len(equation.invars))).unpack()
        return range(len(consts), len(consts) + len(carried))
    return None


def _expanded(equation) -> tuple[jax_core.Jaxpr, Sequence, Sequence[int] | None] | None:
    """The program an equation runs as it lowers, where it is one of JAX's primitives' own, its constants,
    and the equation's operands it takes, in order (None: each): a call's (`programs.called`); a high-level
    operation's expansion as JAX lowers it (`programs.high_expansion`), its literal operands its own values,
    the others taken; the construct's own operation's value (the algebra's law, `scaled.primitive`, as a
    kernel's lowering runs it). None for any other."""
    # The law's module read here: `dew.algebra` reads this module's counts as it is imported (`cost`).
    from dew.algebra import scaled

    if (inner := programs.called(equation)) is not None:
        return inner, (), None
    if (expansion := programs.high_expansion(equation)) is not None:
        operands = equation.invars
        literals = [at for at, operand in enumerate(operands) if isinstance(operand, jax_core.Literal)]
        taken = [at for at in range(len(operands)) if at not in literals] if literals else None
        return expansion, expansion.consts, taken
    if (made := scaled.MADE.get(equation.primitive)) is None:
        return None
    traced = jax.make_jaxpr(functools.partial(made[0], **equation.params))(*(v.aval for v in equation.invars))
    return traced.jaxpr, traced.consts, None


def _platform_branch(platforms) -> int:
    """The branch of a `lax.platform_dependent` whose platforms (`platform_index`'s `platforms`, a branch's
    names, or None for its default) hold the platform the call lowers for (`generation.lowering_platform`),
    as JAX keeps it (`programs.platform_branch`); unpriced where its facts do not name one."""
    if (name := generation.lowering_platform()) is None:
        raise Unpriced(f"a platform choice among {platforms} on a GPU whose platform its facts do not name")
    if not any(names is None or name in names for names in platforms):
        raise Unpriced(f"no branch of a platform choice among {platforms} runs on {name}")
    return programs.platform_branch(platforms, name)


def layouts(jaxpr) -> provenance.Layouts:
    """Each array value of a Mosaic GPU kernel's body whose register layout its provenance names
    (`provenance.layouts`), its elementwise operations and reductions the count's."""
    return provenance.layouts(jaxpr, _ELEMENTWISE, REDUCTIONS)


_REDUCTION_PARAMS = ("axes", "accumulator_ilp", "out_sharding")
"""The parameters a reduction binds (its lowering's: `accumulator_ilp` its grouping), its merge key's."""


def _computes(equation) -> tuple | None:
    """What a reduction of a variable computes, a key two reductions of one body computing the same share:
    its primitive, its operand (the variable itself) and each parameter it binds; None for any other
    equation, or a reduction binding one beyond `_REDUCTION_PARAMS`. Only reductions merge here: a repeated
    product's readers decide its fusion (`_Counting.fused`), which a merge would have to rewrite."""
    if (equation.primitive not in REDUCTIONS or not isinstance(equation.invars[0], jax_core.Var)
            or not set(equation.params) <= set(_REDUCTION_PARAMS)):
        return None
    return (equation.primitive, equation.invars[0],
            *(equation.params.get(name) for name in _REDUCTION_PARAMS))


def _redux(primitive, dtype, capability: tuple[int, int] | None) -> bool:
    """Whether Mosaic GPU lowers a reduction across all of a warp's lanes by `redux.sync`, no shuffle
    (`FragmentedArray.reduce`'s `redux_op`): a 32-bit integer's sum, maximum or minimum, and an fp32 maximum
    or minimum where the kernel lowers for compute `capability` 10.x (`generation.lowering_capability`;
    a datacenter Blackwell alone has the float form)."""
    if np.dtype(dtype).itemsize == 4 and np.issubdtype(dtype, np.integer):
        return primitive in (lax.reduce_sum_p, lax.reduce_max_p, lax.reduce_min_p)
    blackwell = capability is not None and capability[0] == 10
    return blackwell and np.dtype(dtype) == np.float32 and primitive in (lax.reduce_max_p, lax.reduce_min_p)


def _laid_reduction(layout: fragments.TiledLayout, value, axes: Sequence[int], threads: int,
                    primitive, capability: tuple[int, int] | None) -> Work | None:
    """A reduction of `value`, laid out as `layout`, along `axes`, as Mosaic GPU's `FragmentedArray.reduce`
    lowers it: each thread combines its registers' values per output it keeps, then exchanges them across the
    lanes `layout` spreads `axes` over, log2 of them rounds of a shuffle per 32-bit word and a combine per
    value, on each of the role's `threads`; None where `layout` states no such lowering (a scalar's, an axis
    no tile holds, an exchange across warps, a full-warp one `redux.sync` may take, `_redux`)."""
    shape = tuple(value.shape)
    untiled = len(shape) - len(layout.base_tile_shape)
    kept = tuple(size for axis, size in enumerate(shape) if axis not in axes)
    if not kept or any(axis < untiled for axis in axes):
        return None
    reduced = layout.reduce(tuple(axis - untiled for axis in axes))

    def spread(dims) -> int:
        return math.prod(dim.times for dim in dims if isinstance(dim, fragments.Replicated))

    if spread(reduced.warp_dims) > spread(layout.warp_dims):
        return None
    # As the lowering decides: every lane dimension one the reduction collapses (`all_lanes`).
    every_lane = all(isinstance(target, fragments.Replicated) and not isinstance(source, fragments.Replicated)
                     for source, target in zip(layout.lane_dims, reduced.lane_dims, strict=True))
    if every_lane and _redux(primitive, value.dtype, capability):
        return None
    rounds = int(math.log2(spread(reduced.lane_dims) // spread(layout.lane_dims)))
    # A thread's values in and out as its registers hold them (a replicated layout's every copy's).
    given = math.prod(layout.registers_shape(shape)) * layout.vector_length
    kept_values = math.prod(reduced.registers_shape(kept)) * reduced.vector_length
    words = math.prod(reduced.registers_shape(kept)) * math.ceil(
        reduced.vector_length * np.dtype(value.dtype).itemsize / 4)
    return Work(operations=(given - kept_values + rounds * kept_values) * threads,
                shuffles=rounds * words * threads)


_ARITHMETIC = OPERATIONS | REDUCTIONS | SPECIAL_FUNCTIONS | {lax.convert_element_type_p, lax.atan2_p}
"""The primitives a kernel body's count prices by `operation_work`: its elementwise arithmetic, a product
apart (`_Counting.equation`'s, a TPU core's)."""

_PURE = _ARITHMETIC | frozenset({lax.broadcast_in_dim_p, lax.reshape_p, lax.squeeze_p, lax.transpose_p,
                                 lax.bitcast_convert_type_p, gpu_core.layout_cast_p, lax.slice_p,
                                 lax.concatenate_p, lax.rev_p, pallas.multiple_of_p})
"""What computes its outputs of its operands' values alone, nothing read of memory nor of a thread's place:
elementwise arithmetic and a value's elements rearranged, which of static operands is static (`_static`)."""

_EMITTED: "weakref.WeakKeyDictionary[jax_core.Jaxpr, dict[tuple, tuple]]" = weakref.WeakKeyDictionary()
"""Each counted jaxpr's equations its lowering emits (`_emitted_equations`) by the outputs read past it, found
once: a body runs once a warpgroup and a loop's body once a trial."""


def _emitted_equations(jaxpr: jax_core.Jaxpr, returned: tuple) -> tuple:
    """`jaxpr`'s equations but those its lowering drops: a pure one (`_PURE`, of no effect) whose outputs no
    equation it emits reads, nor its outputs read past it (`returned`), transitively, as MLIR's
    canonicalization and LLVM's dead-code elimination drop it, a call's inlined into its caller among them.
    A call's outputs alone are pruned so: its operands are read at the call whatever its body reads."""
    found_for = _EMITTED.setdefault(jaxpr, {})
    if (found := found_for.get(key := tuple(map(id, returned)))) is not None:
        return found
    read = {atom for atom in returned if isinstance(atom, jax_core.Var)}
    kept = []
    for equation in reversed(jaxpr.eqns):
        if (equation.primitive in _PURE and not equation.effects and equation.outvars
                and read.isdisjoint(equation.outvars)):
            continue
        kept.append(equation)
        read.update(atom for atom in equation.invars if isinstance(atom, jax_core.Var))
    return found_for.setdefault(key, tuple(reversed(kept)))


def _static(equation, given: Sequence[Number]) -> bool:
    """Whether `equation`'s outputs are of the program's constants alone: an iota's (a tile's row and column
    indices), and what a pure operation (`_PURE`) computes of static operands (`given`: literals, and values
    so computed); a call's, a scope's or a branch's outputs are as the body the count runs states them
    (`_Counting.run`). The GPU's compile folds such a value or hoists it out of every loop, so it issues
    nothing a step. A value the count holds concretely of a thread's place or a trip's is none of them."""
    if equation.primitive in (lax.iota_p, control_flow.platform_index_p):
        # An iota's, and the platform its program's compile chooses for (`_platform_branch`).
        return True
    return equation.primitive in _PURE and bool(given) and all(given)


def _shared(arms: Sequence[Work], issued: float) -> Work:
    """A conditional's arms on whether a consumer's share issues its products (`_ISSUED`: the idle arm, the
    issuing one), each at its share of the walk's steps, `issued` the issuing one's (`Stated.issued`): their
    work's mean over the steps; their span and paths the most of either's, as a program whose every share
    issues walks them (`most`)."""
    idle, issuing = arms
    envelope = most(arms)
    mean = repeated(idle, 1 - issued) + repeated(issuing, issued)
    return dataclasses.replace(mean, span=envelope.span, chains=envelope.chains)


def built_with(cost: pl.CostEstimate | Stated | None) -> pl.CostEstimate | None:
    """The estimate a launch of `cost` is built with: its own, or none where its emission counts it
    (`costed`)."""
    return None if isinstance(cost, Stated) else cost


def costed(launch: Callable, cost: pl.CostEstimate | Stated | None,
           counting: "Callable[[Launched], None] | None" = None) -> Callable:
    """`launch` (a `mosaic.Family.kernel`, built `built_with` its `cost`), its `pallas_call`'s `cost_estimate`
    counted from its emission where it states its walk (`Stated`): traced once, its estimate filled
    (`_filled`), then bound as traced, declaring it a bound where the walk is the most its data takes
    (`Stated.bounded`, `instrumentation.BOUNDED`), its data's work where only the common walk is stated
    (`Stated.common`, `instrumentation.UNSIZED`). Any other cost is the launch's own. Each kernel's count
    (`launched_of`: at no steps where its cost states no walk) is handed to `counting` where given."""
    if not isinstance(cost, Stated) and counting is None:
        return launch
    stated = cost if isinstance(cost, Stated) else None
    declared = {} if stated is None else {**({BOUNDED: "1"} if stated.bounded else {}),
                                          **({UNSIZED: "1"} if stated.common else {})}

    @functools.wraps(launch)
    def counted(*operands):
        traced, shape = jax.make_jaxpr(launch, return_shape=True)(*operands)
        filled = traced if stated is None else _filled(traced, stated)
        if counting is not None:
            for kernel in programs.equations(filled.jaxpr):
                if kernel.primitive in programs.NATIVE_KERNELS:
                    counting(launched_of(kernel))
        with set_xla_metadata(**declared):
            return jax.tree.unflatten(jax.tree.structure(shape),
                                      jax_core.eval_jaxpr(filled, filled.consts, *jax.tree.leaves(operands)))

    return counted


def _filled(jaxpr: jax_core.Jaxpr, stated: Stated) -> jax_core.Jaxpr:
    """`jaxpr` with its kernel's estimate counted (`_estimate`), the calls holding it (a custom batching
    rule's, `plgpu.kernel`'s) rewritten around it."""
    def rewritten(equation):
        if equation.primitive in programs.NATIVE_KERNELS:
            launched = _LAUNCHED[_body(equation)] = _counted_once(equation, stated)
            work = launched.work
            return equation.replace(params={**equation.params, "cost_estimate": _estimate(work)})
        return equation.replace(params={name: _filled(value, stated) if isinstance(value, jax_core.Jaxpr)
                                        else value for name, value in equation.params.items()})

    return jaxpr.replace(eqns=[rewritten(equation) for equation in jaxpr.eqns])


def _counted_once(kernel, stated: Stated) -> "Launched":
    """A kernel equation's count (`_launched`), once a process for what it reads (`_count_key`): every later
    trace of the same kernel reads it (`_COUNTED`), a trace counting it meanwhile on another thread
    waited for rather than counted again; a count within a count counted on its own, waiting on none,
    so no thread waits on the count it is taking. A kernel `_count_key` cannot key counted afresh."""
    forms, buffers = _effective_forms(kernel), buffers_of(kernel)
    key = _count_key(kernel, stated, forms, buffers)
    if key is None or _COUNTING_HERE.get():
        return _launched(kernel, stated, forms, buffers)
    with _COUNTING:
        if (found := _COUNTED.get(key)) is not None:
            _COUNTED.move_to_end(key)
            return found
        counting = _IN_FLIGHT.get(key)
        if owned := counting is None:
            counting = _IN_FLIGHT[key] = concurrent.futures.Future()
    if not owned:
        # Another trace's count of it, or none where that count raised: then its own, which raises alike.
        found = counting.result()
        return _launched(kernel, stated, forms, buffers) if found is None else found
    settled: Launched | None = None
    token = _COUNTING_HERE.set(True)
    try:
        return (settled := _kept(kernel, stated, key, forms, buffers))
    finally:
        _COUNTING_HERE.reset(token)
        with _COUNTING:
            del _IN_FLIGHT[key]
            if settled is not None:
                _COUNTED[key] = settled
                while len(_COUNTED) > _COUNTED_MOST:
                    _COUNTED.popitem(last=False)
        counting.set_result(settled)


def _count_key(kernel, stated: Stated, forms: Mapping | None, buffers: Mapping) -> tuple | None:
    """What a kernel equation's count reads (`_launched`): its kernel by its `report.named` name in this
    process (`report.named_here`), operand buffers (`_buffers`), grid, cluster, threads and their axis or a
    Triton program's warps (`triton_warps`), forms (`_effective_forms`), platform, architecture, target
    (`gpu_target` whole: `_Counting.exposed` reads its rates and latencies), whether it interprets and its
    statement; None for a kernel no launch named here or a statement holding a traced value."""
    if kernel.primitive is mpmd.mpmd_map_p:
        (mesh,) = kernel.params["meshes"]
        name, threads = mesh.kernel_name, (mesh.num_threads, mesh.thread_name)
    else:
        name, threads = kernel.params["name"], triton_warps(kernel)
    if not isinstance(name, str) or not report.named_here(name):
        return None
    if any(isinstance(leaf, jax_core.Tracer) for leaf in jax.tree.leaves(dataclasses.astuple(stated))):
        # A statement a trace holds (a ragged walk's steps) is its trace's own.
        return None
    return (name, kernel.primitive.name, tuple(var.aval for var in _body(kernel).invars),
            tuple(buffers.items()), _grid(kernel), tuple(_cluster(kernel).items()), threads,
            next((kind for kind, table in _FORMS_BY_KIND.items() if forms is table), None),
            generation.lowering_platform(), generation.lowering_capability(),
            generation.gpu_target(), generation.interpreted_target().generation, launches.interpreting(),
            stated)


def _kept(kernel, stated: Stated, key: tuple, forms: Mapping | None, buffers: Mapping) -> "Launched":
    """A named kernel's count (`_launched`) as a start before kept it in the tuning store for what decides it
    (`_kept_key`, `tuning.stored_choice`), else counted and kept there where it read no declared fact
    (`dew._facts.recording`, which no key states); counted each start where no key states what decides it."""
    from dew import _facts
    from dew.nn.kernels import tuning

    stored_key, bucket = _kept_key(kernel, key), generation.gpu_target().generation
    if stored_key is not None and isinstance(found := tuning.stored_choice(bucket, stored_key), tuple):
        return Launched(*found)
    with _facts.recording() as reads:
        launched = _launched(kernel, stated, forms, buffers)
    if stored_key is not None and not reads:
        # A count holding a value no JSON states (a NumPy scalar of its own type, a NaN) is kept by none.
        with contextlib.suppress(TypeError, ValueError):
            tuning.store_choice(bucket, stored_key, tuple(launched))
    return launched


def _kept_key(kernel, key: tuple) -> str | None:
    """What decides a named kernel's count across starts (`report.stored_key`): its process key (`_count_key`)
    but its name, for which its body's identity stands (`report.kernel_identity`: its launch, all its body is
    traced from and Dew's code it runs), avals by their text, the whole targets it counts for and interprets
    (`gpu_target`, `interpreted_target`) and this module's code. None where a part has no JSON form
    (`tuning.encoded`), the name no identity, or the installation none."""
    from dew.nn.kernels import tuning

    name, primitive, avals, buffers, grid, cluster, threads, forms, platform, capability, *_, interpreting, \
        stated = key
    if (body := report.kernel_identity(name)) is None:
        return None
    try:
        fields = (primitive, [str(aval) for aval in avals],
                  [[at, given, str(aval)] for at, (given, aval) in buffers], [*grid],
                  [[axis, size] for axis, size in cluster], tuning.encoded(threads), forms, platform,
                  tuning.encoded(capability), tuning.encoded(generation.gpu_target()),
                  tuning.encoded(generation.interpreted_target()), interpreting, tuning.encoded(stated), body)
    except TypeError as unencoded:
        _log.debug("%s's count is kept by no start: %s", name, unencoded)
        return None
    return report.stored_key(frozenset({__name__}), *fields)


def _effective_forms(kernel) -> Mapping | None:
    """The special functions' forms a kernel's count reads (`forms_of` its compiler parameters): a Mosaic GPU
    kernel stating no compiler parameters its defaults' (accurate forms)."""
    forms = forms_of(kernel.params["compiler_params"])
    if forms is None and kernel.primitive is mpmd.mpmd_map_p and isinstance(
            kernel.params["meshes"][0], gpu_core.Mesh | gpu_core.WarpMesh):
        return ACCURATE_FORMS
    return forms


def launch_programs(kernel) -> int:
    """The programs launched by `kernel` (`mpmd_map` or `pallas_call`), each a multiprocessor's: its grid's
    product, a core map's each cluster's CTAs (`_cluster`; its grid's clusters, as Mosaic GPU launches them,
    the CUDA grid its grid times its cluster)."""
    return math.prod(_grid(kernel)) * math.prod(_cluster(kernel).values())


def _grid(kernel) -> tuple[int, ...]:
    """A kernel equation's grid: a core map's (its clusters), a `pallas_call`'s."""
    if kernel.primitive is mpmd.mpmd_map_p:
        (mesh,) = kernel.params["meshes"]
        return tuple(mesh.grid)
    return tuple(kernel.params["grid_mapping"].grid)


def _cluster(kernel) -> dict[str, int]:
    """A kernel equation's cluster, its CTAs along each of its axes by name (a core map's); none for a
    `pallas_call`."""
    if kernel.primitive is not mpmd.mpmd_map_p:
        return {}
    (mesh,) = kernel.params["meshes"]
    return dict(zip(mesh.cluster_names, mesh.cluster, strict=True))


def buffers_of(kernel) -> dict[int, tuple[int, jax_core.AbstractValue]]:
    """Each input of a kernel equation's body that is a buffer of the launch's, by its place: the buffer it
    is (its place; an output aliased to an input, that input's, `input_output_aliases`) and its whole aval.
    A core map's every input whole (`plgpu.kernel` allocates its scratch in its body); a pallas_call's index
    operands, then its blocks' arrays whole (`BlockMapping.array_aval`: a program's block is a view of its
    array), its scratch none."""
    body = _body(kernel)
    if kernel.primitive is mpmd.mpmd_map_p:
        return {at: (at, var.aval) for at, var in enumerate(body.invars)}
    mapping = kernel.params["grid_mapping"]
    index = mapping.num_index_operands
    aliased = {index + mapping.num_inputs + output: given
               for given, output in kernel.params["input_output_aliases"]}
    held = {at: (at, body.invars[at].aval) for at in range(index)}
    for at, block in enumerate(mapping.block_mappings, start=index):
        held[at] = (aliased.get(at, at), block.array_aval)
    return held


def launch_work(kernel, stated: Stated) -> Work:
    """A kernel equation's work from its body's emission, a launch's: each unit's, a step's `stated.steps`
    times and the rest each program's (`Emitted.issued`), under a consumer's share's issue at the share of
    the steps that issue (`Stated.issued`); compulsory bytes its device's (those it states, else each buffer
    it touches once), the bytes its copies read past each buffer's whole its L2's (`Work.l2_bytes`); span the
    steps its longest program walks (`Stated.longest`, else their mean); one kernel. Its cost estimate's
    (`_estimate`) and a step's price (`work_of`, `attention_decode.priced_step`) alike."""
    return _counted_once(kernel, stated)[0]


def emitted_of(kernel, stated: Stated, *, forms: Mapping | None = None) -> Emitted:
    """`kernel`'s body `Emitted` at `stated`'s step-issue and segment shares (`_effective_forms` where
    `forms` is None); split counts alter only grid and buffer extents, not the body's `Emitted`."""
    forms = _effective_forms(kernel) if forms is None else forms
    # The share of its walk's steps whose consumer's share issues its products, each where it states none.
    share = 1.0 if stated.issued is None or not stated.steps else stated.issued / stated.steps
    shares, body = stated.segment_shares, _body(kernel)
    if kernel.primitive is mpmd.mpmd_map_p:
        (mesh,) = kernel.params["meshes"]
        return emitted(body, mesh.num_threads or 1, mesh.thread_name, forms=forms, issued=share,
                       cluster=_cluster(kernel), segments=shares, alike=stated.alike)
    warps = triton_warps(kernel)
    return emitted(body, 1, None, forms=forms, issued=share, segments=shares,
                   threads=resources.THREADS if warps is None else warps * inline_work.WARP)


def launched_from(counted: Emitted, stated: Stated, programs: int, buffers: Mapping, *,
                  mosaic: bool, warps: int | None = None) -> "Launched":
    """`launch_work`'s work and issue warps from `counted`, `stated`, `programs` (`Emitted.ctas`), and
    `buffers`: one arithmetic owner shared by `_launched` and split-invariant repricing."""
    # The steps on its critical path: its longest program's walk where it states one, else their mean, a
    # CTA's.
    walked = stated.steps / (programs * counted.ctas) if stated.longest is None else stated.longest
    # Its buffers its body touches, each once, an output aliased to an input the input's.
    touched = {buffers[at][0]: buffers[at][1] for at in counted.touched if at in buffers}
    # Its compulsory bytes: those it states (a buffer it reads a part of, a laid recurrence's), else each
    # buffer its body touches whole, once.
    compulsory = stored(*touched.values()) if stated.bytes_accessed is None else stated.bytes_accessed
    # Its copies' reads of each buffer past the buffer's whole, read again from the L2: at most its rereads,
    # a first read no reread (an operand's, an output's read back) nor a store or a reduction, and one
    # buffer's rereads hiding no other's reads (row 14209). Its tiles' reads where it states the tiles its
    # programs visit, none where not: a program may visit none.
    reads: dict[int, float] = collections.defaultdict(float)
    for at in counted.touched & buffers.keys():
        reads[buffers[at][0]] += counted.read(at, stated, programs)
    rereads = sum(max(0.0, read - stored(touched[buffer])) for buffer, read in reads.items())
    # The tiles on its critical path: its programs' mean share, one where it states none.
    visited = 1 if stated.tiles is None else stated.tiles / programs
    # Its reads by buffer spent on its L2 bytes, none carried past the launch.
    work = Work(**{u: counted.issued(operator.attrgetter(u), stated.steps, programs, stated.tiles)
                   for u in ISSUED_UNITS if u != "issue_excess"}, device_bytes=compulsory, l2_bytes=rereads,
                device_reads=(), span=walked, kernels=1, chains=counted.paths(walked, visited))
    # Its walking roles' issue slots, the most one of them issues a step (`Work.issue_excess`).
    issuing = counted.issued(issue_slots, stated.steps, programs, stated.tiles)
    # A Mosaic GPU program's warps: a core map's (`plgpu.kernel`) or a call compiled with Mosaic GPU's
    # parameters (`forms_of`); a Triton program's every warp, each issuing its one body (`triton_warps`);
    # another backend's unknown.
    return Launched(dataclasses.replace(work, issue_excess=max(0.0, issue_slots(work) - issuing)),
                    _warps(counted) if mosaic else float(warps or 0), counted.live)


def _launched(kernel, stated: Stated, forms: Mapping | None, buffers: Mapping) -> "Launched":
    """`launch_work`'s work and warps (`warps_of`), with `forms` (`_effective_forms`) and `buffers`."""
    mosaic = kernel.primitive is mpmd.mpmd_map_p or forms in KERNEL_FORMS.values()
    return launched_from(emitted_of(kernel, stated, forms=forms), stated, math.prod(_grid(kernel)),
                         buffers, mosaic=mosaic, warps=None if mosaic else triton_warps(kernel))


def _warps(counted: Emitted) -> float:
    """The warps a Mosaic GPU program's issue spreads over, from the population its issue slots count
    (`Emitted.issued`: the busiest walking warpgroup's step, the steps they walk together): each warpgroup
    whose step has at least half the busiest's issue slots its four, weighted by its share of the busiest's,
    a step of its walk's where any walks, else outside it; a warpgroup issuing a sliver hides no interval the
    slots count. A program is a CTA's: a cluster's warpgroups (`Emitted.ctas`) its CTAs' together."""
    stepped = [step for step in counted.stepped if step is not None]
    slots = ([issue_slots(step) for step in stepped] if stepped
             else [issue_slots(role.fixed + role.tiled) for role in counted.roles])
    busiest = max(slots, default=0.0)
    if busiest <= 0:
        return 0.0
    return 4 * sum(each for each in slots if 2 * each >= busiest) / busiest / counted.ctas


def _estimate(work: Work) -> pl.CostEstimate:
    """A kernel's cost estimate from its launch's work (`launch_work`): its tensor work (every precision's
    FLOPs), its exponentials and the bytes it states, each the nearest whole count (a share's work at a
    fraction of its steps no binary fraction states, `Stated.issued`, sits a hair under its whole:
    truncated, a unit short)."""
    return pl.CostEstimate(flops=round(work.flops + work.tf32_flops + work.fp8_flops),
                           transcendentals=round(work.exponentials), bytes_accessed=round(work.device_bytes))


class Launched(NamedTuple):
    """A costed launch as its emission counted it once: its work (`launch_work`), the warps its programs
    issue over (`_warps`) and its warpgroups' live registers (`live`)."""

    work: Work
    warps: float
    live: tuple[int, ...] = ()
    """Each warpgroup's most registers a thread holds its values in at once (`Emitted.live`)."""


_LIVE_POINTS: contextvars.ContextVar[bool] = contextvars.ContextVar("live_points", default=False)
"""Whether a count keeps what its roles hold at each program point (`live_points`)."""
_LAUNCHED: "weakref.WeakKeyDictionary[jax_core.Jaxpr, Launched]" = weakref.WeakKeyDictionary()
"""Each costed launch's count (`Launched`) by its kernel's body, as `_filled` counted it: a program a
launch's lowering cache holds (`tuning.lowered_once`) answers with the body it traced once."""

_COUNTED: "collections.OrderedDict[Hashable, Launched]" = collections.OrderedDict()
"""Each launch-named kernel's count by what it reads (`_count_key`), shared by every trace of the kernel in a
process (`_counted_once`) so a planner tracing a step's candidates does not recount the same launches; the
least recently read past `_COUNTED_MOST` dropped."""
_COUNTED_MOST = 4096
_COUNTING = threading.Lock()
"""`_COUNTED`'s and `_IN_FLIGHT`'s guard: traces on several threads read and fill them."""
_COUNTING_HERE: contextvars.ContextVar[bool] = contextvars.ContextVar("counting_here", default=False)
"""Whether a count is being taken in this context (`_counted_once`): a count within it waits on none."""
_IN_FLIGHT: "dict[Hashable, concurrent.futures.Future]" = {}
"""Each count a trace is taking (`_counted_once`), by its key, the count it settles to (None where it
raised), which another trace of the kernel meanwhile waits for."""


def forms_of(compiler_params) -> Mapping | None:
    """The special functions' forms a kernel compiled with `compiler_params` (a `CompilerParams` instance
    or a mapping of one) lowers them to: a Mosaic GPU kernel's approximate forms where they ask
    `approx_math`, its accurate ones elsewhere; a Pallas Triton kernel's own (`TRITON_FORMS`); None for
    another backend's, counted by `operation_work`'s one rule."""
    held = compiler_params
    if isinstance(compiler_params, Mapping):
        held = compiler_params.get("mosaic_gpu") or compiler_params.get("triton")
    if isinstance(held, triton_core.CompilerParams):
        return TRITON_FORMS
    if not isinstance(held, gpu_core.CompilerParams):
        return None
    return APPROXIMATE_FORMS if held.approx_math else ACCURATE_FORMS


def _body(kernel) -> jax_core.Jaxpr:
    """A kernel equation's body: its `mpmd_map`'s one jaxpr or its `pallas_call`'s."""
    return kernel.params["jaxprs"][0] if kernel.primitive is mpmd.mpmd_map_p else kernel.params["jaxpr"]


def live_points(kernel) -> tuple[tuple[liveness.Point, ...], ...]:
    """Each warpgroup's live set at each program point its count passes, in order (`liveness.Point`: the
    registers a thread holds there and the values holding them, `liveness.Held`), the kernel counted again
    at no steps with them asked for (`_Counting.rose`); a body run more than once (a loop's counted trips,
    each warp of a warp-specialized body, each arm of a branch) its points each time. A role's most words
    of any point are its `Launched.live`."""
    token = _LIVE_POINTS.set(True)
    try:
        return tuple(role.points for role in emitted_of(kernel, Stated(steps=0)).roles)
    finally:
        _LIVE_POINTS.reset(token)


def launched_of(kernel) -> Launched:
    """A kernel equation's launch (`Launched`: its work, the warps its programs issue over, each warpgroup's
    most live registers a thread) as its emission counted it costing it (`costed`), or, where costing counted
    none (a launch stating no walk: a spans call's unsized cost, a rewalk's none), counted now at no steps for
    its registers and warps, kept by nothing a price reads (`launched_kernels`, `work_of`, `held_of`)."""
    launched = _LAUNCHED.get(_body(kernel))
    return _counted_once(kernel, Stated(steps=0)) if launched is None else launched


def resident_of(kernel) -> int:
    """The programs a multiprocessor holds of a kernel equation's launch as its plan compiled it: its Mosaic
    GPU parameters' `min_blocks_per_sm` (`mosaic.compiler_params`' `resident`), one where it states none."""
    params = kernel.params.get("compiler_params")
    held = params.get("mosaic_gpu") if isinstance(params, Mapping) else params
    if not isinstance(held, gpu_core.CompilerParams):
        return 1
    return max(1, held.min_blocks_per_sm)


def triton_warps(kernel) -> int | None:
    """The warps each program of a Pallas Triton launch runs (its `CompilerParams.num_warps`; Pallas's 4
    where it names none), each issuing the program's body over its share of the block; None for another
    backend's launch."""
    params = None if kernel.primitive is mpmd.mpmd_map_p else kernel.params.get("compiler_params")
    held = params.get("triton") if isinstance(params, Mapping) else params
    if not isinstance(held, triton_core.CompilerParams):
        return None
    return TRITON_WARPS if held.num_warps is None else held.num_warps


TRITON_WARPS = 4
"""The warps a Pallas Triton program runs where its parameters name none (Pallas's default)."""


def held_of(kernel, target: targets.GpuTarget) -> int | None:
    """The programs a multiprocessor of `target` can hold at once of a Mosaic GPU launch as its plan
    compiled it: as many as its register file holds at the most registers its compile lets a thread take
    (its `min_blocks_per_sm` programs' share, at most 255, `resources.thread_share`), at least those, within
    `Multiprocessor.resident_blocks` and `resident_threads`; one whose roles raise their registers
    (setmaxnreg) takes its residency's share whole (`resources.RAISES_HONORED`), so holds its
    `min_blocks_per_sm` alone, and one of few threads holds more whatever its registers. Reads no shared
    memory, which a caller's plan bounds (`resident_at`). A Pallas Triton launch's: at most those its
    threads, blocks and live registers leave room for (`_triton_held`); None for another backend's."""
    if (warps := triton_warps(kernel)) is not None:
        return _triton_held(kernel, warps, target)
    if kernel.primitive is not mpmd.mpmd_map_p:
        return None
    (mesh,) = kernel.params["meshes"]
    threads = (mesh.num_threads or 1) * resources.THREADS
    floor = resident_of(kernel)
    with generation.as_target(target):
        held = resources.facts()
        registers = held.registers // (resources.thread_share(threads, floor) * threads)
        return max(floor, min(registers, held.resident_blocks, held.resident_threads // threads))


def _triton_held(kernel, warps: int, target: targets.GpuTarget) -> int:
    """The programs a multiprocessor of `target` holds at most of a Pallas Triton launch of `warps` warps a
    program: within its resident blocks and threads, and its register file at the registers its count
    finds a thread holding at once (`Launched.live`, in the allocator's steps), a floor on its compile's:
    Triton's compile chooses its registers, which no parameter states."""
    threads = warps * inline_work.WARP
    launched = _LAUNCHED.get(_body(kernel))
    live = max(launched.live, default=0) if launched is not None else 0
    with generation.as_target(target):
        held = resources.facts()
        fitting = min(held.resident_blocks, held.resident_threads // threads)
        if not live:
            return max(1, fitting)
        registers = -(-live // held.register_step) * held.register_step
        return max(1, min(fitting, held.registers // (registers * threads)))


def resident_at(kernel, planned: int, target: targets.GpuTarget) -> int:
    """The programs a multiprocessor of `target` runs at once of a kernel equation's launch its plan holds
    `planned` of: at most those its compile can hold (`held_of`), where it compiled for fewer (no
    attention launch states its plan's residency); `planned` for another backend's."""
    held = held_of(kernel, target)
    return planned if held is None else max(1, min(planned, held))


def launched_kernels(jaxpr: jax_core.Jaxpr) -> list[tuple[jax_core.JaxprEqn, Launched]] | None:
    """A traced program's native launches in sequence, through the calls it makes (`_expanded`), each with
    its costed launch (`Launched`: work and warps as its emission counted them): the one discovery a planner
    prices a program's launches by. None where any launch's work its emission does not count, or a launch
    lies under a loop or a branch, whose trips or taken arm no sequence states: its price unknown, never 0."""
    found = []
    for equation in jaxpr.eqns:
        if equation.primitive in programs.NATIVE_KERNELS:
            if (launched := _LAUNCHED.get(_body(equation))) is None:
                return None
            found.append((equation, launched))
        elif (expanded := _expanded(equation)) is not None:
            if (called := launched_kernels(expanded[0])) is None:
                return None
            found += called
        elif any(inner.primitive in programs.NATIVE_KERNELS for inner in programs.equations(jaxpr.replace(
                eqns=[equation]))):
            return None
    return found


def work_of(kernel) -> Work | None:
    """A kernel equation's work as its costed launch counted it (`launch_work`), None where no costed launch
    counted it (a launch whose cost its emission does not count, `costed`)."""
    launched = _LAUNCHED.get(_body(kernel))
    return None if launched is None else launched.work
