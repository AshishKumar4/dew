"""XLA's portable grouped and dense products, the arm every grouped launch's selector falls back to and the
GEMM's own portable branch (`kernels.gemm`): its products as the call's precision multiplies them
(`as_multiplied`), dense (`xla_dot`) and ragged (`xla_ragged_dot`, its rows placed past the groups,
`ragged_placement`), a step-scaled one (`step_scaled`), a projection differentiated by its own products
(`portable_projection`), the small product a decode step forms as its reduction (`small_product`), and the
platform choice between a kernel and them (`_on_platform`)."""

import contextlib
import functools
import itertools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.dtypes import canonicalize_dtype, promote_dtype
from flax.typing import Dtype, PrecisionLike

from dew._rime.op_work import eight
from dew.nn.kernels.product import SCALE_DEPTH

from ... import _facts
from ..contracted import kept_partial, partial_contraction, requested_partial, without_reduced
from ..derivative_kinds import KernelGlue, Protected
from ..derivatives import Realization, Statement, bind, held_together
from ..precision import (
    accumulated,
    at_least_fp32,
    computed_einsum,
    exact_products,
    float32_einsum,
    fp32_sum,
    ragged,
    rounded_operand,
    stated_algorithm,
    twice_scaled,
)
from ..sharding import explicit_spec, manual_map, spec_partitions, typed_mesh
from . import generation, targets


def interpreted(interpret_on_cpu: bool) -> bool:
    """Whether a call asking `interpret_on_cpu` interprets its kernel: where the context places it on a CPU
    (`generation.placed_platform`), not wherever this process's default backend is one. A GPU's program a
    CPU host compiles ahead (its default device a compile-only GPU's, `dew.training.ahead`) holds no
    interpreted branch: the interpreter's host callbacks' ordered effect, every branch's in the program, took
    a token parameter on its CUDA executable, which its run on the GPU did not pass (row 8099)."""
    return interpret_on_cpu and generation.placed_platform() == 'cpu'


@contextlib.contextmanager
def interpreted_context(interpret_on_cpu: bool):
    """Bind `generation.assumed(generation.interpreted_target())` while `interpreted(interpret_on_cpu)` holds
    (row 12158)."""
    with (generation.assumed(generation.interpreted_target())
          if interpreted(interpret_on_cpu) else contextlib.nullcontext()):
        yield


def _on_platform(kernel, fallback, interpret_on_cpu: bool):
    """`kernel` where the call lowers for its target's platform (CUDA, or a TPU's), and `fallback`
    everywhere else: a TPU's program, which never runs on CUDA, holds no CUDA branch, and a GPU's no TPU
    branch. A test's `interpret_on_cpu` interprets the kernel in a CPU process, as the GPU or TPU it
    emulates (`generation.assumed`), which it must state: interpreted for no device's facts, a launch
    would have none to derive its tile from, and the call would quietly run `fallback`. Interpreted, the
    program holds that branch alone: placed on a CPU (`interpreted`), it lowers for the CPU, a device's
    lowering placing its program on that device (`generation.gpu_mesh`), so a device's branch beside it
    would derive and trace the kernel again for no lowering, as a device's program holds no interpreted
    branch (row 8099). A new family member runs its template after the hardware-free checks, its native
    qualification an open item until measured."""
    target = generation.gpu_target()
    tpu = targets.tpu(target)
    if not interpreted(interpret_on_cpu):
        native = functools.partial(kernel, interpret=False)
        # Rime's PJRT plugin compiles a CUDA program as XLA's CUDA backend does: its kernel's selector runs
        # Rime's composites there, refusing XLA's kernel languages (`selection.Kernel`), each platform's
        # branch chosen for its own compiler where either may lower the call (`generation.lowered_by_each`).
        return ({'tpu': native} if tpu else generation.lowered_by_each(native)), fallback
    if not tpu and targets.capability(target.generation) is None:
        raise ValueError("interpret_on_cpu interprets the kernel as the GPU or TPU this CPU process "
                         "emulates; state it with generation.assumed(...)")
    return {'cpu': functools.partial(kernel, interpret=True)}, fallback


def committed_device(operands):
    """A process-local device of concrete `operands` when every committed leaf shares one platform
    (including homogeneous multi-host sharding), or None if uncommitted, traced, empty, or mixed-platform."""
    from jax.core import Tracer

    devices = {
        device
        for leaf in jax.tree.leaves(operands)
        if isinstance(leaf, jax.Array) and not isinstance(leaf, Tracer) and leaf.committed
        for device in leaf.devices()
    }
    platforms = {device.platform for device in devices}
    if len(platforms) != 1:
        return None
    local = next((device for device in devices if device.process_index == jax.process_index()), None)
    return local if local is not None else jax.local_devices(backend=next(iter(platforms)))[0]


@contextlib.contextmanager
def committed_context(operands):
    """Bind `jax.default_device(committed_device(operands))` for concrete committed `operands` (row 12158)."""
    from jax.core import Tracer

    if any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(operands)):
        yield
        return
    device = committed_device(operands)
    with jax.default_device(device) if device is not None else contextlib.nullcontext():
        yield


def dispatched(kernel, portable, interpret_on_cpu: bool, *operands):
    """`kernel` where the call lowers for CUDA, interpreted on the CPU where asked, `portable` elsewhere
    (`_on_platform`). Resolves concrete committed placement before `_on_platform`, traces abstractly so every
    branch selects, then runs eagerly on the committed device (row 11887). Host constants among `operands`
    (NumPy arrays: a call's stated group sizes) reach each branch as they are, the rest traced through the
    dispatch: a launch's tile reads stated sizes (`row_tiles.whole_tiles`) and makes its tables of them on
    the host, where traced through the dispatch they read as no sizes the call states."""
    from jax.core import Tracer

    held = {at: each for at, each in enumerate(operands) if isinstance(each, np.ndarray)}
    if held:
        def bound(function):
            def call(*traced, **named):
                given = iter(traced)
                return function(*(held[at] if at in held else next(given) for at in range(len(operands))),
                                **named)
            return call

        return dispatched(bound(kernel), bound(portable), interpret_on_cpu,
                          *(each for at, each in enumerate(operands) if at not in held))

    def run():
        branches, default = _on_platform(kernel, portable, interpret_on_cpu)

        def call(*args):
            return jax.lax.platform_dependent(*args, default=default, **branches)

        return call

    if not any(isinstance(leaf, Tracer) for leaf in jax.tree.leaves(operands)):
        with committed_context(operands):
            call = run()
            jax.eval_shape(call, *operands)
            return call(*operands)
    return run()(*operands)


def as_multiplied(tokens: jax.Array, kernel: jax.Array, precision: PrecisionLike) -> tuple:
    """`tokens` and `kernel` as XLA's portable product multiplies them, and its precision (`xla_ragged_dot`,
    `xla_dot`). A precision level (`lax.Precision`) on 16-bit operands is their product's at the default,
    every level the same exact products; a dot algorithm the product is declared with (`lax.DotAlgorithm`,
    `DotAlgorithmPreset`: its accumulator among it), the call's or, where it states none, the run's
    (`precision.stated_algorithm`), reaches XLA as stated, run or refused by the backend, never another
    computation."""
    if any(eight(operand.dtype) for operand in (tokens, kernel)):
        # FP8 codes are each exact in bfloat16: the product is theirs there, summed in the preferred type
        # (the FP8 contract's reference arm, testing.md, FP8 products). XLA's GPU compiler rewrites no
        # ragged dot of widened FP8 codes into its narrower-summing FP8 GEMM (sm90's lowering of this
        # product holds no F8 GEMM, row 1625).
        return tokens.astype(jnp.bfloat16), kernel.astype(jnp.bfloat16), jax.lax.Precision.DEFAULT
    if all(jnp.finfo(operand.dtype).bits == 16 for operand in (tokens, kernel)):
        # The algorithm the product is declared with, the call's or the run's (an omitted precision under a
        # run's algorithm is that algorithm, row 13686), passed explicitly; a level, the default's.
        algorithm = stated_algorithm(precision)
        return tokens, kernel, jax.lax.Precision.DEFAULT if algorithm is None else algorithm
    if tokens.dtype != kernel.dtype:
        # A 16-bit operand beside a wider one would reach the TPU kernel
        # 16-bit at HIGHEST too; widened, it is the same values (exactly),
        # and the wider operand keeps the precision the call asked for.
        wide = jnp.promote_types(tokens.dtype, kernel.dtype)
        return tokens.astype(wide), kernel.astype(wide), precision
    return tokens, kernel, precision


def _forced_xla_product[T](fn: Callable[..., T], *args: jax.typing.ArrayLike | None) -> T:
    """A forced-XLA grouped/dense product, its operations marked as Rime's fusion leaves them
    (`composites.common.xla_passthrough`)."""
    from . import selection

    if selection.forced(generation.Choice.GROUPED_MATMUL) == "xla":
        from dew._rime.composites.common import xla_passthrough

        return xla_passthrough(fn, *args)
    return fn(*args)


def xla_contracted_dot(
    lhs: jax.Array, rhs: jax.Array, *, dimension_numbers, precision: PrecisionLike = None,
    preferred_element_type: Dtype | None = None, placed: jax.sharding.NamedSharding | None = None,
    unreduced: frozenset[str] = frozenset(),
) -> jax.Array:
    """A dense `dot_general` under `accumulated` and `_forced_xla_product`: aligns Explicit placements
    through `sharding.contracted_placement`, and when Explicit axes split a contracted dimension on both
    operands under forced `grouped_matmul="xla"`, or keeps some of them partial and sums the others, runs
    the local dot inside `shard_map` with its non-manual output placement and emits `jax.lax.psum` outside
    the forced-XLA marker (`composites.common.xla_passthrough`), the local dot marked alone
    (`contracted.partial_contraction`)."""
    from dew.mesh import contracted_placement, summed_over

    from . import selection

    forced_xla = selection.forced(generation.Choice.GROUPED_MATMUL) == "xla"
    lhs, rhs, contracted_placed, summed = contracted_placement(
        lhs, rhs, dimension_numbers, separate_collectives=forced_xla)
    base_placed, requested = requested_partial(placed, unreduced)
    out_placed = contracted_placed if contracted_placed is not None else base_placed
    if out_placed is not None and summed:
        whole = summed_over(out_placed.spec, frozenset())

        def run_local(a: jax.Array, b: jax.Array) -> jax.Array:
            local_out = jax.sharding.NamedSharding(jax.sharding.get_abstract_mesh(), whole)
            return accumulated(
                functools.partial(jax.lax.dot_general, dimension_numbers=dimension_numbers,
                                  precision=precision, out_sharding=local_out),
                a, b, preferred_element_type=preferred_element_type)

        local = functools.partial(_forced_xla_product, run_local) if forced_xla else run_local
        mapped = partial_contraction(local, (lhs, rhs), summed=summed, out=out_placed, requested=requested,
                                     always=forced_xla, native_unreduced=True)
        if mapped is not None:
            return mapped
        if kept := kept_partial(requested, summed, out_placed):
            out_placed = jax.sharding.NamedSharding(out_placed.mesh, out_placed.spec.update(unreduced=kept))
    located = {} if out_placed is None else {"out_sharding": out_placed}

    def run(a: jax.Array, b: jax.Array) -> jax.Array:
        return accumulated(functools.partial(jax.lax.dot_general, dimension_numbers=dimension_numbers,
                                             precision=precision, **located),
                           a, b, preferred_element_type=preferred_element_type)

    return _forced_xla_product(run, lhs, rhs)


def xla_dot(tokens: jax.Array, matrix: jax.Array, *, transposed: bool = False,
            precision: PrecisionLike = None, preferred_element_type: Dtype | None = None,
            unreduced: frozenset[str] = frozenset()) -> jax.Array:
    """A dense product, every row through one matrix (`[depth, width]`, or `[width, depth]` where
    `transposed`: a depth-contiguous weight's view, contracted where it lies, so a pass replaying the
    program's product reads that order), as `xla_ragged_dot` multiplies a group's rows (`as_multiplied`), as
    XLA's own dot: no group, so no row masked, and no ragged dot to trace or to expand (a dense call's
    portable branch, `gemm`'s), summed as `precision.accumulated` sums a contraction (XLA's own on a CPU,
    row 5448)."""
    tokens, matrix, precision = as_multiplied(tokens, matrix, precision)
    numbers = (((1,), (1 if transposed else 0,)), ((), ()))
    return xla_contracted_dot(tokens, matrix, dimension_numbers=numbers, precision=precision,
                              preferred_element_type=preferred_element_type, unreduced=unreduced)


def xla_ragged_dot(tokens: jax.Array, kernel: jax.Array, group_sizes: jax.Array, *,
                   precision: PrecisionLike = None, preferred_element_type: Dtype | None = None,
                   transposed: bool = False, unreduced: frozenset[str] = frozenset()) -> jax.Array:
    """`jax.lax.ragged_dot` as every backend runs it alike: each group's rows times its `[depth, width]`
    matrix, or its `[width, depth]` one where `transposed`, contracted where it lies (`xla_dot`'s), no
    transpose of it formed: XLA:TPU, compiling a reference as written (its simplifier off), lowers no
    standalone transpose of a matrix stack (row 12127). Nor does a derivative of a transposed read: its
    transposes form each operand's cotangent in the order and placement it is stored
    (`_transposed_ragged_dot`, row 19496).

    A 16-bit product is exact at any precision, and XLA's TPU ragged-dot
    kernel refuses 16-bit operands at HIGHEST ("Bad lhs type"), so two of
    them multiply at DEFAULT: the same products, summed in the preferred
    type. A 16-bit operand beside a wider one is widened to it.
    XLA's TPU kernel writes values into the rows past the groups, where
    other backends write zeros, and its lhs cotangent is the same kernel.
    Those rows are zeroed going in and coming out, so neither the output
    nor a dropped row's gradient carries them. Its sums are `precision.accumulated`'s (XLA's own on a CPU,
    row 5448).
    """
    from dew.mesh import align_contracted_pair

    tokens, kernel = without_reduced(tokens), without_reduced(kernel)
    tokens, kernel, precision = as_multiplied(tokens, kernel, precision)
    # bincount widens under x64; TPU ragged-dot only lowers int32 counts.
    # Keep the wider domain for CPU calls whose row count actually needs it.
    index_dtype = jnp.int32 if tokens.shape[0] <= np.iinfo(np.int32).max else jnp.int64
    if group_sizes.dtype == jnp.int64:
        group_sizes = group_sizes.astype(index_dtype)

    def run_plain(t: jax.Array, k: jax.Array, gs: jax.Array) -> jax.Array:
        grouped = jnp.arange(t.shape[0], dtype=index_dtype)[:, None] < jnp.sum(
            gs, dtype=index_dtype
        )
        product = ragged_product(t, k, gs, precision=precision, transposed=transposed)
        # A transposed read's product as every platform but a CPU summing wide runs it, its transposes its own
        # (`_transposed_ragged_dot`); a CPU's wide sum differentiates the product's float64 sum as before.
        narrow = functools.partial(_transposed_read, precision=precision) if transposed else None
        out = ragged(product, jnp.where(grouped, t, 0), k, gs,
                     preferred_element_type=preferred_element_type, summed_wide=True, narrow=narrow)
        return jnp.where(grouped, out, 0)

    if unreduced:
        tokens, kernel, shared_k = align_contracted_pair(
            tokens, kernel, 1, 2 if transposed else 1, only_if=frozenset(unreduced))
        out_p = ragged_placement(((tokens, 0), (kernel, 1 if transposed else -1)), group_sizes)
        if out_p is not None:
            mapped = partial_contraction(functools.partial(_forced_xla_product, run_plain),
                                         (tokens, kernel, group_sizes), summed=shared_k, out=out_p,
                                         requested=frozenset(unreduced))
            if mapped is not None:
                return mapped

    return _forced_xla_product(run_plain, tokens, kernel, group_sizes)


def _transposed_read(tokens: jax.Array, matrices: jax.Array, group_sizes: jax.Array, *,
                     precision: PrecisionLike, preferred_element_type: Dtype | None) -> jax.Array:
    """`xla_ragged_dot`'s narrow product of a transposed read (`precision.ragged`'s `narrow`)."""
    return _transposed_ragged_dot(tokens, matrices, group_sizes, precision, preferred_element_type)


def _transposed_value(tokens: jax.Array, matrices: jax.Array, group_sizes: jax.Array,
                      precision: PrecisionLike, preferred_element_type: Dtype | None) -> jax.Array:
    """Each group's rows times its matrix held `[width, depth]`, contracted where it lies
    (`ragged_product`)."""
    product = ragged_product(tokens, matrices, group_sizes, precision=precision, transposed=True)
    return product(tokens, matrices, group_sizes, preferred_element_type=preferred_element_type)


def _transposed_meaning(tokens: jax.Array, matrices: jax.Array, group_sizes: jax.Array,
                        precision: PrecisionLike, preferred_element_type: Dtype | None) -> jax.Array:
    """What `_transposed_value` is, a bilinear map of the rows and the matrices (`generation.bilinear_map`)
    whose transposes each form their operand's cotangent as it is stored: the rows' each group's cotangent
    rows times its `[width, depth]` matrix, contracted along the width it holds first; the matrices' each
    group's cotangent rows contracted with its rows into `[groups, width, depth]` (`contracted_rows`), placed
    as the matrices are. JAX's own transpose of the ragged dot formed the matrices' `[groups, depth, width]`
    and swapped it after: a standalone transpose of a stack, which XLA:TPU compiling a reference as written
    lowers none of (row 19496). Each sum the work dtype's, as the platform sums it, and rounded once to its
    operand's dtype; every order a contraction of two of the three."""
    rows_dtype, matrices_dtype = tokens.dtype, matrices.dtype
    placed = ragged_placement(((matrices, 0), (matrices, 1), (matrices, 2)), group_sizes)

    def product(sizes, rows, stack):
        return _transposed_value(rows, stack, sizes, precision, preferred_element_type)

    def rows_pulled(sizes, stack, cotangent):
        cotangent, stack, multiplied = as_multiplied(cotangent, stack, precision)
        pulled = ragged_product(cotangent, stack, sizes, precision=multiplied)
        return ragged(pulled, cotangent, stack, sizes,
                      preferred_element_type=at_least_fp32(cotangent.dtype)).astype(rows_dtype)

    def stack_pulled(sizes, rows, cotangent):
        work = at_least_fp32(jnp.promote_types(cotangent.dtype, rows.dtype))
        return contracted_rows(cotangent, rows, sizes, precision=precision, placed=placed,
                               preferred_element_type=work, summed_wide=False).astype(matrices_dtype)

    return generation.bilinear_map(product, rows_pulled, stack_pulled, group_sizes, tokens, matrices)


_transposed_ragged_dot = bind(
    Statement("test_a_transposed_ragged_dot_holds_every_order", meaning=_transposed_meaning,
              nondiff_argnums=(3, 4)),
    Realization(_transposed_value, kind=KernelGlue()))


def contracted_rows(left: jax.Array, right: jax.Array, group_sizes: jax.Array, *, precision: PrecisionLike,
                    placed: jax.sharding.NamedSharding | None, preferred_element_type: Dtype | None,
                    summed_wide: bool = True, unreduced: frozenset[str] = frozenset()) -> jax.Array:
    """Each group's rows of `left` `[rows, m]` and `right` `[rows, n]` contracted into its `[m, n]`, `[groups,
    m, n]` (`CONTRACTED_ROWS`, XLA's ragged dot's own weight gradient form) placed at `placed`: its operands
    and precision as every product of XLA's ragged dot takes them (`as_multiplied`: XLA's TPU kernel refuses
    16-bit operands at HIGHEST, row 7064), summed as `precision.ragged` sums it (`summed_wide` a CPU's wide
    sum where its arithmetic takes one). When Explicit axes split axis 0 (`rows`) on both operands and
    `unreduced` or `placed`'s own unreduced axes ask to keep any of those axes partial
    (`contracted.partial_contraction`), clips `group_sizes` to each shard's contiguous row
    interval inside `shard_map`, sums only non-kept row axes, and returns the partial `[G, m, n]`."""
    from dew.mesh import align_contracted_pair, kept_axes, summed_over

    from .projections import local_sizes

    left, right = without_reduced(left), without_reduced(right)
    left, right, multiplied = as_multiplied(left, right, precision)
    clean_placed, requested = requested_partial(placed, unreduced)
    if requested and clean_placed is not None:
        left, right, l_rows = align_contracted_pair(left, right, 0, 0, only_if=requested)
        dropped_rows = set(l_rows)
        kept_spec = kept_axes(summed_over(clean_placed.spec, frozenset()), lambda ax: ax not in dropped_rows)

        def local(a: jax.Array, b: jax.Array, gs: jax.Array) -> jax.Array:
            local_gs = local_sizes(gs, a.shape[0], l_rows).astype(gs.dtype)
            inner_mesh = jax.sharding.get_abstract_mesh()
            local_placed = (jax.sharding.NamedSharding(inner_mesh, kept_spec) if inner_mesh.explicit_axes
                            else None)
            local_prod = functools.partial(
                jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=CONTRACTED_ROWS,
                precision=multiplied, out_sharding=local_placed)
            return _forced_xla_product(
                lambda x, y, s: ragged(local_prod, x, y, s, preferred_element_type=preferred_element_type,
                                       summed_wide=summed_wide),
                a, b, local_gs)

        mapped = partial_contraction(local, (left, right, group_sizes), summed=l_rows, out=clean_placed,
                                     requested=requested)
        if mapped is not None:
            return mapped

    product = functools.partial(jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=CONTRACTED_ROWS,
                                precision=multiplied, out_sharding=clean_placed)
    return _forced_xla_product(
        lambda a, b, gs: ragged(product, a, b, gs, preferred_element_type=preferred_element_type,
                                summed_wide=summed_wide),
        left, right, group_sizes)


CONTRACTED_ROWS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(([0], [0]), ([], [])), lhs_ragged_dimensions=[0], rhs_group_dimensions=[])
"""A ragged dot over its rows, each group's rows of both operands contracted into the group's matrix: a
grouped GEMM's weight gradient, `[rows, depth]` and `[rows, width]` to `[groups, depth, width]`."""


_GROUPED_ROWS = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(((1,), (1,)), ((), ())), lhs_ragged_dimensions=(0,), rhs_group_dimensions=(0,))
"""`jax.lax.ragged_dot`'s own: each group's rows of `[rows, depth]` times its `[depth, width]` matrix."""

_GROUPED_ROWS_TRANSPOSED = jax.lax.RaggedDotDimensionNumbers(
    dot_dimension_numbers=(((1,), (2,)), ((), ())), lhs_ragged_dimensions=(0,), rhs_group_dimensions=(0,))
"""Each group's rows of `[rows, depth]` times its `[width, depth]` matrix, contracted along the depth it
holds last."""


def ragged_product(values: jax.Array, matrices: jax.Array, group_sizes: jax.Array, *,
                   precision: PrecisionLike = None, transposed: bool = False) -> Callable[..., jax.Array]:
    """`jax.lax.ragged_dot_general` bound for `values` times `matrices` (`product(values, matrices,
    group_sizes, preferred_element_type=...)`): its grouped rows, `precision`, and its output placed where an
    Explicit mesh axis places its operands (`ragged_placement`): JAX infers no placement for a ragged dot
    there (row 12401). A partial of the primitive itself, which `precision.accumulated` reads as a ragged
    dot, its group sizes counted, not multiplied (row 12460)."""
    placed = ragged_placement(((values, 0), (matrices, 1 if transposed else -1)), group_sizes)
    numbers = _GROUPED_ROWS_TRANSPOSED if transposed else _GROUPED_ROWS
    return functools.partial(jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=numbers,
                             precision=precision, out_sharding=placed)


def placed_ragged_dot(values: jax.Array, matrices: jax.Array, group_sizes: jax.Array, *,
                      precision: PrecisionLike = None,
                      preferred_element_type: Dtype | None = None) -> jax.Array:
    """`jax.lax.ragged_dot` as written (its one primitive, which a fuser reads as the program's dot), placed
    where an Explicit mesh axis places its operands (`ragged_product`); its zeros where it has no groups
    (`precision.ragged`)."""
    values, matrices = without_reduced(values), without_reduced(matrices)
    product = ragged_product(values, matrices, group_sizes, precision=precision)
    return ragged(product, values, matrices, group_sizes, preferred_element_type=preferred_element_type)


def ragged_placement(sources: tuple, group_sizes: jax.Array | None = None
                     ) -> jax.sharding.NamedSharding | None:
    """Where a ragged product lands where an operand's type places it on a mesh with Explicit axes, split or
    not. JAX infers no placement for a ragged dot. The counts alone can carry the mesh even when
    neither multiplicand does. Each output dimension is placed as the operand
    dimension it comes from (`sources`, each `(operand, axis)`, or None for one no operand dimension gives: a
    group axis), a contraction's sum whole, a mesh axis placing two dimensions placing the first alone
    (`mesh.placed_once`: a later dimension keeps its other axes); whole on the context's mesh where no
    operand's type names one but the context's has an Explicit axis; None otherwise."""
    from dew.mesh import placed_once
    from dew.nn.sharding import explicit_placement

    shardings = [None if source is None else explicit_placement(jax.typeof(source[0])) for source in sources]
    counts = None if group_sizes is None else explicit_placement(jax.typeof(group_sizes))
    mesh = next((each.mesh for each in (*shardings, counts) if each is not None), None)
    if mesh is None:
        # Operands no mesh types (a jitted program's constants) under a context mesh with an Explicit axis,
        # which still asks a ragged dot its placement: whole on it.
        context = jax.sharding.get_abstract_mesh()
        if context.empty or not context.explicit_axes:
            return None
        return jax.sharding.NamedSharding(context, jax.sharding.PartitionSpec())
    entries = []
    for source, each in zip(sources, shardings, strict=True):
        axis = 0 if source is None else source[1] % source[0].ndim
        entries.append(None if each is None or axis >= len(each.spec) else each.spec.partitions[axis])
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*placed_once(entries)))


def _explicit_axes_at(array: jax.Array, axis: int) -> tuple[str, ...]:
    from dew.mesh import mesh_axes, spec_partitions

    placed = explicit_spec(array)
    return () if placed is None else mesh_axes(spec_partitions(placed.spec, array.ndim)[axis])


def _unshard_axis(array: jax.Array, axis: int, drop: frozenset[str]) -> jax.Array:
    from dew.mesh import mesh_axes, spec_partitions, with_partitions

    placed = explicit_spec(array)
    if placed is None:
        return array
    entries = list(spec_partitions(placed.spec, array.ndim))
    held = mesh_axes(entries[axis])
    kept = tuple(name for name in held if name not in drop)
    if kept == held:
        return array
    entries[axis] = None if not kept else kept[0] if len(kept) == 1 else kept
    return jax.sharding.reshard(
        array, jax.sharding.NamedSharding(placed.mesh, with_partitions(placed.spec, tuple(entries))))


def explicit_block_sum(
    operands: tuple[jax.Array, ...],
    contracted_axes: tuple[int | None, ...],
    free: tuple[tuple[jax.Array, int], ...],
    blocks: int,
    body: Callable[[tuple[jax.Array, ...]], jax.Array],
) -> jax.Array:
    """Run a block-walk contraction `body(operands)` under Explicit sharding along the contracting dimension:
    picks the largest subset of Explicit axes disjoint from `free` whose product divides `blocks` to run
    shard-local under `manual_map` + `psum`, gathering only residual contracting axes when `blocks > 1`."""
    axes = tuple(dict.fromkeys(
        axis for operand, dim in zip(operands, contracted_axes, strict=True)
        if dim is not None for axis in _explicit_axes_at(operand, dim)))
    if not axes or blocks <= 1:
        return body(operands)
    anchor = next((placed.mesh for operand in operands if (placed := explicit_spec(operand)) is not None),
                  None)
    with typed_mesh(anchor):
        mesh = jax.sharding.get_abstract_mesh()
        blocked = {axis for operand, dim in free for axis in _explicit_axes_at(operand, dim)}
        eligible = tuple(axis for axis in axes if axis not in blocked and axis in mesh.explicit_axes)
        best_subset: tuple[str, ...] = ()
        best_shards = 1
        for size in range(1, len(eligible) + 1):
            for subset in itertools.combinations(eligible, size):
                shards = math.prod(mesh.shape[axis] for axis in subset)
                if blocks % shards == 0 and shards > best_shards:
                    best_subset, best_shards = subset, shards
        mapped = best_subset
        gather = frozenset(axis for axis in axes if axis not in mapped)
        if gather:
            operands = tuple(
                operand if dim is None else _unshard_axis(operand, dim, gather)
                for operand, dim in zip(operands, contracted_axes, strict=True))
        if not mapped:
            return body(operands)
        part = mapped[0] if len(mapped) == 1 else mapped
        P = jax.sharding.PartitionSpec

        def spec_for(operand: jax.Array, dim: int | None) -> jax.sharding.PartitionSpec:
            if dim is None:
                return P()
            return P(*(part if axis_index == dim else None for axis_index in range(operand.ndim)))

        in_specs = tuple(
            spec_for(operand, dim) for operand, dim in zip(operands, contracted_axes, strict=True))

        def local(*shard_operands: jax.Array) -> jax.Array:
            return jax.lax.psum(body(shard_operands), mapped)

        return manual_map(local, in_specs, P(), over=mapped)(*operands)


def step_scaled(tokens: jax.Array, kernel: jax.Array, group_sizes: jax.Array, row_scales: jax.Array,
                column_scales: jax.Array, *, precision: PrecisionLike = None) -> jax.Array:
    """Each group's rows of `tokens` `[rows, depth]` times its matrix of `kernel` `[groups, depth, width]`,
    each `SCALE_DEPTH`-deep block's fp32 partial times its rows' scales (`row_scales`, `[depth / 128,
    rows]`) and its group's column scales (`column_scales`, `[groups, depth / 128, width / c]`, each
    scale `c` columns': 128 a weight block's, 1 a column's) before it is added into the fp32 sum, in the
    blocks' order (`_block_walk`): a blockwise-scaled FP8 product's sum (DeepSeek-V3's recipe, row 4518),
    the GEMM template's portable branch. The rows past the groups are zero, whatever their scales."""
    blocks = row_scales.shape[0]
    scaled = column_scales.shape[2]
    width = kernel.shape[2]
    if tokens.shape[1] != blocks * SCALE_DEPTH or width % scaled:
        raise ValueError(f"scales {row_scales.shape} and {column_scales.shape} do not cover a "
                         f"{tokens.shape} x {kernel.shape} product in {SCALE_DEPTH}-deep blocks")

    def run(local_operands: tuple[jax.Array, ...]) -> jax.Array:
        local_tokens, local_kernel, local_sizes, local_rows, local_cols = local_operands

        def added(index, partial, owner, total, aligned):
            gathered = local_cols[:, index][owner]
            columns = aligned(gathered if width == scaled else jnp.repeat(gathered, width // scaled, axis=1))
            # Each scale in the order that keeps the intermediate normal (`twice_scaled`, ledger 2715).
            return total + twice_scaled(partial, local_rows[index][:, None].astype(jnp.float32),
                                        columns.astype(jnp.float32))

        return _block_walk(local_tokens, local_kernel, local_sizes, SCALE_DEPTH, lambda zeros: zeros,
                           added, lambda total: total, precision=precision)

    return explicit_block_sum(
        (tokens, kernel, group_sizes, row_scales, column_scales),
        (1, 1, None, 0, 1),
        ((tokens, 0), (kernel, 0), (kernel, 2), (group_sizes, 0)),
        blocks,
        run,
    )


def blockwise_values(tokens: jax.Array, kernel: jax.Array, group_sizes: jax.Array, row_scales: jax.Array,
                     column_scales: jax.Array, *, precision: PrecisionLike) -> jax.Array:
    """`step_scaled`'s product of its operands' values instead of its codes' (each code times its scale: a
    row's 128-deep step's, its group's columns'), in fp32 under `precision`: the product a declared
    arithmetic other than the codes' asks of a blockwise FP8 product (`gemm.blockwise_fp8_product`), whose
    codes' products, unscaled, are no operands of it."""
    wide = jnp.float32
    rows = tokens.astype(wide) * jnp.repeat(row_scales.T.astype(wide), SCALE_DEPTH, axis=-1)
    per = kernel.shape[2] // column_scales.shape[2]
    scales = jnp.repeat(jnp.repeat(column_scales.astype(wide), SCALE_DEPTH, axis=-2), per, axis=-1)
    return xla_ragged_dot(rows, kernel.astype(wide) * scales, group_sizes, precision=precision,
                          preferred_element_type=wide)


def _block_walk(lhs: jax.Array, kernel: jax.Array, group_sizes: jax.Array, depth: int, start: Callable,
                added: Callable, finished: Callable, *, precision: PrecisionLike,
                dtype=jnp.float32) -> jax.Array:
    """The block-scaled products' walk (`step_scaled`'s): each `depth`-deep block of
    each group's rows of `lhs` `[rows, k]` times its matrix of `kernel` `[groups, k, width]`, its partial
    in `dtype` added in the blocks' order into a carry (`start` of the zero sum, `added(index, partial,
    owner, carry, aligned)`, `owner` each row's group, `aligned` placing a matrices'-side `[rows, width]`
    operand as the sum) that `finished` makes the sum, placed as the products'
    operands place it (`ragged_placement`); then the rows past the groups zero, selected once after every
    block, so a padded row's infinite scale leaves no NaN (row 13164). No contraction, or no group: zeros."""
    from ..sharding import placed_zeros

    rows, groups, width = lhs.shape[0], kernel.shape[0], kernel.shape[2]
    placed = ragged_placement(((lhs, 0), (kernel, -1)), group_sizes)
    # Made where a product of the operands runs (`sharding.placed_zeros`), eagerly too.
    zeros = placed_zeros((rows, width), dtype, placed, lhs, kernel)

    def aligned(value: jax.Array) -> jax.Array:
        # A `[rows, width]` operand gathered by its rows' groups from the matrices' side, placed as the sum
        # is: its columns' axis may be the rows' too, which their broadcast together could not place.
        return value if placed is None else jax.sharding.reshard(value, placed)
    blocks = lhs.shape[1] // depth
    if blocks == 0 or groups == 0:
        # No contraction, or no group a row could belong to: the empty sum.
        return zeros.astype(jnp.float32)
    owner = jnp.minimum(jnp.repeat(jnp.arange(groups), group_sizes, total_repeat_length=rows), groups - 1)
    if blocks == 1:
        partial = xla_ragged_dot(lhs.astype(dtype) if dtype == jnp.float64 else lhs,
                                 kernel.astype(dtype) if dtype == jnp.float64 else kernel,
                                 group_sizes, precision=precision, preferred_element_type=dtype)
        total = finished(added(0, partial, owner, start(zeros), aligned))
    else:
        def block(index, carry):
            lhs_block = jax.lax.dynamic_slice_in_dim(lhs, index * depth, depth, axis=1)
            kernel_block = jax.lax.dynamic_slice_in_dim(kernel, index * depth, depth, axis=1)
            partial = xla_ragged_dot(lhs_block.astype(dtype) if dtype == jnp.float64 else lhs_block,
                                     kernel_block.astype(dtype) if dtype == jnp.float64 else kernel_block,
                                     group_sizes, precision=precision, preferred_element_type=dtype)
            return added(index, partial, owner, carry, aligned)

        total = finished(jax.lax.fori_loop(0, blocks, block, start(zeros)))
    return jnp.where((jnp.arange(rows) < jnp.sum(group_sizes))[:, None], total, jnp.zeros((), total.dtype))


def _portable_projection(x: jax.Array, kernel: jax.Array, group_sizes: jax.Array,
                dtype: Dtype | None, precision: PrecisionLike, out_dtype: Dtype | None = None,
                transposed: bool = False) -> jax.Array:
    """The grouped projection on `xla_ragged_dot`, in every differentiation mode: `x`'s rows `[rows, in]`
    through each group's matrix of `kernel` `[groups, in, out]`, both cast to `dtype` (flax's promotion
    where None), summed in at least fp32 and rounded once. Its tangent is `dx @ Q(kernel) + Q(x) @
    dkernel`, `Q` the rounded operands, summed over the widest of the compute, input and kernel dtypes,
    so an input gradient keeps its input's dtype and a kernel gradient its master's: the portable
    projection `dew.nn.moe.expert_projection`'s XLA route and the GEMM template's portable branch run.
    `out_dtype`, where given, is the dtype its sum rounds to in place of the products' (the template's
    fp32 accumulator, which its epilogue reads). `transposed`: each group's matrix `[out, in]`, contracted
    where it lies (`xla_ragged_dot`'s). A protected span (`portable_projection`, bound by its meaning,
    `_portable_projection_meaning`): each rounded operand and barrier holds a rounding the algebra must not
    move."""
    x, kernel = promote_dtype(x, kernel, dtype=dtype)
    accumulated = xla_ragged_dot(x, kernel, group_sizes, precision=precision,
                                 preferred_element_type=at_least_fp32(x.dtype), transposed=transposed)
    return accumulated.astype(out_dtype or x.dtype)


def _portable_projection_meaning(x: jax.Array, kernel: jax.Array, group_sizes: jax.Array,
                                 dtype: Dtype | None, precision: PrecisionLike,
                                 out_dtype: Dtype | None = None, transposed: bool = False) -> jax.Array:
    """What `_portable_projection` is, the meaning its every derivative is JAX's of (`portable_projection`):
    the grouped product of its operands each rounded to the compute dtype (`rounded_operand`, a straight-
    through rounding, so a tangent is never rounded a second time), held in the work dtype (the widest of
    the output, input and kernel dtypes, at least fp32: an fp16 master's largest value rounds to bf16's
    65536, which fp16 does not hold), summed there and rounded once to the output's dtype. Its first
    derivative is `dx @ Q(kernel) + Q(x) @ dkernel`, so an input gradient keeps its input's dtype and a
    kernel gradient its master's; its second the product of the two directions, a bilinear form's, which
    a typed replay of a program it is part of differentiates wide (row 15781). The rounding to the output
    is held (`optimization_barrier`): XLA's excess-precision simplification (`SimplifyFPConversions`) would
    drop a round trip through bf16 a fusion forms. Its compute dtype is the primal's, flax's promotion of
    the operands themselves (`canonicalize_dtype`: a weak float32 row beside a bf16 bank computes in bf16),
    so its tangent is of its primal's dtype."""
    compute = jnp.dtype(canonicalize_dtype(x, kernel, dtype=dtype))
    output = compute if out_dtype is None else jnp.dtype(out_dtype)
    work = at_least_fp32(jnp.result_type(output, x.dtype, kernel.dtype))
    inputs = jnp.asarray(rounded_operand(x.astype(work), compute))
    matrix = jnp.asarray(rounded_operand(kernel.astype(work), compute))
    summed = xla_ragged_dot(inputs, matrix, group_sizes, precision=precision, preferred_element_type=work,
                            transposed=transposed)
    return jax.lax.optimization_barrier(summed.astype(output))


portable_projection = bind(
    Statement("test_a_portable_grouped_projection_holds_every_order", meaning=_portable_projection_meaning,
              nondiff_argnums=(3, 4, 5, 6)),
    # A protected span: each rounded operand and barrier of its value holds a rounding the algebra must not
    # move. Its tangents (`x`'s, the kernel's, the group sizes') scheduled through one barrier, every
    # live floating one a lone one too (`held_together`): each keeps its dtype before the derivative widens
    # it, an activation's bf16 direction or cotangent fused into no wider expression (XLA's excess-precision
    # simplification, `SimplifyFPConversions`, drops a round trip through bf16 a fusion forms), and, both
    # live, the transpose returns `x`'s cotangent only with the kernel's gradient formed.
    Realization(_portable_projection, kind=Protected(), schedule=held_together))


def decoded_dot(rows: jax.Array, matrix: jax.Array, group_sizes: jax.Array | None) -> jax.Array:
    """A packed matrix's decoded product as XLA's own dot: bf16 `rows` times its decoded `matrix`, summed in
    fp32, dense (XLA's dot at the configured precision, its transpose too) or grouped by `group_sizes`
    (`_decoded_ragged_dot`); no nested `gemm`, whose native transpose of an fp32 cotangent may round it."""
    if group_sizes is None:
        return _forced_xla_product(
            lambda lhs, rhs: jax.lax.dot(lhs, rhs, preferred_element_type=jnp.float32),
            rows, matrix)
    return _decoded_ragged_dot(rows, matrix, group_sizes)


def _ragged_value(rows: jax.Array, matrix: jax.Array, group_sizes: jax.Array) -> jax.Array:
    return xla_ragged_dot(rows, matrix, group_sizes, preferred_element_type=jnp.float32)


def _ragged_meaning(rows: jax.Array, matrix: jax.Array, group_sizes: jax.Array) -> jax.Array:
    # The rows' direction whole, widening the matrix beside it, at the configured precision, which reverse
    # mode transposes into the whole cotangent's product (`xla_ragged_dot` multiplies two 16-bit operands at
    # the default alone, which a TPU's kernel takes at no other).
    return xla_ragged_dot(rows.astype(jnp.float32), matrix, group_sizes, precision=_facts.matmul_precision(),
                          preferred_element_type=jnp.float32)


_decoded_ragged_dot = bind(Statement("test_a_window_product_holds_every_order", meaning=_ragged_meaning),
                           Realization(_ragged_value, kind=KernelGlue()))
"""`decoded_dot`'s grouped product: `xla_ragged_dot` (every backend's ragged dot alike, the rows
past the groups masked), bound by its meaning, the fp32 rows' ragged dot at the configured precision
(`derivatives.bind`): its rows' tangent the ragged dot of the whole fp32 direction, whose transpose
multiplies the whole cotangent; a frozen matrix moves nothing."""


TERMS = 16
"""The most terms a small product under a tile's rows sums one by one (a read's knots, an adapter's rank)."""


TOKEN_AXES = ("activation_batch", "activation_length")
"""The logical axes a product's tokens lie along, their batch's then their positions' (`sharding.RESIDUAL`'s
leading two): what places them on a mesh's automatic axes no type of theirs states (`token_rows`)."""


def token_rows(x: jax.Array, trailing: int = 0) -> int:
    """The rows a device holds of `x`'s tokens, its axes before its `trailing` ones, which its products launch
    over: their count where no mesh splits them, else its share as they are placed
    (`sharding.placed_on_mesh`): each axis's Explicit axes as its type states them, and the automatic axes
    their logical axes place them on (`TOKEN_AXES`), as every activation's are."""
    from dew.mesh import mesh_axes

    from ..sharding import automatic_axes, placed_on_mesh, spec_partitions, typed_mesh

    lead = x.ndim - trailing
    with typed_mesh(x):
        if not automatic_axes():
            return math.prod(x.shape[:lead])
        mesh = jax.sharding.get_abstract_mesh()
        spec = placed_on_mesh(x, (*TOKEN_AXES, *(None,) * lead)[:lead])
        return math.prod(extent // math.prod(mesh.shape[name] for name in mesh_axes(entry))
                         for extent, entry in zip(x.shape[:lead], spec_partitions(spec, lead), strict=True))


def under_a_tile(rows: int) -> bool:
    """Whether a product of `rows` on the GPU the call is chosen for fills less than one tile of its tensor
    cores, a warp's product (`targets.WARP_PRODUCT_ROWS`, of a target issuing `mma.sync`), which a launch
    would pad: a decode step's few, each device's (`token_rows`). Its rows and its target decide it, no
    kernel a call names for others."""
    return (generation.backend() == "gpu" and "mma.sync" in generation.gpu_target().architecture.issuers
            and rows < targets.WARP_PRODUCT_ROWS)


def small_product(subscripts: str, rows: jax.Array, matrix: jax.Array, *, precision: PrecisionLike = None,
                  dtype=None, tokens: int | None = None) -> jax.Array:
    """`jnp.einsum(subscripts, rows, matrix)` of a small matrix no layer projects (a router's, a loop read's
    adapter's), one or a stack the same rows read (`'...d,rdk->...rk'`), the contracted axes in one order in
    both. Under a tile's rows on a GPU (`under_a_tile`, a device's `token_rows`; `tokens` of them where a
    table's rows are fewer) it is the reduction it means, summed in at least float32, into which XLA fuses
    what forms its operands, or its few `TERMS`' sum: a launch reads them written and pads its rows.
    Elsewhere, and where the call or its run states a dot algorithm that rounds the operands
    (`exact_products`) or an Explicit axis splits the matrix, which may split the rows too and only a
    contraction takes on two axes, it is that einsum, at `precision` or in the compute `dtype` a layer names
    (`computed_einsum`)."""
    first, second = subscripts.split("->")[0].replace("...", "").split(",")
    extents = dict(zip(second, matrix.shape[-len(second):], strict=True))
    depth = math.prod(extents[name] for name in second if name in first)
    compute = jnp.result_type(rows, matrix) if dtype is None else jnp.dtype(dtype)
    if not (under_a_tile(token_rows(rows, len(first)) if tokens is None else tokens)
            and exact_products(precision, compute) and explicit_spec(matrix) is None):
        return (float32_einsum(subscripts, rows, matrix, precision=precision) if dtype is None
                else computed_einsum(subscripts, rows, matrix, dtype=dtype))
    # The rows beside the matrix, one of each of its own axes.
    rows = rows.reshape(*rows.shape[:rows.ndim - len(first)],
                        *(extents[name] if name in first else 1 for name in second))
    rows, matrix = (each.astype(compute).astype(at_least_fp32(compute)) for each in (rows, matrix))
    axes = tuple(at - len(second) for at, name in enumerate(second) if name in first)
    if len(axes) == 1 and depth <= TERMS:
        return functools.reduce(jnp.add, map(jnp.multiply, *(
            jnp.moveaxis(each, axes[0], 0) for each in (rows, matrix))))
    return fp32_sum(rows * matrix, axes)


def _flat_1d_weights(weights: jax.Array, wide: jax.Array) -> jax.Array | None:
    if weights.ndim == 1:
        return weights
    if (weights.ndim <= wide.ndim and all(extent == 1 for extent in weights.shape[:-1])
            and explicit_spec(weights) is None):
        return weights.reshape(-1)
    return None


def _batch_row_weights(weights: jax.Array, wide: jax.Array) -> jax.Array | None:
    if not (weights.ndim == wide.ndim and wide.ndim >= 3 and weights.shape[0] == wide.shape[0]
            and math.prod(wide.shape[1:-1]) > 1 and all(extent == 1 for extent in weights.shape[1:-1])):
        return None
    if (weight_spec := explicit_spec(weights)) is not None and any(
            spec_partitions(weight_spec.spec, weights.ndim)[1:-1]):
        return None
    return weights.reshape(weights.shape[0], weights.shape[-1])


def _batch_pass_kernel(batch_weights: jax.Array, delta: jax.Array, wide: jax.Array) -> jax.Array:
    from dew.mesh import mesh_axes

    b_part = None
    if (wide_spec := explicit_spec(wide)) is not None:
        b_part = spec_partitions(wide_spec.spec, wide.ndim)[0]
        want = jax.sharding.PartitionSpec(b_part, None)
        weight_spec = explicit_spec(batch_weights)
        if weight_spec is None or spec_partitions(weight_spec.spec, 2) != spec_partitions(want, 2):
            batch_weights = jax.sharding.reshard(
                batch_weights, jax.sharding.NamedSharding(wide_spec.mesh, want))
    work = at_least_fp32(jnp.result_type(wide.dtype, delta.dtype, batch_weights.dtype))
    delta_spec = explicit_spec(delta)
    delta_parts = None if delta_spec is None else spec_partitions(delta_spec.spec, 3)
    b_axes = set(mesh_axes(b_part))
    local_r = delta_parts is None or (
        delta_parts[0] is None
        and not (b_axes & (set(mesh_axes(delta_parts[1])) | set(mesh_axes(delta_parts[2])))))
    if under_a_tile(token_rows(wide, 1)) and local_r:
        return fp32_sum(batch_weights[:, :, None, None].astype(work) * delta[None, ...].astype(work), (1,))
    return float32_einsum('br,rde->bde', batch_weights.astype(work), delta.astype(work))


def _batched_router_product(wide: jax.Array, batch_kernel: jax.Array,
                            precision: PrecisionLike) -> jax.Array:
    from dew.mesh import mesh_axes

    wide_spec, kernel_spec = explicit_spec(wide), explicit_spec(batch_kernel)
    wide_parts = None if wide_spec is None else spec_partitions(wide_spec.spec, wide.ndim)
    kernel_parts = None if kernel_spec is None else spec_partitions(kernel_spec.spec, 3)
    unsplit_d = ((wide_parts is None or wide_parts[-1] is None)
                 and (kernel_parts is None or kernel_parts[1] is None))
    e_axes = set() if kernel_parts is None else set(mesh_axes(kernel_parts[2]))
    wide_lead_axes = (set() if wide_parts is None
                      else {ax for part in wide_parts[:-1] for ax in mesh_axes(part)})
    work = at_least_fp32(jnp.result_type(wide.dtype, batch_kernel.dtype))
    if (under_a_tile(token_rows(wide, 1)) and exact_products(precision, work)
            and unsplit_d and not (e_axes & wide_lead_axes)):
        expanded = batch_kernel[(slice(None), *(None,) * (wide.ndim - 2), slice(None), slice(None))]
        return fp32_sum(wide.astype(work)[..., None] * expanded.astype(work), (-2,))
    return float32_einsum('b...d,bde->b...e', wide.astype(work), batch_kernel.astype(work),
                          precision=precision)


def weighed_small_product(wide: jax.Array, delta: jax.Array, weights: jax.Array, *,
                          base: jax.Array | None = None, precision: PrecisionLike = None) -> jax.Array:
    """Contract tokens `wide` `[..., D]` against a weighted combination of row matrices `delta` `[r, D, E]`
    (and optional `base` `[D, E]`): folds 1D `[r]` weights, and under non-narrowing operand precision
    (`exact_products`) folds singleton `[1, ..., r]` and per-batch `[B, 1, ..., r]` weights into the kernel
    before multiplying `wide`; otherwise reduces per-row projections elementwise in the promoted wide dtype
    without a batched small-k dot."""
    work = at_least_fp32(jnp.result_type(wide.dtype, delta.dtype, weights.dtype,
                                         *(() if base is None else (base.dtype,))))
    distributive = exact_products(precision, work)
    if weights.ndim == 1 or (distributive and _flat_1d_weights(weights, wide) is not None):
        pass_delta = small_product('r,rde->de', weights.reshape(-1), delta, tokens=token_rows(wide, 1))
        kernel = pass_delta if base is None else base + pass_delta
        return small_product('...d,de->...e', wide, kernel, precision=precision)
    if (distributive and (batch_weights := _batch_row_weights(weights, wide)) is not None
            and (base is not None or delta.shape[0] > 1)):
        pass_delta = _batch_pass_kernel(batch_weights, delta, wide)
        batch_kernel = pass_delta if base is None else base[None, ...] + pass_delta
        return _batched_router_product(wide, batch_kernel, precision)
    changes = small_product('...d,rde->...re', wide, delta, precision=precision)
    reduce_dtype = at_least_fp32(jnp.result_type(changes.dtype, weights.dtype))
    change = fp32_sum(changes.astype(reduce_dtype) * weights.astype(reduce_dtype)[..., None], (-2,))
    if base is None:
        return change
    return small_product('...d,de->...e', wide, base, precision=precision) + change
