"""The grouped GEMM template (docs/design/kernel-templates.md): one grouped matmul with its hooks.

`gemm(lhs, rhs, group_sizes)` multiplies each group's rows of `lhs` `[rows, depth]` by its matrix of
`rhs` `[groups, depth, width]` (or `[groups, width, depth]` with `transpose_rhs`), a dense product
where `group_sizes` is None. `gemm_t(lhs, rhs, group_sizes)` is each group's rows of `lhs` transposed
times its rows of `rhs`, `[groups, depth, width]`: the kernel gradient. Both multiply in `lhs`'s dtype,
`rhs` rounded to it, sum in fp32 and round once.

The hooks (`hooks.Hook`) are plain JAX functions the kernels trace into their bodies: the
prologue's `fn(lhs_tile, *side_tiles)` transforms each loaded tile of `lhs` before its product, its result
rounded to `lhs`'s dtype; the epilogue's `fn(acc, *side_tiles)` each fp32 accumulator tile before its one
rounding, returning one output or a tuple (`out_dtypes`). A side operand is a `hooks.Side`, its `axes`
naming per dimension the launch axis it follows ('rows', 'depth' for the prologue's; 'rows', 'columns' for
the epilogue's), 'groups' for one value a group, or None for a dimension of one the hook broadcasts; the
kernels load each side tile at their own origins, a `groups` axis at the tile's group, handing the hook each
row its group's value, and the hook broadcasts a vector itself (`ms[:, None]`). The epilogue applies to
every row: a row past the routed ones sums nothing, so `gemm(..., epilogue=Hook(e))` is `e` of the plain
product, and a function `jax.experimental.pallas.fuser` hands over keeps its value (`fused`).

Each call runs the first of the implementations that takes it, in a fixed order
(`grouped_matmul.GROUPED`: a pair's products apart, then Rime's GEMMs wherever Rime's planner takes the
launch), and XLA's ragged dot with the hooks applied around it everywhere else, for a product no launch
takes (the route says why), or where `generation.chosen` names XLA; a launch it names that does not take
the call raises (`selection.KernelRefused`).
`gemm` is differentiable at every order, bound by its meaning, the portable program
(`derivatives.bind`, its launch the realization stating its own pullback): its reverse mode runs the
template's own launches with the arithmetic of the portable program's derivative, the products'
cotangents through `gemm` and `gemm_t` and the hooks' through their VJPs in XLA, recomputing the
accumulator only where the epilogue's VJP reads it.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import types
from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import PrecisionLike
from jax.ad_checkpoint import checkpoint_name
from jax.custom_derivatives import zero_from_primal

from dew import _cache
from dew._facts import Held
from dew._rime.composites import packing as _rime_packing
from dew.nn import float_bits
from dew.nn.copies import WideCopy
from dew.nn.derivative_kinds import KernelGlue, Protected
from dew.nn.derivatives import Realization, Statement, bind, marked, with_gradients_formed, zero_cotangent
from dew.nn.kernels import bits, combined, formats, generation, selection, targets, xla_products
from dew.nn.kernels._gemm import epilogue_vjp, quantized, sides as hook_sides
from dew.nn.kernels._gemm.factored import factored
from dew.nn.kernels._gemm.hooks import (
    ColumnLocal,
    Hooks,
    Parted,
    Residualized,
    held_outputs,
    kept_outputs,
    launch_parts,
    stated_forms,
)
from dew.nn.kernels.axes import GROUPS
from dew.nn.kernels.call_scope import one_call
from dew.nn.kernels.formats import (
    PACKED_FORMATS,
    WORD_PACKED_FORMATS,
    Bf16Window,
    Fp8Bank,
    MxFp8,
    MxFp8Bank,
    NvFp4,
    NvFp4Block,
    PackedBank,
    TernaryWeights,
)
from dew.nn.kernels.gemm_xla import (
    Transposed,
    XlaConfig,
    as_tuple,
    gathered as _gathered,
    stored_products,
    transposed_mainloop,
    xla_mainloop,
)
from dew.nn.kernels.grouped_rows import (
    Gather,
    as_given,
    as_groups,
    banks_shared,
    gather_rows,
    gradient_groups,
    group_offsets,
    grouped_call as _grouped,
    grouped_shape,
    grouped_spec,
    held_sizes as _held,
    layer_matrices,
    matrices_grouped as _matrices_grouped,
    product_sizes,
    routed_rows,
    rows_gathered_wide,
    scattered,
)
from dew.nn.kernels.hooks import NO_HOOK, Hook, Prepared, Side
from dew.nn.kernels.product import (
    MXFP8 as MXFP8_BLOCKS,
    NVFP4 as NVFP4_BLOCKS,
    SCALE_DEPTH,
    bf16_part_count,
    block_format,
    declared,
    formed,
)
from dew.nn.kernels.routed import tokens_summed
from dew.nn.precision import at_least_fp32, rounded_operand, stated_algorithm
from dew.nn.programs import narrow_reads, read_by
from dew.nn.sharding import launched_whole, placed_zeros, rows_taken, varying_like

if TYPE_CHECKING:
    from dew._rime.composites import Quote


def gemm(lhs: jax.Array, rhs: jax.Array | WideCopy | PackedBank | TernaryWeights | Bf16Window,
         group_sizes: jax.Array | np.ndarray | None = None, *,
         transpose_rhs: bool = False, prologue: Hook = NO_HOOK, epilogue: Hook = NO_HOOK, out_dtype,
         out_dtypes: tuple | None = None, precision: PrecisionLike = None, interpret_on_cpu: bool = False,
         compute=None, layer: jax.Array | None = None, paired: jax.Array | WideCopy | None = None,
         beside: tuple = (),
         gather: jax.Array | Gather | None = None, scatter: jax.Array | combined.Combined | None = None,
         applied: jax.Array | None = None, applied_name: str | None = None, named: tuple = (),
         selected: generation.Route | None = None, summed_as: tuple = (), gathered: jax.Array | None = None,
         stages: tuple[generation.Choice, ...] = ()):
    """Multiply each group's rows by its matrix, returning `[rows, width]` in `out_dtype` or a tuple
    in `out_dtypes`. Forward and reverse use the same declared precision (`product.declared`).
    `stages` names the hook stages its launch must run where the call names their kernel fused.
    `compute` rounds both operands before multiplication, passing tangents through unrounded.
    The input cotangent accumulates in fp32 before rounding to the input dtype.
    A traced `layer` selects matrices in place from stacked weights. Its gradient fills that layer
    and is zero everywhere else. `paired` supplies a second matrix of the same shape. Its accumulator is
    either a second output or the second argument of `epilogue(acc, paired_acc, *sides)`.
    `gather` indexes rows of `lhs`. Row sides follow the gathered order. The reverse pass sums routes
    per token in FP32, after the prologue's rounding. `gathered` gives those routes as `[tokens, k]`.
    `scatter` permutes output rows. The pullback gathers through the same table.
    `applied` supplies rounded prologue values but keeps the prologue's derivative. Retaining
    `applied_name` lets dW read the sorted operand. An NVFP4 matrix is frozen.
    `named` marks outputs a remat policy may keep. `beside` adds matrices with separate outputs and
    gradients sharing one input gradient accumulator. `selected` reuses a previously priced route.
    `summed_as` preserves the original accumulation contract across a change in storage dtype.
    A `hooks.Parted` prologue reads the column ranges of `lhs` where they lie."""
    lhs, prologue, applied, refused = _packed_call(rhs, lhs, prologue, (applied, applied_name), group_sizes, (
        transpose_rhs, paired, out_dtypes, beside, selected, summed_as, gather))
    rhs = _window_served(lhs, rhs, compute, precision, out_dtypes or (out_dtype,), (*refused, gather, layer))
    if isinstance(rhs, Fp8Bank):
        rhs, layer, transpose_rhs = _decoded_for(rhs if layer is None else rhs.layer(layer), lhs), None, True
    if isinstance(rhs, MxFp8Bank):
        rhs, layer, mx_out = _mxfp8_served(
            lhs, rhs, group_sizes, refused, compute=compute, precision=precision, epilogue=epilogue,
            out_dtype=out_dtype, layer=layer, gather=gather, scatter=scatter,
            interpret_on_cpu=interpret_on_cpu)
        if mx_out is not None:
            return mx_out
        group_sizes = _packed_sizes(group_sizes, gather)
    if isinstance(rhs, WORD_PACKED_FORMATS):
        return _packed_gemm(lhs, rhs, group_sizes, refused, epilogue=epilogue, out_dtype=out_dtype,
                            layer=layer, gather=gather, scatter=scatter, precision=precision,
                            interpret_on_cpu=interpret_on_cpu)
    prologue_arrays, prologue_axes = hook_sides.split(prologue.sides, 'prologue', group_sizes)
    epilogue_arrays, epilogue_axes = hook_sides.split(epilogue.sides, 'epilogue', group_sizes)
    before, after = prologue.fn, epilogue.fn
    _gemm_refused(group_sizes, gather=gather, scatter=scatter, compute=compute, applied=applied,
                  prologue=before, lhs=lhs, beside=beside and (before, after, paired, gather, scatter,
                                                                applied, compute, layer, out_dtypes, *named))
    straight, compute = compute is not None, jnp.dtype(lhs.dtype if compute is None else compute)
    plain = {'transpose_rhs': transpose_rhs, 'interpret_on_cpu': interpret_on_cpu, 'precision': precision,
             'dense': group_sizes is None and layer is None}
    groups_read = not banks_shared(beside) or any(GROUPS in axes for axes in (*prologue_axes, *epilogue_axes))
    rhs, paired, beside, group_sizes, first, weight_copies = _grouped_matrices(
        lhs, rhs, paired, beside, group_sizes, layer, groups_read=groups_read)
    rows_n = lhs.shape[0] if gather is None else gather_rows(gather).shape[0]
    before, prologue_arrays, prologue_axes, after, epilogue_arrays, epilogue_axes = hook_sides.lifted(
        (before, prologue_arrays, prologue_axes), (after, epilogue_arrays, epilogue_axes),
        (rows_n, lhs.shape[1], rhs.shape[-2 if transpose_rhs else -1]), compute, 1 if paired is None else 2)
    held = _held(group_sizes)
    dtypes = tuple(jnp.dtype(dtype) for dtype in (out_dtypes or (out_dtype,) * (1 + len(beside))))
    # One output whose epilogue states its form (`hooks.Formed`) runs as its tuple of one, which a launch
    # stores only as one of several outputs, and is returned alone.
    formed_alone = out_dtypes is None and not beside and stated_forms(after) is not None
    several = bool(formed_alone or out_dtypes or beside)
    residuals = after.residuals if isinstance(after, Residualized) else 0  # what a derivative alone reads

    def value(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
              applied, beside, gathered, weight_copies, epilogue=after, dtypes=dtypes):
        del gathered  # the rows' cotangent's statement alone (`_pulled`)
        rhs, paired, beside = _matrices_grouped(*_read_matrices(rhs, paired, beside, weight_copies))
        shared = {'several': several, 'paired': paired, 'first': first, 'scatter': scatter, **plain,
                  'summed_as': summed_as, 'selected': selected, 'stages': stages}
        if applied is not None:
            return _gemm(applied, rhs, held(group_sizes), None, (), (), epilogue, epilogue_arrays,
                         epilogue_axes, dtypes, **shared)
        return _gemm(lhs.astype(compute), rhs, held(group_sizes), before, prologue_arrays, prologue_axes,
                     epilogue, epilogue_arrays, epilogue_axes, dtypes, gather=gather, beside=beside,
                     **shared)

    def portable(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                 applied, beside, gathered, weight_copies):
        # `applied` (the prologue's operand formed) and `gathered` (a sum's statement) the derivative's alone.
        del applied, gathered
        rhs, paired, beside = _matrices_grouped(*_portable_matrices(rhs, paired, beside, weight_copies))
        config = XlaConfig(transpose_rhs, precision, compute if straight else None, plain['dense'])
        lhs = lhs if gather is None else rows_gathered_wide(lhs, gather)
        out = xla_mainloop(config, lhs if straight else lhs.astype(compute), rhs, group_sizes, before,
                           prologue_arrays, prologue_axes, after, epilogue_arrays, epilogue_axes, dtypes,
                           several, paired=paired, first=first, beside=beside, scatter=scatter)
        return tuple(out[residuals:]) if residuals else out

    from dew.nn.kernels import grouped_matmul

    retained = applied_name if applied is not None else None
    call = _Call(before, prologue_axes, after, epilogue_axes, dtypes, several, compute, plain,
                 kept_outputs(named, residuals), retained is not None)

    def backward(saved, operands, cotangent, live):
        given = (None,) * residuals + tuple(cotangent) if residuals else cotangent  # none a residual's
        return _pulled(call, (*operands[:2], held(operands[2]), *operands[3:]), given, live, saved)

    with grouped_matmul.route_scope(selected):
        selected_value = _grouped_bound(value)

        def forward(*operands):
            return held_outputs(selected_value(*operands), named, several, residuals)

        primal = (functools.partial(selected_value, epilogue=after.unsaved(), dtypes=dtypes[residuals:])
                  if isinstance(after, Residualized) and residuals else None)
        # Bound by its meaning inside `route_scope` so canonical capture covers primal, JVP tangent,
        # and VJP pullback with one forced product choice (`21042`, `21076`).
        pulled = _grouped_bound(backward)
        differentiable = bind(Statement("test_a_grouped_gemm_holds_every_order", meaning=portable),
                              Realization(selected_value, launch=True, forward=forward, pulled=pulled,
                                          zero_cotangents=True, unread=(9,) if retained is None else (),
                                          nested=not any(named), primal=primal))
        outs = differentiable(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                              scatter, _held_applied(applied, retained), beside, gathered, weight_copies)
    return outs[0] if formed_alone else outs


_EPILOGUE_CAPABLE: collections.OrderedDict[Hashable, Held[bool]] = collections.OrderedDict()


def _no_change(acc):
    """The epilogue `epilogue_capable` asks a launch to take: its accumulator as it is."""
    return acc


def epilogue_capable(rows: jax.Array | jax.ShapeDtypeStruct, matrix: jax.Array | jax.ShapeDtypeStruct, *,
                     out_dtype, precision: PrecisionLike = None, epilogue: Hook | None = None,
                     group_sizes: np.ndarray | None = None, transpose_rhs: bool = False) -> bool:
    """Whether the launch `gemm(rows, matrix, group_sizes)` takes on the call's target accepts `epilogue`
    (`matrix` one `[depth, width]`, or `[width, depth]` read transposed with `transpose_rhs`; or `[groups,
    depth, width]` with `group_sizes`, host sizes known as it traces, a grouped call whose groups are whole
    tiles storing its outputs' forms, `row_tiles.whole_tiles`; by default an epilogue of Dew's own,
    `_no_change`): False where XLA's program
    runs it or a kernel the call names (`generation.chosen`) refuses the product or its hooked call
    (`selection.KernelRefused`), where a layer runs its product and its own
    epilogue apart. Read as a probe, reporting, recording and binding nothing (`generation.probing`): the
    rows, the matrix and the epilogue's side values eval_shape's arguments, so the hook is called at its own
    signature alone. Credited by the GROUPED_MATMUL
    route the call records. Decided once a key of the operands' and sides' abstract values, the sizes, the
    sides' axes, the output's dtype, the precision and the context a kernel is chosen in, where the hook's
    function is a module's own, closure-free (no captured value or user's equality held); probed afresh
    otherwise."""
    from dew.nn.kernels.options import DECISIONS_HELD, choice_context

    hook = Hook(_no_change, ()) if epilogue is None else epilogue

    def made() -> bool:
        def hooked(rows, matrix, hook):
            return gemm(rows, matrix, group_sizes, transpose_rhs=transpose_rhs, epilogue=hook,
                        out_dtype=out_dtype, precision=precision)

        with generation.probing() as found:
            try:
                jax.eval_shape(hooked, rows, matrix, hook)
            except selection.KernelRefused:
                return False
        return any(route.choice == generation.Choice.GROUPED_MATMUL and route.kernel != 'xla'
                   for route in found)

    def abstract(value):
        return ((value.shape, value.dtype, value.weak_type, value.sharding)
                if isinstance(value, jax.ShapeDtypeStruct) else jax.typeof(value))

    # Held by the hook's identity alone where its function closes over nothing (no captured tracer or value
    # outlives the call, no user's `__eq__` is read).
    if not (isinstance(hook.fn, types.FunctionType) and not hook.fn.__closure__):
        return made()
    # The hook's structure holds its function and its sides' axes (static), its leaves the side values.
    sides, structure = jax.tree.flatten(hook)
    key = (abstract(rows), abstract(matrix), structure, tuple(map(abstract, sides)), jnp.dtype(out_dtype),
           str(precision), choice_context(), transpose_rhs,
           None if group_sizes is None else tuple(np.asarray(group_sizes).tolist()))
    return _cache.holding(_EPILOGUE_CAPABLE, key, made, DECISIONS_HELD)


def _grouped_matrices(lhs, rhs, paired, beside: tuple, group_sizes, layer, *, groups_read: bool) -> tuple:
    """Normalize grouped matrices (preserving explicit `WideCopy` pairs across shared-bank slicing) and
    unpack masters beside stopped narrow copies."""
    rhs, paired, group_sizes, first = _grouped(lhs, rhs, paired, group_sizes, layer, groups_read=groups_read)

    def split(matrix):
        if isinstance(matrix, WideCopy):
            return matrix.master, jax.lax.stop_gradient(matrix.copy)
        return matrix, None

    rhs, rhs_narrow = split(rhs)
    paired, paired_narrow = split(paired)
    beside_pairs = tuple(split(matrix) for matrix in beside)
    return (rhs, paired, tuple(matrix for matrix, _ in beside_pairs), group_sizes, first,
            (rhs_narrow, paired_narrow, *(narrow for _, narrow in beside_pairs)))


def _read_matrices(rhs, paired, beside: tuple, weight_copies: tuple) -> tuple:
    """Substitute narrow compute copies where given for forward and input-gradient products."""
    rhs_narrow, paired_narrow, *beside_narrow = weight_copies
    return (
        rhs if rhs_narrow is None else rhs_narrow,
        paired if paired_narrow is None else paired_narrow,
        tuple(matrix if narrow is None else narrow
              for matrix, narrow in zip(beside, beside_narrow, strict=True)),
    )


def _portable_matrices(rhs, paired, beside: tuple, weight_copies: tuple) -> tuple:
    """Bind narrow compute copies to their wide masters via `WideCopy.read_wide` for portable meaning."""
    rhs_narrow, paired_narrow, *beside_narrow = weight_copies
    return (
        rhs if rhs_narrow is None else WideCopy(rhs, rhs_narrow).read_wide(),
        paired if paired_narrow is None else WideCopy(paired, paired_narrow).read_wide(),
        tuple(matrix if narrow is None else WideCopy(matrix, narrow).read_wide()
              for matrix, narrow in zip(beside, beside_narrow, strict=True)),
    )


def _held_applied(applied: jax.Array | None, name: str | None) -> jax.Array | None:
    """Keep a formed value as data, never as a second differentiable path to the prologue."""
    if applied is None:
        return None
    held = jax.lax.stop_gradient(applied)
    return held if name is None else checkpoint_name(held, name)


def _grouped_bound(function):
    """Preserve the ambient named product and prologue pullback when a primal, forward or pullback runs."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels._gemm import pulled

    return pulled.PULLED.bound(grouped_matmul.GROUPED.bound(function))


@dataclasses.dataclass(frozen=True)
class _Call:
    """A `gemm` call's hooks and options its reverse mode reads (`_pulled`): the prologue and epilogue with
    their side operands' axes, the outputs' dtypes and whether there are several, the products' compute dtype,
    and the plain options (`transpose_rhs`, `interpret_on_cpu`, `precision`, `dense`)."""

    prologue: object
    prologue_axes: tuple
    epilogue: object
    epilogue_axes: tuple
    dtypes: tuple
    several: bool
    compute: jnp.dtype
    plain: dict
    named: tuple[int, ...] = ()
    """The outputs the forward saves under their names (`gemm`'s `named`), in order: its `saved`."""
    keep_applied: bool = False


def _pulled(call: _Call, operands, cotangent, live, saved: tuple = ()) -> tuple:
    """`gemm`'s reverse mode at `call` (its launch's `Realization.pulled`): the cotangents of the operands'
    leaves at `live`, from the outputs' `cotangent`, None for an output no reverse pass reaches."""
    prologue, prologue_axes, epilogue, epilogue_axes = (call.prologue, call.prologue_axes, call.epilogue,
                                                        call.epilogue_axes)
    dtypes, several, compute, plain = call.dtypes, call.several, call.compute, call.plain
    (tokens, own_rhs, group_sizes, prologue_arrays, epilogue_arrays, own_paired, first, gather, scatter,
     applied, own_beside, gathered, weight_copies) = operands
    # The matrices as the launches read them, each kernel gradient given back in its matrix's own shape;
    # `read_matrices` carries the narrow `WideCopy.copy` where present (zero recast, zero master read).
    rhs, paired, beside = _matrices_grouped(own_rhs, own_paired, own_beside)
    read_rhs, read_paired, read_beside = _matrices_grouped(
        *_read_matrices(own_rhs, own_paired, own_beside, weight_copies))
    cotangent, saved, read = combined.read(cotangent, saved, scatter, epilogue=epilogue, first=first,
                                           named=call.named, out_dtype=dtypes[0])
    # The operands a reverse pass differentiates, by their place among the operands' leaves: a frozen
    # matrix's kernel gradient, or an operand no reverse pass reaches, is never formed.
    wanted = set(live)
    options = {**plain, 'first': first}
    # The further matrices, a pair's or those side by side (`beside`, whose call has no hooks or tables, so
    # their leaves follow the rows' sizes as a pair's follows the sides), each a kernel gradient's.
    matrices = (rhs, *(() if paired is None else (paired,)), *beside)
    read_matrices = (read_rhs, *(() if read_paired is None else (read_paired,)), *read_beside)
    after = 3 + len(prologue_arrays) + len(epilogue_arrays)
    places = (1, *range(after, after + len(matrices) - 1))
    # An output no reverse pass reaches has no cotangent (None: `Realization.zero_cotangents`).
    cotangents = cotangent if several else (cotangent,)
    rows_of = None if gather is None else gather_rows(gather)  # each row's token, as XLA's gathers read it
    d_accs, d_epilogue, narrow = _cotangents(tokens.astype(compute), read_matrices, group_sizes, prologue,
                                             prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
                                             epilogue_axes, cotangents, dtypes, compute, rows_of,
                                             {**options, 'gather': gather},
                                             dict(zip(call.named, saved, strict=True)), scatter=scatter)
    # Each accumulator's cotangent meets the forward's rounded operands as the portable program's
    # derivative has it: in `lhs`'s dtype where that holds it exactly (a cotangent no wider, passed
    # through), wide otherwise, each product rounding once.
    d_products, works = _worked(d_accs, narrow, compute)
    tabled = after + len(matrices) - 1 + (first is not None) + (gather is not None)  # the scatter's leaves
    d_lhs, d_prologue, emitted, d_weights, weighed = None, (), None, None, None
    if wanted & set(range(3 + len(prologue_arrays))) - {1, 2} or combined.weighed(scatter, wanted, tabled):
        pulled_lhs = tokens if (rows_of is None or prologue is None) else rows_taken(tokens, rows_of)
        read_options = {**options, 'gather': read}  # the input gradient's products' call options
        if isinstance(scatter, combined.Combined):
            # The input gradient's product, wide, weighed (`combined.pulled`, the routes' weights' too).
            product = _input_cotangents(pulled_lhs, d_products, read_matrices, group_sizes, None, (), (),
                                        compute, read_options, wide_rows=True)[0]
            rows = (applied if call.keep_applied else _meaning_of(prologue)(pulled_lhs, *hook_sides.rows(
                        prologue_arrays, prologue_axes, group_sizes, pulled_lhs.shape[0]))
                    if callable(prologue) else tokens if rows_of is None else rows_taken(tokens, rows_of))
            d_operand, d_weights = combined.pulled(product, rows.astype(compute), scatter)
            d_lhs, d_prologue = ((d_operand if gather is not None else d_operand.astype(tokens.dtype), ())
                                 if prologue is None else
                                 _prologue_cotangents(prologue, pulled_lhs, prologue_arrays, prologue_axes,
                                                      group_sizes, d_operand.astype(compute), compute,
                                                      read_options))
            d_prologue = tuple(_as_cotangent(d, a) for d, a in zip(d_prologue, prologue_arrays, strict=True))
        else:
            d_lhs, d_prologue, emitted = _input_cotangents(
                pulled_lhs, d_products, read_matrices, group_sizes, prologue, prologue_arrays, prologue_axes,
                compute, read_options, wide_rows=gather is not None, emit_operand=not call.keep_applied)
        if rows_of is not None:
            d_lhs = tokens_summed(d_lhs, tokens, rows_of, gathered)
        if d_lhs is not None:
            from ..contracted import as_cotangent_placement

            d_lhs = as_cotangent_placement(d_lhs, tokens)
    # Read the retained forward operand if there is one; otherwise use the VJP's side output or form
    # it through the existing prologue when the derivative ran apart.
    formed = applied if call.keep_applied else emitted
    multiplied = ((formed, None, (), ()) if formed is not None
                  else (tokens, prologue, prologue_arrays, prologue_axes))
    # A combined product's rows each weighed, by its input gradient's epilogue where that ran its weighing.
    multiplied = ((weighed, None, (), ()) if weighed is not None
                  else combined.scaled_operand(multiplied, scatter))
    given = (own_rhs, *(() if own_paired is None else (own_paired,)), *own_beside)
    unnarrowed = tuple(work if not each else None for work, each in zip(works, narrow, strict=True))
    tabled = {**options, 'tables': (gather, read)}
    active_wanted = tuple(i for i, p in enumerate(places) if p in wanted and d_products[i] is not None)
    by_index = _gradients_together(multiplied, active_wanted, (d_products, matrices, given), group_sizes,
                                   compute, unnarrowed, tabled) or {}
    gradients = [None if p not in wanted else zero_cotangent(own) if dp is None
                 else by_index[i] if i in by_index else as_given(_kernel_gradient(
                     multiplied[0], dp, m, group_sizes, *multiplied[1:], compute, w, tabled), own)
                 for i, (p, dp, m, own, w) in enumerate(zip(places, d_products, matrices, given, unnarrowed,
                                                            strict=True))]
    d_sides = tuple(_as_cotangent(d, a) for d, a in zip(d_epilogue, epilogue_arrays, strict=True))
    d_lhs, (gradients, d_prologue, d_sides) = with_gradients_formed(d_lhs, (gradients, d_prologue, d_sides))
    leaves = [d_lhs, gradients[0], zero_from_primal(group_sizes),
              *(d_prologue or (None,) * len(prologue_arrays)), *d_sides,
              *gradients[1:], *(() if first is None else (zero_from_primal(first),)),
              *(() if gather is None else jax.tree.leaves(zero_from_primal(gather))),
              *(() if scatter is None else combined.leaves(scatter, d_weights, cotangent)),
              # Held still (`stop_gradient`): its derivative is the prologue's, through `lhs` and the sides.
              *(() if applied is None else (None,)),
              *(() if gathered is None else (zero_from_primal(gathered),)),
              *jax.tree.leaves(zero_from_primal(weight_copies))]
    return tuple(leaves[index] for index in live)


def _gemm_refused(group_sizes, *, prologue, gather, scatter, compute, applied, lhs,
                  beside: tuple = ()) -> None:
    """`gemm`'s refusal of a call it does not take: gathered rows but a grouped call's, or beside a formed
    operand (`applied`, a producer's rows already in the product's order), scattered rows but a grouped
    call's, a formed operand but a prologue's, of `lhs`'s shape and its products' dtype (`compute`, `lhs`'s
    where None), and matrices side by side beside any of the call's parts `beside` holds (its hooks, pair,
    tables, formed operand, named `compute`, layer, several dtypes and names, None where the call has
    none)."""
    if any(part not in (None, ()) for part in beside):
        raise ValueError("matrices side by side take no hooks, pair, tables, formed operand, named compute, "
                         "layer, several dtypes or names")
    if gather is not None and (group_sizes is None or applied is not None):
        raise ValueError("gathered rows are a grouped call's, beside no formed operand")
    if scatter is not None and group_sizes is None:
        raise ValueError("scattered rows are a grouped call's")
    expected = jnp.dtype(lhs.dtype if compute is None else compute)
    if applied is not None and (prologue is None or (applied.shape, applied.dtype) != (lhs.shape, expected)):
        raise ValueError(f"a formed operand is a prologue's, of the rows' shape {lhs.shape} and dtype "
                         f"{expected}, not {applied.shape} {applied.dtype}")

def _window_served(lhs, rhs, compute, precision, outputs: tuple, refused: tuple):
    """`gemm`'s matrix: a `Bf16Window` whose product (`window_product`: bf16 rows' exact products, fp32 sums
    none promoted, its dot the run's) is the call's (`product.declared`'s of its `compute` into
    its `outputs`, neither the call nor the run stating an algorithm) and takes the call's other parts (none
    of `refused` given, `_packed_takes`: a transposed matrix, a prologue, a pair, several outputs, a gather,
    a layer), else its decoded matrix (13686)."""
    if not isinstance(rhs, Bf16Window):
        return rhs
    computed = jnp.dtype(lhs.dtype if compute is None else compute)
    asked = declared(computed, precision, outputs=outputs)
    kept = (_packed_takes(refused) and computed == jnp.dtype(jnp.bfloat16) and not asked.promoted
            and asked.refusal is None and stated_algorithm(precision) is stated_algorithm(None) is None)
    return rhs if kept else decoded_matrix(rhs.admitted(), lhs)


def _packed_call(rhs, lhs, prologue: Hook, formed: tuple, group_sizes, given: tuple) -> tuple:
    """A `gemm` call's rows, prologue and formed value (`formed`'s, beside the name it is held under) as a
    packed matrix's product takes them, and what of the call it refuses (`_packed_takes`: `given`'s parts
    but its gather, which it takes, a prologue and a formed value; none of an unpacked matrix's): of a
    formed prologue of the rows' shape (a gated MLP's down projection over the gated product its pair's
    epilogue formed, row 16680), its rows the formed value itself, held as `gemm` holds one
    (`_held_applied`), their derivatives the prologue's (`_applied_rows`), no prologue left; the call as
    given elsewhere (no formed value, or one beside a gather, each refused)."""
    applied, name = formed
    if not isinstance(rhs, PACKED_FORMATS):
        return lhs, prologue, applied, ()
    *taken, gather = given
    refused = tuple(taken)
    if (applied is None or prologue.fn is None or gather is not None or applied.shape != lhs.shape
            or not _packed_takes(refused)):
        return lhs, prologue, applied, (*refused, prologue.fn, prologue.sides, applied)
    arrays, axes = hook_sides.split(prologue.sides, 'prologue', group_sizes)
    sizes = jnp.asarray([lhs.shape[0]], jnp.int32) if group_sizes is None else group_sizes
    sides = tuple(hook_sides.rows(arrays, axes, sizes, lhs.shape[0]))
    rows = _FORMED_ROWS(prologue.fn, jnp.dtype(applied.dtype), lhs, sides, _held_applied(applied, name))
    return rows, NO_HOOK, None, refused


def _prologue_rows(fn: Callable, dtype, lhs, sides: tuple, applied) -> jax.Array:
    """A prologue `fn`'s rows of `lhs` rounded to `dtype`, the product's (`applied`'s), beside its side
    operands' rows `sides`, rounded to it: the value its producer formed (`applied`, unread) as
    `_FORMED_ROWS` differentiates it, as a portable product's prologue reads its rows
    (`gemm_xla.xla_mainloop`)."""
    del applied
    [rows] = as_tuple(fn(lhs.astype(dtype), *sides))
    return rows.astype(dtype)


def _formed_value(fn: Callable, dtype, lhs, sides: tuple, applied) -> jax.Array:
    """The rows `_FORMED_ROWS` multiplies: `applied`, the prologue's value its producer formed."""
    del fn, dtype, lhs, sides
    return applied


_FORMED_ROWS = bind(Statement("test_a_packed_products_formed_rows_hold_every_order", meaning=_prologue_rows,
                              nondiff_argnums=(0, 1)),
                    Realization(_formed_value, kind=KernelGlue()))
"""A formed prologue's rows as a packed matrix's product multiplies them (`_packed_call`): the value its
producer formed, its derivatives the prologue's of the rows and their side operands' rows at every order,
none of the formed value's own, as `gemm` differentiates a formed value its launch multiplies."""


def _packed_takes(refused: tuple) -> bool:
    """Whether a packed matrix's product (`_packed_gemm`) takes a call: none of the parts it refuses (a
    transposed matrix, a prologue, its side operands, a pair, several outputs) given, each
    None, False or empty where it is not (an array where it is, never compared)."""
    return all(given is None or given is False or (isinstance(given, tuple) and not given)
               for given in refused)


def _packed_sizes(sizes, gather, *, rows=None):
    """A packed launch's group sizes: the call's, else one group of the rows it walks (its gather's or its
    rows'), built after selection, where the launch needs it."""
    if sizes is not None:
        return sizes
    walked = rows if gather is None else gather
    return None if walked is None else jnp.asarray([walked.shape[0]], jnp.int32)


def _packed_groups(matrix, group_sizes, layer) -> tuple:
    """`(matrix, sizes, layer)`: one read per distinct matrix at a stacked layer's stride, a layer of one
    shared expert its bank's call at the routed sizes' sum; the caller's sizes stay for its groups' sides."""
    matrix.admitted()
    if group_sizes is None:
        return matrix if layer is None else matrix.layer(layer), None, None
    matrix, _, layer = layer_matrices(matrix, None, group_sizes, layer)
    sizes = product_sizes(group_sizes, grouped_shape(matrix.shape)[0], stacked=layer is not None)
    return matrix, sizes.astype(jnp.int32), layer


def _mxfp8_served(lhs, rhs, group_sizes, refused: tuple, *, compute, precision, epilogue: Hook,
                  out_dtype, layer, gather, scatter, interpret_on_cpu: bool) -> tuple:
    """An `MxFp8Bank`'s product as its planes lie: `(rhs, layer, out)` where its selector (`MXFP8_BANK`, the
    grouped products' choice) runs Rime's GEMM reading the codes and scales in place (`PackedCase.packed`)
    for a call the read is: a plain product (no hook, no combine) of bfloat16 rows whose declared product is
    the read's (`product.declared`: bf16 products exact, fp32 sums none promoted, no algorithm
    stated, as `_window_served` asks); else `(decoded, None, None)`, the bank's call's layer decoded in
    `compute` for this product alone (`launches.tied`) for the ordinary product, its kernel and precision the
    call's."""
    from dew.nn.kernels import launches

    rhs, sizes, layer = _packed_groups(rhs, group_sizes, layer)
    compute_dt = jnp.dtype(lhs.dtype if compute is None else compute)
    out_dt = jnp.dtype(out_dtype or compute_dt)
    asked = declared(compute_dt, precision, outputs=(out_dt,))
    if (epilogue.fn is None and _packed_takes(refused) and not isinstance(scatter, combined.Combined)
            and compute_dt == jnp.dtype(jnp.bfloat16) and not asked.promoted and asked.refusal is None
            and stated_algorithm(precision) is None):
        table = None if gather is None else gather_rows(gather)
        case = PackedCase.of(lhs, rhs.codes, rhs.scales, sizes, table, layer, MXFP8_READ)
        if selection.select(MXFP8_BANK, case).kernel == 'rime':
            sizes = jnp.asarray(_packed_sizes(sizes, table, rows=lhs), jnp.int32)
            first = None if layer is None else jnp.asarray(layer, jnp.int32) * rhs.codes.shape[1]
            operands = (lhs, jnp.asarray(rhs.codes), jnp.asarray(rhs.scales), sizes, table, first)
            out = _packed(*operands, interpret_on_cpu, dense=case.dense, launch=case.packed[0],
                          bank=MxFp8Bank)
            return rhs, layer, scattered(out, scatter).astype(out_dt)
    selected = rhs.layer(layer, sizes.shape[0]) if layer is not None else rhs
    return launches.tied(selected, lhs).decoded(compute_dt), None, None


def _packed_gemm(lhs, matrix: NvFp4 | TernaryWeights | Bf16Window, group_sizes, refused: tuple, *,
                 epilogue: Hook, out_dtype, layer, gather, scatter, precision: PrecisionLike,
                 interpret_on_cpu: bool) -> jax.Array:
    """`gemm` of a word-packed weight matrix (`NvFp4`, `TernaryWeights`: its fp32 sums times its scale,
    frozen; `Bf16Window`: decoded fp32 sums), its epilogue on them in XLA before the one rounding, its rows
    scattered as any, one output; none of `refused` (a transposed matrix, a prologue, its side operands, a
    pair, several outputs) given. An NVFP4 matrix's product is the one the call's `precision` declares
    (`nvfp4_product`)."""
    if not _packed_takes(refused):
        raise ValueError("a packed matrix's product takes no prologue, pair, transposed matrix or several "
                         "outputs")
    if isinstance(matrix, NvFp4):
        summed = nvfp4_product(lhs, matrix, group_sizes, gather=gather, layer=layer, out_dtype=jnp.float32,
                               precision=precision, interpret_on_cpu=interpret_on_cpu)
    elif isinstance(matrix, Bf16Window):
        # A window reaches here only where it takes the call, gather and layer none (`_window_served`).
        summed = window_product(lhs, matrix, group_sizes, out_dtype=jnp.float32,
                                interpret_on_cpu=interpret_on_cpu)
    elif isinstance(matrix, TernaryWeights):
        if gather is not None or layer is not None:
            raise ValueError(f"{type(matrix).__name__} product in gemm does not take gather or layer")
        summed = ternary_weight_product(lhs, matrix, group_sizes, quantize_activations=False,
                                        out_dtype=jnp.float32, interpret_on_cpu=interpret_on_cpu)
    else:
        raise TypeError(f"unsupported packed format in _packed_gemm: {type(matrix).__name__}")
    if epilogue.fn is not None:
        arrays, axes = hook_sides.split(epilogue.sides, 'epilogue', group_sizes)
        sizes = jnp.asarray([summed.shape[0]], jnp.int32) if group_sizes is None else group_sizes
        [summed] = as_tuple(epilogue.fn(summed, *hook_sides.rows(arrays, axes, sizes, summed.shape[0])))
    return scattered(summed.astype(out_dtype), scatter)


def joined_depths(products: Sequence[tuple[jax.Array, jax.Array]], group_sizes: jax.Array | None = None, *,
                  transpose_rhs: bool = False, out_dtype, precision: PrecisionLike = None,
                  interpret_on_cpu: bool = False) -> jax.Array:
    """The sum of `products`' `rows @ matrix` (dense or grouped by `group_sizes`), in the first rows' dtype,
    rounded to `out_dtype`: joined along depth into one `gemm`."""
    dtype = products[0][0].dtype
    joined_rows = jnp.concatenate([rows.astype(dtype) for rows, _ in products], axis=1)
    axis = (2 if transpose_rhs else 1) if group_sizes is not None else (1 if transpose_rhs else 0)
    joined = jnp.concatenate([matrix.astype(dtype) for _, matrix in products], axis=axis)
    return gemm(joined_rows, joined, group_sizes, transpose_rhs=transpose_rhs, out_dtype=out_dtype,
                precision=precision, interpret_on_cpu=interpret_on_cpu)

def batched_product(a: jax.Array, b: jax.Array, contract: tuple[int, int]) -> jax.Array:
    """`jax.lax.dot_general(a, b, ((contract[0],), (contract[1],)), (batch, batch))` over every leading axis
    of `a` and `b` but their last two (`batch`, as many as there are, none for a plain product), contracting
    `a`'s axis `contract[0]` with `b`'s `contract[1]`, each one of their last two: XLA's batched dot, as
    the caller wrote it. Muon's Newton-Schulz products' route (dew/newton_schulz.py, row 5972)."""
    last = a.ndim - 1
    batch = tuple(range(a.ndim - 2))
    if (b.ndim != a.ndim or a.shape[:-2] != b.shape[:-2] or {contract[0], contract[1]} - {last - 1, last}):
        raise ValueError(f"a batched product of {a.shape} and {b.shape} over their leading axes contracts "
                         f"one of each one's last two, not {contract}")
    return jax.lax.dot_general(a, b, (((contract[0],), (contract[1],)), (batch, batch)))


def decoded_matrix(matrix, rows: jax.Array) -> jax.Array:
    """A packed matrix (`TernaryWeights` its codes unscaled, `NvFp4`, `Bf16Window`) decoded to bf16 for its
    one product with `rows` (a cotangent's, its transpose), depth-major (`[..., depth, width]`), once they
    are made (`_decoded_for`)."""
    return jnp.swapaxes(_decoded_for(matrix, rows), -1, -2)


def _decoded_for(matrix, rows: jax.Array) -> jax.Array:
    """A packed matrix's values (`stage_values`: bf16, K-major as its words lie) decoded for its one product
    with `rows`, once they are made (`launches.tied`): its copy lives for that product alone. Untied, the
    passes of a looped core and the prefill and the block of one served step read one copy, so every layer's
    whole bank was live at once."""
    from dew.nn.kernels import launches

    return launches.tied(matrix, rows).stage_values()


def decoded_product(rows: jax.Array, matrix, group_sizes: jax.Array | None,
                    gather: jax.Array | None = None, *, interpret_on_cpu: bool,
                    precision: PrecisionLike = jax.lax.Precision.DEFAULT) -> jax.Array:
    """A packed matrix's portable product: bf16 `rows` (`gather`'s where given, read where they lie) times
    the packed `matrix` decoded here, so a derivative holds it packed (row 14220; grouped by `group_sizes`,
    or dense), each product exact and summed in fp32, or as a declared `precision` states. The product reads
    its values K-major, as they are decoded: decoded depth-major, every call past a decode's rows wrote its
    whole bank turned."""
    summed = gemm(rows, _decoded_for(matrix, rows), group_sizes, transpose_rhs=True, out_dtype=jnp.float32,
                  precision=precision, interpret_on_cpu=interpret_on_cpu, gather=gather)
    assert isinstance(summed, jax.Array), "an unpaired product has one output"
    return summed


def _interpreted(product: Callable, interpret_on_cpu: bool, *operands) -> jax.Array:
    """`product(*operands)` interpreted on a CPU where `interpret_on_cpu` asks, wherever it is traced."""
    with xla_products.interpreted_context(interpret_on_cpu):
        return product(*operands)


def ternary_weight_product(lhs: jax.Array, weights, group_sizes: jax.Array | None = None, **kw) -> jax.Array:
    from ._gemm import ternary
    return ternary.ternary_weight_product(lhs, weights, group_sizes, **kw)


def window_product(lhs: jax.Array, window: Bf16Window, group_sizes: jax.Array | None = None,
                   **kw) -> jax.Array:
    """`window.window_product`: a lossless bfloat16 window's product, decoded in the template's stages
    (row 5387)."""
    from ._gemm import window as window_module
    return window_module.window_product(lhs, window, group_sizes, **kw)


def gemm_t(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array | None, *, prologue: Hook = NO_HOOK,
           out_dtype, precision: PrecisionLike = None, interpret_on_cpu: bool = False,
           gather: tuple | None = None, epilogue: Callable | Hook | None = None,
           stages: tuple[generation.Choice, ...] = (), derived: bool = False) -> jax.Array:
    """Each group's rows of `prologue(lhs)` transposed times its rows of `rhs`: `[groups, depth, width]`
    in `out_dtype`, an empty group's zero, summed as `gemm`'s `precision` asks; without `group_sizes`,
    every row one group, a dense product's (`[1, depth, width]`). A value, as `gemm`'s reverse mode
    takes it. `gather`, a grouped call's table for either operand (`(lhs_table, rhs_table)`, int32
    `[rows]`, a `Gather`, or None), makes the rows that operand's rows at its entries, read where they lie
    (`gemm`'s `gather`: the reverse pass of gathered tokens and of a scattered product's cotangent, row
    1376).
    `epilogue`, an entrywise function of the fp32 sums, the output stored through it: a rounding to a
    narrower dtype stored in a wider `out_dtype` (a narrowed read's kernel gradient widened to its master's,
    `lambda sums: sums.astype(jnp.bfloat16)` into fp32) is the cast pair's values in one launch, its output
    never stored narrow and read back; a `Hook` its function of the sums and its sides' tiles, each side on
    the gradient's `groups`, depth `rows` and width `columns` (`sides.gradient_sides`: an optimizer's state
    of the matrix updated from its gradient as it is stored).
    `derived`, whether a reverse pass asks for it (a stated reverse's kernel gradient,
    `GroupedCase.derived`): a derivative Rime's GEMMs do not take is the ordinary product's where a call
    names Rime; a transposed product asked for of its own, a primal's, refuses as `gemm`'s forward does."""
    if gather is not None and group_sizes is None:
        raise ValueError("gathered rows are a grouped call's")
    prologue_arrays, prologue_axes = hook_sides.split(prologue.sides, 'prologue', group_sizes)
    fn, sides = (epilogue.fn, epilogue.sides) if isinstance(epilogue, Hook) else (epilogue, ())
    return _gemm_t(lhs, rhs, group_sizes, prologue.fn, prologue_arrays, prologue_axes, out_dtype=out_dtype,
                   precision=precision, interpret_on_cpu=interpret_on_cpu, gather=gather, epilogue=fn,
                   epilogue_sides=hook_sides.gradient_sides(sides), stages=stages, derived=derived)


def _summed_dtype(epilogue: Callable | None, dtype, lhs, rhs, sides: tuple = (), axes_of: tuple = (),
                  parts: int = 1):
    """Type the epilogue at the gradient's own shape. Tile locality is a
    separate question and a call naming XLA needs no tile at all."""
    if epilogue is None:
        return dtype
    shape = (lhs.shape[1] // parts, rhs.shape[1])
    specs = (hook_sides.gradient_side(axes).tile_struct(shape, side.dtype)
             for side, axes in zip(sides, axes_of, strict=True))
    acc = jax.ShapeDtypeStruct(shape, jnp.float32)
    graph, stored = jax.make_jaxpr(epilogue, return_shape=True)(acc, *specs)
    [rounded] = narrow_reads(graph.jaxpr, graph.jaxpr.invars[:1])
    return rounded or stored.dtype


def _formed_rows(prologue, lhs, table, prologue_arrays: tuple, prologue_axes: tuple, group_sizes,
                 dtype=None):
    """A product's operand formed by XLA: `lhs`'s rows at `table`'s entries (`_gathered`; None, as they are)
    through `prologue` (None, none), its sides read at the rows (`sides.rows`), rounded to `dtype` (`lhs`'s
    where None) as a launch's stage holds it; a `Parted` prologue over gathered rows (row 17035) in one
    fusion, each range read once (`hooks.launch_parts`): a kernel gradient's rows no launch prologue takes."""
    (rows,) = _gathered((lhs,), (table,))
    if prologue is None:
        return rows
    sides = hook_sides.rows(prologue_arrays, prologue_axes, group_sizes, rows.shape[0])
    return prologue(rows, *sides).astype(lhs.dtype if dtype is None else dtype)


def _gemm_t(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, *, out_dtype,
            precision: PrecisionLike, interpret_on_cpu: bool, gather: tuple | None = None,
            epilogue: Callable | None = None, epilogue_sides: tuple = ((), ()), summed_as=None,
            stages: tuple[generation.Choice, ...] = (),
            unreduced: frozenset[str] = frozenset(), derived: bool = False) -> jax.Array:
    """Multiply in the joint operand dtype and apply the store after the complete gradient sum, a reverse
    pass's where `derived` (`gemm_t`'s)."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.gemm_route import cells_mapped, product_dtype, transposed_hooks

    dense, compute = group_sizes is None, product_dtype(lhs.dtype, rhs.dtype)
    epilogue_arrays, epilogue_axes = epilogue_sides
    base_call = Transposed(
        prologue, prologue_axes, epilogue, epilogue_axes, compute, dense, precision, out_dtype,
        unreduced=unreduced)
    # Each device computes its gradient cells over the full contraction; when admitted, bind the exact
    # chosen splits into the portable meaning so primal and derivative share one layout and one hook trace.
    mapped, fallback_units = cells_mapped(
        functools.partial(
            _gemm_t, prologue=prologue, prologue_axes=prologue_axes, out_dtype=out_dtype,
            precision=precision, interpret_on_cpu=interpret_on_cpu, stages=stages, unreduced=unreduced,
            derived=derived),
        lhs, rhs, group_sizes, (prologue, prologue_arrays, prologue_axes), gather, epilogue, epilogue_sides,
        out_dtype=out_dtype,
        meaning_for=lambda chosen: functools.partial(
            transposed_mainloop, dataclasses.replace(base_call, mapped_splits=chosen)),
    )
    if mapped is not None:
        return mapped
    portable = functools.partial(
        transposed_mainloop, dataclasses.replace(base_call, cell_units=fallback_units))
    group_sizes = jnp.full((1,), lhs.shape[0], jnp.int32) if dense else group_sizes.astype(np.int32)
    tables, held = (None, None) if gather is None else tuple(gather), _held(group_sizes)

    def kernel(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays, *, interpret):
        group_sizes = held(group_sizes)
        tabled = any(table is not None for table in tables)
        # Every operand the launch reads, the epilogue's sides too, as the forward's (`_gemm`).
        whole = launched_whole(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays)
        hooks, sides, (_, _, _, parts) = transposed_hooks(
            prologue, lhs, prologue_arrays, prologue_axes, epilogue, epilogue_axes, compute)
        # Promoted and summed as a rounding epilogue stores.
        summed = summed_as or _summed_dtype(epilogue, out_dtype, lhs, rhs, epilogue_arrays, epilogue_axes,
                                            parts)
        product = declared(compute, precision, outputs=(summed,), operands=(lhs.dtype, rhs.dtype))
        call = grouped_matmul.tgmm_call(lhs.astype(compute), rhs.astype(compute), group_sizes, sides,
                                        tables if tabled else None, out_dtype=out_dtype, hooks=hooks,
                                        interpret=interpret, promoted=product.promoted, dense=dense,
                                        summed_as=summed, epilogue_operands=epilogue_arrays)
        launch = grouped_matmul.launched(*call, product=product, whole=whole, stages=stages, derived=derived)
        if callable(launch):
            return launch()
        direct = not interpret and not targets.tpu(generation.gpu_target())
        return portable(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays, direct_bf16=direct)

    from ._gemm import batched

    call = batched.batched_gemm_t(
        lambda *a: xla_products.dispatched(one_call(kernel), portable, interpret_on_cpu, *a),
        lambda lf, rf, s, pa, ep, *, dense, prologue=prologue, prologue_axes=prologue_axes: _gemm_t(
            lf, rf, None if dense else s, prologue, pa, prologue_axes,
            out_dtype=out_dtype, precision=precision, interpret_on_cpu=interpret_on_cpu,
            epilogue=epilogue, epilogue_sides=ep, summed_as=summed_as, stages=stages,
            unreduced=unreduced, derived=derived),
        portable, dense=dense, prologue=(prologue, prologue_axes), epilogue_axes=epilogue_axes,
        required=bool(grouped_matmul.required(stages)))
    # Its `custom_vmap` dispatch bound by its meaning, so reverse-mode higher orders differentiate `portable`
    # without linearizing `custom_vmap_p` (row 6104).
    differentiable = bind(Statement("test_a_grouped_gemm_holds_every_order", meaning=portable),
                          Realization(call, launch=True, pulled=_pulled_by(portable)))
    return differentiable(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays)


def _pulled_by(meaning: Callable) -> Callable:
    """A bound launch's reverse mode (`Realization.pulled`): `meaning`'s VJP at the operands, the cotangents
    of the leaves a reverse pass differentiates (`live`), no residuals saved."""
    def pulled(saved, operands, cotangent, live):
        del saved
        _, pull = jax.vjp(meaning, *operands)
        leaves = jax.tree.leaves(pull(cotangent))
        return tuple(leaves[index] for index in live)

    return pulled


def _gradients_together(multiplied: tuple, indices: Sequence[int], products: tuple, group_sizes, compute,
                        works: tuple, plain: dict) -> dict[int, jax.Array] | None:
    """The kernel gradients of a call's active matrices (`indices`) from one launch over their cotangents
    side by side (`gemm_route.kernel_gradients_beside`), keyed by index, each in its matrix's own shape;
    None where fewer than two qualify or any is not the plain one `_made_kernel_gradient` forms apart."""
    rows, prologue = multiplied[0], multiplied[1]
    table, read = plain['tables']
    d_products, matrices, given = (tuple(seq[i] for i in indices) for seq in products)
    from dew.nn.sharding import holds_sum

    if (len(indices) < 2 or prologue is not None or read is not None or plain['first'] is not None
            or plain['transpose_rhs'] or any(works[i] is not None for i in indices)
            or any(d is None for d in d_products) or len({matrix.dtype for matrix in matrices}) > 1
            or any(holds_sum(own) for own in given)):
        return None
    from dew.nn.kernels.gemm_route import kernel_gradients_beside

    outs = kernel_gradients_beside(
        rows.astype(compute), d_products, gradient_groups(matrices[0], group_sizes, plain)[0], table,
        out_dtype=matrices[0].dtype, precision=plain['precision'], interpret_on_cpu=plain['interpret_on_cpu'])
    return {i: as_given(out, own) for i, out, own in zip(indices, outs, given, strict=True)}


@dataclasses.dataclass(frozen=True)
class RimeRead:
    """How Rime's GEMM reads a word-packed matrix where it lies (`word_packed`): its words' `packing`
    (`dew._rime.composites.packing`; None where its B is its own elements, each a lane), its element program
    (`program(grouped=...)`'s canonical text, `dew._rime.hooks.program`: each depth's codes its lanes, its
    sides the arrays `sides` makes of its bank's leaves past its words, each `[..., width, depth / span]`,
    a bank's led by its group), and of A's rows where they too are read through one (`rows`, the program
    the rows' elements are, None where they are bfloat16 as given). Its product is the decoded matrix's, a
    scale the caller applies after it."""

    packing: str | None
    program: Callable[..., str]
    sides: Callable[..., tuple[jax.Array, ...]] = lambda *leaves: ()
    rows: str | None = None


NVFP4_PACKING = _rime_packing(
    NVFP4_BLOCKS.depth, NVFP4_BLOCKS.depth // bits.E2M1.codes_per_word, (bits.E2M1.width, 1, 0))
"""How an `NvFp4`'s words lie as Rime's GEMM reads them (`bits.packed`'s order): each 16 depths of a row
two words, eight 4-bit E2M1 codes a word, code `i` at bits `4i`, OCP's natural order."""


@functools.cache
def _nvfp4_read(*, grouped: bool) -> str:
    """The program Rime's GEMM reads an `NvFp4` matrix through (`NVFP4_PACKING`'s codes its one lane): each
    depth's E2M1 value (`bits.decoded`) times its 16-deep block's E4M3 scale (a side over the matrix's rows
    and blocks of its depth, a bank's by its group) over 2^8, the decoded matrix's own values
    (`NvFp4.decoded`, `bits.NVFP4_OWED` owed), exact in bfloat16."""
    from dew._rime import hooks as rime_hooks
    from dew.nn.kernels.axes import depth_blocks

    def read(code, scale):
        # The code's E2M1 value times its block's scale over what the decode owes: one product of an E2M1
        # value and a value a column's codes share, which Rime makes two elements an instruction.
        return bits.decoded(code, bits.E2M1) * (scale.astype(jnp.float32) * (1.0 / bits.NVFP4_OWED))

    axes = (*((GROUPS,) if grouped else ()), 'rows', depth_blocks(NVFP4_BLOCKS.depth))
    tile = jax.ShapeDtypeStruct((rime_hooks.TILE[0], 1), jnp.float8_e4m3fn)
    return rime_hooks.program(read, 1, [(tile, axes)], ('rows', 'depth'), jnp.float32, (jnp.bfloat16,),
                              unsigned=(0,)).text


def rime_read(rows: jax.Array, words: jax.Array, sizes: jax.Array, *sides: jax.Array, read: RimeRead,
              dense: bool, gather: jax.Array | None = None, first: jax.Array | None = None) -> jax.Array:
    """`rows` (bfloat16, or as `read.rows` reads them; `gather`'s rows of them where given) times each group's
    matrix read from its words where they lie on Rime's GEMM (`RimeRead`), a stack's layer's from `first`
    where given, in fp32, frozen. Rime reads a bank's words and its read's `sides` from `first` in place."""
    from dew._rime import composites as rime

    rows = rows if read.rows is not None else rows.astype(jnp.bfloat16)
    words, *held = (jax.lax.stop_gradient(as_groups(each)) for each in (words, *sides))
    reads = {'prologue_a': read.rows, 'prologue_b': read.program(grouped=not dense),
             'prologue_b_packing': read.packing}
    if dense:
        made = rime.gemm(rows, words[0], *(side[0] for side in held), output_dtype=jnp.dtype(jnp.float32),
                         **reads)
    else:
        tables = () if gather is None else (gather.astype(jnp.int32),)
        made = rime.grouped_gmm(rows, words, group_offsets(sizes), *tables, *held,
                                output_dtype=jnp.dtype(jnp.float32),
                                gather_mode='gathered_rows' if tables else 'none',
                                first=first, **reads)
    assert isinstance(made, jax.Array), "an unpaired product has one output"
    return made


NVFP4_READ = RimeRead(NVFP4_PACKING, _nvfp4_read)
"""Rime's read of an `NvFp4` matrix where it lies: its words (`NVFP4_PACKING`) through `_nvfp4_read`, its
block scales the read's one side."""


@functools.cache
def _mxfp8_read(*, grouped: bool) -> str:
    """The program Rime's GEMM reads an `MxFp8Bank`'s codes through, its elements: each E4M3 code (its lane,
    widened exactly) times its 32-deep block's native E8M0 scale (a side over the bank's rows and blocks of
    its depth, a bank's by its group), exact in bfloat16."""
    from dew._rime import hooks as rime_hooks
    from dew.nn.kernels.axes import depth_blocks

    axes = (*((GROUPS,) if grouped else ()), 'rows', depth_blocks(MXFP8_BLOCKS.depth))
    tile = jax.ShapeDtypeStruct((rime_hooks.TILE[0], 1), jnp.float8_e8m0fnu)
    return rime_hooks.program(lambda code, scale: code * scale.astype(jnp.float32), 1, [(tile, axes)],
                              ('rows', 'depth'), jnp.float32, (jnp.bfloat16,)).text


MXFP8_READ = RimeRead(None, _mxfp8_read)
"""Rime's read of an `MxFp8Bank`'s matrices where they lie: each E4M3 code a lane through `_mxfp8_read`, the
block scales the read's one native `float8_e8m0fnu` side."""


def _read_bank(rows, stored, scales, sizes, gather, first, *, read: RimeRead, dense: bool) -> jax.Array:
    return rime_read(rows, stored, sizes, scales, read=read, dense=dense, gather=gather, first=first)


def _weight_only(rows, stored, scales, sizes, gather, first) -> jax.Array:
    """A grouped bank's native weight-only ABI takes byte scales before its gather table."""
    from dew._rime import composites as rime

    weights, blocks = (jax.lax.stop_gradient(as_groups(each)) for each in (stored, scales))
    packed = weights.dtype == jnp.uint32
    if packed:
        shape = (*weights.shape[:-1], weights.shape[-1] * weights.dtype.itemsize)
        weights = jax.lax.bitcast_convert_type(weights, jnp.uint8).reshape(shape)
    tables = () if gather is None else (gather.astype(jnp.int32),)
    made = rime.grouped_gmm(
        rows.astype(jnp.bfloat16), weights, group_offsets(sizes),
        jax.lax.bitcast_convert_type(blocks, jnp.uint8), *tables,
        scale_mode="nvfp4_w" if packed else "mxfp8_w", output_dtype=jnp.dtype(jnp.float32),
        gather_mode="gathered_rows" if tables else "none", first=first)
    assert isinstance(made, jax.Array), "an unpaired product has one output"
    return made * jnp.float32(1.0 / bits.NVFP4_OWED) if packed else made


@functools.cache
def _decode_seconds(target: targets.GpuTarget, groups: int, words: jax.ShapeDtypeStruct,
                    scales: jax.ShapeDtypeStruct, depth: int) -> float:
    """Price one layer's decode, including the padded input planes and logical BF16 output."""
    from dew._rime import pricing

    def selected(plane):
        return jax.ShapeDtypeStruct((groups, *plane.shape[-2:]), plane.dtype)

    def decode(w, s, factor):
        return NvFp4(w, s, factor, depth=depth).stage_values()

    factor = jax.ShapeDtypeStruct((groups,), jnp.float32)
    program = jax.make_jaxpr(decode)(selected(words), selected(scales), factor)
    return pricing.priced(program.jaxpr, target).value


@dataclasses.dataclass(eq=False)
class PackedCase:
    """A bank's abstract launch arguments, shared by the planner and the selected read, and why the packed
    read computes no product the call declares, None where it does (`declared`)."""

    operands: tuple
    dense: bool
    whole: bool
    depth: int
    read: RimeRead
    declared: str | None = None

    @classmethod
    def of(cls, lhs, stored, scales, groups, gather, layer, read: RimeRead, *, past: int = 0,
           declared: str | None = None) -> PackedCase:
        rows = jax.ShapeDtypeStruct((lhs.shape[0], lhs.shape[1] + past), jnp.bfloat16)
        sizes = jax.ShapeDtypeStruct((1,) if groups is None else groups.shape, jnp.int32)
        first = None if layer is None else jax.ShapeDtypeStruct((), jnp.int32)
        operands = _abstract(rows, grouped_spec(stored), grouped_spec(scales), sizes, gather, first)
        whole = launched_whole(lhs, stored, scales, groups, gather, layer)
        return cls(operands, groups is None and gather is None, whole, lhs.shape[1], read, declared)

    @property
    def groups(self) -> int:
        """Only the selected layer's participating matrices need decoding."""
        return self.operands[3].shape[0]

    @functools.cached_property
    def packed(self) -> tuple[Callable, Quote]:
        """Compare the actual prologue and weight-only calls once, including any gather and first group."""
        from dew._rime import composites as rime

        read = functools.partial(_read_bank, read=self.read, dense=self.dense)
        best = rime.quote_here(read, *self.operands)
        if not self.dense:
            native = rime.quote_here(_weight_only, *self.operands)
            if native.beats(best):
                return _weight_only, native
        return read, best

    def preferred(self) -> str:
        """Automatic NVFP4 also weighs forming the BF16 bank and multiplying by it."""
        from dew.nn.kernels import gemm_route, grouped_matmul as grouped

        if not self.whole or self.declared is not None:
            return 'xla'
        _, packed = self.packed
        if packed.reason is not None:
            return 'xla'
        rows, words, scales, sizes, gather, _ = self.operands
        groups = self.groups
        tokens = jax.ShapeDtypeStruct((rows.shape[0], self.depth), jnp.bfloat16)
        bank = jax.ShapeDtypeStruct((groups, words.shape[-2], self.depth), jnp.bfloat16)
        call = grouped.gmm_call(tokens, bank, sizes, gather=gather, trans_rhs=True, out_dtype=jnp.float32,
                                dense=self.dense, interpret=False)
        product = declared(jnp.bfloat16, jax.lax.Precision.DEFAULT, outputs=(jnp.float32,))
        case = grouped.grouped_case(*call, product=product, whole=self.whole)
        # A forced ordinary XLA product or a named launch that cannot run has no Rime price.
        if not gemm_route.rime_route(case):
            return PACKED.name
        ordinary = case.rime
        assert isinstance(ordinary, grouped.RimeLaunch), ordinary
        if ordinary.quote.seconds is not None:
            decode = _decode_seconds(case.target, groups, words, scales, self.depth)
            if packed.seconds is None or ordinary.quote.seconds + decode < packed.seconds:
                return 'xla'
        return PACKED.name


_DECLARED = selection.Requirement(
    'precision', lambda case: case.declared is None, lambda case: str(case.declared), generation.INHERENT)
"""A packed or scaled product's own launch computes the product its call declares (`packed_declared`), the
case's `declared` why not: a launch named for it refuses it, and its selector's other kernels take it."""


PACKED = selection.Kernel[PackedCase]('packed', (
    selection.Requirement(
        'placement', lambda case: case.whole, "a mesh axis splits the product's operands, and the packed "
        "launch sees whole arrays (row 11642)", 'ledger 1306'),
    _DECLARED,
    selection.Requirement('rime', lambda case: case.packed[1].reason is None,
                          lambda case: str(case.packed[1].reason), 'ledger 3621'),
), rime=True)


NVFP4: selection.Op[PackedCase] = selection.Op(generation.Choice.NVFP4, (
    PACKED, selection.Kernel('xla', (), generic=True, portable=True)), PackedCase.preferred)
"""Compare the admitted packed reads with decoding one bank for the ordinary product.
A named packed route only compares packed reads. A named XLA route decodes directly."""


MXFP8_BANK: selection.Op[PackedCase] = selection.Op(generation.Choice.GROUPED_MATMUL, (
    selection.Kernel[PackedCase]('rime', PACKED.supports, rime=True),
    selection.Kernel('xla', (), generic=True, portable=True)))
"""An `MxFp8Bank`'s product's selector (`_mxfp8_served`), the grouped products' choice (`grouped_matmul`, an
`ExpertMLP`'s `implementation`): Rime's GEMM reading the bank's codes and scales where they lie
(`PackedCase.packed`) where admitted, else the layer decoded for the ordinary product (`gemm`)."""


def packed_declared(precision: PrecisionLike, out_dtype) -> str | None:
    """Why a packed bank's own product (its rows times its values, each product exact and summed in fp32:
    an NVFP4 matrix's, an FP8 release's codes', a coded expert layer's launches') computes no product a call
    declaring `precision` asks (`product.declared`), None where it does: the declaration's refusal, or the
    dot algorithm it states."""
    asked = declared(jnp.bfloat16, precision, outputs=(jnp.dtype(out_dtype),))
    if asked.refusal is not None:
        return str(asked.refusal)
    if (algorithm := stated_algorithm(precision)) is not None:
        return f"the call states the dot algorithm {algorithm}, which the packed product does not compute"
    return None


def nvfp4_product(lhs: jax.Array, matrix: NvFp4, group_sizes: jax.Array | None = None,
                  gather: jax.Array | Gather | None = None, *, layer: jax.Array | None = None, out_dtype,
                  precision: PrecisionLike = None, interpret_on_cpu: bool = False) -> jax.Array:
    """`lhs · W` of an NVFP4 matrix `W` (`NvFp4`), its weights frozen (a quantized checkpoint's): `lhs`
    rounded to bfloat16, each value of `W` decoded exactly to bfloat16 (`NvFp4.decoded`, its block's scale
    applied, 2^8 owed), the products summed in fp32, each step's apart (`product.promoted`, row
    4331), and the accumulator times its tensor scale (one a column where it is, `NvFp4.columned`, row 13743)
    and the decode's owed 2^8 (`bits.NVFP4_OWED`) before the one rounding to `out_dtype`: the deferred factor
    is the epilogue's first operation, ahead of any output hook (PLAN piece 10). Its selector (`NVFP4`) runs
    the template's mainloop decoding each stage in place (`_packed`) where named, else decodes the matrix once
    a call (`gemm`). With `group_sizes`, `matrix` is a bank of experts' matrices (`NvFp4`'s group axis, row
    4516) and `lhs` their sorted rows: each group's rows times its expert's matrix, each times its expert's
    factor, frozen (no gradient reaches the bank), each tile decoding its group's expert's stages in place on
    the packed kernel; with `gather` besides, its rows `lhs[gather]`, read where they lie (`gemm`'s `gather`).
    With `layer` (a traced index) too, `matrix` is a stack of banks (`NvFp4.layer`: a scanned load's, row
    4861) read at that layer in place, as `gemm` reads a stacked matrix's (`gemm`'s `layer`): the packed
    kernel's groups read the layer's matrices from its first where they lie in the stack, no slice of it made,
    and elsewhere the layer's bank alone is decoded. A product `precision` declares otherwise (a dot
    algorithm stated, `packed_declared`) is the decoded matrix's under that declaration, the same factor
    applied to its sums; the packed kernel, which does not compute it, refuses it."""
    if layer is not None and group_sizes is None:
        raise ValueError("a stack of banks' layer is a grouped call's")
    matrix, group_sizes, layer = _packed_groups(matrix, group_sizes, layer)
    gather = None if gather is None else gather_rows(gather)
    # Packed launches multiply all stored stages. The ordinary product uses the logical depth.
    past = 8 * matrix.words.shape[-1] - lhs.shape[-1]
    case = PackedCase.of(lhs, matrix.words, matrix.scales, group_sizes, gather, layer, NVFP4_READ, past=past,
                         declared=packed_declared(precision, out_dtype))
    bank = matrix if layer is None else matrix.layer(layer, case.groups)
    if selection.select(NVFP4, case).kernel == PACKED.name:
        words, scales = jnp.asarray(matrix.words), jnp.asarray(matrix.scales)
        sizes = _packed_sizes(group_sizes, gather, rows=lhs)
        first = None if layer is None else jnp.asarray(layer, jnp.int32) * matrix.shape[1]
        product: Callable[..., jax.Array] = functools.partial(
            _packed, interpret=interpret_on_cpu, dense=case.dense, launch=case.packed[0])
        operands = (words, scales, sizes, gather, first)
        held = lhs if not past else jnp.pad(lhs, ((0, 0), (0, past)))
    else:
        held = lhs
        # Each product of two bfloat16 values is exact in fp32, so the default precision is the exact
        # product's, whatever precision the program defaults to (`decoded_product`, the bank decoded in it);
        # a declared algorithm the call's own.
        product = functools.partial(decoded_product, interpret_on_cpu=interpret_on_cpu, precision=(
            jax.lax.Precision.DEFAULT if case.declared is None else precision))
        operands = (bank, _packed_sizes(group_sizes, gather), gather)
    # The frozen tensor scale (a matrix's, its columns', a group's: each row its group's, in `factored`) and
    # the owed 2^8.
    scale = jax.lax.stop_gradient(jnp.asarray(bank.scale, jnp.float32))
    return factored(product, operands, scale, held, groups=group_sizes,
                    owed=bits.NVFP4_OWED).astype(out_dtype)


def wide_transpose(cotangent: jax.Array, matrices: jax.Array, sizes: jax.Array | None, *,
                    interpret_on_cpu: bool) -> jax.Array:
    """The rows' transpose of a product with decoded bf16 `matrices` (grouped by `sizes`, or one), in fp32:
    the cotangent as its bf16 parts (`_bf16_parts`), each part's product exact and summed in fp32, the
    parts' sums added in fp32, as the packed kernel's pullback forms it before its one rounding; a bf16
    cotangent is its own one part."""
    parts = _bf16_parts(cotangent, bf16_part_count(cotangent.dtype))
    return functools.reduce(jnp.add, [
        jnp.asarray(gemm(part, matrices, sizes, transpose_rhs=True, out_dtype=jnp.float32,
                         precision=jax.lax.Precision.DEFAULT, interpret_on_cpu=interpret_on_cpu))
        for part in parts])


def _undeferred(words, scales) -> NvFp4:
    """A bank's words and block scales (`NvFp4`'s, led by their group axis) as an `NvFp4` of unit tensor
    scales: the matrices the packed kernel decodes, each one's factor deferred to its product's epilogue."""
    return NvFp4(words, scales, jnp.ones((words.shape[0],), jnp.float32))


def _layer_decoded(words, scales, sizes, first, rows: jax.Array, *,
                   bank: Callable = _undeferred) -> jax.Array:
    """The bank's matrices decoded (grouped, frozen) for their product with `rows` (`decoded_matrix`), a
    stack's layer's alone (from `first`), its words and scales the packed matrix `bank` makes of them."""
    words, scales = (jax.lax.stop_gradient(as_groups(field)) for field in (words, scales))
    if first is not None:
        words, scales = (jax.lax.dynamic_slice_in_dim(each, first, len(sizes)) for each in (words, scales))
    return decoded_matrix(bank(words, scales), rows)


def _packed_portable(rows, words, scales, sizes, gather, first, *, bank: Callable = _undeferred) -> jax.Array:
    """The packed product's portable arm: the rows (`gather`'s) rounded to bfloat16 as Rime's read reads
    them (`rime_read`; `rounded_operand`, its tangent the rows' own), times the matrices decoded, each product
    exact (the default precision the exact one's), summed in fp32."""
    matrices = _layer_decoded(words, scales, sizes, first, rows, bank=bank)
    rows = rounded_operand(rows, jnp.bfloat16)
    selected = rows if gather is None else rows_taken(rows, gather)
    return xla_products.xla_ragged_dot(selected, matrices, sizes,
                                       precision=jax.lax.Precision.DEFAULT,
                                       preferred_element_type=jnp.float32)


def _packed(rows: jax.Array, words: jax.Array, scales: jax.Array, sizes: jax.Array, gather, first,
            interpret: bool, *, dense: bool, launch: Callable,
            bank: Callable = _undeferred) -> jax.Array:
    """The packed matrices' product in fp32 (`nvfp4_product`'s packed kernel, an `MxFp8Bank`'s
    (`_mxfp8_served`); `words` and `scales` led by their group axis, `sizes` each group's rows, `gather` the
    rows of `rows` they are where given, `first` the matrix of a stack the first group reads where given):
    Rime's GEMM reading the words where they lie (`launch`), differentiable at
    every order as `gemm` is (bound by its meaning, `derivatives.bind`): its tangent the decoded product's in
    XLA (the packed matrix `bank` makes of the words and scales, decoded), its reverse mode the rows' gradient
    through the decoded values in fp32, summed back into the rows a gather read before its one rounding (the
    frozen words, scales, sizes and table taking none)."""
    portable_product = functools.partial(_packed_portable, bank=bank)

    def kernel(*operands, interpret: bool):
        del interpret  # Rime's composite lowers its decomposition where no GPU takes it
        return launch(*operands)

    def value(rows, words, scales, sizes, gather, first):
        # The launch where the call lowers for CUDA, interpreted on a CPU where asked, the decoded values'
        # product elsewhere (`_packed_portable`, the tangent's too), as every launch of gemm's: a CPU
        # process's call lowered the launch for its CPU uninterpreted (row 8492: "Only interpret mode is
        # supported on CPU backend").
        return xla_products.dispatched(kernel, portable_product, interpret, rows, words, scales, sizes,
                                       gather, first)

    def backward(saved, operands, cotangent, live):
        # The cotangent at its own precision times the decoded values' transpose, rounded once to the rows',
        # each gathered row's summed back into the row it read: the fp32 cotangent as its bfloat16 parts
        # (`_bf16_parts`: their sum it exactly, a finite value past bfloat16's largest saturating into the
        # parts, not rounding to infinity), each part's product with the bfloat16 values exact and summed in
        # fp32, the parts' sums added in fp32 (narrowed to bfloat16 first, 1 - 511/512 summed to 0).
        del saved
        rows, words, scales, sizes, gather, first = operands
        matrices = _layer_decoded(words, scales, sizes, first, cotangent, bank=bank)
        d_rows = wide_transpose(cotangent, matrices[0] if dense else matrices, None if dense else sizes,
                                interpret_on_cpu=interpret)
        if gather is not None:
            d_rows = tokens_summed(d_rows, rows, gather, None)
        leaves = (d_rows.astype(rows.dtype), zero_from_primal(words), zero_from_primal(scales),
                  zero_from_primal(sizes), *(() if gather is None else (zero_from_primal(gather),)),
                  *(() if first is None else (zero_from_primal(first),)))
        return tuple(leaves[index] for index in live)

    differentiable = bind(Statement("test_an_nvfp4_products_kernels_hold_every_order",
                                    meaning=portable_product),
                          Realization(value, launch=True, pulled=backward))
    return differentiable(rows, words, scales, sizes, gather, first)


@dataclasses.dataclass(frozen=True)
class ScaledCase:
    """A scaled product as its selector reads it (`BLOCKWISE_FP8`, `MXFP8`, `NVFP4_BLOCK_OP`): why Rime's
    planner on an SM declines its launch (`declined`, its epilogue's program in it), and the refusal Rime's
    GEMMs give it where it is traced (`refusal`, asked once and only where its selector weighs them: no Rime
    lowering, no target naming Rime's GPU, or the planner's decline, `rows_dispatch.plan_refused`), None
    where they take it; why Rime's element programs do not say its epilogue (`untranslated`,
    `_scaled_program`), None where they do or it has none; why the planner declines the launch storing
    its fp32 sums for XLA's epilogue (`summed`, `STEP_SCALED_SUMS`'s, its refusal `summed_refusal`), None
    where that launch is `declined`'s, no program in it; whether a launch sees its operands `whole`; and why
    Rime's launches compute no product the call declares (`declared`, `packed_declared`), None where they
    do."""

    declined: Callable[[str], str | None]
    untranslated: str | None = None
    summed: Callable[[str], str | None] | None = None
    whole: bool = True
    declared: str | None = None

    @functools.cached_property
    def refusal(self) -> selection.Refusal | None:
        from dew._rime import rows_dispatch

        return rows_dispatch.plan_refused(self.declined, "GEMM")

    @functools.cached_property
    def summed_refusal(self) -> selection.Refusal | None:
        from dew._rime import rows_dispatch

        return self.refusal if self.summed is None else rows_dispatch.plan_refused(self.summed, "GEMM")


def _rime_declined(launch: Callable, *operands) -> Callable[[str], str | None]:
    """Why Rime's planner on an SM declines `launch` at `operands` (abstract, `_abstract`), asked when called
    (`ScaledCase.declined`, `composites.verdict`, keyed by the launch itself: every layer's call alike asks
    once); None where it takes it."""
    from dew._rime import composites as rime

    return lambda sm: rime.verdict(sm, launch, launch, *operands)


def _rime_takes(product: str, kind: str = 'capability', *, summed: bool = False
                ) -> selection.Requirement[ScaledCase]:
    """A scaled selector's Rime kernel's one requirement: Rime's GEMMs take its launch, or the launch storing
    the fp32 sums where `summed`, its refusal Rime's (`ScaledCase.refusal`, `ScaledCase.summed_refusal`: its
    row the GEMM plan's where the planner declines) naming the `product`; `kind`, `selection.Requirement`'s
    (a 'handoff' passes a call naming Rime on to the op's next kernel, a 'capability' refuses it)."""
    def refused(case: ScaledCase) -> selection.Refusal | None:
        if not case.whole:
            return selection.Refusal('placement', f"a mesh axis splits {product}'s operands", 'ledger 1306')
        found = case.summed_refusal if summed else case.refusal
        return None if found is None else dataclasses.replace(
            found, detail=f"Rime's GEMMs do not take {product} here: {found.detail}")

    return selection.analysed('rime', refused, generation.INHERENT, kind)


_PROGRAM_SAID = selection.Requirement[ScaledCase](
    'program', lambda case: case.untranslated is None,
    lambda case: f"an epilogue Rime's element programs do not say, taken in XLA on the launch's fp32 sums: "
                 f"{case.untranslated}", 'ledger 19967', kind='handoff')
"""A scaled product's epilogue is Rime's element program in its launch (`ScaledCase.untranslated`), else
the launch stores its fp32 sums for XLA's epilogue (`STEP_SCALED_SUMS`, a handoff)."""


def _scaled_op(choice: generation.Choice, product: str, kind: str = 'capability') -> selection.Op[ScaledCase]:
    """A scaled selector: its kernels, in order, Rime's launch, its epilogue in it (`STEP_SCALED`); Rime's
    launch storing its fp32 sums, XLA's epilogue on them (`STEP_SCALED_SUMS`); XLA's product. `product` and
    `kind` are its launches' requirement's (`_rime_takes`). It prefers the first, so a call its epilogue hands
    to the second, or that XLA takes, reports why in its route (`_launch_first`)."""
    kernels = (
        selection.Kernel[ScaledCase]('rime', (_DECLARED, _rime_takes(product, kind), _PROGRAM_SAID),
                                     rime=True),
        selection.Kernel[ScaledCase]('rime_sums', (_DECLARED, _rime_takes(product, kind, summed=True)),
                                     rime=True),
        selection.Kernel('xla', (), generic=True, portable=True))
    return selection.Op(choice, kernels, _launch_first)


def _launch_first(_: ScaledCase) -> str:
    """A scaled selector's preference (`_scaled_op`), whose refusal another kernel's route then states."""
    return STEP_SCALED.name


BLOCKWISE_FP8: selection.Op[ScaledCase] = _scaled_op(generation.Choice.BLOCKWISE_FP8,
                                                     "a blockwise FP8 product")
"""A blockwise-scaled FP8 product's selector (`blockwise_fp8_product`, its kernel gradient, an epilogue's
several outputs): Rime's step-scaled grouped GEMMs (`STEP_SCALED`: `rime.grouped_gmm`'s and
`rime.grouped_tgmm`'s `step_scales_1x128`, each 128-deep step's fp32 partial scaled before it is added)
wherever their planner takes the launch, its epilogue in it or, where Rime's programs do not say it, XLA's
on its fp32 sums (`STEP_SCALED_SUMS`); else the scaled blocks summed in XLA (`xla_products.step_scaled`), a
product a 128-deep block, each block's partial read and written whole."""
STEP_SCALED, STEP_SCALED_SUMS = BLOCKWISE_FP8.kernels[:2]


def _abstract(*arrays) -> tuple:
    """Each of `arrays` (None for none) as its shape and dtype, as a planner traces a launch at them
    (`_rime_declined`)."""
    return tuple(None if array is None else jax.ShapeDtypeStruct(array.shape, array.dtype)
                 for array in arrays)


def _scaled_run(route: generation.Route, launch: Callable, portable: Callable, *operands):
    """A scaled call of `operands` on its `route`: Rime's `launch` where the route names one of Rime's
    kernels, else `portable`, XLA's."""
    return launch(*operands) if _rime_scaled(route) else portable(*operands)


def _rime_scaled(route: generation.Route) -> bool:
    """Whether `route` runs Rime's scaled launch (`STEP_SCALED`, or `STEP_SCALED_SUMS` beside XLA's
    epilogue)."""
    return route.kernel in (STEP_SCALED.name, STEP_SCALED_SUMS.name)


NO_PROGRAM: tuple[None, Callable[[tuple], tuple]] = (None, lambda sides: ())
"""A scaled launch's epilogue program and its sides' reads (`_scaled_program`'s) where it stores its fp32
sums: none."""


def _scaled_route(op: selection.Op, launched: Callable, formed: tuple, abstract: tuple, *,
                  whole: bool = True, declared: str | None = None,
                  choose: Callable = selection.select) -> tuple[generation.Route, tuple]:
    """A scaled product's route by `op` over its `abstract` operands, and the program and sides' reads its
    launch `launched(program, read)` runs there: those `formed` of its epilogue (`_scaled_program`'s), or
    none where the route stores its fp32 sums for XLA's (`STEP_SCALED_SUMS`). `declared` is why its
    launches compute no product the call declares (`ScaledCase.declared`)."""
    program, read, untranslated = formed
    route = choose(op, ScaledCase(
        _rime_declined(launched(program, read), *abstract), untranslated,
        None if program is None else _rime_declined(launched(*NO_PROGRAM), *abstract), whole, declared))
    return route, NO_PROGRAM if route.kernel == STEP_SCALED_SUMS.name else (program, read)


def _scaled_program(epilogue: Callable | None, sides: tuple, axes: tuple, dtypes: tuple,
                    out_forms: tuple | None, shape: tuple[int, int], *, group_tiles: bool = False
                    ) -> tuple[str | None, Callable[[tuple], tuple], str | None]:
    """A scaled product's `epilogue` of its fp32 sums and `sides` (each on its `axes` of the launch's), its
    outputs in `dtypes` stored as `out_forms` state, as Rime's element program in its launch
    (`grouped_matmul.epilogue_program`), beside the sides of a launch's that its launch passes (those the
    epilogue reads, `rime_hooks.Program.operands`); None and no sides where it has none, or where Rime's
    programs do not say it (a formed output, a next product's quantized rows, `quantized.QuantizedRows`),
    and then why: its selector's `STEP_SCALED_SUMS` route stores the launch's fp32 sums, and XLA takes the
    epilogue on them (`_finished`)."""
    from dew._rime import hooks as rime_hooks
    from dew.nn.kernels import grouped_matmul

    hooks = Hooks(epilogue=epilogue, epilogue_axes=axes, out_dtypes=tuple(dtype.name for dtype in dtypes),
                  out_forms=out_forms, group_tiles=group_tiles)
    try:
        program = grouped_matmul.epilogue_program(hooks, sides, dtypes[0], shape)
    except rime_hooks.Untranslatable as untranslatable:
        return *NO_PROGRAM, str(untranslatable)
    if program is None:
        return *NO_PROGRAM, None
    return program.text, functools.partial(program.operands, axes_of=axes), None


def _scaled_stored(program: str | None, epilogue: Callable | None, dtypes: tuple) -> jnp.dtype:
    """What a scaled launch stores: its program's first output, or its one product, in its dtype; else its
    fp32 sums, which XLA's epilogue takes (`_scaled_outputs`)."""
    return dtypes[0] if program is not None or epilogue is None else jnp.dtype(jnp.float32)


def _scaled_outputs(made, sides: tuple, epilogue: Callable | None, program: str | None, dtypes: tuple,
                    out_forms: tuple | None) -> tuple[jax.Array, ...]:
    """A scaled launch's outputs, each a tuple's: its program's (`program`) or its one product's as it
    stored them, else its fp32 sums through `epilogue` in XLA (`_finished`)."""
    if program is not None or epilogue is None:
        return as_tuple(made)
    return _finished(made, sides, epilogue, dtypes, out_forms)


def blockwise_fp8_product(lhs: jax.Array, kernel: jax.Array, group_sizes: jax.Array, row_scales: jax.Array,
                          column_scales: jax.Array, *, out_dtype, gather: jax.Array | None = None,
                          first: jax.Array | None = None, whole: bool = True,
                          precision: PrecisionLike = jax.lax.Precision.DEFAULT) -> jax.Array:
    """Each group's rows of `lhs` (FP8 codes, `[rows, depth]`) times its matrix of `kernel` (FP8 codes,
    K-major `[groups, width, depth]`, as Hopper's FP8 tensor cores read it), each 128-deep block's partial,
    summed exactly in fp32, times its rows' scales (`row_scales`, `[depth / 128, rows]`) and its group's
    column scales (`column_scales`, `[groups, depth / 128, width / c]`, a scale every `c` columns: 128 a
    weight block's, 1 a column's) before it is added, rounded once to `out_dtype`: DeepSeek-V3's blockwise FP8
    product (1 x 128 activation tiles, 128 x 128 weight blocks; row 4518). Its forward alone: a recipe's
    gradients are their own FP8 products of requantized operands (row 2513). Its selector (`BLOCKWISE_FP8`)
    runs Rime's step-scaled grouped GEMM where their planner takes it, else XLA's. `gather` `[rows]` names the
    row of `lhs`, and of its scales, each of the product's reads where it lies; `first`, the matrix of a bank
    `kernel` `[bank, width, depth]`, and its scales, the first group multiplies. `whole` is `ScaledCase`'s. A
    `precision` declaring another arithmetic than the codes' (a dot algorithm stated, `packed_declared`) is
    XLA's product of the operands' values under it, which Rime's launches, named for it, refuse."""
    (out,) = _blockwise_fp8(lhs, kernel, group_sizes, row_scales, column_scales,
                            dtypes=(jnp.dtype(out_dtype),), gather=gather, first=first, whole=whole,
                            precision=precision)
    return out


def blockwise_fp8_finished(lhs: jax.Array, kernel: jax.Array, group_sizes: jax.Array, row_scales: jax.Array,
                           column_scales: jax.Array, *, epilogue: Hook, out_dtypes: tuple,
                           out_forms: tuple | None = None) -> tuple[jax.Array, ...]:
    """`blockwise_fp8_product`'s fp32 sums through `epilogue`, its several outputs in `out_dtypes`, each
    stored as `out_forms` states (`Hooks.out_forms`: an output broadcast across each block's columns stored
    one value a row a block, transposed, as a next blockwise product reads its rows' scales; a next
    product's rows quantized from the sums, `quantized.QuantizedRows`, row 8547): Rime's launch's epilogue
    where its programs say it, else XLA's on the launch's fp32 sums (`_scaled_program`). The epilogue's side
    operands
    (`hooks.Side`s on the output's `('rows', 'columns')`, `sides.finished`), its side tiles, which it takes
    after the sum (a gated MLP's rounded gate product, its up product's SwiGLU taken here, row 12689)."""
    finish, tiles = hook_sides.finished(epilogue)
    return _blockwise_fp8(lhs, kernel, group_sizes, row_scales, column_scales,
                          dtypes=tuple(jnp.dtype(dtype) for dtype in out_dtypes), epilogue=finish,
                          sides=tiles, out_forms=out_forms)


def _blockwise_fp8(lhs, kernel, group_sizes, row_scales, column_scales, *, dtypes: tuple, whole: bool = True,
                   epilogue: Callable | None = None, sides: tuple = (), out_forms: tuple | None = None,
                   gather: jax.Array | None = None, first: jax.Array | None = None,
                   precision: PrecisionLike = jax.lax.Precision.DEFAULT) -> tuple[jax.Array, ...]:
    """The blockwise FP8 product's outputs (`blockwise_fp8_product`'s, `blockwise_fp8_finished`'s), each a
    tuple's: Rime's step-scaled grouped GEMM where its selector names it, else XLA's, under `precision`
    where it declares another arithmetic than the codes' (`packed_declared`)."""
    declared = packed_declared(precision, dtypes[0])
    # Its outputs' forms, refused as every route's where no several outputs state them (`forms_of`).
    out_forms = quantized.forms_of(out_forms, dtypes) or None
    axes = (hook_sides.LAUNCH_AXES['epilogue'],) * len(sides)
    shape = ((lhs if gather is None else gather).shape[0], kernel.shape[1])
    formed = _scaled_program(epilogue, _abstract(*sides), axes, dtypes, out_forms, shape)
    per = kernel.shape[1] // column_scales.shape[-1]

    def launched(program, read):
        def launch(lhs, kernel, sizes, row_scales, column_scales, gather, first, *sides):
            from dew._rime import composites as rime

            # Rime reads 128×128 weight block scales directly (`input_tiled_scales = true`) when the last
            # axis holds `ceil(N / 128) != N`; only repeat for non-128 block widths or single-column N.
            columns = (column_scales if per == 1 or (per == 128 and kernel.shape[1] > 1)
                       else jnp.repeat(column_scales, per, axis=-1))
            table = () if gather is None else (gather.astype(jnp.int32),)
            made = rime.grouped_gmm(lhs, kernel, group_offsets(sizes), row_scales.astype(jnp.float32),
                                    columns.astype(jnp.float32), *table, *read(sides), first=first,
                                    gather_mode='gathered_rows' if table else 'none',
                                    scale_mode='step_scales_1x128', hook=program,
                                    output_dtype=_scaled_stored(program, epilogue, dtypes))
            return _scaled_outputs(made, sides, epilogue, program, dtypes, out_forms)

        return launch

    def portable(lhs, kernel, sizes, row_scales, column_scales, gather, first, *sides):
        if gather is not None:
            lhs, row_scales = lhs[gather], row_scales[:, gather]
        if first is not None:
            kernel, column_scales = (jax.lax.dynamic_slice_in_dim(each, first, sizes.shape[0])
                                     for each in (kernel, column_scales))
        if declared is not None:
            # Another declared arithmetic: the operands' values, each code times its scale, multiplied under
            # it, as the declared product of them is (the codes' products, unscaled, are not its operands).
            wide = jnp.float32
            rows = lhs.astype(wide) * jnp.repeat(row_scales.T.astype(wide), SCALE_DEPTH, axis=-1)
            scales = jnp.repeat(jnp.repeat(column_scales.astype(wide), SCALE_DEPTH, axis=-2), per, axis=-1)
            matrices = jnp.swapaxes(kernel, 1, 2).astype(wide) * scales
            summed = xla_products.xla_ragged_dot(rows, matrices, sizes, precision=precision,
                                                 preferred_element_type=jnp.float32)
            return _finished(summed, sides, epilogue, dtypes, out_forms)
        # Each product of two FP8 values is exact in bfloat16's range and in fp32.
        matrices = jnp.swapaxes(kernel, 1, 2).astype(jnp.bfloat16)
        summed = xla_products.step_scaled(lhs.astype(jnp.bfloat16), matrices, sizes, row_scales,
                                          column_scales, precision=jax.lax.Precision.DEFAULT)
        return _finished(summed, sides, epilogue, dtypes, out_forms)

    operands = (lhs, kernel, group_sizes, row_scales, column_scales, gather, first, *sides)
    route, ran = _scaled_route(BLOCKWISE_FP8, launched, formed, _abstract(*operands), whole=whole,
                               declared=declared)
    return _scaled_run(route, launched(*ran), portable, *operands)


def _finished(summed: jax.Array, sides: tuple, epilogue: Callable | None, dtypes: tuple,
              out_forms: tuple | None) -> tuple[jax.Array, ...]:
    """A scaled product's fp32 sums in XLA through its `epilogue` (none: the sums), each output in its dtype
    and form (`quantized.stored`): Rime's launch's epilogue's outputs, the same function of its sums
    (`blockwise_fp8_finished`'s, `nvfp4_block_finished`'s)."""

    outputs = summed if epilogue is None else epilogue(summed, *sides)
    return quantized.stored_all(as_tuple(outputs), out_forms, dtypes=dtypes)


def blockwise_fp8_kernel_gradient(lhs_t: jax.Array, rhs_t: jax.Array, group_blocks: jax.Array,
                                  row_scales: jax.Array, column_scales: jax.Array, *, out_dtype) -> jax.Array:
    """Each group's rows of `lhs_t` (FP8 codes, `[depth, rows]`, the rows contiguous) times its rows of
    `rhs_t` (FP8 codes, `[width, rows]`), contracted over the rows: `[groups, depth, width]` in `out_dtype`,
    each 128-row block's partial, summed exactly in fp32, times its depth rows' scales (`row_scales`,
    `[rows / 128, depth]`) and its columns' (`column_scales`, `[rows / 128, width]`) before it is added to
    its group's sum: a blockwise FP8 recipe's kernel gradient (DeepSeek-V3's, row 4518). Group `g` holds
    `group_blocks[g]` whole 128-row blocks, in order (a recipe pads each group's rows to them, DeepGEMM's
    contiguous layout), so no block straddles groups. Its selector (`BLOCKWISE_FP8`) runs Rime's step-scaled
    kernel gradient (`rime.grouped_tgmm`'s `step_scales_1x128`) wherever their planner takes it, else
    XLA's."""
    stored = jnp.dtype(out_dtype)

    def launch(lhs_t, rhs_t, group_blocks, row_scales, column_scales):
        from dew._rime import composites as rime

        # Rime's kernel gradient reads its operands' rows first, the cotangent's then the tokens'.
        return rime.grouped_tgmm(lhs_t.T, rhs_t.T, group_offsets(group_blocks * SCALE_DEPTH),
                                 row_scales.astype(jnp.float32), column_scales.astype(jnp.float32),
                                 scale_mode='step_scales_1x128', output_dtype=stored)

    def portable(*operands):
        return _blocks_summed(*operands).astype(stored)

    operands = (lhs_t, rhs_t, group_blocks, row_scales, column_scales)
    case = ScaledCase(_rime_declined(launch, *_abstract(*operands)))
    return _scaled_run(selection.select(BLOCKWISE_FP8, case), launch, portable, *operands)


def _blocks_summed(lhs_t, rhs_t, group_blocks, row_scales, column_scales) -> jax.Array:
    """`blockwise_fp8_kernel_gradient`'s portable arm: each 128-row block's scaled partial as the blockwise
    product's portable arm forms one (`xla_products.step_scaled`: the block's FP8 values' products,
    exact in bfloat16, summed into fp32 by the ragged dot XLA folds into no FP8 GEMM, then its depth rows'
    and columns' scales), added in order into its group's fp32 sum."""
    groups, total_blocks = group_blocks.shape[0], row_scales.shape[0]
    owner = jnp.repeat(jnp.arange(groups), group_blocks, total_repeat_length=total_blocks)

    def run(local_operands: tuple[jax.Array, ...]) -> jax.Array:
        local_lhs, local_rhs, local_owner, local_rows, local_cols = local_operands
        depth, width, blocks = local_lhs.shape[0], local_rhs.shape[0], local_rows.shape[0]
        every_row = jnp.asarray([depth], jnp.int32)
        if groups == 1 and blocks == 1:
            return xla_products.step_scaled(local_lhs, local_rhs.T[None], every_row, local_rows[0][None],
                                            local_cols[0][None, None])[None]
        placed = xla_products.ragged_placement((None, (local_lhs, 0), (local_rhs, 0)), local_owner)
        zeros = placed_zeros((groups, depth, width), jnp.float32, placed, local_lhs, local_rhs)

        def block(index, total):
            rows = jax.lax.dynamic_slice_in_dim(local_lhs, index * SCALE_DEPTH, SCALE_DEPTH, axis=1)
            columns = jax.lax.dynamic_slice_in_dim(local_rhs, index * SCALE_DEPTH, SCALE_DEPTH, axis=1)
            scaled = xla_products.step_scaled(rows, columns.T[None], every_row, local_rows[index][None],
                                              local_cols[index][None, None])
            return total.at[local_owner[index]].add(scaled)

        return jax.lax.fori_loop(0, blocks, block, zeros)

    return xla_products.explicit_block_sum(
        (lhs_t, rhs_t, owner, row_scales, column_scales),
        (1, 1, 0, 0, 0),
        ((lhs_t, 0), (rhs_t, 0)),
        total_blocks,
        run,
    )


MXFP8 = _scaled_op(generation.Choice.MXFP8, "an MX product")
"""An MX product's selector (`mxfp8_product`, `ScaledPlan`, `_scaled_op`): Rime's GEMMs scaling each block in
the instruction (`block_scaled_mxfp8`: Blackwell's block-scaled tensor cores) wherever their planner takes the
launch; else the decoded operands' product in XLA."""

BLOCKWISE_MX = _scaled_op(generation.Choice.BLOCKWISE_FP8, "a blockwise FP8 product's MX form",
                          kind='handoff')
"""The blockwise FP8 recipe's products on Blackwell's block-scaled tensor cores (`projections.as_mx`: each
power-of-two block scale its 32-deep blocks' E8M0), its choice and routes the recipe's own (`BLOCKWISE_FP8`):
named or pinned as the recipe is, the step-scaled product's selector deciding wherever Rime takes no MX
launch, a call naming Rime there too (Hopper's, whose warpgroup MMA takes no block scales: a handoff)."""


def mxfp8_product(lhs: MxFp8, matrices: MxFp8, group_blocks: jax.Array, *, out_dtype,
                  gather: jax.Array | None = None, decoded=jnp.float32) -> jax.Array:
    """Each group's rows of `lhs` (`[rows, depth]`) times its matrix of `matrices` (`[groups, width, depth]`,
    K-major), both MXFP8 (`MxFp8`): each value its code times its 32 depths' scale, every product exact in
    fp32, summed in fp32 and rounded once to `out_dtype` (row 4519). Group `g` holds `group_blocks[g]` whole
    128-row blocks, in order (the block scales' tiles), the rows past them zero. Its selector (`MXFP8`) runs
    Rime's block-scaled grouped GEMM wherever their planner takes it, else the decoded operands' product in
    XLA. `gather`, int32 `[rows]`, makes the rows `lhs`'s rows at its entries (`gemm`'s `gather`, a mixture
    of experts' tokens): their codes and scales read where they lie, by the same table (`ScaledPlan`).
    `decoded`, the dtype XLA's arm decodes the values in: bfloat16 where the codes were quantized from 16-bit
    values, each exact in it (`projections.mxfp8_projection`'s), float32 for any other operand (a least
    scale's subnormal codes lie below bfloat16's least subnormal)."""
    # Rounded where the sums are: the launch stores `out_dtype`, no fp32 product written and read again.
    plan = scaled_plan(lhs, matrices, group_blocks, gather=gather, dtypes=(out_dtype,), decoded=decoded)
    (out,) = plan()
    return out


def block_scaled_gradient(lhs, rhs, group_blocks: jax.Array, op: selection.Op, *, decoded=jnp.bfloat16,
                          out_dtype=jnp.float32, epilogue: Hook = NO_HOOK) -> jax.Array:
    """Contract transposed MXFP8 or NVFP4 operands over each group's 128-row blocks. Return
    `[groups, depth, width]`, summed in fp32 and stored in `out_dtype` after `epilogue`. Where Rime's
    block-scaled kernel gradient does not run, `gemm_t` contracts the operands in `decoded`."""
    return gradient_plan(lhs, rhs, group_blocks, op, out_dtype, epilogue, decoded)()


def _scale_mode(codes) -> str:
    """Rime's scale mode of a block-scaled operand's `codes`: NVFP4's sixteen-deep E4M3 scales, else MX's."""
    return 'block_scaled_nvfp4' if block_format(codes.dtype) == NVFP4_BLOCKS else 'block_scaled_mxfp8'


def gradient_plan(lhs, rhs, group_blocks, op, out_dtype, epilogue: Hook = NO_HOOK, decoded=jnp.bfloat16, *,
                  banks: int = 1) -> ScaledPlan:
    """Select and bind a gradient from the same code and scale layouts, hook and side operands: Rime's
    block-scaled kernel gradient (`rime.grouped_tgmm`, its operands transposed, their blocks along the rows
    it contracts) where `op` names Rime, its epilogue in the launch where Rime's element programs say it,
    else on its fp32 sums in XLA; else the decoded operands' `gemm_t`. `banks` matrices side by side, each
    its own output."""
    sides, axes = hook_sides.gradient_sides(epilogue.sides)
    stored = jnp.dtype(out_dtype)
    mode = _scale_mode(lhs.codes)
    shape = (lhs.codes.shape[0], rhs.codes.shape[0])
    formed = ((*NO_PROGRAM, None) if epilogue.fn is None else _scaled_program(
        epilogue.fn, _abstract(*sides), axes, (stored,), None, shape, group_tiles=True))

    def finished(summed, values, *, in_kernel: bool):
        out = (summed if epilogue.fn is None or in_kernel else hook_sides.gradient_epilogue(
            epilogue.fn, summed, values, axes).astype(stored))
        return out if banks == 1 else tuple(jnp.split(out, banks, axis=-1))

    def launched(lhs, rhs, prog, read_sides):
        def launch(lhs_codes, lhs_scales, rhs_codes, rhs_scales, group_blocks, *values):
            from dew._rime import composites as rime

            summed = rime.grouped_tgmm(lhs_codes, rhs_codes, group_offsets(group_blocks * SCALE_DEPTH),
                                       *_laid_alike(lhs, lhs_scales, rhs, rhs_scales), *read_sides(values),
                                       scale_mode=mode, hook=prog,
                                       output_dtype=_scaled_stored(prog, epilogue.fn, (stored,)))
            return finished(summed, values, in_kernel=prog is not None)

        return launch

    def portable(lhs, rhs):
        summed_dtype = _scaled_stored(None, epilogue.fn, (stored,))

        def decoded_product(lhs_codes, lhs_scales, rhs_codes, rhs_scales, group_blocks, *values):
            pairs = ((lhs, lhs_codes, lhs_scales), (rhs, rhs_codes, rhs_scales))
            rows, columns = (dataclasses.replace(each, codes=codes, scales=scales).decoded(decoded).T
                             for each, codes, scales in pairs)
            sizes = (group_blocks * SCALE_DEPTH).astype(jnp.int32)
            return finished(gemm_t(rows, columns, sizes, out_dtype=summed_dtype, derived=True), values,
                            in_kernel=False)

        # Either route's decoded product a protected span the algebra pass keeps whole (`ScaledPlan`'s).
        return marked(Protected(), decoded_product)

    abstract = (*_abstract(lhs.codes, lhs.scales, rhs.codes, rhs.scales, group_blocks), *_abstract(*sides))
    route, ran = _scaled_route(op, functools.partial(launched, lhs, rhs), formed, abstract,
                               choose=selection.decided)

    def run(lhs, rhs, group_blocks, *values):
        operands = (lhs.codes, lhs.scales, rhs.codes, rhs.scales, group_blocks, *values)
        return _scaled_run(generation.published(route), launched(lhs, rhs, *ran), portable(lhs, rhs),
                           *operands)

    return ScaledPlan(route, (lhs, rhs, group_blocks, *sides), run)


def _laid_alike(lhs, lhs_scales, rhs, rhs_scales) -> tuple:
    """Two block-scaled operands' scales as Rime's block-scaled launch reads them, alike: in their tiles (the
    tcgen05 layout Rime takes rank-4 scales as), an operand's in rows laid in them (`formats.scales_in_tiles`)
    where its devices hold whole tiles of them (`formats.tiled_on_devices`), so only scales stored in rows (a
    product's epilogue's) are laid out; else both in rows (`formats.scales_in_rows`), which it reads as
    well."""
    pairs = ((lhs, lhs_scales), (rhs, rhs_scales))
    if all(operand.tiled or formats.tiled_on_devices(scales) for operand, scales in pairs):
        return tuple(scales if operand.tiled else formats.scales_in_tiles(scales)
                     for operand, scales in pairs)
    return tuple(formats.scales_in_rows(scales, formats.scale_extents(operand)) if operand.tiled else scales
                 for operand, scales in pairs)


class ScaledPlan(NamedTuple):
    """The selected product or gradient owns every concrete operand. Only abstract slots
    take execution arguments, in order, including any deferred epilogue sides."""

    route: generation.Route
    operands: tuple
    run: Callable

    @property
    def tiled(self) -> bool:
        """Whether the plan's launch is Rime's, which reads its operands' block scales in their tiles where
        they lie so (`_laid_alike`): its quantizations lay them so as they form them (`formats.laid`)."""
        return _rime_scaled(self.route)

    def __call__(self, *values):
        inputs = list(self.operands)
        slots = (i for i, v in enumerate(inputs) if isinstance(v, (formats.Laid, jax.ShapeDtypeStruct)))
        for i, value in zip(slots, values, strict=True):
            inputs[i] = value
        return self.run(*inputs)


def _scaled_epilogue_setup(
    rows: tuple[int, ...], *, tensor_scaled: bool, native_scales: bool, epilogue: Hook | None,
    scalars: tuple, weight_factors: Side | None,
) -> tuple[Callable | None, tuple, tuple, tuple]:
    """Resolve the epilogue hook, tile operands, side specs, and axes for `scaled_plan`."""
    if native_scales:
        return None, (), (), ()
    if tensor_scaled:
        row = Side(jax.ShapeDtypeStruct(rows, jnp.float32), ("rows",))
        factors = (row, weight_factors or row, *(row for _ in scalars))
        scale_axes = tuple(hook_sides.LAUNCH_AXES['epilogue'].index(side.axes[0]) for side in factors)
        finish, tiles, axes = quantized.nvfp4_finish(SUMMED if epilogue is None else epilogue, scale_axes)
        sides = tiles + tuple(side.value for side in factors)
        if weight_factors is not None:
            tiles += (weight_factors.value,)
        return finish, tiles, sides, axes
    finish, tiles = (None, ()) if epilogue is None else hook_sides.finished(epilogue)
    return finish, tiles, tiles, (hook_sides.LAUNCH_AXES['epilogue'],) * len(tiles)


def _scaled_epilogue_operands(
    lhs, matrices, sides: tuple, rows: tuple[int, ...], *, tensor_scaled: bool, native_scales: bool,
    scalars: tuple, weight_factors: Side | None,
) -> tuple[tuple, tuple]:
    """Split tensor scale operands into native `F32[1]` device scales or broadcast hook sides."""
    if native_scales:
        return (bits.nvfp4_given_scale(lhs.scale).reshape(1),
                bits.nvfp4_given_scale(matrices.scale).reshape(1)), sides
    if not tensor_scaled:
        return (), sides

    def row_scale(scale):
        return jnp.broadcast_to(bits.nvfp4_given_scale(scale), rows)

    if weight_factors is None:
        weight = row_scale(matrices.scale)
    else:
        weight = sides[-1] * bits.nvfp4_given_scale(matrices.scale)
        sides = sides[:-1]
    return (), (*sides, row_scale(lhs.scale), weight, *map(row_scale, scalars))


def scaled_plan(lhs, matrices, group_blocks, *, dtypes: tuple, mx_op: selection.Op = MXFP8,
                epilogue: Hook | None = None, scalars: tuple = (), forms: tuple | None = None,
                gather=None, decoded=None, weight_factors: Side | None = None,
                dense: bool = False) -> ScaledPlan:
    """Bind concrete or abstract (`Laid`) codes and scales: Rime's block-scaled dense (`rime.gemm`) or
    grouped (`rime.grouped_gmm`) GEMM where its selector names Rime, its rows gathered by `gather`'s table
    (codes and scales alike), plain NVFP4 tensor scales passed natively (`has_a_tensor_scale` /
    `has_b_tensor_scale`) in fast mode, its epilogue in its launch where Rime's programs say it
    (`_scaled_program`), else on its fp32 sums in XLA; else the decoded operands' product in XLA. A joined
    NVFP4 bank supplies its members' individual tensor scales as a column side. The selected route is
    published only when used."""
    tables = () if gather is None else (gather_rows(gather),)
    dtypes = tuple(map(jnp.dtype, dtypes))
    tensor_scaled = block_format(lhs.codes.dtype) == NVFP4_BLOCKS
    op = NVFP4_BLOCK_OP if tensor_scaled else mx_op
    if decoded is None:
        decoded = jnp.float32 if op is MXFP8 else jnp.bfloat16
    rows = tables[0].shape if tables else lhs.codes.shape[:1]
    out_forms = quantized.forms_of(forms, dtypes) or None
    use_dense = dense and not tables and matrices.codes.shape[0] == 1
    native_scales = (tensor_scaled and (epilogue is None or epilogue is SUMMED) and not scalars
                     and out_forms is None and len(dtypes) == 1 and weight_factors is None
                     and not generation.numerics().accurate)
    finish, tiles, sides, axes = _scaled_epilogue_setup(
        rows, tensor_scaled=tensor_scaled, native_scales=native_scales, epilogue=epilogue,
        scalars=scalars, weight_factors=weight_factors)
    shape = (rows[0], matrices.codes.shape[-2])
    formed = _scaled_program(finish, _abstract(*sides), axes, dtypes, out_forms, shape)
    mode = _scale_mode(lhs.codes)
    ep_scale_count = 2 if native_scales else 0

    def launched(lhs, matrices, program, read):
        def launch(lhs_codes, lhs_scales, mat_codes, mat_scales, group_blocks, *rest):
            from dew._rime import composites as rime

            gather_arg = rest[:len(tables)]
            ep_scale_args = rest[len(tables):len(tables) + ep_scale_count]
            side_args = rest[len(tables) + ep_scale_count:]
            lhs_sc, mat_sc = _laid_alike(lhs, lhs_scales, matrices, mat_scales)
            stated: dict = {'scale_mode': mode, 'output_dtype': _scaled_stored(program, finish, dtypes),
                            'has_a_tensor_scale': native_scales, 'has_b_tensor_scale': native_scales,
                            'hook': program}
            made = (rime.gemm(lhs_codes, mat_codes[0], lhs_sc, mat_sc[0], *ep_scale_args, *read(side_args),
                              **stated) if use_dense else rime.grouped_gmm(
                lhs_codes, mat_codes, group_offsets(group_blocks * SCALE_DEPTH), lhs_sc, mat_sc, *gather_arg,
                *ep_scale_args, *read(side_args), gather_mode='gathered_rows' if gather_arg else 'none',
                **stated))
            return _scaled_outputs(made, side_args, finish, program, dtypes, out_forms)

        return launch

    def portable(lhs, matrices):
        def decoded_product(lhs_codes, lhs_scales, mat_codes, mat_scales, group_blocks, *rest):
            from dew.nn.kernels import launches

            gather_arg = rest[:len(tables)]
            ep_scale_args = rest[len(tables):len(tables) + ep_scale_count]
            side_args = rest[len(tables) + ep_scale_count:]
            sizes = (group_blocks * SCALE_DEPTH).astype(jnp.int32)
            lhs_val = dataclasses.replace(lhs, codes=lhs_codes, scales=lhs_scales).decoded(decoded)
            mat_val = launches.tied(dataclasses.replace(matrices, codes=mat_codes, scales=mat_scales),
                                    lhs_codes).decoded(decoded)
            values = lhs_val if not gather_arg else lhs_val[gather_arg[0]]
            summed = xla_products.xla_ragged_dot(values, mat_val, sizes, precision=jax.lax.Precision.DEFAULT,
                                                 preferred_element_type=jnp.float32, transposed=True)
            if native_scales:
                a_ts, b_ts = ep_scale_args
                summed = summed * (a_ts[0] * b_ts[0])
            return _finished(summed, side_args, finish, dtypes, out_forms)

        # Protect the decoded dot so fusion cannot reroute it to the declined launch.
        return marked(Protected(), decoded_product)

    ep_scale_abs = (jax.ShapeDtypeStruct((1,), jnp.float32),) * ep_scale_count
    abstract = _abstract(lhs.codes, lhs.scales, matrices.codes, matrices.scales, group_blocks, *tables,
                         *ep_scale_abs, *sides)
    route, ran = _scaled_route(op, functools.partial(launched, lhs, matrices), formed, abstract,
                               choose=selection.decided)

    def run(lhs, matrices, group_blocks, *sides):
        ep_scales, hook_side_args = _scaled_epilogue_operands(
            lhs, matrices, sides, rows, tensor_scaled=tensor_scaled, native_scales=native_scales,
            scalars=scalars, weight_factors=weight_factors)
        operands = (lhs.codes, lhs.scales, matrices.codes, matrices.scales, group_blocks, *tables,
                    *ep_scales, *hook_side_args)
        return _scaled_run(generation.published(route), launched(lhs, matrices, *ran),
                           portable(lhs, matrices), *operands)

    return ScaledPlan(route, (lhs, matrices, group_blocks, *tiles), run)


NVFP4_BLOCK_OP = _scaled_op(generation.Choice.NVFP4_BLOCK, "an NVFP4 product")
"""An NVFP4 block product's selector (`nvfp4_block_product`, `_scaled_op`), as `MXFP8`'s
(`block_scaled_nvfp4`)."""


def nvfp4_block_product(lhs: NvFp4Block, matrices: NvFp4Block, group_blocks: jax.Array, *, out_dtype,
                        gather: jax.Array | None = None) -> jax.Array:
    """Each group's rows of `lhs` (`[rows, depth]`) times its matrix of `matrices` (`[groups, width,
    depth]`, K-major), both NVFP4 (`NvFp4Block`): each code times its sixteen depths' scale, every product
    exact in fp32, summed in fp32, times both tensor scales, rounded once to `out_dtype`. Group `g` holds
    `group_blocks[g]` whole 128-row blocks, in order (the block scales' tiles). Its selector
    (`NVFP4_BLOCK_OP`) runs Rime's block-scaled grouped GEMM (`kind::mxf4nvf4`) wherever their planner takes
    it, its tensor scales applied and its output rounded in the launch's program (`nvfp4_block_finished`),
    so no fp32 sums are stored and read back; else the decoded operands' product in XLA; `gather` as
    `mxfp8_product`'s."""
    (product,) = nvfp4_block_finished(lhs, matrices, group_blocks, epilogue=SUMMED, out_dtypes=(out_dtype,),
                                      gather=gather)
    return product


SUMMED = Hook(ColumnLocal(jnp.asarray, rows_local=True))


def nvfp4_block_finished(lhs: NvFp4Block, matrices: NvFp4Block, group_blocks: jax.Array, *,
                         epilogue: Hook, out_dtypes: tuple, epilogue_scalars: tuple = (),
                         out_forms: tuple | None = None,
                         gather: jax.Array | None = None) -> tuple[jax.Array, ...]:
    """`nvfp4_block_product`'s fp32 sums times both tensor scales (`twice_scaled`) through `epilogue`, its
    several outputs in `out_dtypes`: Rime's launch's program where it says them, its sums scaled there
    before any function of them, else XLA's the same function of its sums (a next product's rows quantized
    from them, `quantized.QuantizedRows`, row 12721), each stored as `out_forms` states (`Hooks.out_forms`:
    an output broadcast across each block's columns stored one value a row a block, transposed). The
    epilogue's side operands, its side tiles (`[rows, columns]` each, `sides.finished`), it takes after the
    sums; `epilogue_scalars`, fp32 scalars after them (a delayed recipe's next tensor scale, refused unless
    one scalar as every tensor scale is, `bits.nvfp4_given_scale`), each a vector of its value over the
    rows. `gather`, `mxfp8_product`'s. Each NVFP4 value (a code's
    at most two significant bits times its E4M3 scale, 2^-10 to 2688) is exact in bfloat16, its decoded
    product's dtype in XLA."""
    plan = scaled_plan(lhs, matrices, group_blocks, dtypes=out_dtypes, gather=gather, epilogue=epilogue,
                       forms=out_forms, scalars=epilogue_scalars)
    return plan()


def _local_rime_row_programs(split, lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes,
                             epilogue, epilogue_arrays, epilogue_axes, dtypes, first, *, several: bool,
                             transpose_rhs: bool, precision: PrecisionLike, dense: bool, summed_as: tuple,
                             stages: tuple[generation.Choice, ...], derived: bool, paired=None,
                             selected: generation.Route | None = None):
    """Whether Rime's GEMMs take a single device's row-sharded slice of a product."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.projections import device_rows as rows_held

    rows = rows_held(lhs, split).shape[0]

    def device_share(value, axes=None):
        if value is None:
            return None
        shape = tuple(rows if axis == 'rows' else extent
                      for axis, extent in zip(axes or (None,) * value.ndim, value.shape, strict=True))
        return jax.ShapeDtypeStruct(shape, value.dtype)

    sizes = jax.ShapeDtypeStruct((1 if dense else group_sizes.shape[0],), jnp.int32)
    call, product = _gemm_call(
        device_share(lhs, ('rows', None)), device_share(rhs), sizes, prologue,
        tuple(map(device_share, prologue_arrays, prologue_axes)), prologue_axes, epilogue,
        tuple(map(device_share, epilogue_arrays, epilogue_axes)), epilogue_axes, dtypes, several=several,
        transpose_rhs=transpose_rhs, interpret=False, precision=precision, dense=dense,
        paired=device_share(paired), first=device_share(first), gather=None, scatter=None,
        summed_as=summed_as)
    case = grouped_matmul.grouped_case(*call, product=product, whole=True, stages=stages, derived=derived)
    return grouped_matmul.row_programs(case, lhs.shape[0], selected=selected)


@combined.through
def _gemm(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
          epilogue_axes, dtypes, *, several: bool, transpose_rhs: bool, interpret_on_cpu: bool,
          precision: PrecisionLike, dense: bool = False, paired: jax.Array | None = None,
          first: jax.Array | None = None, gather: jax.Array | None = None, scatter: jax.Array | None = None,
          summed_as: tuple = (), beside: tuple = (), selected: generation.Route | None = None,
          stages: tuple[generation.Choice, ...] = (), derived: bool = False, bound=None,
          unreduced: frozenset[str] = frozenset()):
    """`gemm`'s value, on grouped operands; `summed_as`, the outputs of the product whose accumulator it
    recomputes (a reverse pass's, at fp32), whose sums it repeats (`product.promoted`: an fp32 output's exact
    sums, a 16-bit one's not); `first`, a stacked `rhs`'s matrix its first group reads (`_grouped`); `gather`,
    the rows of `lhs` its rows are, and `scatter`, the outputs' rows they land at (`gemm`'s); `beside`,
    matrices side by side with `rhs`, an output each (`gemm`'s); `selected`, the route a caller's selection of
    the call found (`joined.side_by_side`'s), run and reported as it is (`grouped_matmul.launched`'s);
    `derived`, whether a reverse pass asks for it (an input gradient's dispatch, `GroupedCase.derived`)."""
    from dew.nn.kernels import grouped_matmul

    held = _held(group_sizes)

    def kernel(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
               beside, *, interpret):
        group_sizes = held(group_sizes)
        whole = launched_whole(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                               scatter, beside)
        if not whole and gather is None and scatter is None and not beside:
            mapped = on_device_rows(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first)
            if mapped is not None:
                return mapped
        call, product = _gemm_call(
            lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
            epilogue_axes, dtypes, several=several, transpose_rhs=transpose_rhs, interpret=interpret,
            precision=precision, dense=dense, paired=paired, first=first, gather=gather, scatter=scatter,
            summed_as=summed_as, beside=beside)
        # A paired call, or matrices side by side, its products apart, each through the launch that takes it
        # (`_apart`); a call Rime's GEMMs take their launch; every other XLA's program.
        launch = grouped_matmul.launched(*call, product=product, whole=whole, selected=selected,
                                         stages=stages, derived=derived, bound=bound)
        if launch is grouped_matmul.APART:
            return _apart(lhs, (rhs, *(() if paired is None else (paired,)), *beside), group_sizes,
                          prologue, prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
                          epilogue_axes, dtypes, several=several, summed_as=summed_as or dtypes,
                          transpose_rhs=transpose_rhs, interpret_on_cpu=interpret_on_cpu,
                          precision=precision, dense=dense, first=first, gather=gather, scatter=scatter,
                          derived=derived)
        if not callable(launch):
            direct = not interpret and not targets.tpu(generation.gpu_target())
            return portable(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                            scatter, beside, direct_bf16=direct)
        return launch()

    def on_device_rows(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first):
        # A call a mesh splits by its rows alone (`gemm_route.device_rows`), each device's rows its own call
        # where Rime's GEMMs take that call: no exchange of a matrix every device holds, where the whole
        # call, split, ran XLA's program (row 19864). Elsewhere None, the call as it is.
        from dew.nn.kernels.gemm_route import device_rows
        from dew.nn.kernels.projections import rows_split

        split = rows_split(lhs)
        if split is None:
            return None
        programs = _local_rime_row_programs(
            split, lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue,
            epilogue_arrays, epilogue_axes, dtypes, first, several=several, transpose_rhs=transpose_rhs,
            precision=precision, dense=dense, summed_as=summed_as, stages=stages, derived=derived,
            paired=paired, selected=selected)
        if programs is None:
            return None
        count = len(prologue_arrays)
        # A quantized epilogue storing transposed rows splits those outputs along their second axis.
        forms = quantized.forms_of(stated_forms(epilogue), dtypes)
        out_specs = None
        if forms and any(form is not None and form.transposed for form in forms):
            transposed = jax.sharding.PartitionSpec(None, split[0] if len(split) else None)
            specs = tuple(transposed if form is not None and form.transposed else split for form in forms)
            out_specs = specs if several else specs[0]

        def local(lhs, rhs, sizes, *rest):
            return _gemm(lhs, rhs, sizes, prologue, rest[:count], prologue_axes, epilogue,
                         rest[count:count + len(epilogue_arrays)], epilogue_axes, dtypes, several=several,
                         transpose_rhs=transpose_rhs, interpret_on_cpu=interpret_on_cpu, precision=precision,
                         dense=dense, paired=rest[-2], first=rest[-1], summed_as=summed_as,
                         selected=selected, stages=stages, derived=derived, bound=programs,
                         unreduced=unreduced)

        return device_rows(local, lhs, rhs, group_sizes, (*prologue_arrays, *epilogue_arrays),
                           (*prologue_axes, *epilogue_axes), dense=dense, extra=(paired, first),
                           out_specs=out_specs)

    def portable(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                 beside, *, direct_bf16: bool = False):
        config = XlaConfig(transpose_rhs, precision, dense=dense, direct_bf16=direct_bf16,
                           unreduced=unreduced)
        operand = lhs if gather is None else rows_taken(lhs, gather_rows(gather))
        return xla_mainloop(config, operand, rhs, group_sizes,
                            prologue, prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
                            epilogue_axes, dtypes, several, paired=paired, first=first, beside=beside,
                            scatter=scatter)

    from ._gemm import batched

    def run_folded(lf, ri, s, pa, ea, *, dense, prologue=prologue, prologue_axes=prologue_axes,
                   epilogue=epilogue, epilogue_axes=epilogue_axes, paired=None):
        return _gemm(
            lf, ri, s, prologue, pa, prologue_axes, epilogue, ea, epilogue_axes, dtypes, several=several,
            transpose_rhs=transpose_rhs, interpret_on_cpu=interpret_on_cpu, precision=precision,
            dense=dense, paired=paired, summed_as=summed_as, selected=selected, stages=stages,
            derived=derived, unreduced=unreduced)

    scoped_kernel = one_call(kernel)
    native_batched = functools.partial(
        _native_batched_gemm, dtypes=dtypes, several=several, transpose_rhs=transpose_rhs,
        interpret_on_cpu=interpret_on_cpu, precision=precision, summed_as=summed_as)
    with grouped_matmul.route_scope(selected):
        call = batched.batched_gemm(
            lambda *a: xla_products.dispatched(scoped_kernel, portable, interpret_on_cpu, *a),
            run_folded, portable, dense=dense, hooks=(prologue, prologue_axes, epilogue, epilogue_axes),
            named=selected is not None, required=bool(grouped_matmul.required(stages)),
            native_batched=native_batched,
            out_forms=quantized.forms_of(stated_forms(epilogue), dtypes) or None)
        return call(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                    beside)


def _native_batched_gemm(lhs_3d, rhs_3d, *, dtypes, several: bool, transpose_rhs: bool,
                         interpret_on_cpu: bool, precision: PrecisionLike, summed_as: tuple):
    """Run native `rime.batched_gemm` for vmapped plain `[B, M, K] @ [B, N, K]^T` products."""
    if several or xla_products.interpreted(interpret_on_cpu):
        return None
    from dew.nn.kernels import grouped_matmul

    rhs_cast = rhs_3d.astype(lhs_3d.dtype)
    whole = launched_whole(lhs_3d, rhs_cast)
    product = declared(lhs_3d.dtype, precision, outputs=summed_as or dtypes,
                       operands=(lhs_3d.dtype, rhs_3d.dtype))
    launch = grouped_matmul.batched_launched(
        lhs_3d, rhs_cast, out_dtype=dtypes[0], trans_rhs=transpose_rhs,
        product=product, whole=whole, interpret=False)
    return None if launch is None else launch(lhs_3d, rhs_cast)


def _gemm_call(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
               epilogue_axes, dtypes, *, several: bool, transpose_rhs: bool, interpret: bool,
               precision: jax.lax.PrecisionLike, dense: bool, paired, first, gather, scatter,
               summed_as: tuple, beside: tuple = ()):
    """`_gemm`'s grouped call of its operands (`grouped_matmul.gmm_call`'s launches, arguments and options)
    and the product it declares: one construction for the launch it runs and for a reverse pass's question
    of which launch a call would run (`_keeps_launch`), its operands arrays or, a question's, abstract
    (`jax.ShapeDtypeStruct`, `gemm_route.side_by_side`'s)."""
    from dew.nn.kernels import grouped_matmul

    prologue, *launched, parts = launch_parts(prologue, lhs, prologue_arrays, prologue_axes)
    before_sides, before_axes, before_broadcast = hook_sides.launchable(*launched)
    after_sides, after_axes, after_broadcast = hook_sides.launchable(epilogue_arrays, epilogue_axes)
    # Matrices side by side state one dtype, each one's output's (`gmm_call`'s `beside`); an epilogue stating
    # its outputs' forms (`hooks.Formed`: a wide product's narrowed gated product, a fused quantize's codes
    # and block scales), each stored so.
    stated = tuple(dtype.name for dtype in dtypes) if several and not beside else None
    hooks = Hooks(prologue, before_axes, epilogue, after_axes, stated, prologue_broadcast=before_broadcast,
                  epilogue_broadcast=after_broadcast, out_forms=stated_forms(epilogue) if stated else None,
                  ranges=parts)
    product = declared(lhs.dtype, precision, outputs=summed_as or dtypes, operands=(lhs.dtype, rhs.dtype))
    def cast(matrix):
        # A matrix in the rows' dtype, as the product multiplies it; an abstract one's statement.
        if isinstance(matrix, jax.ShapeDtypeStruct):
            return jax.ShapeDtypeStruct(matrix.shape, lhs.dtype)
        return matrix.astype(lhs.dtype)

    call = grouped_matmul.gmm_call(lhs, cast(rhs), group_sizes, before_sides, after_sides,
                                   None if paired is None else cast(paired), first, gather, scatter,
                                   tuple(map(cast, beside)), out_dtype=dtypes[0], trans_rhs=transpose_rhs,
                                   hooks=hooks,
                                   interpret=interpret, promoted=product.promoted, dense=dense)
    return call, product


def _worked(d_accs: tuple, narrow: tuple, compute) -> tuple[tuple, tuple]:
    """Dew: each accumulator's cotangent (`_cotangents`' `d_accs`) as the products read it, and the dtype it
    works in: `compute`'s where that holds it exactly (`narrow`: a cotangent no wider, passed through), else
    the floor of both (an fp64 cotangent of a complex64 product's complex128, its matrix's imaginary part
    kept), each product rounding once (None for an output no reverse pass reaches)."""
    works = tuple(None if d is None else compute if each else at_least_fp32(d.dtype, compute)
                  for d, each in zip(d_accs, narrow, strict=True))
    return tuple(None if d is None else d.astype(work) for d, work in zip(d_accs, works, strict=True)), works


def _cotangents(lhs, matrices: tuple, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue,
                epilogue_arrays, epilogue_axes, cotangents: tuple, dtypes: tuple, compute, gathered_rows,
                plain: dict, saved: dict | None = None, scatter=None) -> tuple[tuple, tuple, tuple]:
    """Each accumulator's cotangent (one a matrix of `matrices`: the product's, and its `paired`'s), the
    epilogue side operands' and whether each accumulator's passes an output's through in `compute`'s dtype
    (`epilogue_vjp.passes_cotangent`): the outputs' own without an epilogue (None for an output no reverse
    pass reaches), else through the VJP of the epilogue's outputs that have a cotangent, at the
    accumulators recomputed at their own width, where that VJP reads them (from `lhs`'s rows at `plain`'s
    `gather`, a gathered product's), or read from the forward's named output `saved` holds where the
    epilogue reads its accumulator through that output's rounding alone (`_rounded_accumulators`, a pair's
    alike). An output no reverse pass reaches is no part of the VJP, so an output formed for a product of
    its own (`gemm`'s `applied`) recomputes nothing."""
    count = len(matrices)
    if epilogue is None:
        d_accs = tuple(cotangents[:count])
        return d_accs, (), tuple(d is None or float_bits.dtype_lossless_in(d.dtype, compute) for d in d_accs)
    # An integer output (a quantizing epilogue's codes and scale bytes) carries no cotangent: its tangent
    # space is float0's, so its zeros join no VJP.
    reached = tuple(at for at, cotangent in enumerate(cotangents)
                    if cotangent is not None and jnp.issubdtype(dtypes[at], jnp.inexact))

    forms = stated_forms(epilogue) or (None,) * len(dtypes)

    def kept(*args):
        # Each output as its launch stores it (`quantized.stored`: a summed one's blocks' row sums), so a
        # cotangent of its stored shape pulls back through its store.
        outs = as_tuple(epilogue(*args))
        return tuple(quantized.stored(outs[at], forms[at]) for at in reached)

    row_source = lhs if gathered_rows is None else gathered_rows
    column_axis = -2 if plain['transpose_rhs'] else -1
    acc_shape = (row_source.shape[0], matrices[0].shape[column_axis])
    rows = functools.partial(hook_sides.rows, axes_of=epilogue_axes, group_sizes=group_sizes,
                             rows=acc_shape[0])
    sides = jax.eval_shape(rows, epilogue_arrays)
    # The accumulator the products sum in: fp32, an fp64 product's fp64 (`xla_mainloop`), which the
    # epilogue's derivative reads at that width (a row scale's gradient sums it times the cotangent), summed
    # as its own dtype sums (`product.promoted`), not as the forward's narrower outputs, whose rounding hid
    # the tensor cores' sums (row 5406: an A100's fp16 row-scaled product's scale gradient past XLA's error).
    # Varying over every manual axis its operands and routing tables vary over (`sharding.varying_like`, from
    # their types: the backward traces with no map's context): typed the same on every device, the VJP of
    # an epilogue adding a side each device reads its own of summed the devices' cotangents into it (the
    # add's broadcast transposed to a psum, row 10526), as the forward's is typed.
    operands = (lhs, *matrices, *jax.tree.leaves(prologue_arrays),
                *(table for table in (group_sizes, plain.get('gather'), scatter) if table is not None))

    # The VJP consumes the stored output's cotangent, including its explicit placement. Even
    # when it reads no primal sum, its stand-in must occupy the product's rows and columns.
    placement = xla_products.ragged_placement(((row_source, 0), (matrices[0], column_axis)), group_sizes)

    def zero() -> jax.Array:
        return varying_like(placed_zeros(acc_shape, at_least_fp32(compute), placement, *operands), *operands)

    acc = jax.eval_shape(zero)
    # The epilogue's VJP, traced once, its accumulators' reads and pass-through cotangents read from it.
    vjp = _epilogue_vjp(kept, count, acc, sides)
    backward = vjp[0].jaxpr
    if set(backward.invars[:count]).isdisjoint(read_by(backward.eqns, backward.outvars)):
        accs = (zero(),) * count
    elif (rounded := _rounded_accumulators(saved or {}, count, epilogue, acc, sides,
                                           dtypes=dtypes, vjp=vjp)) is not None:
        # The epilogue reads its accumulators through their roundings alone, which the forward kept under
        # their names: its VJP at them widened is its VJP at the accumulators (`_rounded_accumulators`).
        accs = tuple(each.astype(acc.dtype) for each in rounded)
    else:
        accs = as_tuple(_gemm(lhs, matrices[0], group_sizes, prologue, prologue_arrays, prologue_axes, None,
                               (), (), (acc.dtype,) * count, several=count > 1,
                               paired=matrices[1] if count > 1 else None, summed_as=(acc.dtype,) * count,
                               derived=True, **plain))
    # Each typed as the stand-in is, whatever its own operands vary over: a recomputed product reads its rows
    # in the product's order, no scatter table among its operands, though its cotangent is the scattered
    # one's, read back through it.
    accs = tuple(varying_like(each, *operands) for each in accs)
    def epilogued(*args):
        # Each row's side values, whose transpose sums a groups axis's cotangents over each group's rows; the
        # hook differentiated by JAX at its own signature (a bias's wide sum its own rule's, inside it).
        return kept(*args[:count], *rows(args[count:]))

    outs, pull = jax.vjp(epilogued, *accs, *epilogue_arrays)
    pulled = pull(tuple(cotangents[at].astype(out.dtype) for at, out in zip(reached, outs, strict=True)))
    reached_dtypes = tuple(dtypes[at] for at in reached)
    narrow = tuple(epilogue_vjp.passes_cotangent(vjp, at, reached_dtypes, compute) for at in range(count))
    return tuple(pulled[:count]), tuple(pulled[count:]), narrow


def _input_cotangents(lhs, d_products: tuple, matrices: tuple, group_sizes, prologue, prologue_arrays,
                      prologue_axes, compute, plain: dict, *, wide_rows: bool = False,
                      emit_operand: bool = True) -> tuple:
    """`lhs`'s and the prologue side operands' cotangents from the cotangent of the operand the forward
    multiplied (`prologue(lhs)` rounded to `lhs`'s dtype): each matrix's product with its accumulator's
    cotangent (none where it has none), one matrix's rounded once to `lhs`'s dtype, a paired product's two
    summed wide and rounded once (the unfused program's law: each projection's cotangent rounded, their
    products added), each summed as the gradient's own dtype sums (`_gemm`'s `summed_as`); each
    cotangent's rows read at `plain`'s `gather` where given (a scattered product's cotangent, read where its
    rows landed). Where the prologue is entrywise (`_entrywise`), its VJP is the last product's epilogue
    (`gemm_route.prologue_pulled`, kernel-templates Appendix C row 17), so the operand's cotangent is never
    written,
    the operand is written beside the cotangents unless the kernel gradient already holds it: returned third,
    where the prologue's VJP ran apart, which reads the operand's cotangent rounded to `compute`
    (`_prologue_cotangents`), so its product stores it so. With `wide_rows`, `lhs`'s cotangent is left wide
    (fp32 or wider), through a prologue's VJP taken wide too: a gathered call's, whose routes `_pulled` sums
    before it rounds once (row 12396)."""
    from dew.mesh import explicit_placement, summed_over
    from dew.nn.kernels.gemm_route import Consumer, _keeps_launch, prologue_pulled

    from ..contracted import align_cotangent_pair, compatible_added, cotangent_aval

    # The reverse pass's role on every probe and launch these options reach (`GroupedCase.derived`).
    options = {'interpret_on_cpu': plain['interpret_on_cpu'], 'precision': plain['precision'],
               'transpose_rhs': not plain['transpose_rhs'], 'dense': plain['dense'], 'first': plain['first'],
               'gather': plain['gather'], 'derived': True}
    reached = [(d, matrix.astype(compute)) for d, matrix in zip(d_products, matrices, strict=True)
               if d is not None]
    entrywise = _entrywise(lhs, prologue, prologue_arrays, prologue_axes, plain)
    at_compute = prologue is not None or float_bits.dtype_lossless_in(lhs.dtype, compute)
    operand_dtype = jnp.dtype(compute if at_compute else lhs.dtype)
    target_ct = None
    if any(explicit_placement(jax.typeof(a)) is not None for a in (lhs, *prologue_arrays)):
        if prologue is None:
            target_ct = cotangent_aval(lhs)
        else:
            meaning = _meaning_of(prologue)
            out_sds = jax.eval_shape(
                lambda x, *s: meaning(
                    x.astype(operand_dtype),
                    *hook_sides.rows(s, prologue_axes, group_sizes, lhs.shape[0]),
                ).astype(operand_dtype),
                lhs, *prologue_arrays,
            )
            target_ct = cotangent_aval(out_sds)
        tp = explicit_placement(target_ct)
        if plain['gather'] is not None and tp is not None and tp.spec.unreduced:
            target_ct = target_ct.update(
                sharding=jax.sharding.NamedSharding(tp.mesh, summed_over(tp.spec, frozenset())))
    ct_placed = explicit_placement(target_ct) if target_ct is not None else None
    unreduced = ct_placed.spec.unreduced if ct_placed is not None else frozenset()
    wide = at_least_fp32(lhs.dtype, operand_dtype, *(d.dtype for d, _ in reached if wide_rows))
    rounded, d_operand = wide if wide_rows else jnp.dtype(lhs.dtype), None
    stored = rounded if prologue is None else operand_dtype
    for at, (d, matrix) in enumerate(reached[::-1]):
        last = at == len(reached) - 1
        if last and entrywise:
            pulled = prologue_pulled(prologue, lhs, prologue_arrays, d, matrix, group_sizes, d_operand,
                                     compute, options, emit_operand=emit_operand)
            if pulled is not None:
                return pulled
        out = stored if last else wide
        if (d_operand is not None
                and compatible_added(d_operand, d, matrix,
                                     transpose_rhs=options['transpose_rhs'], unreduced=unreduced)
                and _keeps_launch(d, matrix, group_sizes, _added, (d_operand,), (out,),
                                  (operand_dtype,), options, consumer=Consumer.PRIOR_ADD)):
            d_operand = jnp.asarray(_gemm(d, matrix, group_sizes, None, (), (), _added, (d_operand,),
                                          (('rows', 'columns'),), (out,), several=False,
                                          summed_as=(operand_dtype,), **options))
            continue
        product = jnp.asarray(_gemm(d, matrix, group_sizes, None, (), (), None, (), (),
                                    (out if d_operand is None else wide,), several=False,
                                    summed_as=(operand_dtype,), unreduced=unreduced, **options))
        if d_operand is None:
            d_operand = product
        else:
            if target_ct is not None:
                d_operand, product = align_cotangent_pair(d_operand, product, target_ct)
            d_operand = (d_operand + product).astype(out)
    if d_operand is None:
        return jnp.zeros_like(lhs), tuple(_as_cotangent(jnp.zeros_like(a, dtype=wide), a)
                                          for a in prologue_arrays), None
    if prologue is None:
        d_lhs = d_operand.astype(rounded if wide_rows else lhs.dtype)
        return d_lhs, (), None
    rows = lhs.astype(wide) if wide_rows else lhs
    d_lhs, d_prologue = _prologue_cotangents(prologue, rows, prologue_arrays, prologue_axes, group_sizes,
                                             d_operand, compute, plain)
    sides = tuple(_as_cotangent(d, a) for d, a in zip(d_prologue, prologue_arrays, strict=True))
    return d_lhs.astype(wide if wide_rows else lhs.dtype), sides, None


def _entrywise(lhs, prologue, arrays: tuple, axes_of: tuple, plain: dict) -> bool:
    """The tile's prologue VJP, without a gather and with one floating side entry per input entry.
    A grouped launch also needs row locality: dropping its unrouted rows must not change the VJP. A parted
    prologue's (`Parted`) operand is narrower than its rows: its VJP runs in XLA."""
    return (prologue is not None and plain['gather'] is None and not isinstance(prologue, Parted)
            and (plain['dense'] or (isinstance(prologue, ColumnLocal) and prologue.rows_local))
            and all(tuple(axes) == ('rows', 'depth') and array.shape == lhs.shape
                    and jnp.issubdtype(array.dtype, jnp.floating)
                    for array, axes in zip(arrays, axes_of, strict=True)))


def _added(acc, prior):
    """An accumulator plus a wide product before it (`_input_cotangents`' paired sum)."""
    return acc + prior


def _kernel_gradient(*args, **kwargs):
    """`_made_kernel_gradient` within one kernel call's making (`call_scope.one_call`): its preview of the
    launch its prologue keeps and the launch it emits read one binding of the hook (row 15067)."""
    return one_call(_made_kernel_gradient)(*args, **kwargs)


def _made_kernel_gradient(lhs, d_product, matrix, group_sizes, prologue, prologue_arrays, prologue_axes,
                          compute, work, plain: dict):
    """A matrix's kernel gradient from its accumulator's cotangent `d_product`: the rows multiplied as the
    forward multiplied them (through the prologue, fused, where the cotangent is in `compute`'s dtype and the
    launch the plain kernel gradient runs on takes the prologue, `_prologue_launch`; the forward's
    rounded operand, formed by XLA, otherwise, in the cotangent's wider dtype `work` where it is wider). A
    stack's whose groups read its matrices from `plain['first']` (`_grouped`) is theirs there and zero at
    every other. Each operand's rows are read at its table of `plain['tables']` where given (`gemm_t`'s
    `gather`: a gathered product's tokens, `lhs` then the tokens, and a scattered product's cotangent),
    stored in the matrix's dtype. A matrix its groups share (`shares_matrix`) its one sum over the routed rows
    (`routed_group`), never a gradient a group, a prologue reading its groups' sides formed first."""
    from dew.nn.kernels.gemm_route import _prologue_launch

    tables = plain['tables']
    options = {'interpret_on_cpu': plain['interpret_on_cpu'], 'precision': plain['precision'],
               'gather': None if all(table is None for table in tables) else tables,
               'out_dtype': matrix.dtype, 'derived': True}
    sizes, shared = gradient_groups(matrix, group_sizes, plain)
    # A shared matrix's one group reads no group's side: a prologue of any its rows are formed first.
    by_group = shared and any(GROUPS in axes for axes in prologue_axes)
    kept = None if work is not None or prologue is None or by_group else _prologue_launch(
        lhs.astype(compute), d_product, sizes, prologue, prologue_arrays, prologue_axes, matrix.dtype,
        options)
    # A matrix stored transposed (`[groups, width, depth]`) takes its gradient as the cotangent's product with
    # the rows, `dYᵀ X`, its operands and their tables in turn: no transpose of the stack formed (row 19471;
    # XLA:TPU lowers none of a reference compiled as written), XLA's rows formed first where its program
    # would take the prologue. A template's launch taking the rows' prologue fused takes them as its left
    # operand, laid as stored after.
    turned = plain['transpose_rhs'] and kept in (None, 'xla')
    # The rows as the launch reads them: with the prologue on its own launch, or formed first (by XLA, at
    # the wider cotangent's width where it is wider, their table spent).
    if work is None and (prologue is None or (kept is not None and not turned)):
        operand, hooked = lhs.astype(compute), (prologue, prologue_arrays, prologue_axes)
    else:
        table = None if prologue is None else tables[0]
        if table is not None:
            options = {**options, 'gather': None if tables[1] is None else (None, tables[1])}
        # A combined product's rows weighed at the wider cotangent's width (`combined.weighed_at`).
        weighed, formed = combined.weighed_at(prologue, work)
        operand = _formed_rows(weighed, lhs.astype(compute), table, prologue_arrays, prologue_axes,
                               group_sizes, formed)
        hooked = (None, (), ())
    # One request in the stored order: its operands, their tables in turn, the prologue its rows' launch's.
    pair = (d_product, operand) if turned else (operand, d_product)
    if turned and options['gather'] is not None:
        options = {**options, 'gather': options['gather'][::-1]}
    from dew.mesh import explicit_placement

    placed = explicit_placement(jax.typeof(matrix))
    unreduced = placed.spec.reduced if placed is not None else frozenset()
    gradient = _gemm_t(*pair, sizes, *hooked, unreduced=unreduced, **options)
    gradient = jnp.swapaxes(gradient, 1, 2) if plain['transpose_rhs'] and not turned else gradient
    if plain['first'] is None:
        return gradient
    return jax.lax.dynamic_update_slice_in_dim(jnp.zeros_like(matrix, dtype=gradient.dtype), gradient,
                                               plain['first'], 0)


def _in_dtype(prologue, dtype, rows, *sides):
    """`prologue` on widened `rows` read back in their own `dtype` (exact) and its result rounded there, as
    the portable program rounds a prologue's rows before a product in a wider dtype (`_gemm_t`)."""
    return prologue(rows.astype(dtype), *sides).astype(dtype)


def _bf16_parts(x, count: int) -> tuple[jax.Array, ...]:
    """`x`'s `count` bf16 parts (`product.formed`: their sum it exactly, a finite value past bf16's largest
    saturating into them); one part, `x` rounded to bf16."""
    return (x.astype(jnp.bfloat16),) if count == 1 else formed(x.astype(jnp.float32), count)


def _apart(lhs, matrices: tuple, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue,
           epilogue_arrays, epilogue_axes, dtypes, *, several: bool, summed_as: tuple, scatter, **options):
    """A paired product no launch takes whole (`grouped_matmul.APART`): each matrix's product through the
    launches that take it (`_gemm`, each reading the rows through `options`' `gather` where given), summed as
    the call's outputs sum (`summed_as`), then the epilogue in
    XLA on the two fp32 accumulators, as the paired launch's and XLA's program give it them (so a forward,
    its recomputation and its tangent read the same values); without an epilogue, each product its own
    output. Where XLA's ragged dot would run the pair instead, it ran far behind the launches."""
    wide = at_least_fp32(lhs.dtype)
    kept = (wide,) * len(matrices) if epilogue is not None else tuple(dtypes)
    products = tuple(_gemm(lhs, matrix, group_sizes, prologue, prologue_arrays, prologue_axes, None, (), (),
                           (dtype,), several=False, summed_as=summed_as, **options)
                     for matrix, dtype in zip(matrices, kept, strict=True))
    if epilogue is not None:
        # The products' rows: the gathered ones where each read them where they lie (`gather`).
        gather = options.get('gather')
        rows = lhs.shape[0] if gather is None else gather_rows(gather).shape[0]
        sides = hook_sides.rows(epilogue_arrays, epilogue_axes, group_sizes, rows)
        products = as_tuple(epilogue(*products, *sides))
    return stored_products(products, dtypes, epilogue, several=several, scatter=scatter)


def _meaning_of(prologue: Callable) -> Callable:
    """The function `prologue` is however a launch wraps it (`Prepared`, `ColumnLocal`): the
    prologue as written, which a reverse pass differentiates whole."""
    while isinstance(prologue, Prepared | ColumnLocal):
        prologue = prologue.source if isinstance(prologue, Prepared) else prologue.hook
    return prologue


def _prologue_cotangents(prologue, lhs, arrays, axes_of, group_sizes, d_operand, compute=None, plain=None):
    """The cotangents of `lhs` and the prologue's side operands from the multiplied operand's, through the VJP
    of `prologue(...)` rounded to `compute`, an entrywise one's on its launch (`pulled.launched`, `plain` its
    call's options). Rows past the routed rows take zero cotangent; a whole prologue may read inputs past
    them, and only a row-independent VJP gives an unused row the first active one's (normalization at 0)."""
    from ._gemm import pulled
    from ._gemm.locality import independent_pullback
    entrywise = plain is not None and _entrywise(lhs, prologue, arrays, axes_of, {**plain, 'gather': None})
    prologue = _meaning_of(prologue)  # a bound prologue pulled back through its meaning, whole
    dtype = jnp.dtype(lhs.dtype if compute is None else compute)
    if entrywise and (found := pulled.launched(prologue, dtype, d_operand, lhs, arrays, group_sizes)):
        return found[0], tuple(found[1:])
    routed = routed_rows(group_sizes, lhs.shape[0])
    nonempty = jnp.sum(group_sizes) > 0
    independent = independent_pullback(prologue, lhs, arrays, axes_of, dtype)

    from ..contracted import as_cotangent_placement, select_placed

    def kept(array, axis):
        # An axis of no rows (a call of none, row 7610) holds no row to keep and none to take in its place.
        if not independent or array.shape[axis] <= 1:
            return array
        shape = [1] * array.ndim
        shape[axis] = array.shape[axis]
        return select_placed(routed.reshape(shape), array, jax.lax.slice_in_dim(array, 0, 1, axis=axis))

    rows_at = tuple(axes.index('rows') if 'rows' in axes else None for axes in axes_of)
    inputs = (kept(lhs, 0), *(array if axis is None else kept(array, axis)
                              for array, axis in zip(arrays, rows_at, strict=True)))

    def multiplied(x, *sides):
        # A groups axis's value at each row, kept as a row operand's is; its transpose sums each group's rows.
        sides = tuple(kept(side, axes.index(GROUPS)) if GROUPS in axes else side
                      for side, axes in zip(hook_sides.rows(sides, axes_of, group_sizes, lhs.shape[0]),
                                            axes_of, strict=True))
        return prologue(x.astype(dtype), *sides).astype(dtype)

    out, pull = jax.vjp(multiplied, *inputs)
    d_in = as_cotangent_placement(d_operand.astype(dtype), out)
    d_lhs, *d_sides = pull(select_placed(routed[:, None], d_in))
    mask = routed[:, None] & nonempty if independent else nonempty
    d_lhs = select_placed(mask, d_lhs)
    d_sides = [d if d.dtype == jax.dtypes.float0 else select_placed(nonempty, d) for d in d_sides]
    return d_lhs, tuple(d_sides)


def _as_cotangent(cotangent, operand):
    """`cotangent` in `operand`'s dtype; an integer or boolean operand's stays float0, its tangent space."""
    return cotangent if cotangent.dtype == jax.dtypes.float0 else cotangent.astype(operand.dtype)


def _rounded_accumulators(kept: dict, count: int, epilogue, acc, sides, *, dtypes: tuple,
                          vjp: tuple) -> tuple | None:
    """The forward's kept outputs (`gemm`'s `named`, by their places among the outputs) that are the
    epilogue's `count` accumulators each as its derivative reads it, None where any is not (an accumulator's
    output not kept, read otherwise), the derivative then recomputing them. An output is an accumulator's
    where the epilogue returns it at its own width (an fp32 or fp64 call's, its value the accumulator's) or
    reads it through one rounding alone, which the output is, stored in a dtype that holds the rounding's
    values exactly (`dtypes`: the call casts its outputs, a bf16 rounding stored as fp16 not the rounding's
    value), and the epilogue's derivative (`vjp`, `_epilogue_vjp`'s program) reads the accumulator through
    that rounding alone too (a custom JVP whose tangent reads the accumulator at its width reads more than
    the rounding): its VJP at the rounding widened back is then its VJP at the accumulator, exactly. A
    paired product's two alike (a MoE's gate and up, their activation in the epilogue, each kept: its
    backward reads them, the pair not recomputed, row 1376)."""
    if not kept:
        return None
    jaxpr = jax.make_jaxpr(epilogue)(*(acc,) * count, *sides).jaxpr
    differentiated = vjp[0].jaxpr

    def stored(value, width):
        # The kept output that is `value`, stored exactly (`float_bits.dtype_lossless_in`), at any of its
        # places.
        return next((kept[out] for out, var in enumerate(jaxpr.outvars) if var is value and out in kept
                     and float_bits.dtype_lossless_in(width, dtypes[out])), None)

    def read(at: int):
        var = jaxpr.invars[at]
        if var in jaxpr.outvars:
            # Returned at its own width: the output is the accumulator, whatever its derivative reads.
            return stored(var, acc.dtype)
        rounded = epilogue_vjp.rounding(jaxpr, var)
        if rounded is None or rounded not in jaxpr.outvars:
            return None
        width = rounded.aval.dtype
        if not epilogue_vjp.read_rounded_alone(differentiated, differentiated.invars[at], width):
            return None
        return stored(rounded, width)

    found = [read(at) for at in range(count)]
    return None if any(value is None for value in found) else tuple(found)


def _epilogue_vjp(epilogue, count: int, acc: jax.ShapeDtypeStruct, sides: tuple):
    """The epilogue's VJP as a program of its `count` accumulators (each `acc`), its side operands (a side
    held whole the tuple of its entries, `axes.entries`: as many variables) and its outputs' cotangents, and
    the cotangents' variables in it."""
    def pulled(accs, sides, cotangents):
        return jax.vjp(epilogue, *accs, *sides)[1](cotangents)

    accs = (acc,) * count
    outs = jax.eval_shape(epilogue, *accs, *sides)
    closed = jax.make_jaxpr(pulled)(accs, sides, outs)
    return closed, list(closed.jaxpr.invars[count + len(jax.tree.leaves(sides)):])
