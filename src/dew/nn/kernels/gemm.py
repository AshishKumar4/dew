"""The grouped GEMM template (docs/design/kernel-templates.md): one grouped matmul with a prologue and an
epilogue.

`gemm(lhs, rhs, group_sizes)` multiplies each group's rows of `lhs` `[rows, depth]` by its matrix of
`rhs` `[groups, depth, width]` (or `[groups, width, depth]` with `transpose_rhs`), a dense product
where `group_sizes` is None. `gemm_t(lhs, rhs, group_sizes)` is each group's rows of `lhs` transposed
times its rows of `rhs`, `[groups, depth, width]`: the kernel gradient. Both multiply in `lhs`'s dtype,
`rhs` rounded to it, sum in fp32 and round once.

The hooks (`templates.hooks.Hook`) are plain JAX functions the kernels trace into their bodies: the
prologue's `fn(lhs_tile, *side_tiles)` transforms each loaded tile of `lhs` before its product, its result
rounded to `lhs`'s dtype; the epilogue's `fn(acc, *side_tiles)` each fp32 accumulator tile before its one
rounding, returning one output or a tuple (`out_dtypes`). A side operand is a `hooks.Side`, its `axes`
naming per dimension the launch axis it follows ('rows', 'depth' for the prologue's; 'rows', 'columns' for
the epilogue's), 'groups' for one value a group, or None for a dimension of one the hook broadcasts; the
kernels load each side tile at
their own origins, a `groups` axis at the tile's group, handing the hook each row its group's value, and
the hook broadcasts a vector itself (`ms[:, None]`). The epilogue applies to every row: a row past the
routed ones sums nothing, so `gemm(..., epilogue=Hook(e))` is `e` of the plain product, and a function
`jax.experimental.pallas.fuser` hands over keeps its value (`fused`).

Each call runs the first of the implementations that takes it, in a fixed order
(`grouped_matmul.GROUPED`: its Mosaic GPU launches, the TPU's on Megablox's schedule; CUTLASS's
on its declared cells and by name) where it lowers for its target's platform, interpreted on the CPU where
`interpret_on_cpu` asks, and XLA's ragged dot with the hooks applied around it everywhere else, for a
product no launch takes (the route says why), or where `generation.chosen` names XLA; a launch it
names that does not take the call raises (`selection.KernelRefused`).
`gemm` is differentiable at every order, bound by its meaning, the portable program
(`derivatives.bind`, its launch the realization stating its own pullback): its reverse mode runs the
template's own launches with the arithmetic of the portable program's derivative, the products'
cotangents through `gemm` and `gemm_t` and the hooks' through their VJPs in XLA, recomputing the
accumulator only where the epilogue's VJP reads it.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import functools
import types
import weakref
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
from dew.algebra import bits
from dew.nn import float_bits
from dew.nn.derivative_kinds import KernelGlue, Protected
from dew.nn.derivatives import Realization, Statement, Tiling, bind, marked, with_gradients_formed
from dew.nn.kernels import combined, formats, generation, selection, targets, xla_products
from dew.nn.kernels.formats import PACKED_FORMATS, Bf16Window, Laid, MxFp8, NvFp4, NvFp4Block, TernaryWeights
from dew.nn.kernels.gemm_xla import (
    Transposed,
    XlaConfig,
    as_tuple,
    gathered as _gathered,
    stored_through as _stored_through,
    transposed_mainloop,
    xla_mainloop,
)
from dew.nn.kernels.grouped_cells import NVFP4_CELLS, NVFP4_DECODE_ROWS, PackedRows
from dew.nn.kernels.routed import tokens_summed
from dew.nn.kernels.templates.axes import GROUPS
from dew.nn.kernels.templates.gemm import (
    Gather,
    as_given,
    as_groups,
    epilogue_vjp,
    gather_rows,
    grouped_shape,
    grouped_spec,
    launched_whole,
    quantized,
    routed_group,
    routed_rows,
    rows_gathered_wide,
    rows_permuted,
    scattered,
    shares_matrix,
    sides as hook_sides,
)
from dew.nn.kernels.templates.gemm.factored import factored, owed_product, per_row
from dew.nn.kernels.templates.gemm.hooks import (
    NO_HOOKS,
    ColumnLocal,
    Hooks,
    MatrixCotangent,
    Parted,
    Residualized,
    RowsCotangent,
    StatedPrologue,
    column_local,
    given_hook,
    held_outputs,
    kept_outputs,
    launch_parts,
    pulled_sides,
    stated_forms,
)
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook
from dew.nn.kernels.templates.product import SCALE_DEPTH, bf16_part_count, declared, formed, terms
from dew.nn.precision import at_least_fp32, stated_algorithm, twice_scaled
from dew.nn.programs import read_by
from dew.nn.sharding import varying_like

if TYPE_CHECKING:
    from . import grouped_quantized
    from .templates.gemm import tiling


_UNBUILT: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar('gemm_unbuilt', default=False))
"""Whether the calls traced here are weighed, not built (`unbuilt`)."""


@contextlib.contextmanager
def unbuilt():
    """Within the block a call is weighed, not built: it selects and reports its launch as it would run, and
    its value is XLA's program of the same outputs, so a pass that reads only the routes and the shapes
    (`fused_gemm.analysis`) traces no launch's kernel, whose body is most of a call's trace (on a
    compile-only H100, a 4B projection's and most of a fused region's)."""
    token = _UNBUILT.set(True)
    try:
        yield
    finally:
        _UNBUILT.reset(token)


def _formed_alone(epilogue, out_dtypes, beside) -> bool:
    """Whether a `gemm` asking for one output (no `out_dtypes`, nothing `beside`) runs as its tuple of one:
    its epilogue states that output's form (`hooks.Formed`: `wide.Narrowed`'s narrowed product), which a
    launch stores only as one of several outputs, its one output returned alone."""
    return out_dtypes is None and not beside and stated_forms(epilogue) is not None


def gemm(lhs: jax.Array, rhs: jax.Array | NvFp4 | TernaryWeights | Bf16Window,
         group_sizes: jax.Array | np.ndarray | None = None, *,
         transpose_rhs: bool = False, prologue: Hook = NO_HOOK, epilogue: Hook = NO_HOOK, out_dtype,
         out_dtypes: tuple | None = None, precision: PrecisionLike = None, interpret_on_cpu: bool = False,
         prologue_meaning: Callable | None = None, prologue_tiling: Tiling | None = None, compute=None,
         layer: jax.Array | None = None, paired: jax.Array | None = None, beside: tuple = (),
         gather: jax.Array | Gather | None = None, scatter: jax.Array | combined.Combined | None = None,
         applied: jax.Array | None = None, applied_name: str | None = None, named: tuple = (),
         selected: generation.Route | None = None, summed_as: tuple = (), gathered: jax.Array | None = None):
    """Each group's rows of `lhs` times its matrix of `rhs`, through the hooks (the module's docstring):
    `[rows, width]` in `out_dtype`, or a tuple in `out_dtypes`. A `precision` above the default (explicitly
    or through `jax_default_matmul_precision`) sums an fp32 output in IEEE fp32, in XLA as in the kernels:
    the product `precision` declares (`templates.product.declared`), which every launch of the call and of
    its derivative keeps. The prologue's derivatives are those of `prologue_meaning(lhs, *sides)`, what it
    computes (a fused producer's program, `fused`), on tiles as `prologue_tiling` runs it where given
    (`_prologued`). `compute`, where given, is the dtype the products take, `lhs` rounded to it as `rhs`
    is, where `lhs`'s own dtype is what its cotangent takes, summed in fp32 and rounded once to it (an fp32
    input's of a bf16 product); the rounding passes tangents through unrounded, the MoE projection's law
    (`xla_products.portable_projection`); a prologue forms its operand in it. `layer`, where given (a
    traced index), picks one layer of a stacked `rhs` (`[layers, *matrices]`: a layer's groups, or its one
    matrix for a dense product), read in place: the launches take the layer's groups and read their
    matrices where they lie in the stack, from the layer's first (`_grouped`), no slice made: they tile,
    split and sum as over the layer's alone. Its gradient is the stack's, every other layer's zero.
    `paired`, a second matrix of `rhs`'s shape (a stack of them at the same `layer`), the rows multiply
    into a second accumulator the epilogue takes before its side operands (`epilogue(acc, paired_acc,
    *sides)`: a gate's and an up projection's SwiGLU), else an output. `gather`, int32 `[rows]` of a
    grouped call (a stack's layer's too) or a `Gather`, makes the product's rows `lhs[gather]`, read where
    they lie: a mixture of experts' tokens in their own order, the router's sort fused into the rows' loads
    where Mosaic GPU's launch takes the call (row 1376), gathered by XLA elsewhere; the rows' cotangent is
    summed back into each token's, wide, rounded once (row 12396; a narrow prologue's routes round at its
    dtype first, row 13508), read at each token's rows and summed once each where `gathered` (int32
    `[tokens, k]`) states them (`routed.routes_summed`, row 16705). With a prologue, its side operands
    along the rows are the product's rows' (`gather`'s order, a normalized stream's scale gathered with
    it), and the prologue runs fused on the gathered rows where Mosaic GPU's launch takes both (row 5391:
    an expert projection over a normalized or scaled token stream). `scatter`, int32 `[rows]` of a grouped
    call, a permutation, writes the product's row `i` at each output's row `scatter[i]`: the slots in token
    order, the un-permute fused into Mosaic GPU's stores (`stores.Scattered`), written by XLA elsewhere;
    the outputs' cotangents are read back through it, a gather (a `combined.Combined`'s: its rows summed
    into their tokens). `applied` is the producer's already formed `prologue(lhs, *sides)` rounded to
    `lhs`'s dtype. The product multiplies it, but all derivatives are the prologue's; the transposed
    product's epilogue forms its VJP. A retained `applied_name` lets dW read the sorted operand, the output
    scattered or not. An NVFP4 `rhs` (row 4861) is frozen. `named` marks outputs a remat policy may keep; a
    saved rounding can stand in for its accumulator in the epilogue's VJP (row 7131). `beside` puts
    matrices of the same groups and depth side by side in a launch, each with its own output and kernel
    gradient; the input gradient sums in one accumulator (row 6794). `selected` runs the route the caller
    found (`gemm_route.side_by_side`); `summed_as`, the dtypes its products sum as (a fused stage's). A
    `hooks.Parted` prologue reads `lhs`'s column ranges, each where it lies."""
    lhs, prologue, applied, refused = _packed_call(rhs, lhs, prologue, (applied, applied_name), group_sizes, (
        transpose_rhs, paired, prologue_meaning, out_dtypes, beside, selected, summed_as, gather))
    rhs = _window_served(lhs, rhs, compute, precision, out_dtypes or (out_dtype,), (*refused, gather, layer))
    if isinstance(rhs, PACKED_FORMATS):
        return _packed_gemm(lhs, rhs, group_sizes, refused, epilogue=epilogue, out_dtype=out_dtype,
                            layer=layer, gather=gather, scatter=scatter, interpret_on_cpu=interpret_on_cpu)
    prologue_arrays, prologue_axes = hook_sides.split(prologue.sides, 'prologue', group_sizes)
    epilogue_arrays, epilogue_axes = hook_sides.split(epilogue.sides, 'epilogue', group_sizes)
    before, after = prologue.fn, epilogue.fn
    _gemm_refused(group_sizes, gather=gather, scatter=scatter, compute=compute, applied=applied,
                  prologue=before, lhs=lhs, beside=beside and (before, after, paired, gather, scatter,
                                                                applied, compute, layer, out_dtypes, *named))
    straight, compute = compute is not None, jnp.dtype(lhs.dtype if compute is None else compute)
    dense = group_sizes is None and layer is None
    before = _prologued(before, prologue_meaning, prologue_tiling)
    rhs, paired, group_sizes, first = _grouped(lhs, rhs, paired, group_sizes, layer)
    held = _held(group_sizes)
    dtypes = tuple(jnp.dtype(dtype) for dtype in (out_dtypes or (out_dtype,) * (1 + len(beside))))
    several = bool((formed_alone := _formed_alone(after, out_dtypes, beside)) or out_dtypes or beside)
    plain = {'transpose_rhs': transpose_rhs, 'interpret_on_cpu': interpret_on_cpu, 'precision': precision,
             'dense': dense}
    residuals = after.residuals if isinstance(after, Residualized) else 0  # what a derivative alone reads

    def value(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
              applied, beside, gathered, epilogue=after, dtypes=dtypes):
        del gathered  # the rows' cotangent's statement alone (`_pulled`)
        rhs, paired, beside = _matrices_grouped(rhs, paired, beside)
        shared = {'several': several, 'paired': paired, 'first': first, 'scatter': scatter,
                  'summed_as': summed_as, 'visible_epilogue': not dense and epilogue is not None, **plain}
        if applied is not None:
            return _gemm(applied, rhs, held(group_sizes), None, (), (), epilogue, epilogue_arrays,
                         epilogue_axes, dtypes, **shared)
        return _gemm(lhs.astype(compute), rhs, held(group_sizes), before, prologue_arrays, prologue_axes,
                     epilogue, epilogue_arrays, epilogue_axes, dtypes, gather=gather, beside=beside,
                     selected=selected, rows_dtype=lhs.dtype, **shared)

    def portable(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                 applied, beside, gathered):
        # `applied` (the prologue's operand formed) and `gathered` (a sum's statement) the derivative's alone.
        del applied, gathered
        rhs, paired, beside = _matrices_grouped(rhs, paired, beside)
        config = XlaConfig(transpose_rhs, precision, compute if straight else None, dense)
        lhs = lhs if gather is None else rows_gathered_wide(lhs, gather)
        out = scattered(xla_mainloop(config, lhs if straight else lhs.astype(compute), rhs, group_sizes,
                                      before, prologue_arrays, prologue_axes, after, epilogue_arrays,
                                      epilogue_axes, dtypes, several, paired=paired, first=first,
                                      beside=beside), scatter)
        return tuple(out[residuals:]) if residuals else out

    selected_value = _grouped_bound(value)

    def forward(*operands):
        return held_outputs(selected_value(*operands), named, several, residuals)

    retained = applied_name if applied is not None else None
    call = _Call(before, prologue_axes, after, epilogue_axes, dtypes, several, compute, plain,
                 kept_outputs(named, residuals), retained is not None)

    def backward(saved, operands, cotangent, live, **hook):
        given = (None,) * residuals + tuple(cotangent) if residuals else cotangent  # none a residual's
        return _pulled(call, (*operands[:2], held(operands[2]), *operands[3:]), given, live, saved, **hook)

    primal = (functools.partial(selected_value, epilogue=after.unsaved(), dtypes=dtypes[residuals:])
              if isinstance(after, Residualized) and residuals else None)
    # Bound by its meaning; its launch states its forward and its pullback (`_pulled`, its operands hooked).
    pulled = _grouped_bound(backward)
    differentiable = bind(Statement("test_a_grouped_gemm_holds_every_order", meaning=portable), Realization(
        selected_value, launch=True, forward=forward, pulled=pulled, hooked=pulled, zero_cotangents=True,
        hooked_operands=_hooked_leaves(prologue_arrays, epilogue_arrays, paired, beside), hooked_scalars=(1,),
        unread=(9,) if retained is None else (), nested=not any(named), primal=primal))
    outs = differentiable(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                          scatter, _held_applied(applied, retained), beside, gathered)
    return outs[0] if formed_alone else outs


def _hooked_leaves(prologue_arrays: tuple, epilogue_arrays: tuple, paired, beside: tuple) -> tuple[int, ...]:
    """The leaves of `gemm`'s operands its pullback's hook takes (`_pulled`): its rows (0), its matrix (1) and
    a pair's or matrices beside's, each at its leaf's place past the group sizes and the hooks' sides."""
    further = 3 + len(prologue_arrays) + len(epilogue_arrays)
    return (0, 1, *range(further, further + (paired is not None) + len(beside)))


_EPILOGUE_CAPABLE: collections.OrderedDict[Hashable, Held[bool]] = collections.OrderedDict()


def _no_change(acc):
    """The epilogue `epilogue_capable` asks a launch to take: its accumulator as it is."""
    return acc


def epilogue_capable(rows: jax.Array | jax.ShapeDtypeStruct, matrix: jax.Array | jax.ShapeDtypeStruct, *,
                     out_dtype, precision: PrecisionLike = None, epilogue: Hook | None = None,
                     group_sizes: np.ndarray | None = None) -> bool:
    """Whether the launch `gemm(rows, matrix, group_sizes)` takes on the call's target accepts `epilogue`
    (`matrix` one `[depth, width]`, or `[groups, depth, width]` with `group_sizes`, host sizes known as it
    traces, a grouped call whose groups are whole tiles storing its outputs' forms, `row_tiles.whole_tiles`;
    by default an epilogue of Dew's own, `_no_change`): False where XLA's program runs it or a kernel the call
    names (`generation.chosen`) refuses the product or its hooked call (`selection.KernelRefused`: CUTLASS
    takes no epilogue), where a layer runs its product and its own epilogue apart. Read reporting nothing
    (`generation.routes`' `alone`): the rows, the matrix and the epilogue's side values eval_shape's
    arguments, so the hook is called at its own signature alone. Credited by the GROUPED_MATMUL route the call
    records. Decided once a key of the operands' and sides' abstract values, the sizes, the sides' axes, the
    output's dtype, the precision and the context a kernel is chosen in, where the hook's function is a
    module's own, closure-free (no captured value or user's equality held); probed afresh otherwise."""
    from dew.algebra.fusion import DECISIONS_HELD, choice_context

    hook = Hook(_no_change, ()) if epilogue is None else epilogue

    def made() -> bool:
        def hooked(rows, matrix, hook):
            return gemm(rows, matrix, group_sizes, epilogue=hook, out_dtype=out_dtype, precision=precision)

        with generation.routes(alone=True) as found:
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
           str(precision), choice_context(),
           None if group_sizes is None else tuple(np.asarray(group_sizes).tolist()))
    return _cache.holding(_EPILOGUE_CAPABLE, key, made, DECISIONS_HELD)


def _held_applied(applied: jax.Array | None, name: str | None) -> jax.Array | None:
    """Keep a formed value as data, never as a second differentiable path to the prologue."""
    if applied is None:
        return None
    held = jax.lax.stop_gradient(applied)
    return held if name is None else checkpoint_name(held, name)


def _grouped_bound(function):
    """Preserve the named product and prologue pullback when a primal, forward or pullback runs later."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.templates.gemm import pulled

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


def _pulled(call: _Call, operands, cotangent, live, saved: tuple = (), *, hook: Hook | None = None,
            stored_as: tuple[str, ...] = (), operand: int | tuple[int, ...] = 0) -> tuple:
    """`gemm`'s reverse mode at `call` (its launch's `Realization.pulled`): the cotangents of the operands'
    leaves at `live`, from the outputs' `cotangent`, None for an output no reverse pass reaches. With `hook`
    (its `Realization.hooked`), `(fused, rest)`: the hook's results in `stored_as`' dtypes and the other
    leaves'; at `operand` 0, the rows' cotangent's consumers as its input gradient's epilogue
    (`RowsCotangent`), refused (`KernelRefused`) where that product is no plain call's one launch (its rows
    gathered, scattered or formed by a prologue, a pair or matrices beside, its operand held) or a side spans
    none of the cotangent's dimensions (`pulled_sides`); at a matrix's, or every matrix's of a pair or side by
    side (a tuple of their places), their kernel gradients' (`_matrix_hooked`). A combined product's weighing
    and prologue pulled back in its input gradient's epilogue where it takes them (`combined_pulled`)."""
    from dew.nn.kernels.gemm_route import combined_pulled

    prologue, prologue_axes, epilogue, epilogue_axes = (call.prologue, call.prologue_axes, call.epilogue,
                                                        call.epilogue_axes)
    dtypes, several, compute, plain = call.dtypes, call.several, call.compute, call.plain
    transpose_rhs = plain['transpose_rhs']
    (tokens, own_rhs, group_sizes, prologue_arrays, epilogue_arrays, own_paired, first, gather, scatter,
     applied, own_beside, gathered) = operands
    # The matrices as the launches read them, each kernel gradient given back in its matrix's own shape.
    rhs, paired, beside = _matrices_grouped(own_rhs, own_paired, own_beside)
    # Gathered rows are read where they lie (row 1376), their cotangent summed back into the tokens.
    cotangent, read = combined.read(cotangent, scatter, epilogue=epilogue, first=first)
    # The forward's named outputs (`named`), stored where their rows landed, read in the product's row order.
    saved = saved if not isinstance(scatter, jax.Array) else tuple(rows_permuted(v, scatter) for v in saved)
    # The operands a reverse pass differentiates, by their place among the operands' leaves: a frozen
    # matrix's kernel gradient, or an operand no reverse pass reaches, is never formed.
    hooked = () if hook is None or operand == 0 else (operand,) if isinstance(operand, int) else operand
    wanted = set(live) - set(hooked)  # a hooked matrix's: fused
    options = {**plain, 'first': first}
    # The further matrices, a pair's or those side by side (`beside`, whose call has no hooks or tables, so
    # their leaves follow the rows' sizes as a pair's follows the sides), each a kernel gradient's.
    matrices = (rhs, *(() if paired is None else (paired,)), *beside)
    after = 3 + len(prologue_arrays) + len(epilogue_arrays)
    places = (1, *range(after, after + len(matrices) - 1))
    # An output no reverse pass reaches has no cotangent (None: `Realization.zero_cotangents`).
    cotangents = cotangent if several else (cotangent,)
    acc_shape = ((tokens if gather is None else gather).shape[0], rhs.shape[1 if transpose_rhs else 2])
    rows_of = None if gather is None else gather_rows(gather)  # each row's token, as XLA's gathers read it
    d_accs, d_epilogue, narrow = _cotangents(tokens.astype(compute), matrices, group_sizes, prologue,
                                             prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
                                             epilogue_axes, cotangents, dtypes, compute, acc_shape,
                                             {**options, 'gather': gather},
                                             dict(zip(call.named, saved, strict=True)), scatter=scatter)
    # Each accumulator's cotangent meets the forward's rounded operands as the portable program's
    # derivative has it: in `lhs`'s dtype where that holds it exactly (a cotangent no wider, passed
    # through), wide otherwise, each product rounding once.
    d_products, works = _worked(d_accs, narrow, compute)
    tabled = after + len(matrices) - 1 + (first is not None) + (gather is not None)  # the scatter's leaves
    d_lhs, d_prologue, emitted, d_weights, weighed = None, (), None, None, None
    consumers = None if hook is None or hooked else _rows_consumers(hook, stored_as, tokens, (
        len(matrices) > 1 or d_products[0] is None or None, prologue, gather, scatter, applied))
    if wanted & set(range(3 + len(prologue_arrays))) - {1, 2} or combined.weighed(scatter, wanted, tabled):
        pulled_lhs = tokens if (gather is None or prologue is None) else tokens[rows_of]
        read_options = {**options, 'gather': read}  # the input gradient's products' call options
        fused = (combined_pulled(prologue, pulled_lhs, prologue_arrays, prologue_axes, d_products[0],
                                 matrices, group_sizes, compute, read_options, scatter)
                 if isinstance(scatter, combined.Combined) and gather is None and narrow[0] else None)
        if fused is not None:
            # Its weighing's and the prologue's pullbacks the input gradient's epilogue, its kernel gradient's
            # rows weighed there (`gemm_route.combined_pulled`): no wide product stored.
            d_lhs, d_prologue, weighed, d_weights = fused
        elif isinstance(scatter, combined.Combined):
            # The input gradient's product, wide, weighed (`combined.pulled`, the routes' weights' too).
            product = _input_cotangents(pulled_lhs, d_products, matrices, group_sizes, None, (), (), compute,
                                        read_options, wide_rows=True)[0]
            rows = (applied if call.keep_applied else _meaning_of(prologue)(pulled_lhs, *prologue_arrays)
                    if callable(prologue) else tokens if gather is None else tokens[rows_of])
            d_operand, d_weights = combined.pulled(product, rows.astype(compute), scatter)
            d_lhs, d_prologue = ((d_operand if gather is not None else d_operand.astype(tokens.dtype), ())
                                 if prologue is None else
                                 _prologue_cotangents(prologue, pulled_lhs, prologue_arrays, prologue_axes,
                                                      group_sizes, d_operand.astype(compute), compute,
                                                      read_options))
            d_prologue = tuple(_as_cotangent(d, a) for d, a in zip(d_prologue, prologue_arrays, strict=True))
        else:
            d_lhs, d_prologue, emitted = _input_cotangents(
                pulled_lhs, d_products, matrices, group_sizes, prologue, prologue_arrays, prologue_axes,
                compute, read_options, wide_rows=gather is not None, emit_operand=not call.keep_applied,
                consumers=consumers)
        if gather is not None:
            d_lhs = tokens_summed(d_lhs, tokens, gather_rows(gather), gathered)
    # Read the retained forward operand if there is one; otherwise use the VJP's side output or form
    # it through the existing prologue when the derivative ran apart.
    formed = applied if call.keep_applied else emitted
    multiplied = ((formed, None, (), ()) if formed is not None
                  else (tokens, prologue, prologue_arrays, prologue_axes))
    # A combined product's rows each weighed, by its input gradient's epilogue where that ran its weighing.
    multiplied = ((weighed, None, (), ()) if weighed is not None
                  else combined.scaled_operand(multiplied, scatter))
    given = (own_rhs, *(() if own_paired is None else (own_paired,)), *own_beside)
    # A pair's or matrices side by side's kernel gradients, every one wanted, one launch where it takes them.
    unnarrowed = tuple(work if not each else None for work, each in zip(works, narrow, strict=True))
    tabled = {**options, 'tables': (gather, read)}
    together = (_gradients_together(multiplied, d_products, matrices, given, group_sizes, compute, unnarrowed,
                                    tabled) if wanted.issuperset(places) else None)
    gradients = together or [None if place not in wanted
                             else jnp.zeros(own.shape, own.dtype) if d_product is None
                             else as_given(_kernel_gradient(multiplied[0], d_product, matrix, group_sizes,
                                                            *multiplied[1:], compute, work, tabled), own)
                             for place, d_product, matrix, own, work
                             in zip(places, d_products, matrices, given, unnarrowed, strict=True)]
    # A hooked matrix's update (`_matrix_hooked`) leaves with every parameter gradient and dX: one fence.
    fused = None if hook is None or not hooked else _matrix_hooked(
        hook, stored_as, (hooked, places), multiplied, (d_products, matrices, given), group_sizes, compute,
        (works, unnarrowed), tabled)
    d_sides = tuple(_as_cotangent(d, a) for d, a in zip(d_epilogue, epilogue_arrays, strict=True))
    d_lhs, (gradients, d_prologue, d_sides, fused) = with_gradients_formed(
        d_lhs, (gradients, d_prologue, d_sides, fused))
    leaves = [d_lhs, gradients[0], zero_from_primal(group_sizes),
              *(d_prologue or (None,) * len(prologue_arrays)), *d_sides,
              *gradients[1:], *(() if first is None else (zero_from_primal(first),)),
              *(() if gather is None else jax.tree.leaves(zero_from_primal(gather))),
              *(() if scatter is None else combined.leaves(scatter, d_weights, cotangent)),
              # Held still (`stop_gradient`): its derivative is the prologue's, through `lhs` and the sides.
              *(() if applied is None else (None,)),
              *(() if gathered is None else (zero_from_primal(gathered),))]
    if hook is not None:
        return fused or d_lhs, tuple(leaves[index] for index in live if index not in (hooked or (0,)))
    return tuple(leaves[index] for index in live)


def _matrix_hooked(hook: Hook, stored_as: tuple, hooked: tuple, multiplied: tuple, products: tuple,
                   group_sizes, compute, works: tuple, plain: dict) -> tuple:
    """`_pulled`'s hook on its matrices' cotangents (`hooked`: the leaves it hooks and every matrix's leaf) as
    their kernel gradients' epilogue (`MatrixCotangent`): its results, one each in `stored_as`' dtype, each
    matrix's own shape (`as_given`), in the hooked leaves' order. One matrix read as it lies (no pair or
    matrices beside, no stacked layer, not transposed), its cotangent in `compute` (no wider `works`), its
    sides laid by its dimensions as given (`sides.matrix_sides`); or every matrix of a pair or side by side,
    the hook of no side, their kernel gradients one launch over their cotangents side by side
    (`_gradients_together`), the same consumers stored through by each: never a pair split, one of its
    matrices hooked apart from the other's launch. Refused (`KernelRefused`) otherwise, its consumers left
    to run as written."""
    d_products, matrices, given = products
    works, unnarrowed = works
    at = tuple(hooked[1].index(each) if each in hooked[1] else -1 for each in hooked[0])
    every = len(matrices) > 1 and sorted(at) == list(range(len(matrices))) and not hook.sides
    laid = hook_sides.matrix_sides(hook.sides, given[0].shape)
    if (laid is None or hook.fn is None or not ((at == (0,) and len(matrices) == 1) or every)
            or any(d is None for d in d_products) or len(stored_as) != 1 or plain['transpose_rhs']
            or plain['first'] is not None
            or any(jnp.dtype(work) != jnp.dtype(compute) for work in works)):
        raise _matrix_refused()
    cotangent = MatrixCotangent(hook.fn, jnp.dtype(matrices[0].dtype).name,
                                tuple(jnp.dtype(side.value.dtype).name for side in hook.sides),
                                tuple(map(hook_sides.tile_dims, laid[1])))
    if isinstance(hook.fn, ColumnLocal):
        # Its maker's declaration kept through the cotangent's rounding and its sides' spread, both
        # entrywise: a launch binds it as it is at every output's width (`locality.bound`).
        cotangent = ColumnLocal(cotangent, rows_local=hook.fn.rows_local)
    if not every:
        gradient = _kernel_gradient(multiplied[0], d_products[0], matrices[0], group_sizes, *multiplied[1:],
                                    compute, None, plain, epilogue=cotangent, epilogue_sides=laid,
                                    out_dtype=stored_as[0])
        return (as_given(gradient, given[0]),)
    together = _gradients_together(multiplied, d_products, matrices, given, group_sizes, compute, unnarrowed,
                                   plain, epilogue=cotangent, out_dtype=stored_as[0])
    if together is None:
        raise _matrix_refused()
    return tuple(together[place] for place in at)


def _matrix_refused() -> selection.KernelRefused:
    """`_matrix_hooked`'s refusal: its consumers left to run as written."""
    return selection.KernelRefused(generation.Choice.GROUPED_MATMUL.value, "mosaic", selection.Refusal(
        "matrix_side", "a matrix's cotangent's consumers fuse into one plain matrix's kernel gradient, or "
        "every matrix's of a pair or side by side alike in their one launch with no side, one result each, "
        "its sides spanning the matrix's dimensions"), iter(()))


def _rows_consumers(hook: Hook, stored_as: tuple, tokens, parts: tuple) -> tuple:
    """`_pulled`'s hook on its rows' cotangent as its input gradient's epilogue: `RowsCotangent`, its sides
    laid by the cotangent's dimensions (`pulled_sides`), its results' dtypes `stored_as`'; refused
    (`KernelRefused`) where that product is no plain call's one launch (`parts`, any given: a hook on another
    operand, a pair, matrices beside or no cotangent, its prologue, tables, scatter or held operand) or a
    side spans none of the cotangent's dimensions."""
    laid = pulled_sides(hook.sides, tokens.shape)
    if laid is None or hook.fn is None or any(part is not None for part in parts):
        raise selection.KernelRefused(generation.Choice.GROUPED_MATMUL.value, "mosaic", selection.Refusal(
            "cotangent_side", "a product's rows' cotangent's consumers fuse into a plain call's input "
            "gradient alone, its sides spanning the cotangent's rows or columns"), iter(()))
    dims = tuple(tuple(side.axes) for side in hook.sides)
    return (RowsCotangent(hook.fn, jnp.dtype(tokens.dtype).name, dims, len(stored_as) > 1), *laid,
            tuple(map(jnp.dtype, stored_as)))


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
    none promoted, its dot the run's) is the call's (`templates.product.declared`'s of its `compute` into
    its `outputs`, neither the call nor the run stating an algorithm) and takes the call's other parts (none
    of `refused` given, `_packed_takes`: a transposed matrix, a prologue, a pair, several outputs, a gather,
    a layer), else its decoded matrix (13686)."""
    if not isinstance(rhs, Bf16Window):
        return rhs
    computed = jnp.dtype(lhs.dtype if compute is None else compute)
    asked = declared(computed, precision, outputs=outputs)
    kept = (_packed_takes(refused) and computed == jnp.dtype(jnp.bfloat16) and not asked.promoted
            and asked.refusal is None and stated_algorithm(precision) is stated_algorithm(None) is None)
    return rhs if kept else rhs.admitted().decoded()


def _packed_call(rhs, lhs, prologue: Hook, formed: tuple, group_sizes, given: tuple) -> tuple:
    """A `gemm` call's rows, prologue and formed value (`formed`'s, beside the name it is held under) as a
    packed matrix's product takes them, and what of the call it refuses (`_packed_takes`: `given`'s parts
    but its gather, which it takes, a prologue and a formed value; none of an unpacked matrix's): of a
    formed prologue of the rows' shape (a gated MLP's down projection over the gated product its pair's
    epilogue formed, row 16680), its rows the formed value itself, held as `gemm` holds one
    (`_held_applied`), their derivatives the prologue's (`_applied_rows`), no prologue left; the call as
    given elsewhere (no formed value, or one beside a gather or a prologue's JVP stated apart, each
    refused)."""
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
    [rows] = _tupled(fn, lhs.astype(dtype), *sides)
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
    transposed matrix, a prologue, its side operands, a pair, a prologue's JVP, several outputs) given, each
    None, False or empty where it is not (an array where it is, never compared)."""
    return all(given is None or given is False or (isinstance(given, tuple) and not given)
               for given in refused)


def _packed_gemm(lhs, matrix: NvFp4 | TernaryWeights | Bf16Window, group_sizes, refused: tuple, *,
                 epilogue: Hook, out_dtype, layer, gather, scatter, interpret_on_cpu: bool) -> jax.Array:
    """`gemm` of a packed weight matrix (`NvFp4`, `TernaryWeights`: its fp32 sums times its scale, frozen;
    `Bf16Window`: its decoded weights' fp32 sums), its epilogue on them in XLA before the one rounding, its
    rows scattered as any, one output; none of `refused` (a transposed matrix, a prologue, its side operands,
    a pair, a prologue's JVP, several outputs) given."""
    if not _packed_takes(refused):
        raise ValueError("a packed matrix's product takes no prologue, pair, transposed matrix or several "
                         "outputs")
    if isinstance(matrix, NvFp4):
        summed = nvfp4_product(lhs, matrix, group_sizes, gather=gather, layer=layer, out_dtype=jnp.float32,
                               interpret_on_cpu=interpret_on_cpu)
    elif isinstance(matrix, Bf16Window):
        # A window reaches here only where it takes the call, gather and layer none (`_window_served`).
        summed = window_product(lhs, matrix, group_sizes, out_dtype=jnp.float32,
                                interpret_on_cpu=interpret_on_cpu)
    else:
        if gather is not None or layer is not None:
            raise ValueError(f"{type(matrix).__name__} product in gemm does not take gather or layer")
        summed = ternary_weight_product(lhs, matrix, group_sizes, quantize_activations=False,
                                        out_dtype=jnp.float32, interpret_on_cpu=interpret_on_cpu)
    if epilogue.fn is not None:
        arrays, axes = hook_sides.split(epilogue.sides, 'epilogue', group_sizes)
        sizes = jnp.asarray([summed.shape[0]], jnp.int32) if group_sizes is None else group_sizes
        [summed] = _tupled(epilogue.fn, summed, *hook_sides.rows(arrays, axes, sizes, summed.shape[0]))
    return scattered(summed.astype(out_dtype), scatter)


BATCHED_ROW = 'ledger 5972'


@dataclasses.dataclass(frozen=True)
class BatchedCase:
    """A batched product as its selector reads it (`BATCHED`): its operands' dtype, and whether its left
    operand contracts its last axis (`rows`: the template's rows, unmoved)."""

    dtype: jnp.dtype
    rows: bool


BATCHED: selection.Op[BatchedCase] = selection.Op(generation.Choice.GROUPED_MATMUL, (
    selection.Kernel('mosaic', (
        selection.Requirement(
            'host', lambda case: generation.backend() == 'gpu',
            "a host's: the template's grouped product would run XLA's arithmetic there by another order",
            BATCHED_ROW, kind='measured'),
        selection.Requirement(
            'dtype', lambda case: case.dtype in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)),
            lambda case: f"a batched product of {case.dtype} operands, where the template's grouped products "
            "take 16-bit ones (a complex or wider one keeps XLA's dot, uncast)", BATCHED_ROW),
        selection.Requirement(
            'rows', lambda case: case.rows, "its left operand contracts an axis other than its last: the "
            "template's rows would be a transposed copy", BATCHED_ROW))),
    selection.Kernel('xla', (), generic=True)))
"""A batched product's selector (`batched_product`): the template's grouped product, its batches the groups,
wherever its operands are 16-bit and its left operand's rows its own; else XLA's dot as the caller wrote
it."""


def joined_depths(products: Sequence[tuple[jax.Array, jax.Array]], group_sizes: jax.Array | None = None, *,
                  transpose_rhs: bool = False, out_dtype, precision: PrecisionLike = None,
                  interpret_on_cpu: bool = False) -> jax.Array:
    """The sum of `products`' `rows @ matrix` (dense or grouped by `group_sizes`), in the first rows' dtype,
    rounded to `out_dtype`: walked in place via `mosaic_gpu.gmm`'s `chained` launch when Mosaic takes it
    (zero copy of base operands; row 1304), else joined along depth into one `gemm`."""
    from dew.nn.kernels.gemm_route import _launch_route

    from .templates.gemm import chained as chained_mod

    dtype = products[0][0].dtype
    nonempty = [(rows.astype(dtype), matrix.astype(dtype)) for rows, matrix in products if rows.shape[1]]
    if len(nonempty) >= 2:
        out = chained_mod.joined_in_place(
            nonempty, group_sizes=group_sizes, transpose_rhs=transpose_rhs, out_dtype=out_dtype,
            precision=precision, interpret_on_cpu=interpret_on_cpu, launch_route=_launch_route,
            run_gemm=_gemm, gemm_fn=gemm, gemm_t_fn=gemm_t)
        if out is not None:
            return out
    joined_rows = jnp.concatenate([rows.astype(dtype) for rows, _ in products], axis=1)
    axis = (2 if transpose_rhs else 1) if group_sizes is not None else (1 if transpose_rhs else 0)
    joined = jnp.concatenate([matrix.astype(dtype) for _, matrix in products], axis=axis)
    return gemm(joined_rows, joined, group_sizes, transpose_rhs=transpose_rhs, out_dtype=out_dtype,
                precision=precision, interpret_on_cpu=interpret_on_cpu)

def batched_product(a: jax.Array, b: jax.Array, contract: tuple[int, int], *,
                    interpret_on_cpu: bool = False) -> jax.Array:
    """`jax.lax.dot_general(a, b, ((contract[0],), (contract[1],)), (batch, batch))` over every leading axis
    of `a` and `b` but their last two (`batch`, as many as there are, none for a plain product), contracting
    `a`'s axis `contract[0]` with `b`'s `contract[1]`, each one of their last two: XLA's dot itself, or,
    where the selector takes it (`BATCHED`), the template's grouped product of its batches, `a`'s rows
    `[batches x m, k]` in equal groups by `b`'s matrices `[batches, k, n]` (`[batches, n, k]` read
    transposed), in `a`'s dtype, summed in fp32 and rounded once. Muon's Newton-Schulz products' route
    (dew/newton_schulz.py, row 5972)."""
    last = a.ndim - 1
    batch = tuple(range(a.ndim - 2))
    if (b.ndim != a.ndim or a.shape[:-2] != b.shape[:-2] or {contract[0], contract[1]} - {last - 1, last}):
        raise ValueError(f"a batched product of {a.shape} and {b.shape} over their leading axes contracts "
                         f"one of each one's last two, not {contract}")
    dimensions = (((contract[0],), (contract[1],)), (batch, batch))
    taken = selection.select(BATCHED, BatchedCase(
        jnp.dtype(a.dtype) if a.dtype == b.dtype else jnp.dtype(jnp.result_type(a, b)), contract[0] == last))
    if taken.kernel != 'mosaic':
        return jax.lax.dot_general(a, b, dimensions)
    *batches, rows, depth = a.shape
    count = int(np.prod(batches, dtype=np.int64))
    matrices = b.reshape(count, *b.shape[-2:])
    out = gemm(a.reshape(count * rows, depth), matrices if batches else matrices[0],
               np.full((count,), rows, np.int32) if batches else None,
               transpose_rhs=contract[1] == last, out_dtype=a.dtype, interpret_on_cpu=interpret_on_cpu)
    return out.reshape(*batches, rows, out.shape[-1])


def decoded_matrix(matrix) -> jax.Array:
    """A packed matrix (`TernaryWeights` its codes unscaled, `NvFp4`, `Bf16Window`) decoded to bf16."""
    return matrix.unscaled(jnp.bfloat16) if isinstance(matrix, TernaryWeights) else matrix.decoded()


def decoded_product(rows: jax.Array, matrix, group_sizes: jax.Array | None,
                    gather: jax.Array | None = None, *, interpret_on_cpu: bool) -> jax.Array:
    """A packed matrix's portable product: bf16 `rows` (`gather`'s where given, read where they lie) times
    the packed `matrix` decoded here, so a derivative holds it packed (row 14220; grouped by `group_sizes`,
    or dense), each product exact and summed in fp32."""
    summed = gemm(rows, decoded_matrix(matrix), group_sizes, out_dtype=jnp.float32,
                  precision=jax.lax.Precision.DEFAULT, interpret_on_cpu=interpret_on_cpu, gather=gather)
    assert isinstance(summed, jax.Array), "an unpaired product has one output"
    return summed


def _interpreted(product: Callable, interpret_on_cpu: bool, *operands) -> jax.Array:
    """`product(*operands)` interpreted on a CPU where `interpret_on_cpu` asks, wherever it is traced."""
    with xla_products.interpreted_context(interpret_on_cpu):
        return product(*operands)


def ternary_weight_product(lhs: jax.Array, weights, group_sizes: jax.Array | None = None, **kw) -> jax.Array:
    from .templates.gemm import ternary
    return ternary.ternary_weight_product(lhs, weights, group_sizes, **kw)


def window_product(lhs: jax.Array, window: Bf16Window, group_sizes: jax.Array | None = None,
                   **kw) -> jax.Array:
    """`window.window_product`: a lossless bfloat16 window's product, decoded in the template's stages
    (row 5387)."""
    from .templates.gemm import window as window_module
    return window_module.window_product(lhs, window, group_sizes, **kw)


def fp8_codes_product(lhs: jax.Array, rhs: jax.Array, **kw) -> jax.Array:
    """`converted.fp8_codes_product`: FP8 codes' product, converted in the template's stages where no tensor
    core multiplies FP8 (row 8548)."""
    from .templates.gemm import converted
    return converted.fp8_codes_product(lhs, rhs, **kw)


def gemm_t(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array | None, *, prologue: Hook = NO_HOOK,
           out_dtype, precision: PrecisionLike = None, interpret_on_cpu: bool = False,
           gather: tuple | None = None, epilogue: Callable | Hook | None = None) -> jax.Array:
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
    of the matrix updated from its gradient as it is stored)."""
    if gather is not None and group_sizes is None:
        raise ValueError("gathered rows are a grouped call's")
    prologue_arrays, prologue_axes = hook_sides.split(prologue.sides, 'prologue', group_sizes)
    fn, sides = (epilogue.fn, epilogue.sides) if isinstance(epilogue, Hook) else (epilogue, ())
    return _gemm_t(lhs, rhs, group_sizes, prologue.fn, prologue_arrays, prologue_axes, out_dtype=out_dtype,
                   precision=precision, interpret_on_cpu=interpret_on_cpu, gather=gather, epilogue=fn,
                   epilogue_sides=hook_sides.gradient_sides(sides))


def _summed_dtype(epilogue: Callable | None, dtype, sides: tuple = (), axes_of: tuple = ()):
    """The dtype a kernel gradient's sums are stored as: its epilogue's result's (a rounding's, which its sums
    follow as a narrow output's do: `grouped_matmul._summed`), at an `[8, 8]` tile and each of its `sides`'
    tiles on its axes as every route hands them (`sides.gradient_tile`), else its output's `dtype`."""
    if epilogue is None:
        return dtype
    return jax.eval_shape(epilogue, jax.ShapeDtypeStruct((8, 8), jnp.float32), *(
        jax.ShapeDtypeStruct(hook_sides.gradient_tile(axes, (8, 8)), side.dtype)
        for side, axes in zip(sides, axes_of, strict=True))).dtype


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
            epilogue: Callable | None = None, epilogue_sides: tuple = ((), ())) -> jax.Array:
    """`gemm_t` of side operands checked (`sides.split`), its groups the call's, each operand multiplied
    whole: in the wider of their dtypes (a wider cotangent never rounded to the rows'), stored through
    `epilogue` where given, beside its side operands and their axes (`epilogue_sides`,
    `sides.gradient_sides`')."""
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.gemm_route import _parts_launched, part_counts, product_dtype

    dense, compute = group_sizes is None, product_dtype(lhs.dtype, rhs.dtype)
    group_sizes = jnp.full((1,), lhs.shape[0], jnp.int32) if dense else group_sizes.astype(np.int32)
    tables, held = (None, None) if gather is None else tuple(gather), _held(group_sizes)
    epilogue_arrays, epilogue_axes = epilogue_sides
    portable = functools.partial(transposed_mainloop, Transposed(
        prologue, prologue_axes, epilogue, epilogue_axes, compute, dense, precision, out_dtype))

    def kernel(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays, *, interpret):
        group_sizes = held(group_sizes)
        tabled = any(table is not None for table in tables)
        whole = launched_whole(lhs, rhs, group_sizes, prologue_arrays, tables)
        fn, ops, along, parts = launch_parts(prologue, lhs, prologue_arrays, prologue_axes)
        sides, axes, broadcast = hook_sides.launchable(ops, along)
        # The rows widen to the product's dtype after the prologue, which reads and rounds them in their own
        # (as the portable program's: `prologue(lhs).astype(lhs.dtype)`, then the product).
        rewrite = (fn if fn is None or compute == jnp.dtype(lhs.dtype)
                   else functools.partial(_in_dtype, fn, jnp.dtype(lhs.dtype)))
        hooks = Hooks(rewrite, axes, epilogue, epilogue_axes, prologue_broadcast=broadcast, ranges=parts)
        # Promoted and summed as a rounding epilogue stores.
        summed = _summed_dtype(epilogue, out_dtype, epilogue_arrays, epilogue_axes)
        called = functools.partial(grouped_matmul.tgmm_call, sizes=group_sizes, prologue_operands=sides,
                                   gather=tables if tabled else None, interpret=interpret, dense=dense,
                                   epilogue_operands=epilogue_arrays)
        # An fp32 product above the default precision: its bf16 parts formed by its launch (row 16795), else
        # each pair's launch (`_in_parts`; rows a prologue rewrites, one part), else XLA's program, refused.
        counts = part_counts(lhs.dtype, rhs.dtype, precision)
        product = declared(compute, precision, outputs=(summed,), operands=(lhs.dtype, rhs.dtype),
                           formed=counts is not None)
        own = called(lhs.astype(compute), rhs.astype(compute), out_dtype=out_dtype, hooks=hooks,
                     promoted=product.promoted, summed_as=summed)
        if counts is not None and not _parts_launched(own, product, whole=whole):
            product = declared(compute, precision, outputs=(summed,), operands=(lhs.dtype, rhs.dtype))
            parted = declared(jnp.bfloat16, precision, outputs=(jnp.float32,))
            # A part's launch takes no epilogue nor its sides: the epilogue runs once on the parts' sum.
            if (prologue is None or counts[0] == 1) and _parts_launched(called(
                    lhs.astype(jnp.bfloat16), rhs.astype(jnp.bfloat16), out_dtype=jnp.float32,
                    hooks=Hooks(fn, axes, prologue_broadcast=broadcast, ranges=parts),
                    promoted=parted.promoted, epilogue_operands=()), parted, whole=whole):
                def part(left, right, epilogue, prior, axes, dtypes):
                    # A kernel gradient takes no epilogue: the earlier parts' sum is added after.
                    del epilogue, axes, dtypes
                    out = _gemm_t(left, right, None if dense else group_sizes, prologue, prologue_arrays,
                                  prologue_axes, out_dtype=jnp.float32, precision=precision,
                                  interpret_on_cpu=interpret_on_cpu, gather=tables if tabled else None)
                    return out + prior[0] if prior else out
                summed = _in_parts(part, lhs, rhs, counts, None, (), (), (jnp.dtype(jnp.float32),))
                return _stored_through(epilogue, summed, out_dtype, (epilogue_arrays, epilogue_axes))
        launch = grouped_matmul.launched(*own, product=product, whole=whole)  # one product, never apart
        direct = not interpret and not targets.tpu(generation.gpu_target())
        if callable(launch) and not _UNBUILT.get():
            return launch()
        if launch is not None:  # a launch weighed unbuilt, or the whole call's (`XLA`), its tables kept
            return portable(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays,
                        direct_bf16=direct)
        if tabled:
            # No launch reads the rows where they lie (an fp32 call's, mma.sync's): gathered first (ranges
            # formed, `_formed_rows`), the grouped launches taking the product, never XLA's ragged dot (5213).
            if isinstance(prologue, Parted) and tables[0] is not None:
                formed = _formed_rows(prologue, lhs, tables[0], prologue_arrays, prologue_axes, group_sizes)
                return _gemm_t(formed, rhs, group_sizes, None, (), (), out_dtype=out_dtype,
                               precision=precision, interpret_on_cpu=interpret_on_cpu,
                               gather=(None, tables[1]), epilogue=epilogue,
                               epilogue_sides=(epilogue_arrays, epilogue_axes))
            rows, columns = _gathered((lhs, rhs), tables)
            return kernel(rows, columns, group_sizes, prologue_arrays, (None, None), epilogue_arrays,
                          interpret=interpret)
        return portable(lhs, rhs, group_sizes, prologue_arrays, tables, epilogue_arrays,
                        direct_bf16=direct)

    from .templates.gemm import batched

    call = batched.batched_gemm_t(
        lambda *a: xla_products.dispatched(tuning.one_call(kernel), portable, interpret_on_cpu, *a),
        lambda lf, rf, s, pa, ep, *, dense: _gemm_t(lf, rf, None if dense else s, prologue, pa, prologue_axes,
                                                    out_dtype=out_dtype, precision=precision,
                                                    interpret_on_cpu=interpret_on_cpu, epilogue=epilogue,
                                                    epilogue_sides=ep),
        portable, dense=dense, prologue=(prologue, prologue_axes), epilogue_axes=epilogue_axes)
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


def _gradients_together(multiplied: tuple, d_products: tuple, matrices: tuple, given: tuple, group_sizes,
                        compute, works: tuple, plain: dict, *,
                        epilogue: MatrixCotangent | ColumnLocal | None = None,
                        out_dtype=None) -> list | None:
    """The kernel gradients of a call's matrices, a pair's or those side by side, from one launch over their
    cotangents side by side (`gemm_route.kernel_gradients_beside`: each cotangent's column tiles reading the
    rows as its own launch would, one launch's ramp and tail for them all), at their table where gathered (a
    mixture's gate and up over its tokens where they lie), each in its matrix's own shape; None
    where any is not the plain one `_made_kernel_gradient` forms apart (a prologue, the cotangents' table, a
    stack's matrix, a transposed one, a wider cotangent, a dtype of its own, an output no reverse pass
    reaches), each then its own; matrices their groups share (`shares_matrix`) over one group of the routed
    rows, as each one's own launch takes them. Through `epilogue` where given into `out_dtype`
    (`_matrix_hooked`'s: its matrices' cotangents' consumers), refused (`KernelRefused`) where Mosaic GPU's
    launch takes them apart."""
    rows, prologue = multiplied[0], multiplied[1]
    table, read = plain['tables']
    if (len(matrices) < 2 or prologue is not None or read is not None
            or plain['first'] is not None or plain['transpose_rhs'] or any(work is not None for work in works)
            or any(d is None for d in d_products) or len({matrix.dtype for matrix in matrices}) > 1):
        return None
    from dew.nn.kernels.gemm_route import kernel_gradients_beside

    outs = kernel_gradients_beside(
        rows.astype(compute), tuple(d_products), _gradient_sizes(matrices[0], group_sizes, plain)[0], table,
        out_dtype=matrices[0].dtype if out_dtype is None else out_dtype, precision=plain['precision'],
        interpret_on_cpu=plain['interpret_on_cpu'], epilogue=epilogue)
    return [as_given(out, own) for out, own in zip(outs, given, strict=True)]


@dataclasses.dataclass(eq=False)
class PackedCase:
    """An NVFP4 product as its selector reads it (`NVFP4`): the tile the template's packed launch plans for
    it on the target (`grouped_quantized.MosaicPackedGmm`, `plan`'s), None where it plans none, planned only
    where the selector weighs the packed kernel (`gemm_words.WordPackedCase`'s rule); its `rows`, and whether
    its operands are whole arrays (`whole`: no mesh or placement splits them, `launched_whole`), which the
    packed launch reads one device's of whole."""

    plan: Callable[[], tiling.Tiles | None]
    rows: int
    whole: bool = True

    @functools.cached_property
    def tile(self) -> tiling.Tiles | None:
        return self.plan()

    @property
    def cell(self) -> tuple[str, PackedRows]:
        """The cell a receipt measures (`selection.Celled`): the device's generation and the call's size
        (`PackedRows`)."""
        return (generation.device_generation(),
                PackedRows.DECODE if self.rows <= NVFP4_DECODE_ROWS else PackedRows.PREFILL)


PACKED = selection.Kernel[PackedCase]('packed', (
    selection.Requirement(
        'placement', lambda case: case.whole, "a mesh axis splits the product's operands, and the packed "
        "launch sees whole arrays (row 11642)", 'ledger 1306'),
    selection.Requirement(
        'planned', lambda case: case.tile is not None, "the template plans no tile of the packed "
        "product here: a Mosaic GPU family's, its depth whole 256s and its width whole 64-column tiles",
        'ledger 3621'),
))
"""The packed kernel: the template's mainloop decoding each stage of the packed matrix in place."""


NVFP4: selection.Op[PackedCase] = selection.Op(generation.Choice.NVFP4, (
    PACKED, selection.Kernel('xla', (), generic=True)), lambda case: 'xla',
    declared={cell: (PACKED, receipt) for cell, receipt in NVFP4_CELLS.items()})
"""An NVFP4 product's selector (`nvfp4_product`): the matrix decoded once a call and its product (`gemm`),
but the template's mainloop decoding each stage of the packed matrix in place (`mosaic_gpu.gmm`'s `scales`)
where a receipt measured it faster (a decode-sized call on an A100 or an H100: `NVFP4_CELLS`) or it is
named (`generation.chosen(nvfp4='packed')`), and it plans a tile."""


def nvfp4_product(lhs: jax.Array, matrix: NvFp4, group_sizes: jax.Array | None = None,
                  gather: jax.Array | Gather | None = None, *, layer: jax.Array | None = None, out_dtype,
                  interpret_on_cpu: bool = False) -> jax.Array:
    """`lhs · W` of an NVFP4 matrix `W` (`NvFp4`), its weights frozen (a quantized checkpoint's): `lhs`
    rounded to bfloat16, each value of `W` decoded exactly to bfloat16 (`NvFp4.decoded`, its block's scale
    applied, 2^8 owed), the products summed in fp32, each step's apart (`templates.product.promoted`, row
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
    and elsewhere the layer's bank alone is decoded."""
    from dew.nn.kernels import grouped_quantized

    if layer is not None and group_sizes is None:
        raise ValueError("a stack of banks' layer is a grouped call's")
    # The packed launch reads a plain table: a `Gather`'s rows formed in XLA.
    gather = None if gather is None else gather_rows(gather)
    matrix.admitted()
    bank = matrix if layer is None else matrix.layer(layer)
    # Held as given, frozen and grouped where read (`_packed_launch`, `_layer_decoded`; row 14220).
    words, scales = jnp.asarray(matrix.words), jnp.asarray(matrix.scales)
    # A matrix whose words hold depths past its own (`NvFp4.depth`: zero codes under zero scales) multiplies
    # zero rows there on the packed launch, which walks its words whole (and reads its rows whole,
    # `launched_whole`); its decode is its own depth's.
    past = 8 * words.shape[-1] - lhs.shape[-1]
    rows = jax.ShapeDtypeStruct((lhs.shape[0], lhs.shape[1] + past), jnp.bfloat16)
    launch = grouped_quantized.MosaicPackedGmm()
    count = rows.shape[0] if gather is None else gather.shape[0]
    sizes = jnp.asarray([count], jnp.int32) if group_sizes is None else group_sizes.astype(jnp.int32)
    first = None if layer is None else jnp.asarray(layer, jnp.int32) * sizes.shape[0]
    # The launch's matrix: the bank grouped as it lies, its words' whole depth (`NvFp4`, each factor deferred
    # to the epilogue).
    unit = jax.ShapeDtypeStruct(grouped_shape(words.shape)[:1], jnp.float32)
    banked = jax.tree.unflatten(jax.tree.structure(dataclasses.replace(matrix, depth=None)),
                                [grouped_spec(words), grouped_spec(scales), unit])
    rows_spec, sizes_spec, first_spec, gather_spec = _abstract(rows, sizes, first, gather)
    bound = launch.bind(rows_spec, banked, sizes_spec, (), (), None, first_spec, gather_spec,
                        out_dtype='float32', trans_rhs=False, interpret=interpret_on_cpu,
                        dense=group_sizes is None, exact_sums=True)
    case = PackedCase(functools.partial(_planned, launch, bound), count,
                      whole=launched_whole(lhs, words, scales, sizes, gather, first))
    if selection.select(NVFP4, case).kernel == 'packed':
        assert case.tile is not None, "the selector names the packed kernel where it plans a tile"
        product: Callable[..., jax.Array] = functools.partial(
            _packed, launch=launch, interpret=interpret_on_cpu, dense=group_sizes is None)
        operands = (words, scales, sizes, gather, first)
        finished = _packed_finish(launch, bound, bank, count, dense=group_sizes is None,
                             interpret_on_cpu=interpret_on_cpu)
        held = lhs if not past else jnp.pad(lhs, ((0, 0), (0, past)))
    else:
        finished, held = None, lhs
        # Each product of two bfloat16 values is exact in fp32, so the default precision is the exact
        # product's, whatever precision the program defaults to (`decoded_product`, the bank decoded in it).
        product = functools.partial(decoded_product, interpret_on_cpu=interpret_on_cpu)
        operands = (bank, group_sizes, gather)
    # The frozen tensor scale (a matrix's, its columns', a group's: each row its group's, in `factored`) and
    # the owed 2^8.
    scale = jax.lax.stop_gradient(jnp.asarray(bank.scale, jnp.float32))
    return factored(product, operands, scale, held, groups=None if group_sizes is None else sizes,
                    owed=bits.NVFP4_OWED, finished=finished).astype(out_dtype)


def _packed_finish(launch, bound, bank: NvFp4, count: int, *, dense: bool, interpret_on_cpu: bool):
    """A bank's packed product finished in its launch's epilogue (row 13743): its experts' column scales and
    the owed 2^8 (`factored.owed_product`), the measured case, whose finish after the launch
    gathers each row's expert's columns slower. None elsewhere: a matrix's scale (XLA's
    output conversion takes it free; the epilogue slowed it), a bank's scalar scales (their
    gather unmeasured), a decode's rows, interpreted, a TPU's or a placed scale."""
    if (_UNBUILT.get() or dense or not bank.columned or bank.shape[0] < 2
            or xla_products.interpreted(interpret_on_cpu) or targets.tpu(generation.gpu_target())
            or count <= NVFP4_DECODE_ROWS or not launched_whole(bank.scale)):
        return None
    # Its side the experts' column scales as they lie, each tile reading its group's columns.
    hooks = Hooks(epilogue=functools.partial(owed_product, owed=bits.NVFP4_OWED),
                  epilogue_axes=((GROUPS, 'columns'),))
    finishing = {name: value for name, value in bound.arguments.items() if name not in ('hooks', 'interpret')}
    finishing['epilogue_operands'] = (jax.eval_shape(jnp.asarray, bank.scale),)
    # An optional form, bound as its native launch is (uninterpreted): a pin the hooked call cannot take, or
    # no tile of it, keeps the plain launch.
    hooked = launch.bind(**finishing, hooks=hooks, interpret=False)
    if launch.pin_refuses(hooked) or _planned(launch, hooked) is None:
        return None

    def finish(rows, words, scales, sizes, gather, first, factor, groups):
        def owed(product):
            return owed_product(product, per_row(factor, groups, product.shape[0]), bits.NVFP4_OWED)

        def kernel(*operands, interpret: bool):  # interpreted on the CPU: the plain launch, the exact finish
            if not interpret:
                return _packed_launch(launch, *operands, interpret=False, dense=dense, hooks=hooks)
            return owed(_packed_launch(launch, *operands[:-1], interpret=True, dense=dense))

        def portable(*operands):
            return owed(_packed_portable(*operands[:-1]))

        return xla_products.dispatched(kernel, portable, interpret_on_cpu, rows, words, scales, sizes, gather,
                                       first, factor)

    return finish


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


def _packed_launch(launch, rows, words, scales, sizes, gather, first, *sides, interpret: bool, dense: bool,
                   hooks: Hooks = NO_HOOKS) -> jax.Array:
    """The packed launch of the rows (`gather`'s) by the matrices' words and block scales (grouped, frozen,
    a stack's layer's from `first`) in fp32, its sums exact, through `hooks`' epilogue over any `sides`."""
    bank = _undeferred(*(jax.lax.stop_gradient(as_groups(field)) for field in (words, scales)))
    return launch(rows, bank, sizes, (), sides, None, first, gather, hooks=hooks,
                  out_dtype='float32', trans_rhs=False, interpret=interpret, dense=dense, exact_sums=True)


def _layer_decoded(words, scales, sizes, first) -> jax.Array:
    """The bank's matrices decoded (grouped, frozen), a stack's layer's alone (from `first`)."""
    words, scales = (jax.lax.stop_gradient(as_groups(field)) for field in (words, scales))
    if first is not None:
        words, scales = (jax.lax.dynamic_slice_in_dim(each, first, len(sizes)) for each in (words, scales))
    return _undeferred(words, scales).decoded()


def _packed_portable(rows, words, scales, sizes, gather, first) -> jax.Array:
    """The packed product's portable arm: the rows (`gather`'s) times the matrices decoded, each product
    exact (the default precision the exact one's), summed in fp32."""
    matrices = _layer_decoded(words, scales, sizes, first)
    return xla_products.xla_ragged_dot(rows if gather is None else rows[gather], matrices, sizes,
                                       precision=jax.lax.Precision.DEFAULT,
                                       preferred_element_type=jnp.float32)


def _packed(rows: jax.Array, words: jax.Array, scales: jax.Array, sizes: jax.Array, gather, first,
            launch: grouped_quantized.MosaicPackedGmm, interpret: bool, *, dense: bool) -> jax.Array:
    """The packed matrices' product in fp32 (`nvfp4_product`'s packed kernel, `words` and `scales` led by
    their group axis, `sizes` each group's rows, `gather` the rows of `rows` they are where given, `first`
    the matrix of a stack the first group reads where given, `gmm`'s): the
    template's mainloop, each stage of `words` and `scales` decoded in place (`mosaic_gpu.gmm`'s `scales`),
    differentiable at every order as `gemm` is (bound by its meaning, `derivatives.bind`): its tangent the
    decoded product's in XLA, its reverse mode the rows' gradient through the decoded values, summed back
    into the rows a gather read (the frozen words, scales, sizes and table taking none). It runs through
    `launch` (`grouped_quantized.MosaicPackedGmm`), whose config a pin or a stored pick may name."""
    if _UNBUILT.get():
        return _packed_portable(rows, words, scales, sizes, gather, first)

    kernel = functools.partial(_packed_launch, launch, dense=dense)

    def value(rows, words, scales, sizes, gather, first):
        # The launch where the call lowers for CUDA, interpreted on a CPU where asked, the decoded values'
        # product elsewhere (`_packed_portable`, the tangent's too), as every launch of gemm's: a CPU
        # process's call lowered the launch for its CPU uninterpreted (row 8492: "Only interpret mode is
        # supported on CPU backend").
        return xla_products.dispatched(kernel, _packed_portable, interpret, rows, words, scales, sizes,
                                       gather, first)

    def backward(saved, operands, cotangent, live):
        # The cotangent at its own precision times the decoded values' transpose, rounded once to the rows',
        # each gathered row's summed back into the row it read: the fp32 cotangent as its bfloat16 parts
        # (`_bf16_parts`: their sum it exactly, a finite value past bfloat16's largest saturating into the
        # parts, not rounding to infinity), each part's product with the bfloat16 values exact and summed in
        # fp32, the parts' sums added in fp32 (narrowed to bfloat16 first, 1 - 511/512 summed to 0).
        del saved
        rows, words, scales, sizes, gather, first = operands
        matrices = _layer_decoded(words, scales, sizes, first)
        d_rows = wide_transpose(cotangent, matrices[0] if dense else matrices, None if dense else sizes,
                                interpret_on_cpu=interpret)
        if gather is not None:
            d_rows = jnp.zeros(rows.shape, d_rows.dtype).at[gather].add(d_rows)
        leaves = (d_rows.astype(rows.dtype), zero_from_primal(words), zero_from_primal(scales),
                  zero_from_primal(sizes), *(() if gather is None else (zero_from_primal(gather),)),
                  *(() if first is None else (zero_from_primal(first),)))
        return tuple(leaves[index] for index in live)

    differentiable = bind(Statement("test_an_nvfp4_products_kernels_hold_every_order",
                                    meaning=_packed_portable),
                          Realization(value, launch=True, pulled=backward))
    return differentiable(rows, words, scales, sizes, gather, first)


@dataclasses.dataclass(frozen=True)
class ScaledCase:
    """A scaled product as its selector reads it (`BLOCKWISE_FP8`, `MXFP8`, `NVFP4_BLOCK_OP`): the tile the
    template's launch plans for it on the target (`mosaic_gpu.gmm`'s `step_scales` or `mx_scales`), None
    where it plans none, planned (`planned`) once and only where its selector weighs the template (`tile`),
    whether the launch hands its epilogue off at that tile (`handed`); and whether its launch reads its
    operands whole (`whole`, `launched_whole`), as a launch with no partitioning rule must."""

    planned: Callable[[], tiling.Tiles | None]
    handed: Callable[[tiling.Tiles | None], bool] = lambda tile: False
    whole: bool = True

    @functools.cached_property
    def tile(self) -> tiling.Tiles | None:
        return self.planned()

    @property
    def hook_handoff(self) -> bool:
        return self.handed(self.tile)


_PLACED_WHOLE = selection.Requirement[ScaledCase](
    'placement', lambda case: case.whole, "a mesh axis splits the scaled product's operands, and the "
    "launch sees whole arrays", 'ledger 1306')
"""A scaled launch reads its operands whole (`launched_whole`), as its partitioning rule-less launch does."""

_WHOLE_HOOK = selection.Requirement[ScaledCase]('hook domain', lambda case: not case.hook_handoff,
                                    "the dense epilogue needs rows or columns outside this fragment",
                                    'ledger 15063', kind='handoff')

STEP_SCALED = selection.Kernel[ScaledCase]('mosaic', (_PLACED_WHOLE, _WHOLE_HOOK, selection.Requirement(
    'planned', lambda case: case.tile is not None, "the template plans no step-scaled tile here: an FP8 "
    "product on warpgroup MMA or tcgen05's scaled windows, its matrix K-major, a step 128 deep, its column "
    "scales each a column's or a multiple of its tile's columns", 'ledger 4518'),))
BLOCKWISE_FP8: selection.Op[ScaledCase] = selection.Op(generation.Choice.BLOCKWISE_FP8, (
    STEP_SCALED, selection.Kernel('xla', (), generic=True)))
"""A blockwise-scaled FP8 product's selector (`blockwise_fp8_product`, its kernel gradient, an epilogue's
several outputs): the template's walk (`STEP_SCALED`, `mosaic_gpu.gmm`'s `step_scales`) wherever it plans a
tile, else the scaled blocks summed in XLA (`xla_products.step_scaled`). XLA's arm runs a product a 128-deep
block, each block's partial read and written whole: a GH200's template walk ran the forward at 0.020x to
0.037x XLA's arm at DeepSeek-V3's and Qwen3-30B-A3B's routed products, check 1 green against cuBLASLt's
per-block FP8 GEMM, and the gradient and the several outputs walk the same steps."""


def blockwise_fp8_product(lhs: jax.Array, kernel: jax.Array, group_sizes: jax.Array, row_scales: jax.Array,
                          column_scales: jax.Array, *, out_dtype, interpret_on_cpu: bool = False
                          ) -> jax.Array:
    """Each group's rows of `lhs` (FP8 codes, `[rows, depth]`) times its matrix of `kernel` (FP8 codes,
    K-major `[groups, width, depth]`, as Hopper's FP8 tensor cores read it), each 128-deep block's partial,
    summed exactly in fp32, times its rows' scales (`row_scales`, `[depth / 128, rows]`) and its group's
    column scales (`column_scales`, `[groups, depth / 128, width / c]`, a scale every `c` columns: 128 a
    weight block's, 1 a column's) before it is added, rounded once to `out_dtype`: DeepSeek-V3's
    blockwise FP8 product (1 x 128 activation tiles, 128 x 128 weight blocks; row 4518). Its forward alone:
    a recipe's gradients are their own FP8 products of requantized operands (row 2513). Its selector
    (`BLOCKWISE_FP8`) runs the template's exactly summed walk where it plans a tile, else XLA's."""
    (out,) = _blockwise_fp8(lhs, kernel, group_sizes, row_scales, column_scales,
                            dtypes=(jnp.dtype(out_dtype),), interpret=interpret_on_cpu)
    return out


def blockwise_fp8_finished(lhs: jax.Array, kernel: jax.Array, group_sizes: jax.Array, row_scales: jax.Array,
                           column_scales: jax.Array, *, epilogue: Hook, out_dtypes: tuple,
                           out_forms: tuple | None = None, dense: bool = False,
                           interpret_on_cpu: bool = False) -> tuple[jax.Array, ...]:
    """`blockwise_fp8_product`'s fp32 sums through `epilogue`, its several outputs in `out_dtypes` (the
    template's epilogue, XLA's the same function of its sums: a next product's rows quantized from them,
    `quantized.QuantizedRows`, row 8547), each stored as `out_forms` states (`Hooks.out_forms`: an
    output broadcast across each block's columns stored one value a row a block, transposed, as a next
    blockwise product reads its rows' scales). `dense`: its one group covers every row (a padded chain's,
    `projections.chain`), which a transposed form's stores need (`quantized.forms_refusal`).
    The epilogue's side operands (`hooks.Side`s on the output's `('rows', 'columns')`, `sides.finished`), its
    side tiles, which it takes after the sum (a gated MLP's rounded gate product, its up product's SwiGLU
    taken here, row 12689)."""
    finish, tiles = hook_sides.finished(epilogue)
    return _blockwise_fp8(lhs, kernel, group_sizes, row_scales, column_scales,
                          dtypes=tuple(jnp.dtype(dtype) for dtype in out_dtypes), epilogue=finish,
                          sides=tiles, out_forms=out_forms, dense=dense, interpret=interpret_on_cpu)


def _blockwise_fp8(lhs, kernel, group_sizes, row_scales, column_scales, *, dtypes: tuple,
                   epilogue: Callable | None = None, sides: tuple = (), out_forms: tuple | None = None,
                   dense: bool = False, interpret: bool) -> tuple[jax.Array, ...]:
    """The blockwise FP8 product's outputs (`blockwise_fp8_product`'s, `blockwise_fp8_finished`'s), each a
    tuple's: the template's step-scaled walk where its selector names it, else XLA's."""
    from dew.nn.kernels import grouped_quantized

    sizes_spec = jax.ShapeDtypeStruct(group_sizes.shape, jnp.int32)
    launch = grouped_quantized.MosaicStepScaledGmm()
    per = kernel.shape[1] // column_scales.shape[-1]
    # Its outputs' forms, refused as every route's where no several outputs state them (`forms_of`).
    out_forms = quantized.forms_of(out_forms, dtypes) or None
    several = epilogue is not None
    hooks = NO_HOOKS if not several else Hooks(
        epilogue=epilogue, epilogue_axes=(hook_sides.LAUNCH_AXES['epilogue'],) * len(sides),
        out_dtypes=tuple(dtype.name for dtype in dtypes), out_forms=out_forms)
    stored = dtypes[0].name if several else 'float32'
    if dense and group_sizes.shape != (1,):
        raise ValueError(f"a dense blockwise product is one group's, not {group_sizes.shape[0]}")
    # A column scale covers each column, or whole weight blocks of them, which a column tile falls within.
    bound = (launch.bind(*_abstract(lhs, kernel), sizes_spec, out_dtype=stored, trans_rhs=True,
                         interpret=interpret, exact_sums=True, scales=_abstract(row_scales, column_scales),
                         hooks=hooks, dense=dense, epilogue_operands=_abstract(*sides))
             if per == 1 or per % SCALE_DEPTH == 0 else None)

    def portable(lhs, kernel, sizes, row_scales, column_scales):
        # Each product of two FP8 values is exact in bfloat16's range and in fp32.
        matrices = jnp.swapaxes(kernel, 1, 2).astype(jnp.bfloat16)
        return xla_products.step_scaled(lhs.astype(jnp.bfloat16), matrices, sizes, row_scales,
                                        column_scales, precision=jax.lax.Precision.DEFAULT)

    def mosaic(lhs, kernel, sizes, row_scales, column_scales, *sides, interpret):
        out = launch(lhs, kernel, sizes.astype(jnp.int32), out_dtype=stored, trans_rhs=True,
                     interpret=interpret, exact_sums=True, scales=(row_scales, column_scales), hooks=hooks,
                     dense=dense, epilogue_operands=sides)
        return tuple(out) if several else _finished(out, sides, epilogue, dtypes, out_forms)

    def portable_finished(lhs, kernel, sizes, row_scales, column_scales, *sides):
        return _finished(portable(lhs, kernel, sizes, row_scales, column_scales), sides, epilogue, dtypes,
                         out_forms)

    case = _scaled_case(launch, lambda: bound,
                        whole=launched_whole(lhs, kernel, group_sizes, row_scales, column_scales, *sides))
    return _scaled_run(selection.select(BLOCKWISE_FP8, case), case, mosaic, portable_finished, interpret, lhs,
                       kernel, group_sizes, row_scales, column_scales, *sides)


def _finished(summed: jax.Array, sides: tuple, epilogue: Callable | None, dtypes: tuple,
              out_forms: tuple | None) -> tuple[jax.Array, ...]:
    """A scaled product's fp32 sums in XLA through its launch's `epilogue` (none: the sums), each output in
    its dtype and form (`quantized.stored`): the template's epilogue's outputs, the same function of its
    sums (`blockwise_fp8_finished`'s, `nvfp4_block_finished`'s)."""

    outputs = summed if epilogue is None else epilogue(summed, *sides)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    forms = out_forms or (None,) * len(dtypes)
    return tuple(quantized.stored(value.astype(dtype), form)
                 for value, dtype, form in zip(outputs, dtypes, forms, strict=True))


def blockwise_fp8_kernel_gradient(lhs_t: jax.Array, rhs_t: jax.Array, group_blocks: jax.Array,
                                  row_scales: jax.Array, column_scales: jax.Array, *, out_dtype,
                                  interpret_on_cpu: bool = False) -> jax.Array:
    """Each group's rows of `lhs_t` (FP8 codes, `[depth, rows]`, the rows contiguous) times its rows of
    `rhs_t` (FP8 codes, `[width, rows]`), contracted over the rows: `[groups, depth, width]` in `out_dtype`,
    each 128-row block's partial, summed exactly in fp32, times its depth rows' scales (`row_scales`,
    `[rows / 128, depth]`) and its columns' (`column_scales`, `[rows / 128, width]`) before it is added to
    its group's sum: a blockwise FP8 recipe's kernel gradient (DeepSeek-V3's, row 4518). Group `g` holds
    `group_blocks[g]` whole 128-row blocks, in order (a recipe pads each group's rows to them, DeepGEMM's
    contiguous layout), so no block straddles groups. Its selector (`BLOCKWISE_FP8`) runs the template's
    rows-contiguous kernel gradient wherever it plans a tile (`mosaic_tgmm.tgmm`'s `k_major`), else XLA's."""
    from dew.nn.kernels import grouped_quantized

    launch = grouped_quantized.MosaicStepScaledTgmm()
    # Bound as the call it is, its operands' rows first as a kernel gradient states them: abstract shapes
    # alone during planning so transposes and scaled counts run only in the chosen branch.
    lhs_spec = jax.ShapeDtypeStruct((lhs_t.shape[1], lhs_t.shape[0]), lhs_t.dtype)
    rhs_spec = jax.ShapeDtypeStruct((rhs_t.shape[1], rhs_t.shape[0]), rhs_t.dtype)
    sizes_spec = jax.ShapeDtypeStruct(group_blocks.shape, jnp.int32)
    case = ScaledCase(lambda: _planned(launch, launch.bind(
        lhs_spec, rhs_spec, sizes_spec, out_dtype='float32', interpret=interpret_on_cpu, exact_sums=True,
        step_scales=_abstract(row_scales, column_scales))),
        whole=launched_whole(lhs_t, rhs_t, group_blocks, row_scales, column_scales))

    def mosaic(lhs_t, rhs_t, group_blocks, row_scales, column_scales, *, interpret):
        return launch(lhs_t.T, rhs_t.T, (group_blocks * SCALE_DEPTH).astype(jnp.int32), out_dtype='float32',
                      interpret=interpret, exact_sums=True, step_scales=(row_scales, column_scales))

    return _scaled_run(selection.select(BLOCKWISE_FP8, case), case, mosaic, _blocks_summed, interpret_on_cpu,
                       lhs_t, rhs_t, group_blocks, row_scales, column_scales).astype(out_dtype)


def _scaled_run(route: generation.Route, case: ScaledCase, mosaic: Callable, portable: Callable,
                interpret: bool, *operands):
    """A scaled call of `operands` on its published `route`: the template's launch (`mosaic`, dispatched
    with `portable` another platform's) where the route names it, its tile planned; else `portable`."""
    if route.kernel != 'mosaic':
        return portable(*operands)
    assert case.tile is not None, "the selector names the template where it plans a tile"
    return xla_products.dispatched(mosaic, portable, interpret, *operands)


def _abstract(*arrays) -> tuple:
    """Each of `arrays` (None for none) as its shape and dtype, as a launch's planning binds them
    (`_planned`)."""
    return tuple(None if array is None else jax.ShapeDtypeStruct(array.shape, array.dtype)
                 for array in arrays)


def _scaled_case(launch, binding, *, whole: bool) -> ScaledCase:
    """`launch`'s scaled call as its selector reads it (`ScaledCase`), bound by `binding` (None where no
    launch takes it) and its tile planned only where the selector weighs the template; `whole`, whether the
    launch reads its operands whole (`launched_whole`)."""
    def handed(tile) -> bool:
        # A scaled launch hands no epilogue off (`HANDED_EPILOGUE`): one no fragment computes runs on XLA's
        # sums (row 15323), as one the launch's fragment cannot span does (row 15063).
        call = binding()
        return call is not None and (call.arguments['hooks'].handed is not None or (
            tile is None and launch.lacks_hook_span(call, generation.gpu_target())))

    return ScaledCase(lambda: None if (call := binding()) is None else _planned(launch, call), handed, whole)


def _planned(launch, bound) -> tiling.Tiles | None:
    """The tile `launch` plans for the call it is `bound` to on the target (its derived tile, its allocations
    its kernel's), None where it takes none: derived once (`eligible_tile`)."""
    return launch.eligible_tile(bound, generation.gpu_target())


def _blocks_summed(lhs_t, rhs_t, group_blocks, row_scales, column_scales) -> jax.Array:
    """`blockwise_fp8_kernel_gradient`'s portable arm: each 128-row block's scaled partial as the blockwise
    product's portable arm forms one (`xla_products.step_scaled`: the block's FP8 values' products,
    exact in bfloat16, summed into fp32 by the ragged dot XLA folds into no FP8 GEMM, then its depth rows'
    and columns' scales), added in order into its group's fp32 sum. A dot of the widened codes was folded
    by XLA into cuBLASLt's narrower-summing FP8 GEMM under deterministic ops, far further from float64 on
    a GH200."""
    depth, width, blocks = lhs_t.shape[0], rhs_t.shape[0], row_scales.shape[0]
    groups = group_blocks.shape[0]
    owner = jnp.repeat(jnp.arange(groups), group_blocks, total_repeat_length=blocks)
    every_row = jnp.asarray([depth], jnp.int32)

    def block(index, total):
        rows = jax.lax.dynamic_slice_in_dim(lhs_t, index * SCALE_DEPTH, SCALE_DEPTH, axis=1)
        columns = jax.lax.dynamic_slice_in_dim(rhs_t, index * SCALE_DEPTH, SCALE_DEPTH, axis=1)
        # The block as a one-block product: the depth's rows its rows, the block's columns its one matrix.
        scaled = xla_products.step_scaled(rows, columns.T[None], every_row, row_scales[index][None],
                                            column_scales[index][None, None])
        return total.at[owner[index]].add(scaled)

    return jax.lax.fori_loop(0, blocks, block, jnp.zeros((groups, depth, width), jnp.float32))


def _block_scaled_op(choice: generation.Choice, product: str, *,
                     planned_kind: str = 'capability') -> selection.Op[ScaledCase]:
    """A block-scaled product's selector (`_block_scaled`): the template's products scaling each block in
    the instruction wherever it plans a tile (a family whose products take block scales, tcgen05's on
    Blackwell, whole 128s of rows, columns and depth: B300 receipts timed it faster than the decoded product
    at the MLP projections and on par at every other shape timed), tried first as any call's; else the
    decoded operands' product in XLA. `product` names the format in its refusal; `planned_kind`, its
    unplanned tile's requirement kind (`selection.Requirement`: a 'handoff' passes a call naming the
    template on to the op's next kernel, a 'capability' refuses it)."""
    planned = selection.Requirement[ScaledCase](
        'planned', lambda case: case.tile is not None,
        f"the template plans no block-scaled tile here: {product} on a family whose products take block "
        "scales (tcgen05's), whole 128s of rows, columns and depth", 'ledger 4519', kind=planned_kind)
    template = selection.Kernel[ScaledCase]('mosaic', (_PLACED_WHOLE, _WHOLE_HOOK, planned))
    return selection.Op(choice, (template, selection.Kernel('xla', (), generic=True)), None)


MXFP8 = _block_scaled_op(generation.Choice.MXFP8, "an MX product")
"""An MX product's selector (`mxfp8_product`, `_block_scaled_op`)."""

BLOCKWISE_MX = _block_scaled_op(generation.Choice.BLOCKWISE_FP8, "a blockwise FP8 product's MX form",
                                planned_kind='handoff')
"""The blockwise FP8 recipe's products on Blackwell's block-scaled tensor cores (`projections.as_mx`: each
power-of-two block scale its 32-deep blocks' E8M0), its choice and routes the recipe's own (`BLOCKWISE_FP8`):
named or pinned as the recipe is, the step-scaled walk's selector deciding wherever this plans no tile, a
call naming the template there too (Hopper's, whose warpgroup MMA takes no block scales: its unplanned tile
a handoff)."""


def mxfp8_product(lhs: MxFp8, matrices: MxFp8, group_blocks: jax.Array, *, out_dtype,
                  interpret_on_cpu: bool = False, gather: jax.Array | None = None,
                  decoded=jnp.float32, taken: Taken[_Scaled] | None = None) -> jax.Array:
    """Each group's rows of `lhs` (`[rows, depth]`) times its matrix of `matrices` (`[groups, width, depth]`,
    K-major), both MXFP8 (`MxFp8`): each value its code times its 32 depths' scale, every product exact in
    fp32, summed in fp32 and rounded once to `out_dtype` (row 4519). Group `g` holds `group_blocks[g]` whole
    128-row blocks, in order (the block scales' tiles), the rows past them zero. Its selector (`MXFP8`) runs
    the template on Blackwell's block-scaled tensor cores wherever it plans a tile (`mosaic_gpu.gmm`'s
    `mx_scales`), else the decoded operands' product in XLA. `gather`, int32 `[rows]`, makes the rows `lhs`'s
    rows at its entries (`gemm`'s `gather`, a mixture of experts' tokens): their codes read where they lie,
    their scales by the same table (`_block_scaled`). `decoded`, the dtype XLA's arm decodes the values in:
    bfloat16 where the codes were quantized from 16-bit values, each exact in it
    (`projections.mxfp8_projection`'s), float32 for any other operand (a least scale's subnormal codes lie
    below bfloat16's least subnormal)."""
    # Rounded where the sums are: the launch stores `out_dtype`, no fp32 product written and read again.
    (out,) = _block_scaled(lhs, matrices, group_blocks, MXFP8, interpret_on_cpu, gather,
                           dtypes=(jnp.dtype(out_dtype),), decoded=decoded, taken=taken)
    return out


class Taken[P](NamedTuple):
    """A block-scaled call its selector decided for the template from its operands' shapes alone
    (`mxfp8_takes`, `block_scaled_gradient_takes`): the prepared call (`_scaled`'s, or the gradient's launch
    and case) and the route, published where the call runs, so it is neither prepared nor decided twice."""

    prepared: P
    route: generation.Route


def mxfp8_takes(lhs: Laid, matrices: Laid, group_blocks: jax.Array, *, out_dtype, whole: bool,
                interpret_on_cpu: bool = False, op: selection.Op[ScaledCase] = MXFP8
                ) -> Taken[_Scaled] | None:
    """`mxfp8_product` into `out_dtype` on operands laid as `lhs` and `matrices` (their codes and scales
    abstract, `MxFp8.laid`), placed `whole` (`launched_whole` of their sources), as its selector `op`
    decides it (`MXFP8`; the blockwise FP8 recipe's `BLOCKWISE_MX`), published nowhere: the decision
    (`Taken`, which the product's `taken` runs, its route `op`'s) where it runs the template, else None. A
    caller forms its operands' codes only on the route that reads them, its other route's operands its own
    (`projections._mx_backward`'s dequantized kernel gradient)."""
    scaled = _scaled(lhs, matrices, group_blocks, interpret_on_cpu, dtypes=(jnp.dtype(out_dtype),),
                     whole=whole)
    route = selection.decided(op, scaled.case)
    return Taken(scaled, route) if route.kernel == 'mosaic' else None


def block_scaled_gradient_takes(lhs: Laid, rhs: Laid, group_blocks: jax.Array, op: selection.Op, *,
                                whole: bool, out_dtype=jnp.float32, dense: bool = False,
                                interpret_on_cpu: bool = False) -> Taken[tuple] | None:
    """`block_scaled_gradient` on operands laid as `lhs` and `rhs` (their codes and scales abstract,
    `MxFp8.laid`), placed `whole`, stored in `out_dtype`, `dense` as its, as `op` decides it, published
    nowhere: its decision where it runs the template (`Taken`, the gradient's `taken`), else None."""
    prepared = _gradient_case(lhs, rhs, group_blocks, interpret_on_cpu, whole, out_dtype, dense)
    route = selection.decided(op, prepared[1])
    return Taken(prepared, route) if route.kernel == 'mosaic' else None


def block_scaled_gradient(lhs, rhs, group_blocks: jax.Array, op: selection.Op, *, decoded=jnp.bfloat16,
                          out_dtype=jnp.float32, interpret_on_cpu: bool = False,
                          taken: Taken[tuple] | None = None, dense: bool = False) -> jax.Array:
    """Each group's rows of `lhs` and of `rhs`, both block-scaled along their rows (`MxFp8`'s or
    `NvFp4Block`'s `transpose`: codes `[depth, rows]` and `[width, rows]`, each block of rows a scale),
    contracted over the group's rows: `[groups, depth, width]`, every product exact and summed in fp32, stored
    in `out_dtype` (an MX recipe's matrix's, rounded once by the launch's stores, where its sums were stored
    fp32 and converted after, 0.57 ms of a B200 expert layer's 2.1 ms step; fp32 for the tensor scales an
    NVFP4 caller applies apart). Group `g` holds `group_blocks[g]` whole 128-row blocks, in order. Its
    selector `op` (`MXFP8`, `NVFP4_BLOCK_OP`) runs the template's block-scaled kernel gradient on Blackwell's
    tensor cores (`grouped_quantized.MosaicMxTgmm`) wherever it plans a tile, else the operands decoded in
    `decoded` (each value exact in bfloat16 where quantized from 16-bit values) and contracted by `gemm_t`: a
    recipe's grouped kernel gradient, as `mxfp8_product` over the tokens is its one group's; `dense`, its one
    group every row (a launch's stated walk, `tgmm`'s). `taken`, its `block_scaled_gradient_takes`."""
    operands = (lhs.codes, lhs.scales, rhs.codes, rhs.scales, (group_blocks * SCALE_DEPTH).astype(jnp.int32))
    launch, case = (taken.prepared if taken is not None
                    else _gradient_case(lhs, rhs, group_blocks, interpret_on_cpu, launched_whole(*operands),
                                        out_dtype, dense))
    stored = jnp.dtype(out_dtype)

    def portable(lhs_codes, lhs_scales, rhs_codes, rhs_scales, sizes):
        pairs = ((lhs, lhs_codes, lhs_scales), (rhs, rhs_codes, rhs_scales))
        rows, columns = (dataclasses.replace(each, codes=codes, scales=scales).decoded(decoded).T
                         for each, codes, scales in pairs)
        return gemm_t(rows, columns, sizes, out_dtype=stored, interpret_on_cpu=interpret_on_cpu)

    def mosaic(lhs_codes, lhs_scales, rhs_codes, rhs_scales, sizes, *, interpret):
        tiled = (_in_tiles(lhs_scales, lhs.tiled), _in_tiles(rhs_scales, rhs.tiled))
        return launch(lhs_codes.T, rhs_codes.T, sizes, out_dtype=stored.name, interpret=interpret,
                      mx_scales=tiled)

    # Either route's decoded product a protected span the algebra pass keeps whole (`_block_scaled`'s).
    kept = marked(Protected(), portable)
    route = taken.route if taken is not None else selection.decided(op, case)
    return _scaled_run(generation.published(route), case, mosaic, kept, interpret_on_cpu, *operands)


def _gradient_case(lhs, rhs, group_blocks, interpret: bool, whole: bool, out_dtype, dense: bool) -> tuple:
    """`block_scaled_gradient`'s launch and the case its selector weighs, from its operands' shapes (arrays
    or `Laid`'s), its output's dtype and its `dense` (its planner's and launch's alike): bound as a kernel
    gradient states its operands, rows first, their scales in the template's tiles (`_in_tiles`)."""
    from dew.nn.kernels import grouped_quantized

    launch = grouped_quantized.MosaicMxTgmm()

    def planned() -> tiling.Tiles | None:
        specs = [(_abstract(each.scales)[0], each.tiled) for each in (lhs, rhs)]
        codes = (jax.ShapeDtypeStruct(each.codes.shape[::-1], each.codes.dtype) for each in (lhs, rhs))
        return _planned(launch, launch.bind(
            *codes, jax.ShapeDtypeStruct(group_blocks.shape, jnp.int32), out_dtype=jnp.dtype(out_dtype).name,
            interpret=interpret, dense=dense, mx_scales=tuple(_in_tiles(*each) for each in specs)))

    return functools.partial(launch, dense=dense), ScaledCase(planned, whole=whole)


def _in_tiles(scales, tiled: bool):
    """Block scales (an array or spec) in the tiles the template's products read, padded to whole ones: as
    they lie where a quantization wrote them there (`tiled`, `MxFp8.tiled`), else laid out
    (`formats.scales_in_tiles`)."""
    return scales if tiled else formats.scales_in_tiles(scales)


def _gathered_scales(scales, tiled: bool, table, extents: tuple[int, int]):
    """A gathered call's block scales: `table`'s rows of the rows' scales read in rows wherever they lie
    (`formats.scales_in_rows`, the rows' own `extents`), an array or, `table` a spec, a spec."""
    rows = formats.scales_in_rows(scales, extents) if tiled else scales
    return (jax.ShapeDtypeStruct((table.shape[0], *rows.shape[1:]), rows.dtype)
            if isinstance(table, jax.ShapeDtypeStruct) else rows[table])


class _Scaled(NamedTuple):
    """A block-scaled call's launch, its hooks, stored dtype, row tables and output forms, and the case its
    selector weighs (`_scaled`)."""

    launch: grouped_quantized.MosaicMxGmm
    hooks: Hooks
    stored: str
    tables: tuple
    out_forms: tuple | None
    case: ScaledCase


def _scaled(lhs, matrices, group_blocks: jax.Array, interpret: bool,
            gather: jax.Array | None = None, *, epilogue: Callable | None = None, sides: tuple = (),
            side_axes: tuple = (), dtypes: tuple = (jnp.dtype(jnp.float32),), out_forms: tuple | None = None,
            dense: bool = False, whole: bool) -> _Scaled:
    """`_block_scaled`'s call as its selector weighs it, from its operands' shapes alone (`lhs` and
    `matrices` arrays or `MxFp8.laid`'s abstract ones), placed `whole`."""
    from dew.nn.kernels import grouped_quantized

    launch = grouped_quantized.MosaicMxGmm()
    tables = (() if gather is None else (gather_rows(gather),))
    out_forms = quantized.forms_of(out_forms, dtypes) or None
    hooks = NO_HOOKS if epilogue is None else Hooks(
        epilogue=epilogue, epilogue_axes=side_axes, out_dtypes=tuple(dtype.name for dtype in dtypes),
        out_forms=out_forms)
    stored = dtypes[0].name
    # Gathered rows' block scales are the table's rows of the rows' own (`_gathered_scales`), planned from
    # their shapes alone so gathers and tiling run only in the chosen branch.
    rows_scales = ((_abstract(lhs.scales)[0], lhs.tiled) if gather is None
                   else (_gathered_scales(_abstract(lhs.scales)[0], lhs.tiled, _abstract(*tables)[0],
                                          formats.scale_extents(lhs)), False))
    specs = (rows_scales, (_abstract(matrices.scales)[0], matrices.tiled))
    sizes_spec = jax.ShapeDtypeStruct(group_blocks.shape, jnp.int32)
    scales_spec = tuple(_in_tiles(*each) for each in specs)
    codes_spec, sides_spec = _abstract(lhs.codes, matrices.codes), _abstract(*sides)
    tables_spec = _abstract(*tables)

    def bound():
        # The launch bound to the call's specs alone, where the selector weighs the template.
        return launch.bind(*codes_spec, sizes_spec, (), sides_spec, None, None, *tables_spec,
                           out_dtype=stored, trans_rhs=True, interpret=interpret, scales=scales_spec,
                           hooks=hooks, dense=dense)

    return _Scaled(launch, hooks, stored, tables, out_forms, _scaled_case(launch, bound, whole=whole))


def mxfp8_finished(lhs: MxFp8, matrices: MxFp8, group_blocks: jax.Array, *, epilogue: Hook, out_dtypes: tuple,
                   out_forms: tuple | None = None, dense: bool = False, interpret_on_cpu: bool = False,
                   decoded=jnp.float32, apart: Callable[[], tuple] | None = None) -> tuple[jax.Array, ...]:
    """`mxfp8_product`'s fp32 sums through `epilogue`, its several outputs in `out_dtypes` stored as
    `out_forms` states, as `blockwise_fp8_finished`'s: the template's epilogue on Blackwell's block-scaled
    tensor cores, XLA's the same function of its sums (a next product's rows quantized from them,
    `quantized.QuantizedRows`), its side tiles (`sides.finished`) taken after the sums. `dense` and
    `decoded`, `blockwise_fp8_finished`'s and `mxfp8_product`'s; `apart`, `_block_scaled`'s."""
    finish, tiles = hook_sides.finished(epilogue)
    return _block_scaled(lhs, matrices, group_blocks, MXFP8, interpret_on_cpu, epilogue=finish, sides=tiles,
                         side_axes=(hook_sides.LAUNCH_AXES['epilogue'],) * len(tiles),
                         dtypes=tuple(jnp.dtype(dtype) for dtype in out_dtypes), out_forms=out_forms,
                         dense=dense, decoded=decoded, apart=apart)


def _block_scaled(lhs, matrices, group_blocks: jax.Array, op: selection.Op, interpret: bool,
                  gather: jax.Array | None = None, *, epilogue: Callable | None = None, sides: tuple = (),
                  side_axes: tuple = (), dtypes: tuple = (jnp.dtype(jnp.float32),),
                  out_forms: tuple | None = None, dense: bool = False, decoded=jnp.float32,
                  apart: Callable[[], tuple] | None = None,
                  taken: Taken[_Scaled] | None = None) -> tuple[jax.Array, ...]:
    """A block-scaled grouped product summed in fp32 (`mxfp8_product`'s, `nvfp4_block_product`'s): `op`
    selects the template on Blackwell's block-scaled tensor cores (`mosaic_gpu.gmm`'s `mx_scales`, the
    operands' `codes` and their block `scales`, `product.block_format`'s) wherever it plans a tile, else
    the operands' block-scaled values decoded in `decoded`, summed as XLA sums fp32 products: bfloat16 where
    each value is exact in it, a 16-bit product (no float32 launch, which a B300 ran only on Ampere's MMA), or
    float32, each exact in TF32, so DEFAULT's products are exact either way. Gathered rows (`gather`) are
    the template's gather (tcgen05's load warp's, row 1376) and their block scales the same table's rows of
    `lhs.scales`, gathered as every call's scales are laid out anew for the products
    (`mosaic_sm100.scales_tiled`), a sixteenth or a thirty-second of the rows' bytes (row 4851). Its outputs a
    tuple: the sums alone, or with `epilogue` its outputs in `dtypes` and `out_forms` through the launch's
    epilogue of its `sides` (each at its `side_axes`; `nvfp4_block_finished`), XLA's the same function of its
    sums (`_finished`). `apart`, where given, a caller's same outputs from its products apart, each on its
    own route: an epilogue's call the template plans no tile for runs it. `taken`, the call's decision from
    its operands' shapes (`mxfp8_takes`), run as decided. A `Gather`'s rows are read as a plain table's
    (`Gather.rows`, formed in XLA): its rows' block scales are that table's rows of theirs."""
    tables = (() if gather is None else (gather_rows(gather),))
    operands = (lhs.codes, lhs.scales, matrices.codes, matrices.scales, group_blocks, *tables, *sides)
    launch, hooks, stored, tables, out_forms, case = (taken.prepared if taken is not None else _scaled(
        lhs, matrices, group_blocks, interpret, gather, epilogue=epilogue, sides=sides, side_axes=side_axes,
        dtypes=dtypes, out_forms=out_forms, dense=dense, whole=launched_whole(*operands)))

    def portable(lhs_codes, lhs_scales, mat_codes, mat_scales, group_blocks, *rest):
        gather_arg, side_args = rest[:len(tables)], rest[len(tables):]
        sizes = (group_blocks * SCALE_DEPTH).astype(jnp.int32)
        lhs_val = dataclasses.replace(lhs, codes=lhs_codes, scales=lhs_scales).decoded(decoded)
        mat_val = dataclasses.replace(matrices, codes=mat_codes, scales=mat_scales).decoded(decoded)
        values = lhs_val if not gather_arg else lhs_val[gather_arg[0]]
        summed = xla_products.xla_ragged_dot(values, jnp.swapaxes(mat_val, 1, 2), sizes,
                                             precision=jax.lax.Precision.DEFAULT,
                                             preferred_element_type=jnp.float32)
        return _finished(summed, side_args, epilogue, dtypes, out_forms)

    def mosaic(lhs_codes, lhs_scales, mat_codes, mat_scales, group_blocks, *rest, interpret):
        gather_arg, side_args = rest[:len(tables)], rest[len(tables):]
        sizes = (group_blocks * SCALE_DEPTH).astype(jnp.int32)
        rows_sc = (_in_tiles(lhs_scales, lhs.tiled) if not gather_arg
                   else formats.scales_in_tiles(_gathered_scales(lhs_scales, lhs.tiled, gather_arg[0],
                                                                 formats.scale_extents(lhs))))
        scales = (rows_sc, _in_tiles(mat_scales, matrices.tiled))
        out = launch(lhs_codes, mat_codes, sizes, (), side_args, None, None, *gather_arg, out_dtype=stored,
                     trans_rhs=True, interpret=interpret, scales=scales, hooks=hooks, dense=dense)
        return (out,) if epilogue is None else tuple(out)

    route = taken.route if taken is not None else selection.decided(op, case)
    if apart is not None and route.kernel != 'mosaic':
        # An epilogue's call the template does not take, where its caller has the products apart: theirs,
        # each on its own route, in place of XLA's decoded product and the epilogue after it
        # (`projections._mx_chain_value`); the decision reported by the routes apart alone.
        return apart()
    # XLA's product, as the selector chose it or as another platform runs the launch's dispatch: a protected
    # span the algebra pass keeps whole, which would otherwise hand its bare decoded dot to the grouped
    # template the selector did not choose.
    return _scaled_run(generation.published(route), case, mosaic, marked(Protected(), portable), interpret,
                       *operands)


NVFP4_BLOCK_OP = _block_scaled_op(generation.Choice.NVFP4_BLOCK, "an NVFP4 product")
"""An NVFP4 block product's selector (`nvfp4_block_product`, `_block_scaled_op`)."""


def nvfp4_block_product(lhs: NvFp4Block, matrices: NvFp4Block, group_blocks: jax.Array, *, out_dtype,
                        interpret_on_cpu: bool = False, gather: jax.Array | None = None) -> jax.Array:
    """Each group's rows of `lhs` (`[rows, depth]`) times its matrix of `matrices` (`[groups, width,
    depth]`, K-major), both NVFP4 (`NvFp4Block`): each code times its sixteen depths' scale, every product
    exact in fp32, summed in fp32, times both tensor scales, rounded once to `out_dtype`. Group `g` holds
    `group_blocks[g]` whole 128-row blocks, in order (the block scales' tiles). Its selector
    (`NVFP4_BLOCK_OP`) runs the template on Blackwell's block-scaled tensor cores wherever it plans a tile
    (`mosaic_gpu.gmm`'s `mx_scales`, `kind::mxf4nvf4`), its tensor scales applied and its output rounded in
    the launch's epilogue (`nvfp4_block_finished`), so no fp32 sums are stored and read back; else the decoded
    operands' product in XLA; `gather` as `mxfp8_product`'s."""
    (product,) = nvfp4_block_finished(lhs, matrices, group_blocks, epilogue=Hook(SUMMED),
                                      out_dtypes=(out_dtype,), interpret_on_cpu=interpret_on_cpu,
                                      gather=gather)
    return product


def _summed(acc: jax.Array) -> jax.Array:
    """A product's scaled sums as they are (`SUMMED`)."""
    return acc


SUMMED = ColumnLocal(_summed, rows_local=True)
"""`nvfp4_block_product`'s epilogue: its scaled sums as they are, each column's and each row's its own."""


def nvfp4_block_finished(lhs: NvFp4Block, matrices: NvFp4Block, group_blocks: jax.Array, *,
                         epilogue: Hook, out_dtypes: tuple, epilogue_scalars: tuple = (),
                         out_forms: tuple | None = None, dense: bool = False, interpret_on_cpu: bool = False,
                         gather: jax.Array | None = None,
                         apart: Callable[[], tuple] | None = None) -> tuple[jax.Array, ...]:
    """`nvfp4_block_product`'s fp32 sums times both tensor scales (`twice_scaled`) through `epilogue`, its
    several outputs in `out_dtypes`: the template's epilogue on Blackwell's block-scaled tensor cores, its
    sums scaled there before any function of them, XLA's the same function of its sums (a next product's
    rows quantized from them, `quantized.QuantizedRows`, row 12721), each stored as `out_forms` states
    (`Hooks.out_forms`: an output broadcast across each block's columns stored one value a row a block,
    transposed). The epilogue's side operands, its side tiles (`[rows, columns]` each, `sides.finished`), it
    takes after the sums; `epilogue_scalars`, fp32 scalars after them (a delayed recipe's next tensor scale,
    refused unless one scalar as every tensor scale is, `bits.nvfp4_given_scale`), each a tile of its value
    there, carried as a vector over the rows (the launch's side of one value a row: a
    register a thread where a thread holds a row, tcgen05's, where a vector over the columns held a chunk's
    64 and spilled). `dense`: its one group covers every row, which a
    transposed form's stores need (`quantized.forms_refusal`). `gather`, `mxfp8_product`'s; `apart`,
    `_block_scaled`'s. Each NVFP4 value (a code's at most two significant bits times its E4M3 scale, 2^-10 to
    2688) is exact in bfloat16, its decoded product's dtype in XLA."""
    from .templates.gemm.quantized import QuantizedRows

    finish, tiles = hook_sides.finished(epilogue)
    rows = lhs.codes.shape[:1] if gather is None else gather.shape
    vectors = tuple(jnp.broadcast_to(bits.nvfp4_given_scale(scalar), rows)
                    for scalar in (lhs.scale, matrices.scale, *epilogue_scalars))

    def scaled(acc, *sides):
        held, wide = sides[:len(tiles)], [jax.lax.broadcast_in_dim(vector, acc.shape, (0,))
                                          for vector in sides[len(tiles):]]
        return finish(twice_scaled(acc, *wide[:2]), *held, *wide[2:])

    # A codec's own rows read out as it states them; any other finish scaled entrywise, column-local where
    # it is (a tcgen05 hook's chunks, `ColumnLocal`).
    emit = (dataclasses.replace(finish, scale_vectors_after=len(tiles)) if isinstance(finish, QuantizedRows)
            else ColumnLocal(scaled, rows_local=isinstance(finish, ColumnLocal) and finish.rows_local)
            if column_local(finish) else scaled)
    side_axes = (hook_sides.LAUNCH_AXES['epilogue'],) * len(tiles) + (('rows',),) * len(vectors)
    return _block_scaled(lhs, matrices, group_blocks, NVFP4_BLOCK_OP, interpret_on_cpu, gather, epilogue=emit,
                         decoded=jnp.bfloat16, sides=(*tiles, *vectors), side_axes=side_axes,
                         dtypes=tuple(jnp.dtype(dtype) for dtype in out_dtypes), out_forms=out_forms,
                         dense=dense, apart=apart)


@combined.through
def _gemm(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
          epilogue_axes, dtypes, *, several: bool, transpose_rhs: bool, interpret_on_cpu: bool,
          precision: PrecisionLike, dense: bool = False, paired: jax.Array | None = None,
          first: jax.Array | None = None, gather: jax.Array | None = None, scatter: jax.Array | None = None,
          summed_as: tuple = (), joined: jax.Array | None = None, beside: tuple = (), chained: tuple = (),
          selected: generation.Route | None = None, visible_epilogue: bool = False, rows_dtype=None):
    """`gemm`'s value, on grouped operands; `rows_dtype`, the dtype `lhs`'s values arrived in before their
    widening, its fp32 product's bf16 parts counted from it (`_parts_counted`); `summed_as`, the outputs of
    the product whose accumulator it recomputes (a reverse pass's, at fp32), whose sums it repeats
    (`product.promoted`: an fp32 output's exact sums, a 16-bit one's not); `first`, a stacked `rhs`'s matrix
    its first group reads (`_grouped`); `gather`, the rows of `lhs` its rows are, and `scatter`, the outputs'
    rows they land at (`gemm`'s); `joined`, rows of `lhs`'s shape that `paired` multiplies into the one
    product, `lhs @ rhs + joined @ paired` summed and rounded once, of no hooks, gather or scatter
    (`grouped_matmul.gmm_call`'s; a paired product's input gradient, `_input_cotangents`); `beside`, matrices
    side by side with `rhs`, an output each (`gemm`'s); `chained`, further `(rows, matrix)` products summed
    with `lhs @ rhs`, one output (`grouped_matmul.gmm_call`'s; a multi-matrix input gradient,
    `_input_cotangents`); `selected`, the route a caller's selection of the call found (`_one_launch`'s), run
    and reported as it is (`grouped_matmul.launched`'s)."""
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.gemm_route import in_bf16, parts_route, product_parts

    held = _held(group_sizes)

    def kernel(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
               joined, beside, chained, *, interpret):
        group_sizes = held(group_sizes)
        # An fp32 product above the default precision runs as its operands' bf16 parts: whole where its launch
        # forms them (`mosaic_gpu.formed_count`, row 16795), else through the launches taking its parts
        # (`_in_parts`); its matrix's values `rhs`'s where the rows' dtype holds them, else rounded to it.
        counts = product_parts(lhs, rhs, precision, rows_dtype)
        whole = launched_whole(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                               scatter, joined, beside, chained)
        own = functools.partial(
            _gemm_call, lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue,
            epilogue_arrays, epilogue_axes, dtypes, several=several, transpose_rhs=transpose_rhs,
            interpret=interpret, precision=precision, dense=dense, paired=paired, first=first, gather=gather,
            scatter=scatter, summed_as=summed_as, joined=joined, beside=beside, chained=chained)
        # A user's epilogue runs on the last part alone, handed its whole output there where no fragment
        # computes it (`grouped_matmul._output_launch`): the parts launch as the product's own.
        parts = None if (prologue is not None or paired is not None or scatter is not None or several
                         or chained) else functools.partial(
            in_bf16, lhs, rhs, group_sizes, None, (), (),
            *((None, (), ()) if visible_epilogue else (epilogue, epilogue_arrays, epilogue_axes)), dtypes,
            several=False, transpose_rhs=transpose_rhs, interpret=interpret, precision=precision, dense=dense,
            paired=None, first=first, gather=gather, scatter=None, summed_as=summed_as)
        formed, apart = parts_route(own, counts, whole, parts)
        if apart is not None:
            def part(left, right, epilogue, epilogue_arrays, epilogue_axes, dtypes):
                visible = visible_epilogue and epilogue is not None and epilogue is not _added
                return _gemm(left, right, group_sizes, None, (), (), epilogue, epilogue_arrays, epilogue_axes,
                             dtypes, several=False, transpose_rhs=transpose_rhs,
                             interpret_on_cpu=interpret_on_cpu, precision=precision, dense=dense, first=first,
                             gather=gather, summed_as=summed_as or dtypes, visible_epilogue=visible)
            rows, depth_axis = lhs.shape[0] if gather is None else gather.shape[0], 2 if transpose_rhs else 1
            return _in_parts(part, lhs, rhs, apart, epilogue, epilogue_arrays, epilogue_axes, dtypes,
                             depth_axis=depth_axis, outputs=rows * rhs.shape[3 - depth_axis])
        call, product = own(formed=formed)
        # A call no launch takes (a TPU's widths its blocks do not divide) runs XLA's program; a paired one,
        # or matrices side by side, no launch takes whole its products apart, each through the launches
        # that take it (`_apart`).
        launch = grouped_matmul.launched(*call, product=product, whole=whole, selected=selected,
                                        visible_epilogue=visible_epilogue)
        if launch is grouped_matmul.APART:
            rows, read = _apart_rows(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, gather,
                                     dtypes, epilogue is not None, whole=whole, transpose_rhs=transpose_rhs,
                                     interpret=interpret, precision=precision, dense=dense, first=first,
                                     summed_as=summed_as, formed=counts is not None)
            return scattered(_apart(rows, (rhs, *(() if paired is None else (paired,)), *beside), group_sizes,
                                     prologue, prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
                                     epilogue_axes, dtypes, several=several, summed_as=summed_as or dtypes,
                                     transpose_rhs=transpose_rhs, interpret_on_cpu=interpret_on_cpu,
                                     precision=precision, dense=dense, first=first, gather=read), scatter)
        if launch is None and isinstance(prologue, Parted) and gather is not None:
            # Gathered ranges no launch reads where they lie: formed apart (`_formed_rows`, row 17035).
            formed = _formed_rows(prologue, lhs, gather, prologue_arrays, prologue_axes, group_sizes)
            return _gemm(formed, rhs, group_sizes, None, (), (), epilogue, epilogue_arrays, epilogue_axes,
                         dtypes, several=several, transpose_rhs=transpose_rhs, precision=precision,
                         interpret_on_cpu=interpret_on_cpu, dense=dense, paired=paired, first=first,
                         scatter=scatter, summed_as=summed_as, joined=joined, beside=beside, chained=chained,
                         selected=selected, visible_epilogue=visible_epilogue)
        if launch is None and (gather is not None or scatter is not None):
            # No launch reads the rows where they lie or writes them at their slots (mma.sync's bundle
            # gathers none, row 5213): the rows gathered first and the outputs put at their slots after, the
            # grouped launches taking the rows between, never XLA's ragged dot over every group's matrix.
            return scattered(kernel(lhs if gather is None else lhs[gather_rows(gather)], rhs, group_sizes,
                                    prologue_arrays,
                                    epilogue_arrays, paired, first, None, None, None, beside, chained,
                                    interpret=interpret),
                             scatter)
        if not callable(launch) or _UNBUILT.get():
            direct = not interpret and not targets.tpu(generation.gpu_target())
            return portable(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather,
                            scatter, joined, beside, chained, direct_bf16=direct)
        return launch()

    def portable(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                 joined, beside, chained, *, direct_bf16: bool = False):
        config = XlaConfig(transpose_rhs, precision, dense=dense, direct_bf16=direct_bf16)
        outs = xla_mainloop(config, lhs if gather is None else lhs[gather_rows(gather)], rhs, group_sizes,
                            prologue,
                            prologue_arrays, prologue_axes, epilogue, epilogue_arrays, epilogue_axes, dtypes,
                            several, paired=paired, first=first, joined=joined, beside=beside,
                            chained=chained)
        return scattered(outs, scatter)

    from .templates.gemm import batched

    scoped_kernel = tuning.one_call(kernel)
    call = batched.batched_gemm(
        lambda *a: xla_products.dispatched(scoped_kernel, portable, interpret_on_cpu, *a),
        lambda lf, ri, s, pa, ea, *, dense: _gemm(
            lf, ri, s, prologue, pa, prologue_axes, epilogue, ea, epilogue_axes, dtypes, several=several,
            transpose_rhs=transpose_rhs, interpret_on_cpu=interpret_on_cpu, precision=precision,
            dense=dense, summed_as=summed_as, selected=selected),
        portable, dense=dense, hooks=(prologue, prologue_axes, epilogue, epilogue_axes),
        named=selected is not None)
    return call(lhs, rhs, group_sizes, prologue_arrays, epilogue_arrays, paired, first, gather, scatter,
                joined, beside, chained)


def _gemm_call(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue, epilogue_arrays,
               epilogue_axes, dtypes, *, several: bool, transpose_rhs: bool, interpret: bool,
               precision: jax.lax.PrecisionLike, dense: bool, paired, first, gather, scatter,
               summed_as: tuple, joined=None, beside: tuple = (), chained: tuple = (), formed: bool = False):
    """`_gemm`'s grouped call of its operands (`grouped_matmul.gmm_call`'s launches, arguments and options)
    and the product it declares: one construction for the launch it runs and for a reverse pass's question
    of which launch a call would run (`_keeps_launch`), its operands arrays or, a question's, abstract
    (`jax.ShapeDtypeStruct`, `gemm_route.side_by_side`'s); `formed`, an fp32 product's whose launch forms its
    bf16 parts (`product.declared`'s)."""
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
    product = declared(lhs.dtype, precision, outputs=summed_as or dtypes, operands=(lhs.dtype, rhs.dtype),
                       formed=formed)
    def cast(matrix):
        # A matrix in the rows' dtype, as the product multiplies it; an abstract one's statement.
        if isinstance(matrix, jax.ShapeDtypeStruct):
            return jax.ShapeDtypeStruct(matrix.shape, lhs.dtype)
        return matrix.astype(lhs.dtype)

    call = grouped_matmul.gmm_call(lhs, cast(rhs), group_sizes, before_sides, after_sides,
                                   None if paired is None else cast(paired), first, gather, scatter, joined,
                                   tuple(map(cast, beside)),
                                   tuple((rows, cast(matrix)) for rows, matrix in chained),
                                   out_dtype=dtypes[0], trans_rhs=transpose_rhs, hooks=hooks,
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
                epilogue_arrays, epilogue_axes, cotangents: tuple, dtypes: tuple, compute, acc_shape: tuple,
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
        outs = _tupled(epilogue, *args)
        return tuple(quantized.stored(outs[at], forms[at]) for at in reached)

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
    # add's broadcast transposed to a psum, row 10526), as the forward's is typed (`fused_gemm._product`'s).
    operands = (lhs, *matrices, *jax.tree.leaves(prologue_arrays),
                *(table for table in (group_sizes, plain.get('gather'), scatter) if table is not None))

    def zero() -> jax.Array:
        return varying_like(jnp.zeros(acc_shape, at_least_fp32(compute)), *operands)

    acc = jax.eval_shape(zero)
    # The epilogue's VJP, traced once, its accumulators' reads and pass-through cotangents read from it.
    vjp = _epilogue_vjp(kept, count, acc, sides)
    rounded = _rounded_accumulators(saved or {}, count, epilogue, acc, sides, dtypes=dtypes, vjp=vjp)
    if rounded is not None and _reads_accumulators(vjp, count):
        # The epilogue reads its accumulators through their roundings alone, which the forward kept under
        # their names: its VJP at them widened is its VJP at the accumulators (`_rounded_accumulators`).
        accs = tuple(each.astype(acc.dtype) for each in rounded)
    elif _reads_accumulators(vjp, count):
        accs = as_tuple(_gemm(lhs, matrices[0], group_sizes, prologue, prologue_arrays, prologue_axes, None,
                               (), (), (acc.dtype,) * count, several=count > 1,
                               paired=matrices[1] if count > 1 else None, summed_as=(acc.dtype,) * count,
                               **plain))
    else:
        accs = (zero(),) * count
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
                      emit_operand: bool = True, consumers: tuple | None = None) -> tuple:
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
    before it rounds once (row 12396). With `consumers` (`(epilogue, sides, axes, dtypes)`, a plain call's:
    `_pulled`'s hook), their results in `dtypes` are returned first: the product's epilogue's, `lhs`'s
    cotangent never stored, where its launch keeps the plain product's (`gemm_route.consumed`); else refused
    (`KernelRefused`), the program kept as written: its pullback as it runs unhooked (a product XLA runs, or
    one over a mesh its realization runs a device's rows of), its consumers after."""
    from dew.nn.kernels.gemm_route import _keeps_launch, _one_launch, consumed, prologue_pulled

    options = {'interpret_on_cpu': plain['interpret_on_cpu'], 'precision': plain['precision'],
               'transpose_rhs': not plain['transpose_rhs'], 'dense': plain['dense'], 'first': plain['first'],
               'gather': plain['gather']}
    reached = [(d, matrix.astype(compute)) for d, matrix in zip(d_products, matrices, strict=True)
               if d is not None]
    entrywise = _entrywise(lhs, prologue, prologue_arrays, prologue_axes, plain)
    # The forward's operand: the prologue's, or a widened read's rows at the compute dtype; its routes wide.
    at_compute = prologue is not None or float_bits.dtype_lossless_in(lhs.dtype, compute)
    operand_dtype = jnp.dtype(compute if at_compute else lhs.dtype)
    wide = at_least_fp32(lhs.dtype, operand_dtype, *(d.dtype for d, _ in reached if wide_rows))
    rounded, d_operand = wide if wide_rows else jnp.dtype(lhs.dtype), None
    stored = rounded if prologue is None else operand_dtype  # the last product's, as its reader rounds it
    if consumers is not None:
        return consumed(consumers, *reached[0], group_sizes, stored, operand_dtype, options), (), None
    whole = launched_whole(lhs, reached, group_sizes, prologue_arrays, options['first'], options['gather'])
    taken = (None if entrywise
             else _one_launch(reached, group_sizes, operand_dtype, options, whole=whole))
    if taken is not None:
        # The cotangents through their matrices, one product over their joined depths (`_one_launch`'s form):
        # one launch and accumulator, rounded once (row 6783: lm-moe's paired product built at two tiles; row
        # 8282: q, k and v's three launches each wrote the fp32 sum), overflowing tiles summed again bounded.
        d, matrix, form, route = taken
        d_operand = jnp.asarray(_gemm(d, matrix, group_sizes, None, (), (), None, (), (), (stored,),
                                      several=False, summed_as=(operand_dtype,), selected=route, **form,
                                      **options))
        reached = []
    # Where its rows are gathered, or the last product's epilogue pulls an entrywise prologue back, a paired
    # product's first product, wide, is added in the second's epilogue (`_added`): the same sum, rounded
    # once; where that hook would move the second product off its plain product's launch (a family whose
    # register model counts no hooks: mma.sync's, tcgen05's), in XLA. Summed in the portable program's
    # transpose order, its last product's first (XLA's reverse pass's for a fan-out): 2^127, 2^127 and
    # -2^127 summed in the forward's order overflow where the plain program's sum holds 2^127.
    for at, (d, matrix) in enumerate(reached[::-1]):
        last = at == len(reached) - 1
        if last and entrywise:
            pulled = prologue_pulled(prologue, lhs, prologue_arrays, d, matrix, group_sizes, d_operand,
                                     compute, options, emit_operand=emit_operand)
            if pulled is not None:
                return pulled
        out = stored if last else wide
        if d_operand is not None and _keeps_launch(d, matrix, group_sizes, _added, (d_operand,), (out,),
                                                   (operand_dtype,), options):
            d_operand = jnp.asarray(_gemm(d, matrix, group_sizes, None, (), (), _added, (d_operand,),
                                          (('rows', 'columns'),), (out,), several=False,
                                          summed_as=(operand_dtype,), **options))
            continue
        product = jnp.asarray(_gemm(d, matrix, group_sizes, None, (), (), None, (), (),
                                    (out if d_operand is None else wide,), several=False,
                                    summed_as=(operand_dtype,), **options))
        d_operand = product if d_operand is None else (d_operand + product).astype(out)
    if d_operand is None:
        return jnp.zeros(lhs.shape, lhs.dtype), tuple(_as_cotangent(jnp.zeros(a.shape, wide), a)
                                                      for a in prologue_arrays), None
    if prologue is None:
        d_lhs = d_operand.astype(rounded if wide_rows else lhs.dtype)
        return d_lhs, (), None
    # A gathered call's rows taken wide (exactly) into the prologue, run at its own dtype as the forward ran
    # it: each route's cotangent the prologue's VJP gives, widened, not rounded to the rows' dtype. A narrow
    # prologue's VJP takes its operand's cotangent in its own dtype first (reverse mode's: a value's
    # cotangent is its dtype), each route rounded there before the sum (row 13508, open).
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
    """`_made_kernel_gradient` within one kernel call's making (`tuning.one_call`): its preview of the
    launch its prologue keeps and the launch it emits read one binding of the hook (row 15067)."""
    from dew.nn.kernels import tuning

    return tuning.one_call(_made_kernel_gradient)(*args, **kwargs)


def _made_kernel_gradient(lhs, d_product, matrix, group_sizes, prologue, prologue_arrays, prologue_axes,
                          compute, work, plain: dict, *, epilogue=None, epilogue_sides: tuple = ((), ()),
                          out_dtype=None):
    """A matrix's kernel gradient from its accumulator's cotangent `d_product`: the rows multiplied as the
    forward multiplied them (through the prologue, fused, where the cotangent is in `compute`'s dtype and the
    launch the plain kernel gradient runs on takes the prologue, `_prologue_keeps_launch`; the forward's
    rounded operand, formed by XLA, otherwise, in the cotangent's wider dtype `work` where it is wider). A
    stack's whose groups read its matrices from `plain['first']` (`_grouped`) is theirs there and zero at
    every other. Each operand's rows are read at its table of `plain['tables']` where given (`gemm_t`'s
    `gather`: a gathered product's tokens, `lhs` then the tokens, and a scattered product's cotangent).
    Stored through `epilogue` beside `epilogue_sides` in `out_dtype` where given (`_matrix_hooked`'s), else
    in the matrix's dtype. A matrix its groups share (`shares_matrix`) its one sum over the routed rows
    (`routed_group`), never a gradient a group, a prologue reading its groups' sides formed first."""
    from dew.nn.kernels.gemm_route import _prologue_keeps_launch

    tables = plain['tables']
    options = {'interpret_on_cpu': plain['interpret_on_cpu'], 'precision': plain['precision'],
               'gather': None if all(table is None for table in tables) else tables, 'epilogue': epilogue,
               'epilogue_sides': epilogue_sides,
               'out_dtype': matrix.dtype if out_dtype is None else out_dtype}
    sizes, shared = _gradient_sizes(matrix, group_sizes, plain)
    # A shared matrix's one group reads no group's side: a prologue of any its rows are formed first.
    by_group = shared and any(GROUPS in axes for axes in prologue_axes)
    if work is None and (prologue is None or (not by_group and _prologue_keeps_launch(
            lhs.astype(compute), d_product, sizes, prologue, prologue_arrays, prologue_axes, matrix.dtype,
            options))):
        gradient = _gemm_t(lhs.astype(compute), d_product, sizes, prologue, prologue_arrays, prologue_axes,
                           **options)
    else:
        # A prologue's rows gathered as they are formed, their table spent; a plain product's its launch's.
        table = None if prologue is None else tables[0]
        if table is not None:
            options = {**options, 'gather': None if tables[1] is None else (None, tables[1])}
        # A combined product's rows weighed at the wider cotangent's width (`combined.weighed_at`).
        weighed, formed = combined.weighed_at(prologue, work)
        operand = _formed_rows(weighed, lhs.astype(compute), table, prologue_arrays, prologue_axes,
                               group_sizes, formed)
        gradient = _gemm_t(operand, d_product, sizes, None, (), (), **options)
    gradient = jnp.swapaxes(gradient, 1, 2) if plain['transpose_rhs'] else gradient
    if plain['first'] is None:
        return gradient
    return jax.lax.dynamic_update_slice_in_dim(jnp.zeros(matrix.shape, gradient.dtype), gradient,
                                               plain['first'], 0)


def _gradient_sizes(matrix, group_sizes, plain: dict) -> tuple:
    """The groups a kernel gradient of `matrix` sums over and whether its groups share it
    (`shares_matrix`, a stack's layer never: `_shared_layer`): none a dense call's, one of the routed rows
    where they share it, else the call's."""
    if plain['dense']:
        return None, False
    if shares_matrix(matrix.shape[0], group_sizes.shape[0], stacked=plain['first'] is not None):
        return routed_group(group_sizes), True
    return group_sizes, False


def _in_dtype(prologue, dtype, rows, *sides):
    """`prologue` on widened `rows` read back in their own `dtype` (exact) and its result rounded there, as
    the portable program rounds a prologue's rows before a product in a wider dtype (`_gemm_t`)."""
    return prologue(rows.astype(dtype), *sides).astype(dtype)


def _in_parts(product, lhs, rhs, counts: tuple[int, int], epilogue, epilogue_arrays, epilogue_axes, dtypes, *,
              depth_axis: int | None = None, outputs: int = 0):
    """`product(left, right, epilogue, epilogue_arrays, epilogue_axes, dtypes)` of `lhs` and `rhs` as their
    bf16 parts (`counts` of them, `product.formed`): each pair of parts a product issues (`product.terms`,
    smallest first, those under fp32's significand), each exact, the earlier ones' fp32 sum added in the
    next one's epilogue (`_added`), the last one's epilogue `epilogue` on the whole sum; as exact as the fp32
    product whole, its sums fp32's (an exactly split operand's parts sum to it, row 5405). Where `depth_axis`
    names a product's matrix's depth and its bytes pay, one walk of its terms joined along it (row 16795)."""
    left, right = _bf16_parts(lhs, counts[0]), _bf16_parts(rhs, counts[1])
    pairs = terms(*counts)
    # Joined, a part is written and read once a term takes it, past the parts a split writes anyway (a lone
    # part the operand itself, written by none: a bf16 row's); a launch a term writes its `outputs` entries'
    # fp32 sums and reads them back but the first's (256 deep into 2048 columns: the output six times over).
    split = [0 if count == 1 else count for count in counts]
    repeated = 2 * ((len(pairs) - split[0]) * lhs.size + (len(pairs) - split[1]) * rhs.size)
    if depth_axis is not None and repeated < 8 * (len(pairs) - 1) * outputs:
        return product(jnp.concatenate([left[a] for a, _ in pairs], axis=1),
                       jnp.concatenate([right[b] for _, b in pairs], axis=depth_axis),
                       epilogue, epilogue_arrays, epilogue_axes, dtypes)
    *earlier, (i, j) = pairs
    total = None
    for a, b in earlier:
        summed = () if total is None else (total,)
        total = product(left[a], right[b], _added if summed else None, summed,
                        (('rows', 'columns'),) * len(summed), (jnp.dtype(jnp.float32),))
    if total is None:
        return product(left[i], right[j], epilogue, epilogue_arrays, epilogue_axes, dtypes)
    whole = functools.partial(_summed_then, epilogue) if epilogue is not None else _added
    return product(left[i], right[j], whole, (total, *epilogue_arrays), (('rows', 'columns'), *epilogue_axes),
                   dtypes)


def _bf16_parts(x, count: int) -> tuple[jax.Array, ...]:
    """`x`'s `count` bf16 parts (`product.formed`: their sum it exactly, a finite value past bf16's largest
    saturating into them); one part, `x` rounded to bf16."""
    return (x.astype(jnp.bfloat16),) if count == 1 else formed(x.astype(jnp.float32), count)


def _summed_then(epilogue, acc, prior, *sides):
    """`epilogue` on an accumulator plus the earlier parts' sum before it (`_in_parts`' last part)."""
    return epilogue(acc + prior, *sides)


def _apart_rows(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, gather, dtypes: tuple,
                hooked: bool, *, whole: bool, **call_options) -> tuple:
    """The rows a paired product's products apart read (`_apart`) and the table each reads them through:
    `lhs` and `gather`, each product reading the rows where they lie, where a launch takes one product of
    them so (`_parts_launched` of `rhs`'s product alone, in fp32 where an epilogue (`hooked`) takes the pair's
    accumulators, else in `dtypes`' first; an fp32 product's formed launch, which forms no pair's parts: a
    decode step's gate and up); else the rows gathered once for every product."""
    from dew.nn.kernels.gemm_route import _parts_launched

    if gather is None:
        return lhs, None
    one = (at_least_fp32(lhs.dtype),) if hooked else dtypes[:1]
    alone = _gemm_call(lhs, rhs, group_sizes, prologue, prologue_arrays, prologue_axes, None, (), (), one,
                       several=False, paired=None, gather=gather, scatter=None, **call_options)
    return (lhs, gather) if _parts_launched(*alone, whole=whole) else (lhs[gather_rows(gather)], None)


def _apart(lhs, matrices: tuple, group_sizes, prologue, prologue_arrays, prologue_axes, epilogue,
           epilogue_arrays, epilogue_axes, dtypes, *, several: bool, summed_as: tuple, **options):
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
        products = _tupled(epilogue, *products, *sides)
    outs = tuple(out.astype(dtype) for out, dtype in zip(products, dtypes, strict=True))
    return outs if several else outs[0]


def _prologued(prologue, prologue_meaning, prologue_tiling):
    """`prologue`, its derivatives those of `prologue_meaning` (bound, `derivatives.bind`), on tiles as
    `prologue_tiling` runs it where given (a producer of custom derivatives, `fused_gemm.ProducerTiles`): one
    derivative contract for forward mode, reverse mode and every higher order; the form a prologue states
    (`StatedPrologue`, `fused_gemm`'s) kept stated, as a receipt keys its cell by it."""
    if prologue is None or prologue_meaning is None:
        return prologue
    if isinstance(prologue, Parted):  # each range's tile its function's, a meaning of the rows whole none
        raise ValueError("a parted prologue (`hooks.Parted`) is differentiated as its function is")
    derived = bind(Statement("test_a_gemm_prologue_holds_every_order", meaning=prologue_meaning),
                   Realization(prologue, kind=KernelGlue(), tile=prologue_tiling))
    _PROLOGUE_MEANINGS[derived] = prologue_meaning
    given = given_hook(prologue)
    return StatedPrologue(derived, given.form) if isinstance(given, StatedPrologue) else derived


_PROLOGUE_MEANINGS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
"""Each bound prologue's meaning (`_prologued`), which the product's reverse pass differentiates where it
pulls the prologue back (`_prologue_cotangents` whole, `gemm_route.prologue_pulled` on an entrywise prologue's
tiles): the binder's tiled tangent states no transpose a reverse pass traced within the product's own takes
(two tiles' accumulators met in its transpose), and a meaning is the prologue's derivative whole, an
entrywise one's on any tile."""


def _meaning_of(prologue: Callable) -> Callable:
    """`prologue`'s meaning where it is a bound prologue (`_PROLOGUE_MEANINGS`) however a launch wraps it
    (`tuning.Prepared`, `StatedPrologue`, `ColumnLocal`), else the function it wraps."""
    from dew.nn.kernels.tuning import Prepared

    while isinstance(prologue, Prepared | StatedPrologue | ColumnLocal):
        prologue = (prologue.source if isinstance(prologue, Prepared)
                    else prologue.fn if isinstance(prologue, StatedPrologue) else prologue.hook)
    return _PROLOGUE_MEANINGS.get(prologue, prologue)


def _prologue_cotangents(prologue, lhs, arrays, axes_of, group_sizes, d_operand, compute=None, plain=None):
    """The cotangents of `lhs` and the prologue's side operands from the multiplied operand's, through the VJP
    of `prologue(...)` rounded to `compute`, an entrywise one's on its launch (`pulled.launched`, `plain` its
    call's options). Rows past the routed rows take zero cotangent; a whole prologue may read inputs past
    them, and only a row-independent VJP gives an unused row the first active one's (normalization at 0)."""
    from .templates.gemm import pulled  # its launch lowered once by the tuner (`tuning.lowered_once`)
    from .templates.gemm.locality import independent_pullback
    entrywise = plain is not None and _entrywise(lhs, prologue, arrays, axes_of, {**plain, 'gather': None})
    prologue = _meaning_of(prologue)  # a bound prologue pulled back through its meaning, whole
    dtype = jnp.dtype(lhs.dtype if compute is None else compute)
    if entrywise and (found := pulled.launched(prologue, dtype, d_operand, lhs, arrays, group_sizes)):
        return found[0], tuple(found[1:])
    routed = routed_rows(group_sizes, lhs.shape[0])
    nonempty = jnp.sum(group_sizes) > 0
    independent = independent_pullback(prologue, lhs, arrays, axes_of, dtype)

    def kept(array, axis):
        # An axis of no rows (a call of none, row 7610) holds no row to keep and none to take in its place.
        if not independent or array.shape[axis] <= 1:
            return array
        shape = [1] * array.ndim
        shape[axis] = array.shape[axis]
        return jnp.where(routed.reshape(shape), array, jax.lax.slice_in_dim(array, 0, 1, axis=axis))

    rows_at = tuple(axes.index('rows') if 'rows' in axes else None for axes in axes_of)
    inputs = (kept(lhs, 0), *(array if axis is None else kept(array, axis)
                              for array, axis in zip(arrays, rows_at, strict=True)))

    def multiplied(x, *sides):
        # A groups axis's value at each row, kept as a row operand's is; its transpose sums each group's rows.
        sides = tuple(kept(side, axes.index(GROUPS)) if GROUPS in axes else side
                      for side, axes in zip(hook_sides.rows(sides, axes_of, group_sizes, lhs.shape[0]),
                                            axes_of, strict=True))
        return prologue(x.astype(dtype), *sides).astype(dtype)

    _, pull = jax.vjp(multiplied, *inputs)
    d_lhs, *d_sides = pull(jnp.where(routed[:, None], d_operand.astype(dtype), 0))
    mask = routed[:, None] & nonempty if independent else nonempty
    d_lhs = jnp.where(mask, d_lhs, 0)
    d_sides = [d if d.dtype == jax.dtypes.float0 else jnp.where(nonempty, d, 0) for d in d_sides]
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
    jaxpr = jax.make_jaxpr(lambda *values: _tupled(epilogue, *values))(*(acc,) * count, *sides).jaxpr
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


def _reads_accumulators(vjp: tuple, count: int) -> bool:
    """Whether the epilogue's VJP (`_epilogue_vjp`'s program) reads any of its `count` accumulators: a bias's
    does not, a product with a side operand's does. Read from the VJP's own program, shapes alone."""
    closed, _ = vjp
    return bool(set(closed.jaxpr.invars[:count]) & read_by(closed.jaxpr, closed.jaxpr.outvars))


def _epilogue_vjp(epilogue, count: int, acc: jax.ShapeDtypeStruct, sides: tuple):
    """The epilogue's VJP as a program of its `count` accumulators (each `acc`), its side operands and its
    outputs' cotangents, and the cotangents' variables in it."""
    tupled = functools.partial(_tupled, epilogue)

    def pulled(accs, sides, cotangents):
        return jax.vjp(tupled, *accs, *sides)[1](cotangents)

    accs = (acc,) * count
    outs = jax.eval_shape(tupled, *accs, *sides)
    closed = jax.make_jaxpr(pulled)(accs, sides, outs)
    return closed, list(closed.jaxpr.invars[count + len(sides):])


def _tupled(hook, *args) -> tuple:
    """`hook`'s outputs as a tuple, one or several."""
    return as_tuple(hook(*args))


def _grouped(lhs, rhs, paired, group_sizes, layer=None) -> tuple:
    """A call's matrix and its pair's as its launches read them, its group sizes (a dense product's one group
    of every row) and the matrix of its matrices (`as_groups`, `rhs` held as given across its derivative) the
    first group reads, None for the first: a stack's at `layer` (`gemm`) the layer's first, its stored groups
    a layer apart; a layer of one matrix its groups share the layer's matrix itself (`_shared_layer`). Spread
    over every layer's groups, a launch tiled the stack's, most empty: Qwen3-30B-A3B's 128 experts over 8
    layers on an H100 took a decode step longer over 1024 groups than summing offsets. Refused where a
    layer's (or the bank's) matrices are neither one a group nor one its groups share, as XLA's product is."""
    if group_sizes is not None:
        held = rhs.shape[1] if layer is not None else grouped_shape(rhs.shape)[0]
        if held != group_sizes.shape[0] and not shares_matrix(held, group_sizes.shape[0]):
            raise ValueError(f"a grouped call of {group_sizes.shape[0]} groups reads a matrix a group or one "
                             f"they share, not {held}")
    rhs, paired, layer = _shared_layer(rhs, paired, group_sizes, layer)
    sizes = jnp.full((1,), lhs.shape[0], jnp.int32) if group_sizes is None else group_sizes.astype(np.int32)
    stored = 1 if group_sizes is None else rhs.shape[1]
    return rhs, paired, sizes, None if layer is None else jnp.asarray(layer, jnp.int32) * stored


def _held(group_sizes) -> Callable:
    """The sizes a call's launches read of the traced ones they are given: NumPy's where the call's are,
    known as it traces (a batched product's equal groups), past the binder and the batching wrappers that
    take every operand traced, so its launches make their tables on the host (`row_tiles.static`); traced, a
    batched training step's tables took a prefix sum, a sort and three more fusions beside its products.
    Else the traced ones."""
    if isinstance(group_sizes, np.ndarray):
        return lambda traced: group_sizes
    return lambda traced: traced


def _shared_layer(rhs, paired, group_sizes, layer) -> tuple:
    """A stack's `layer` (`gemm`'s) of one matrix its groups all share (`shares_matrix`: `[layers, 1, depth,
    width]` read by several groups) as that matrix's call, its pair's alike: the layer's one matrix (a slice
    of one matrix, its gradient the stack's at the layer, zero at every other), no layer left, so every
    launch, price and pullback reads the layer's geometry from its operand, none a next layer's matrix for
    its next group. Every other call as it is."""
    if layer is None or group_sizes is None or not shares_matrix(rhs.shape[1], group_sizes.shape[0]):
        return rhs, paired, layer
    layers = (None if matrix is None else jax.lax.dynamic_index_in_dim(matrix, layer, 0, keepdims=False)
              for matrix in (rhs, paired))
    return (*layers, None)


def _matrices_grouped(rhs, paired, beside: tuple) -> tuple:
    """A `gemm` call's matrices as its launches read them (`as_groups`): its own, its pair's, those beside."""
    return as_groups(rhs), None if paired is None else as_groups(paired), tuple(map(as_groups, beside))
