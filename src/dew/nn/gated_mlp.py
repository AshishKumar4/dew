"""A gated MLP's three products composed on the GEMM template's hooks (docs/design/kernel-templates.md,
Appendix C rows 17 and 18).

The gate and up projections share one paired GEMM. Its epilogue rounds both projections and applies the
activation to form the down projection's input. In a dense block retaining that input and the projections,
the down product is plain: only a differentiated producer stores the rounded gate and up for its epilogue's
VJP. A block recomputing those intermediates instead hands the formed input and its prologue to the down
product so its pullback can reconstruct them. Both use GEMM's existing derivative rules. A projection's
bias (a checkpoint's `mlp_bias`) is added in its product's epilogue as its own call adds it
(`_bias_epilogues`), its gradient the epilogue's.

The fused MLP runs where its selector (`GATED_MLP`) takes it: named (`generation.chosen(gated_mlp=
'fused')`), or where the cost model prices its fused region below the products apart on the target
(`priced`); its projections apart otherwise, as `GatedMLP` ran them.
"""

import contextlib
import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.linen.dtypes import canonicalize_dtype, promote_dtype
from flax.typing import PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew import _cache
from dew.nn import activations, precision_values
from dew.nn.copies import read_narrow
from dew.nn.dense import _rounds_once
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Staged, Statement, bind
from dew.nn.joined import Leaves, Projections, projection_requirements, projections_of
from dew.nn.kernels import gemm, projections, selection
from dew.nn.kernels.generation import INHERENT, Choice, Route, chosen, gpu_target
from dew.nn.kernels.selection import Kernel, KernelRefused, Op, Refusal, Requirement, analysed, forced, select
from dew.nn.kernels.targets import GpuTarget
from dew.nn.kernels.templates.gemm import launched_whole, sides as hook_sides, wide
from dew.nn.kernels.templates.gemm.hooks import ColumnLocal, hook_lowers
from dew.nn.kernels.templates.hooks import NO_HOOK, FieldHook, Hook, Side
from dew.nn.kernels.templates.product import declared
from dew.nn.norms import RmsRead
from dew.nn.residuals import RECOMPUTED, RETAINED, Residual, offer, retains
from dew.nn.sharding import on_shards

RECIPE_DOWN_ROW = 'ledger 17087'
"""The row tracking a prologue on a recipe-quantized down product (the activation and its block quantize in
the launch)."""


@dataclasses.dataclass(frozen=True)
class GatedCase:
    """A gated MLP's three projections (gate, up, down) as the fused MLP's selector reads them
    (`GATED_MLP`): their `joined.Projections`, whether they agree in dtype, precision and promotion
    (`uniform`), the rows the products multiply in the dtype they run at (`rows`, flattened,
    `fused_products`'), the gate's and the down projection's kernels in it (`kernels`, `[in, hidden]` /
    `[hidden, out]` for dense or `[experts, in, hidden]` / `[experts, hidden, out]` for grouped, None where
    unavailable; the down projection's None where it is a packed bank's launch over formed rows, alike
    fused or apart, unweighed: `gemm.gemm`'s formed rows, row 16680), whether a launch sees the rows and
    kernels whole (`whole`: no automatic mesh axis splits them), the products' `precision`, the gated
    product's elementwise `hook` (None where the activation has none, e.g. `Situ`), whether the call is
    grouped (`grouped`: expert-sorted rows in `moe.gated_experts`), whether the gate and up projections
    pair (`paired`), and whether the down projection accepts a prologue (`down_prologue`)."""

    projections: Projections
    uniform: bool
    rows: jax.ShapeDtypeStruct
    kernels: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct | None] | None
    whole: bool
    precision: PrecisionLike
    hook: Callable[[jax.Array, jax.Array], jax.Array] | None
    """The gated product's hook (`activations.gated_hook` of the activation and its limit), which the paired
    product's epilogue and the down product's prologue trace; None where the activation has no hook."""
    gated: tuple[str, float | None] | None = None
    """The activation and limit the hook is made from (`activations.gated_hook`), which a price is shared by
    (`priced`); None where a caller hands its own hook."""
    biases: tuple[Hook | None, Hook | None, Hook | None] = (None, None, None)
    """Each projection's bias (gate, up, down) as the fused MLP's epilogues add it (`_bias_epilogues`), its
    side abstract; None where it takes none or no epilogue adds it (`unadded_bias`)."""
    roundings: tuple[bool | None, bool | None, bool | None] = (None, None, None)
    """Whether each projection's own call rounds its bias once with its product (`_roundings`), None where it
    takes none."""
    grouped: bool = False
    paired: bool = True
    down_prologue: bool = True
    group_sizes: jax.ShapeDtypeStruct | None = None
    gather: jax.ShapeDtypeStruct | None = None
    scatter: jax.ShapeDtypeStruct | None = None
    layer: jax.ShapeDtypeStruct | None = None
    names: tuple[str, str, str] | None = None
    unclamped_swiglu: bool = False
    adapted: bool = False
    """Whether an adapter's update adds to each grouped projection's output (`moe.gated_experts`' `adapted`),
    which no fused product holds."""
    packed_mx: bool = False
    """Whether gate and up are prepacked `formats.MxFp8Bank` pairs fused by `mxfp8_grouped`."""
    prologue: Hook | None = None
    """The prologue the pair's launch reads its rows through (a mixture's scaling of the rows it gathers,
    `moe._streamed`'s), its side operands abstract; None for rows read as they lie."""
    placement: tuple[jax.sharding.PartitionSpec, dict, jax.ShapeDtypeStruct] | None = dataclasses.field(
        default=None, compare=False)

    @property
    def dtype(self) -> jnp.dtype:
        """The dtype the products run at, the promotion `gated_mlp` runs (`promote_dtype`'s)."""
        return jnp.dtype(self.rows.dtype)

    @property
    def unadded_bias(self) -> bool:
        """Whether some projection's bias is of a dtype no epilogue adds one in (`projections.bias_epilogue`:
        its own call adds it past the product)."""
        return any(hook is None and once is not None
                   for hook, once in zip(self.biases, self.roundings, strict=True))

    def launch_refusal(self) -> Refusal | None:
        """Why the paired gate/up and down launches themselves do not run, not the two plain products (a
        paired epilogue can exhaust a family's tile resources even where each projection separately takes a
        native launch; a mesh axis splitting them, a CPU, a declared XLA cell, or hooks the gated product's
        operations do not lower on, an exact GELU's erf behind an optimization barrier): the GEMM
        selector's own refusal under its row (`_untaken`), None where they run."""
        if self.packed_mx:
            from dew.nn.kernels import mxfp8_grouped

            return mxfp8_grouped.gated_refusal(
                self.rows.dtype, self.precision, self.whole,
                None if self.gated is None else self.gated[0])
        if self.kernels is None or self.hook is None:
            return Refusal('launched', "the call holds no kernels a launch reads, or no hook")
        # A dense MLP runs under its template backend (`gated_mlp`), as it is admitted.
        with contextlib.nullcontext() if self.grouped else _template_backend():
            return _paired_refusal(
                self.rows, *self.kernels, self.dtype, self.precision, self.hook, whole=self.whole,
                dense=not self.grouped, group_sizes=self.group_sizes, gather=self.gather,
                scatter=self.scatter, layer=self.layer, unclamped_swiglu=self.unclamped_swiglu,
                biases=self.biases)

    def wide_refusal(self) -> Refusal | None:
        """Why the GEMM template does not launch the wide split-epilogue product (`wide.gated_product`) and
        plain down product (`projections.launches`) on this device, None where it does; asked only where
        `wide` is chosen. The selector's own refusal under its row where it takes another kernel
        (`_untaken`)."""
        from dew.nn.kernels import generation, grouped_matmul

        gate, down = self.kernels or (None, None)
        if self.grouped or gate is None or down is None or self.hook is None or gate.shape[-1] % wide.GROUP:
            return Refusal('wide_launched', "the call is outside the wide product (grouped, of no kernels, "
                           "a packed down bank or no hook, or of an unaligned hidden width)")
        if not self.whole:
            return Refusal('wide_launched', "a mesh axis splits the rows or kernels, which the wide product "
                           "reads whole")
        wide_kernel = jax.ShapeDtypeStruct((1, gate.shape[0], 2 * gate.shape[-1]), self.dtype)
        sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
        hidden = jax.ShapeDtypeStruct((self.rows.shape[0], gate.shape[-1]), self.dtype)
        bias = jax.eval_shape(_wide_bias, self.biases[:2])
        epilogue = _wide_epilogue(self.hook, self.dtype, _wide_labels(self.names), bias.fn)
        down_bias = self.biases[2]
        with generation.probing(), _template_backend():
            try:
                call, product = gemm._gemm_call(
                    self.rows, wide_kernel, sizes, None, (), (), epilogue,
                    *hook_sides.split(bias.sides, 'epilogue', sizes),
                    (self.dtype,) * (1 + epilogue.saved), several=True, transpose_rhs=False, interpret=False,
                    precision=self.precision, dense=True, paired=None, first=None, gather=None,
                    scatter=None, summed_as=())
                case = grouped_matmul.grouped_case(*call, product=product, whole=self.whole)
                if (refused := _untaken(_route(case), "the wide gated product")) is not None:
                    return refused
                # A packed SwiGLU's pullback is XLA's (`_packed_pull`), and its down product XLA's but where
                # the call names its products' kernel: then its down and the down's gradient that kernel's.
                packed = _packed_pull(self.unclamped_swiglu)
                if not packed or _callers_products() is not None:
                    if not (projections.launches(hidden, down, self.dtype, self.precision, whole=self.whole)
                            and (down_bias is None or gemm.epilogue_capable(
                                hidden, down, out_dtype=self.dtype, precision=self.precision,
                                epilogue=down_bias))):
                        return Refusal('wide_launched', "no launch of the template takes the down product, "
                                       "with its bias where it takes one")
                    widths = (None if packed else 2 * gate.shape[-1], down.shape[-1])
                    if (refused := _gradients_refusal(self.rows, hidden, *widths, self.dtype, self.precision,
                                                      whole=self.whole)):
                        return refused
            except KernelRefused as error:
                return error.first
        tile = jax.ShapeDtypeStruct((128, 128), self.dtype)
        if not hook_lowers(self.hook, (tile, tile), gpu_target()):
            return Refusal('wide_launched', "the gated product's hook lowers on no launch of this target")
        return None


_BACKEND_NAMED: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar("gated_mlp_backend_named", default=False))
"""Whether the grouped products' kernel named here is `_template_backend`'s own, no caller's: a trace reads
it (`_callers_products`), a kernel's price does not."""


@contextlib.contextmanager
def _template_backend():
    """A fused MLP composes Mosaic launches, its children's derivatives among them (`gemm.gemm`'s execution
    bound to the grouped selector, which a deferred pullback runs under): a bare product's measured fallback
    does not price the whole MLP (a GH200's dense down dW, an XLA cell, under the retained GH200 paired cell,
    row 15167); an explicit product choice still controls both admission and execution, and stays the
    caller's within (`_callers_products`)."""
    if forced(Choice.GROUPED_MATMUL) is not None:
        yield
        return
    token = _BACKEND_NAMED.set(True)
    try:
        with chosen(grouped_matmul="mosaic"):
            yield
    finally:
        _BACKEND_NAMED.reset(token)


def _callers_products() -> str | None:
    """The kernel the call names for its grouped products (`generation.chosen`), None where it names none:
    the template `_template_backend` names for the fused MLP's own launches is no caller's (row 16968: an
    A100's packed SwiGLU ran its down product on XLA under a call naming the template)."""
    return None if _BACKEND_NAMED.get() else forced(Choice.GROUPED_MATMUL)


def _packed_pull(unclamped_swiglu: bool) -> bool:
    return unclamped_swiglu and RECOMPUTED.value == () and gpu_target().architecture.family == "mma.sync"


def _recomputes_gate_up() -> bool:
    """Whether an enclosing remat rung recomputes the gate or up projection (`RECOMPUTED`)."""
    recomputed = RECOMPUTED.value or ()
    return Residual.GATE_PROJ in recomputed or Residual.UP_PROJ in recomputed


def _wide_labels(names: tuple[str, str, str] | None) -> tuple[str, ...]:
    """Checkpoint labels under which `wide_products` names its gate+up residual."""
    return names[:2] if names is not None else (Residual.GATE_PROJ, Residual.UP_PROJ)


def _exposes_wide_residual(labels: tuple[str, ...]) -> bool:
    """Whether an enclosing remat rung retains a gate/up label while recomputing `Residual.GATED_PRODUCT`."""
    recomputed = RECOMPUTED.value or ()
    return (not _recomputes_gate_up()
            and Residual.GATED_PRODUCT in recomputed
            and any(label in RETAINED.value for label in labels))


def _wide_epilogue(hook: Callable, dtype: jnp.dtype, labels: tuple[str, ...],
                   added: Callable | None = None) -> wide.Gated:
    """The `wide.Gated` epilogue shared by `GatedCase.wide_launched` and `wide_products`, adding the gate's
    and up's biases by `added` (`_wide_bias`'s function). A saved biased product is returned
    (`_wide_minimal_rule`): its epilogue reads its accumulator past the bias, which no kept rounding stands
    in for (`gemm._rounded_accumulators`), so a saved residual's reverse would form the product again;
    returned, the down product's prologue differentiates the gated product at the kept gate and up."""
    saved = not _recomputes_gate_up()
    returned = _exposes_wide_residual(labels) or (saved and added is not None)
    return wide.Gated(hook, dtype, saved=saved, returned=returned, added=added)


@dataclasses.dataclass(frozen=True)
class _InTurn(FieldHook):
    """Biases added to an accumulator in turn, each by its function (`added`) and its side, in order: a wide
    product's gate's and up's where their own calls add them differently (`_wide_bias`), each side -0.0 in
    the other's columns, which leaves each value there as it is."""

    added: tuple[Callable, ...]

    def __call__(self, acc: jax.Array, *sides: jax.Array) -> jax.Array:
        for add, side in zip(self.added, sides, strict=True):
            acc = add(acc, side)
        return acc


def _wide_bias(biases: tuple[Hook | None, Hook | None]) -> Hook:
    """The gate's and up's biases (`_bias_epilogues`' hooks, None where one takes none) as the wide product's
    one epilogue adds them (`wide.Gated`'s `added`): one side for each function adding them, each the biases
    it adds interleaved as their kernels' columns are (`wide.interleaved`), -0.0 in the other's columns,
    which leaves each value there as it is (`x + -0.0` is `x`, a zero's sign too), one vector over the
    columns (`('columns',)`), which reaches the epilogue at its own shape, so the launch binds the epilogue
    as its maker declares it (`locality.bound`); two functions added in turn (`_InTurn`: a once-rounded
    bias's and one added past the rounded product, `dense._rounds_once`), the one whose sum keeps the
    accumulator's width first, as a sum the other rounds reads it then; `NO_HOOK` where neither takes one."""
    present = [hook for hook in biases if hook is not None and hook.fn is not None]
    if not present:
        return NO_HOOK
    ways: list[Callable] = []
    for hook in present:
        if (added := hook.fn) is not None and added not in ways:
            ways.append(added)

    def held(added: Callable) -> jax.Array:
        return next(hook.sides[0].value for hook in present if hook.fn is added)

    def rounds(added: Callable) -> bool:
        acc = jax.ShapeDtypeStruct((1, 1), jnp.float32)
        return jax.eval_shape(added, acc, held(added)).dtype != acc.dtype

    ways.sort(key=rounds)

    def side(added: Callable) -> Side:
        laid = [hook.sides[0].value if hook is not None and hook.fn is added else -jnp.zeros_like(held(added))
                for hook in biases]
        return Side(wide.interleaved(*laid).reshape(-1), ('columns',))

    return Hook(ways[0] if len(ways) == 1 else _InTurn(tuple(ways)), tuple(side(added) for added in ways))


def _grouped_stack(matrix: jax.ShapeDtypeStruct, dtype: jnp.dtype,
                   layered: bool) -> jax.ShapeDtypeStruct | None:
    """Flatten a 4D stacked expert bank `[layers, experts, in, out]` to 3D when `layered`, or keep 3D."""
    if layered and matrix.ndim == 4:
        return jax.ShapeDtypeStruct((matrix.shape[0] * matrix.shape[1], *matrix.shape[2:]), dtype)
    return matrix if matrix.ndim == 3 else None


@dataclasses.dataclass(frozen=True)
class _RetainedPair:
    """The rounded gate and up are GEMM residuals; only their gated product leaves the producer."""

    rounded: Callable
    residuals = 2

    def __call__(self, first, second):
        return self.rounded(first, second)

    def unsaved(self) -> Callable:
        return self._hidden

    def _hidden(self, first, second):
        return self.rounded(first, second)[-1:]


@dataclasses.dataclass(frozen=True)
class _PairBiased(FieldHook):
    """A paired product's epilogue past its projections' biases: each accumulator its projection's bias added
    as that projection's own call adds it (`added`, its `projections.bias_epilogue` function, None where it
    takes none), each biased one reading its side in turn (`[1, hidden]`, one value a column), and rounded
    to `dtype`: the pair alone, or through `then` (`activations.rounded_gated`'s: the pair and their gated
    product)."""

    added: tuple[Callable | None, Callable | None]
    dtype: jnp.dtype
    then: Callable | None = None

    def __call__(self, first: jax.Array, second: jax.Array, *sides: jax.Array) -> tuple[jax.Array, ...]:
        biases = iter(sides)
        pair = tuple((acc if add is None else add(acc, next(biases))).astype(self.dtype)
                     for acc, add in zip((first, second), self.added, strict=True))
        return pair if self.then is None else self.then(*pair)


def _paired_form(rows, down, *, dense: bool, unclamped_swiglu: bool, biased: bool) -> str:
    """The paired product's epilogue form under the call's remat policy: 'plain' where an ordinary SwiGLU
    owns its gate/up pull, the pair rounded alone and its gated product formed after it; 'retained' where
    an explicit save keeps the gated product, the gate and up the pair's residuals (`_RetainedPair`), the
    down product plain; 'rounded' otherwise, the pair and their gated product, which the down product's
    prologue differentiates. A `biased` pair (its gate's or up's) is never retained: its epilogue reads its
    accumulators past their biases, which no kept rounding stands in for (`gemm._rounded_accumulators`),
    so its reverse would form the pair again; rounded, the down product's prologue differentiates the gated
    product at the kept gate and up."""
    if dense and unclamped_swiglu and RECOMPUTED.value == () and not RETAINED.value:
        if down is None or "tcgen05" not in gpu_target().architecture.issuers:
            return 'plain'
        # The immediate pair pull reads gate, up and dY and writes dGate and dUp.
        # Its sibling dW consumes the hidden activation. XLA schedules dW first
        # when it frees more than its result costs, otherwise the activation
        # overlaps that pull as well. Apart, the down gradients are both formed
        # before SwiGLU's pull reads dHidden. Compare the two peaks in elements
        # of the common product dtype, excluding the input held by both.
        hidden, width = down.shape
        activation = rows.shape[0] * hidden
        output = rows.shape[0] * width
        kept = activation if activation <= hidden * width else 0
        rounded_peak = 4 * activation + output + kept
        apart_peak = max(4 * activation + output, 5 * activation)
        if rounded_peak > apart_peak:
            return 'plain'
    # Even a decoder with no local remat installs an empty recompute list. Only an explicit save
    # distinguishes its hidden operand from a caller's checkpoint retaining just gate and up.
    if dense and not biased and not _recomputes_gate_up() and kept_gated_product(explicit=True) is not None:
        return 'retained'
    return 'rounded'


def _paired_epilogue(hook: Callable, dtype: jnp.dtype, form: str,
                     added: tuple[Callable | None, Callable | None] = (None, None)
                     ) -> tuple[Callable | None, tuple]:
    """The paired product's epilogue in `form` (`_paired_form`) and its outputs' dtypes, the gate's and up's
    biases added by `added` (`_PairBiased`; None, none): None for a plain unbiased pair."""
    biased = any(add is not None for add in added)
    if form == 'plain':
        return (ColumnLocal(_PairBiased(added, dtype), rows_local=True) if biased else None), (dtype, dtype)
    rounded = activations.rounded_gated(hook, dtype)
    if form == 'retained':
        return _RetainedPair(rounded), (dtype, dtype, dtype)
    # A bias is one value a column (`(None, 'columns')`), so the epilogue stays column- and row-local.
    return (ColumnLocal(_PairBiased(added, dtype, rounded), rows_local=True) if biased else rounded,
            (dtype, dtype, dtype))


def _paired_launch(hook: Callable, dtype: jnp.dtype, form: str,
                   biases: Sequence[Hook | None]) -> tuple[Hook | None, tuple]:
    """The paired product's epilogue in `form` (`_paired_form`) as its launch takes it, admitted, priced and
    run alike (row 16969: a price of the pair's epilogue without its biases' functions and sides): its
    function (`_paired_epilogue`, the gate's and up's biases added by their hooks' functions) and those
    biases' sides after it, and its outputs' dtypes; None for a plain unbiased pair."""
    gate_bias, up_bias = (NO_HOOK if bias is None else bias for bias in biases[:2])
    epilogue, output_dtypes = _paired_epilogue(hook, dtype, form, (gate_bias.fn, up_bias.fn))
    return (None if epilogue is None else Hook(epilogue, (*gate_bias.sides, *up_bias.sides))), output_dtypes


def _route(case) -> Route:
    """The GEMM selector's route for a grouped product's `case` (`grouped_matmul.grouped_case`), reported
    nowhere (`selection.decided`): the kernel it takes, the one it prefers and why that one refused, and the
    kernel the run names for grouped products."""
    # Read at a call: a run configuration imports this module, whose domain imports no tuner (test_imports).
    from dew.nn.kernels import grouped_matmul

    return selection.decided(grouped_matmul.GROUPED, case)


def _untaken(route: Route, what: str) -> Refusal | None:
    """Why the GEMM selector's `route` for `what` takes another kernel than the template, None where it takes
    the template: the run naming that other kernel for grouped products (`chosen`); else the template's own
    refusal its route holds, its detail naming `what`, under the row of the GEMM requirement that gives it
    (`selection.Requirement.check` keeps it), or the measured preference over it; else the selector's
    preference."""
    from dew.nn.kernels import grouped_matmul

    template = grouped_matmul.MOSAIC.name
    if route.kernel == template:
        return None
    if route.forced not in (None, template):
        return Refusal('named', f"{what}: the run names {route.forced} for grouped products")
    if route.preferred == template and route.refusal is not None:
        return dataclasses.replace(route.refusal, detail=f"{what}: {route.refusal.detail}")
    return Refusal('launched', f"the GEMM selector prefers {route.kernel} for {what} here")


def _gradients_refusal(rows: jax.ShapeDtypeStruct, hidden: jax.ShapeDtypeStruct, gate_width: int | None,
                       down_width: int, dtype: jnp.dtype, precision: PrecisionLike, *,
                       whole: bool) -> Refusal | None:
    """Why a dense fused MLP's kernel gradients do not run on the template its backend names
    (`_template_backend`, under which its backward runs too), None where they do: the gate and up
    projections' (`rows` times their cotangent, `gate_width` wide; none where None, a packed pullback's,
    XLA's) and the down projection's (`hidden` times the output's), as the backward forms them
    (`gemm._gemm_t`). An H100's fp32 MLP takes its TF32 forwards on mma.sync and no kernel gradient there, so
    it is not fused. A refusal raises, as the forwards' does."""
    from dew.nn.kernels import grouped_matmul

    product = declared(dtype, precision, outputs=(dtype,), operands=(dtype, dtype))
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    gradients = (((rows, gate_width, "the gate and up kernels' gradient"),) if gate_width is not None else ())
    for lhs, width, what in (*gradients, (hidden, down_width, "the down kernel's gradient")):
        call = grouped_matmul.tgmm_call(lhs, jax.ShapeDtypeStruct((lhs.shape[0], width), dtype), sizes,
                                        out_dtype=dtype, interpret=False, promoted=product.promoted,
                                        dense=True)
        case = grouped_matmul.grouped_case(*call, product=product, whole=whole)
        if (refused := _untaken(_route(case), what)) is not None:
            return refused
    return None


def _paired_refusal(rows: jax.ShapeDtypeStruct, gate: jax.ShapeDtypeStruct, down: jax.ShapeDtypeStruct | None,
                    dtype: jnp.dtype, precision: PrecisionLike,
                    hook: Callable[[jax.Array, jax.Array], jax.Array], *, whole: bool, dense: bool,
                    group_sizes: jax.ShapeDtypeStruct | None, gather: jax.ShapeDtypeStruct | None,
                    scatter: jax.ShapeDtypeStruct | None, layer: jax.ShapeDtypeStruct | None,
                    unclamped_swiglu: bool,
                    biases: tuple[Hook | None, Hook | None, Hook | None] = (None, None, None)
                    ) -> Refusal | None:
    """Weigh the same gate/up pair and down call through the GEMM selector, with actual route tables: None
    where each runs on the template, else the selector's own refusal under its row (`_untaken`). Dense down
    reads the pair's formed value. Grouped admission checks the side hook as well, so a grouped target
    without the needed prologue will not enter the fused chain. Each launch is weighed with the biases its
    epilogue adds (`biases`, `GatedCase`'s), their sides abstract. A packed down bank's (`down` None) is the
    packed launch over formed rows, alike fused or apart, unweighed: a grouped call's alone."""
    from dew.nn.kernels import generation, grouped_matmul

    layered = layer is not None
    if dense and down is None:
        return Refusal('launched', "a dense MLP's down projection is a packed matrix, which no fused "
                       "MLP's dense launches multiply")
    gate_3d = jax.ShapeDtypeStruct((1, *gate.shape), dtype) if dense else _grouped_stack(gate, dtype, layered)
    down_3d = (None if down is None else jax.ShapeDtypeStruct((1, *down.shape), dtype) if dense
               else _grouped_stack(down, dtype, layered))
    if gate_3d is None or (down is not None and down_3d is None):
        return Refusal('launched', "the expert kernels stack into no grouped launch's operands")
    groups = gate.shape[1 if layered else 0] if not dense else 1
    sizes = jax.ShapeDtypeStruct((groups,) if group_sizes is None else group_sizes.shape, jnp.int32)
    if sizes.ndim != 1:
        return Refusal('launched', "the group sizes are not one vector a grouped launch reads")
    sorted_rows = rows.shape[0] if gather is None else gather.shape[0]
    hidden = jax.ShapeDtypeStruct((sorted_rows, gate_3d.shape[-1]), dtype)
    first = jax.ShapeDtypeStruct((), jnp.int32) if layered else None

    form = _paired_form(rows, down, dense=dense, unclamped_swiglu=unclamped_swiglu,
                        biased=any(bias is not None and bias.fn is not None for bias in biases[:2]))
    launch, output_dtypes = _paired_launch(hook, dtype, form, biases)
    epilogue = None if launch is None else launch.fn
    pair_sides = hook_sides.split(() if launch is None else launch.sides, 'epilogue', sizes)
    down_bias = NO_HOOK if biases[2] is None else biases[2]
    down_sides = hook_sides.split(down_bias.sides, 'epilogue', sizes)

    def pair_case(lhs: jax.ShapeDtypeStruct, table: jax.ShapeDtypeStruct | None, after, dtypes: tuple):
        call, product = gemm._gemm_call(
            lhs, gate_3d, sizes, None, (), (), after, *pair_sides, dtypes,
            several=True, transpose_rhs=False, interpret=False, precision=precision, dense=dense,
            paired=gate_3d, first=first, gather=table, scatter=None, summed_as=())
        return grouped_matmul.grouped_case(*call, product=product, whole=whole)

    def down_case(table: jax.ShapeDtypeStruct | None):
        prologue, operands, axes = (None, (), ()) if dense else (hook, (hidden,), (('rows', 'depth'),))
        call, product = gemm._gemm_call(
            hidden, down_3d, sizes, prologue, operands, axes, down_bias.fn, *down_sides, (dtype,),
            several=False, transpose_rhs=False, interpret=False, precision=precision, dense=dense,
            paired=None, first=first, gather=None, scatter=table, summed_as=())
        return grouped_matmul.grouped_case(*call, product=product, whole=whole)

    def untabled(case, table, retry, what: str) -> Refusal | None:
        # Mirror `gemm._gemm`: only when no tabled launch takes `gather`/`scatter` (`XLA`), `gemm._gemm`
        # gathers/scatters around the untabled grouped launch; CUTLASS runs with an XLA-formed prologue.
        route = _route(case)
        if route.kernel == grouped_matmul.XLA.name and table is not None:
            route = _route(retry())
        return _untaken(route, what)

    with generation.probing():
        try:
            sorted_lhs = (sorted_rows, rows.shape[-1])
            refused = untabled(pair_case(rows, gather, epilogue, output_dtypes), gather,
                               lambda: pair_case(jax.ShapeDtypeStruct(sorted_lhs, dtype), None, epilogue,
                                                 output_dtypes), "the paired product")
            if refused is None and isinstance(epilogue, _RetainedPair):
                refused = _untaken(_route(pair_case(rows, None, epilogue.unsaved(),
                                                    output_dtypes[epilogue.residuals:])),
                                   "the paired product's recomputed form")
            if refused is None and down_3d is not None:
                refused = untabled(down_case(scatter), scatter, lambda: down_case(None), "the down product")
            if refused is None and dense and down_3d is not None:
                refused = _gradients_refusal(rows, hidden, gate_3d.shape[-1], down_3d.shape[-1], dtype,
                                             precision, whole=whole)
        except KernelRefused as error:
            refused = error.first
    return refused


_BIAS_ADDED = Requirement[GatedCase](
    'bias_added', lambda case: not case.unadded_bias,
    "a projection's bias is of a dtype no epilogue adds one in (`projections.bias_epilogue`: its own call "
    "adds it past the product)", row=INHERENT, kind='handoff')
"""Both fused forms add each projection's bias in an epilogue (`_bias_epilogues`)."""


def separate_activation(activation: activations.GatedActivation) -> bool:
    """Keep the activation between projections when the caller requests
    separate products or names its activation kernel."""
    return forced(Choice.GATED_MLP) == "apart" or (
        activation == "swiglu" and forced(Choice.SWIGLU) is not None)


_ACTIVATION = Requirement[GatedCase](
    'activation', lambda case: case.gated is None or not separate_activation(case.gated[0]),
    "a named SwiGLU implementation requires a separate activation, incompatible with a fused gated MLP",
    row=INHERENT)


FUSED_SUPPORTS: tuple[Requirement[GatedCase], ...] = (
    # First, so a fused MLP named over an adapted call is refused whatever else hands it off.
    Requirement('unadapted', lambda case: not case.adapted,
                "an adapter's update adds to each projection's output, which neither the paired product's "
                "epilogue nor the down product's prologue holds", row='ledger 19313'),
    _ACTIVATION,
    *projection_requirements(lambda case: case.projections, "the fused MLP"),
    Requirement('uniform', lambda case: case.uniform,
                "the projections differ in dtype, precision or promotion", row=INHERENT, kind='handoff'),
    _BIAS_ADDED,
    Requirement('paired', lambda case: case.paired,
                "the gate and up projections cannot run as one paired product (apart, or of another layer "
                "stack than the down projection's)", row=INHERENT, kind='handoff'),
    Requirement('down_prologue', lambda case: case.down_prologue,
                "the down projection takes no prologue (a run's recipe taking the experts)",
                row=RECIPE_DOWN_ROW, kind='handoff'),
    Requirement('hook', lambda case: case.hook is not None,
                "the gated activation has no elementwise hook to lower on the template", row=INHERENT,
                kind='handoff'),
    analysed('launched', lambda case: case.launch_refusal(), INHERENT, kind='handoff'),
)
"""What the fused MLP needs to stand in for the projections' own calls: but an adapter's update (a
capability, which a named fused MLP is refused for), each a handoff, so a call outside them runs its
projections apart even where the fused MLP is named."""

FUSED = Kernel[GatedCase]('fused', FUSED_SUPPORTS)
"""The three products on the template's hooks (`fused_products`)."""

WIDE_SUPPORTS: tuple[Requirement[GatedCase], ...] = (
    _ACTIVATION,
    *projection_requirements(lambda case: case.projections, "the wide fused MLP"),
    Requirement('dense', lambda case: not case.grouped,
                "the wide split-epilogue product takes dense projections alone", row=INHERENT,
                kind='handoff'),
    Requirement('uniform', lambda case: case.uniform,
                "the projections differ in dtype, precision or promotion", row=INHERENT, kind='handoff'),
    _BIAS_ADDED,
    Requirement('aligned_hidden', lambda case: (
                    case.kernels is not None and case.kernels[0].shape[-1] % wide.GROUP == 0),
                f"the hidden width is not a multiple of {wide.GROUP} columns, the wide product's interleave",
                row=INHERENT, kind='handoff'),
    Requirement('hook', lambda case: case.hook is not None,
                "the gated activation has no elementwise hook to lower on the template", row=INHERENT,
                kind='handoff'),
    analysed('wide_launched', lambda case: case.wide_refusal(), INHERENT, kind='handoff'),
)
"""What the wide split-epilogue MLP needs to stand in for the projections' own calls."""

WIDE = Kernel[GatedCase]('wide', WIDE_SUPPORTS)
"""One wide interleaved gate+up product with a narrowed split-epilogue and plain down (`wide_products`)."""

def priced(case: GatedCase) -> str:
    """The fused MLP's preference (`GATED_MLP`): fused where the cost model prices the paired gate and up
    product, in the epilogue and outputs the call executes under its remat policy (`_paired_epilogue`: a
    dense one's `fused_products`, a grouped expert bank's `moe.gated_experts`, the three it keeps), below the
    two products apart and the gated product after them (`fused_gemm.priced`, on the target's rates, so per
    family and shape: the down product is plain either way); apart where it does not, and with nothing
    traced where neither fused form could take the call (unpaired, of unlike projections, of no kernels a
    launch reads, or of no hook made from an activation: each a requirement both forms state). Biases are
    priced in neither arm: each adds them alike, the fused pair in its epilogue, each projection apart in
    its own launch's (`projections.bias_hook`). A
    grouped call is priced as its launch runs it: the rows it gathers, every expert's matrices read. Held
    receipts: on par with apart at a 4B MLP's microbatch on a Hopper GPU, the wide form on an Ampere one;
    behind in forward at a larger microbatch, on par in training. The price is shared by every layer of
    one activation, epilogue form, shape, dtype and precision on one target (`_paired_price`)."""
    if case.packed_mx:
        return 'fused' if case.launch_refusal() is None else 'apart'
    operands = _price_operands(case)
    return 'fused' if operands is not None and _paired_price(*operands).fused else 'apart'


def paired_walks(case: GatedCase) -> tuple[float | None, float | None] | None:
    """The launches `priced` weighs a fused MLP's paired product by: its fused pair through the epilogue the
    call declares, and the projections apart, each at its own tile (the gate's and the up's launches,
    summed), each launch's seconds at the tile it derives on the target (`fused_gemm.launch_seconds`), over
    the rows, groups, gather and prologue it runs with; None where the price weighs none (`priced`'s early
    refusals)."""
    operands = _price_operands(case)
    return None if operands is None else _paired_price(*operands).walks


def _price_operands(case: GatedCase) -> tuple | None:
    """What a fused MLP's price reads of `case` (`_paired_price`'s arguments), None where it prices none:
    unpaired, of unlike projections, of no kernels a launch reads or of no hook made from an activation,
    each a requirement both fused forms state."""
    from dew.algebra.cost import pricing_key

    if (case.kernels is None or case.hook is None or case.gated is None or not _ACTIVATION.holds(case)
            or not case.uniform or not case.paired):
        return None
    (rows, depth), hidden = case.rows.shape, case.kernels[0].shape[-1]
    # A grouped launch multiplies the rows it gathers from its tokens (each token once a routed expert),
    # reading every bank of its `[..., experts, depth, hidden]` stack, one local expert's too (a grouped
    # launch's walk); a dense one its rows and one matrix.
    gathered = None
    if case.grouped and case.gather is not None:
        gathered, rows = rows, case.gather.shape[0]
    groups = case.kernels[0].shape[-3] if case.grouped else None
    precision = precision_values.effective_precision(case.precision)
    # The epilogue form the call declares under its remat policy and the gate's and up's biases (abstract:
    # their functions and their sides' types), priced as its launch runs them (`_paired_launch`).
    biases = case.biases[:2]
    executed = _paired_form(case.rows, case.kernels[1], dense=not case.grouped,
                            unclamped_swiglu=case.unclamped_swiglu,
                            biased=any(bias is not None and bias.fn is not None for bias in biases))
    return (case.gated, executed, biases, rows, depth, hidden, groups, gathered, case.prologue, case.dtype,
            precision, pricing_key(gpu_target()))


class _PairedPrice(NamedTuple):
    """A fused MLP's paired product as `priced` weighs it (`_paired_price`)."""

    walks: tuple[float | None, float | None]
    """The fused pair's launch seconds and the projections apart's, each at its own tile (the gate's and the
    up's, summed; `paired_walks`)."""
    fused: bool
    """Whether the fused pair prices below the products apart."""


@functools.lru_cache(maxsize=256)
def _paired_price(gated: tuple[str, float | None], form: str, biases: tuple[Hook | None, ...], rows: int,
                  depth: int, hidden: int, groups: int | None, gathered: int | None, prologue: Hook | None,
                  dtype: jnp.dtype, precision: jax.lax.PrecisionLike, target: GpuTarget) -> _PairedPrice:
    """The paired product of `rows` over pairs of `[depth, hidden]` kernels (one for a dense MLP, `groups`
    None; each of `groups` experts' for a grouped one, its rows gathered from `gathered` tokens where it
    gathers them, through `prologue` where it scales them) on `target` in its executed `form`
    (`_paired_form`), its gate's and up's `biases` added in its epilogue (abstract hooks, `GatedCase`'s), its
    epilogue the launch's (`_paired_launch`): one forming `gated`'s product (the rounded pair's,
    `activations.rounded_gated`) but in the plain form, whose gated product runs after it. Its walks: the
    fused pair's launch through that epilogue into its outputs, and the projections apart as they run
    (`fused_gemm.launch_seconds`, reading each epilogue's sides: a fused pair whose epilogue holds narrower
    columns walks more of them): a dense MLP's side by side, the plain pair into its two outputs (its biases
    added alike; `mlp.MLP._gate_and_up`'s one launch over both kernels' columns, `joined.BESIDES`); a
    grouped one's each its own unpaired launch at the tile it derives, its bias its epilogue, one output, None
    where either derives no tile (no beside path: a pair's second matrix and outputs staged beside its first
    can leave it a narrower tile than either projection's alone, a B300's gathered 256-expert pair 64
    columns of shared memory where apart took 128 or more); and whether the fused one prices below the
    products apart (`fused_gemm.priced`), each arm's launch no faster than its walk. The plain form's pair is
    the projections' own launch side by side, so it weighs nothing against itself: never fused, its walk the
    apart one's. Neither walked nor fused where `target` states no tensor rate, the hook untraced."""
    from dew._rime import facts as cost
    from dew.nn.kernels import fused_gemm

    if cost.rates(target, device=True).tensor is None:
        return _PairedPrice((None, None), fused=False)
    hook = activations.gated_hook(*gated)

    def walked(after: Hook | None, dtypes: tuple, *, paired: bool) -> float | None:
        return fused_gemm.launch_seconds(rows, depth, hidden, dtype, precision, paired=paired,
                                         epilogue=after, out_dtypes=dtypes, target=target,
                                         groups=groups, gathered=gathered, prologue=prologue)

    apart = _apart_walk(walked, hook, dtype, biases, dense=groups is None and gathered is None)
    if form == 'plain':
        # One program both ways: two walks of it, derived apart, would decide it by their last bit.
        return _PairedPrice((apart, apart), fused=False)
    launch, output_dtypes = _paired_launch(hook, dtype, form, biases)
    rounded = activations.rounded_gated(hook, dtype)
    paired = jax.ShapeDtypeStruct((rows, 2 * hidden), dtype)
    consumers = jax.make_jaxpr(lambda pair: rounded(pair[:, :hidden], pair[:, hidden:]))(paired).jaxpr
    walks = (walked(launch, output_dtypes, paired=True), apart)
    outputs = len(output_dtypes)
    region = fused_gemm.Region(
        rows=rows, depth=depth, width=2 * hidden, operands=dtype, result=dtype, precision=precision,
        operand_bytes=float((rows + (groups or 1) * 2 * hidden) * depth * dtype.itemsize),
        consumers=consumers, captured_bytes=0.0, output_bytes=float(outputs * rows * hidden * dtype.itemsize),
        launches=walks)
    return _PairedPrice(walks, fused=fused_gemm.priced(region, target)[2])


def _apart_walk(walked: Callable, hook, dtype: jnp.dtype, biases: tuple[Hook | None, ...], *, dense: bool
                ) -> float | None:
    """The seconds a gated MLP's projections apart walk (`_paired_price`'s second arm) as they run: a dense
    one's side by side, one plain pair (`walked(.., paired=True)`) into its two outputs; a grouped one's each
    its own launch (`paired=False`), its bias its epilogue (`projections.bias_hook`), one output, summed, None
    where either walks none."""
    if dense:
        plain, plain_dtypes = _paired_launch(hook, dtype, 'plain', biases)
        return walked(plain, plain_dtypes, paired=True)
    gate, up = (walked(None if bias is None or bias.fn is None else bias, (dtype,), paired=False)
                for bias in biases[:2])
    return None if gate is None or up is None else gate + up


GATED_MLP: Op[GatedCase] = Op(
    Choice.GATED_MLP, (FUSED, WIDE, Kernel('apart', (), generic=True, portable=True)), priced)
"""The fused MLP's selector: fused where its price wins (`priced`) and its requirements hold, the wide form
where the paired one hands the call on, else the projections apart; a call naming one runs it."""


def gated_case(x: jax.Array, projections_: Sequence[nn.Module], activation: str,
               limit: float | None = None, *, names: tuple[str, str, str] | None = None) -> GatedCase:
    """The `GatedCase` of a gated MLP's `projections_` (gate, up, down) over its input `x`, its gated product
    `activation`'s clamped at `limit`."""
    gate = projections_[0]
    found = projections_of(projections_)
    # A kernel a wrapper owns the products of (a served model's quantized kernel, `found.intercepted`) is
    # the wrapper's to read, never an array of the products' dtype.
    leaves = found.leaves if found.leaves is not None and not found.intercepted else None

    def held(index: int) -> tuple[jax.Array, ...]:
        # A projection's kernel and its bias where it takes one, which flax promotes with its input.
        return () if leaves is None else tuple(
            leaf for leaf in (leaves.kernels[index], leaves.stored[index]) if leaf is not None)

    dtype = canonicalize_dtype(x, *held(0), dtype=gate.dtype)
    uniform = all((p.dtype, p.precision, p.promote_dtype) == (gate.dtype, gate.precision, promote_dtype)
                  for p in projections_)
    if uniform and leaves is not None and gate.dtype is None:
        # An apart down projection takes the gated product's dtype, not the original input's.
        up = canonicalize_dtype(x, *held(1))
        uniform = up == dtype and jnp.result_type(dtype, *held(2)) == dtype
    stored: tuple[jax.Array | None, ...] = (None, None, None)
    roundings: tuple[bool | None, bool | None, bool | None] = (None, None, None)
    biases: tuple[Hook | None, Hook | None, Hook | None] = (None, None, None)
    if leaves is not None:
        stored, roundings = leaves.stored, _roundings(leaves, dtype)
        # Their epilogues as a launch reads them, abstract: no value of them is traced into the program.
        biases = jax.eval_shape(
            lambda held_biases: _bias_epilogues(_bias_sides(held_biases, roundings, dtype), roundings, dtype),
            stored)
    # Where the rows run per shard (`_placement`), the products are each shard's, of its rows and the
    # kernels and biases gathered whole in the map.
    placement = None if leaves is None else _placement(x, leaves)
    rows = (math.prod(x.shape[:-1]), x.shape[-1]) if placement is None else placement[2].shape
    return GatedCase(
        projections=found,
        uniform=uniform,
        rows=jax.ShapeDtypeStruct(rows, dtype),
        kernels=None if leaves is None else (jax.ShapeDtypeStruct(leaves.kernels[0].shape, dtype),
                                             jax.ShapeDtypeStruct(leaves.kernels[2].shape, dtype)),
        whole=placement is not None or launched_whole(x, None if leaves is None else leaves.kernels, stored),
        precision=gate.precision, hook=activations.gated_hook(activation, limit), gated=(activation, limit),
        biases=biases, roundings=roundings, names=names, placement=placement,
        unclamped_swiglu=activation == "swiglu" and limit is None)


def _roundings(leaves: Leaves, dtype) -> tuple[bool | None, bool | None, bool | None]:
    """Whether each projection's own call rounds its bias once with its product in `dtype`
    (`dense._rounds_once`, of the layer holding it, `leaves.layers`: a 16-bit product and an fp32-stored bias,
    added to its fp32 sums), else adds it, promoted to `dtype` as flax promotes it, to the rounded product;
    None where it takes none. Read of the dtypes alone (`dtype`'s own scalar standing in for the product's
    operands and the promoted bias)."""
    operand = np.zeros((), dtype)

    def once(index: int) -> bool | None:
        stored, layer = leaves.stored[index], leaves.layers[index]
        return None if stored is None else _rounds_once(layer, operand, operand, operand, stored)

    return once(0), once(1), once(2)


def _bias_sides(stored: Sequence[jax.Array | None], roundings: Sequence[bool | None],
                dtype) -> tuple[jax.Array | None, ...]:
    """Each projection's bias (`stored`, as its leaf holds it; None where it takes none) as its epilogue's
    side reads it (`_bias_epilogues`): as stored where its own call rounds it once with its product
    (`roundings`), else promoted to the products' `dtype`, as flax promotes it; widened to at least fp32, so
    shards a map splits the rows over sum its gradient there and it rounds once past their sum, as the
    projection's own rule sums it (`precision.biased`): the one value the map carries (`gated_mlp`)."""
    def side(bias: jax.Array | None, once: bool | None) -> jax.Array | None:
        if bias is None:
            return None
        value = bias if once else bias.astype(dtype)
        return value.astype(jnp.promote_types(value.dtype, jnp.float32))

    return tuple(side(bias, once) for bias, once in zip(stored, roundings, strict=True))


def _bias_epilogues(sides: Sequence[jax.Array | None], roundings: Sequence[bool | None],
                    dtype) -> tuple[Hook | None, Hook | None, Hook | None]:
    """Each projection's bias as the fused MLP's epilogue adds it to that projection's product in `dtype`, as
    its own call adds it (`dense._biased`): its side (`_bias_sides`) one value a column
    (`projections.bias_epilogue`), added to the fp32 sums and rounded once with them where that call rounds
    them once (`roundings`), else added to the rounded product; None where it takes none or for one of a
    dtype no epilogue adds one in."""
    def epilogue(index: int) -> Hook | None:
        side = sides[index]
        if side is None:
            return None
        return projections.bias_epilogue(side, side.shape[-1], dtype, rounded_once=roundings[index] is True)

    return epilogue(0), epilogue(1), epilogue(2)


def _placement(x: jax.Array, leaves: Leaves):
    """Where a gated MLP of `x` through its projections' `leaves` (gate, up, down) runs per shard
    (`projections.shard_placement`): its rows split alone on the mesh, each kernel, and each bias where it
    takes one, after them, gathered whole in the map from where the traced program's layout places it, as a
    projection's product maps its rows (`projections.mapped_shards`); None elsewhere."""
    paths = tuple(map(projections.kernel_path, leaves.layers))
    biased = [(path, bias) for path, bias in zip(paths, leaves.stored, strict=True) if bias is not None]
    return projections.shard_placement(
        x, (*leaves.kernels, *(bias for _, bias in biased)),
        (*paths, *((*path[:-1], jax.tree_util.DictKey('bias')) for path, _ in biased)))


_GROUPED_PROJECTIONS = Projections(
    dense=True, dot_general=True, intercepted=False, held=True, recipe=False, observed=False)
"""`Projections` stand-in for grouped expert banks (`moe.gated_experts`), which hold no Flax `Dense` modules
and validate pairing, recipes, and down-projection prologue eligibility directly via `GatedCase`."""


def _shape_struct(value: jax.Array | jax.ShapeDtypeStruct | None,
                  dtype=None) -> jax.ShapeDtypeStruct | None:
    """Normalize an array or `ShapeDtypeStruct` operand descriptor for `GatedCase`."""
    if value is None:
        return None
    return jax.ShapeDtypeStruct(value.shape, value.dtype if dtype is None else dtype)


def grouped_case(rows: jax.Array | jax.ShapeDtypeStruct,
                 kernels: tuple[jax.Array | jax.ShapeDtypeStruct,
                                jax.Array | jax.ShapeDtypeStruct | None] | None,
                 precision: PrecisionLike, gated: tuple[str, float | None] | None, *,
                 paired: bool = True, down_prologue: bool = True,
                 whole: bool | None = None,
                 group_sizes: jax.Array | jax.ShapeDtypeStruct | None = None,
                 gather: jax.Array | jax.ShapeDtypeStruct | None = None,
                 scatter: jax.Array | jax.ShapeDtypeStruct | None = None,
                 layer: int | jax.Array | jax.ShapeDtypeStruct | None = None,
                 prologue: Hook | None = None, adapted: bool = False,
                 packed_mx: bool = False) -> GatedCase:
    """The `GatedCase` of a grouped gated expert MLP (`moe.gated_experts`, row 12847) over `rows` in its
    compute dtype and `(gate, down)` expert kernel shapes (`[experts, in, hidden]` / `[experts, hidden, out]`
    or stacked `[layers, experts, ...]` with `layer`, None where unavailable; the down's None where it is a
    packed bank's launch over formed rows, alike fused or apart, unweighed), its gated product `gated`'s
    (the activation and the limit its hook is made from, `activations.gated_hook`; None for an activation
    with no hook, a `Situ`), plus optional `group_sizes`, `gather`, `scatter`, `layer` and `prologue` (the
    rows' scaling the pair's launch reads them through) launch descriptors, and whether an adapter's update
    adds to each projection (`adapted`). `whole`, whether the launches
    read their operands whole on every device (`launched_whole`); unnamed, as these describe them, which a
    caller holding the operands themselves names from theirs (`moe.gated_experts`)."""
    dtype = jnp.dtype(rows.dtype)
    flat_rows = jax.ShapeDtypeStruct((math.prod(rows.shape[:-1]), rows.shape[-1]), dtype)
    typed_kernels = (None if kernels is None else (
        jax.ShapeDtypeStruct(kernels[0].shape, dtype),
        None if kernels[1] is None else jax.ShapeDtypeStruct(kernels[1].shape, dtype)))
    return GatedCase(
        projections=_GROUPED_PROJECTIONS,
        uniform=True,
        rows=flat_rows,
        kernels=typed_kernels,
        whole=launched_whole(rows, kernels, group_sizes, gather, scatter) if whole is None else whole,
        precision=precision,
        hook=None if gated is None else activations.gated_hook(*gated),
        gated=gated,
        grouped=True,
        paired=paired,
        down_prologue=down_prologue,
        group_sizes=_shape_struct(group_sizes, jnp.int32),
        gather=_shape_struct(gather, jnp.int32),
        scatter=_shape_struct(scatter, jnp.int32),
        layer=None if layer is None else jax.ShapeDtypeStruct((), jnp.int32),
        unclamped_swiglu=gated == ("swiglu", None), adapted=adapted, packed_mx=packed_mx,
        prologue=None if prologue is None else Hook(prologue.fn, tuple(
            Side(_shape_struct(side.value), side.axes) for side in prologue.sides)))


def fuses_grouped(rows: jax.Array | jax.ShapeDtypeStruct,
                  kernels: tuple[jax.Array | jax.ShapeDtypeStruct,
                                 jax.Array | jax.ShapeDtypeStruct | None] | None,
                  precision: PrecisionLike, gated: tuple[str, float | None] | None, *,
                  paired: bool = True, down_prologue: bool = True,
                  whole: bool | None = None,
                  group_sizes: jax.Array | jax.ShapeDtypeStruct | None = None,
                  gather: jax.Array | jax.ShapeDtypeStruct | None = None,
                  scatter: jax.Array | jax.ShapeDtypeStruct | None = None,
                  layer: int | jax.Array | jax.ShapeDtypeStruct | None = None,
                  prologue: Hook | None = None, adapted: bool = False,
                  packed_mx: bool = False) -> bool:
    """Whether a grouped gated expert MLP (`moe.gated_experts`) runs fused on the GEMM template's hooks, as
    `GATED_MLP` selects it (`grouped_case`'s arguments)."""
    return select(GATED_MLP, grouped_case(
        rows, kernels, precision, gated, paired=paired, down_prologue=down_prologue, whole=whole,
        group_sizes=group_sizes, gather=gather, scatter=scatter, layer=layer,
        prologue=prologue, adapted=adapted, packed_mx=packed_mx)).kernel == 'fused'


def gated_mlp(x: jax.Array, projections_: Sequence[nn.Module], activation: str, *,
              limit: float | None = None, names: tuple[str, str, str] | None = None,
              squares: RmsRead | None = None):
    """Select and run the gated MLP once. None leaves the projections to their own calls; a fused route
    uses the kernels, dtype and placement already read for its admission. Empty contractions belong
    to the projections themselves; the templates don't flatten or launch them."""
    if not x.size or projections_[0].is_initializing():
        return None
    case = gated_case(x, projections_, activation, limit, names=names)
    form = select(GATED_MLP, case).kernel
    leaves = case.projections.leaves
    if form == 'apart' or leaves is None:
        return None
    # Both kernels admit only the standard uniform promotion. Cast the common input once, and each kernel
    # through the step's copy of it where it holds one (`copies.read_narrow`), as each projection apart does.
    inputs = jnp.asarray(x, dtype=case.dtype)
    kernels = tuple(jnp.asarray(read_narrow(projection, 'kernel', kernel, case.dtype), dtype=case.dtype)
                    for projection, kernel in zip(projections_, leaves.kernels, strict=True))
    # Each bias's side widened before the map (`_bias_sides`), so its gradient leaves each shard unrounded.
    sides = _bias_sides(leaves.stored, case.roundings, case.dtype)
    carried = tuple(side for side in sides if side is not None)

    def products(inputs, gate, up, down, *held_sides):
        # Each bias as its projection's own call adds it, in the epilogue of that projection's product.
        held = iter(held_sides)
        epilogues = _bias_epilogues(tuple(None if side is None else next(held) for side in sides),
                                    case.roundings, case.dtype)
        rows = inputs.reshape(-1, inputs.shape[-1])
        if form == 'wide':
            out = wide_products(rows, (gate, up, down), activation, limit=limit, precision=case.precision,
                                names=names, biases=epilogues, squares=squares)
        else:
            out = fused_products(rows, (gate, up, down), activation, limit=limit, precision=case.precision,
                                 names=names, biases=epilogues, squares=squares)
        return jax.tree.map(lambda a: a.reshape(*inputs.shape[:-1], a.shape[-1]), out)

    # Each device reads its own rows and gathers the kernels and biases, so gradients are reduce-scattered
    # back, a bias's summed over the devices where a gathered loop holds it replicated.
    placement = case.placement
    with _template_backend():
        if placement is None:
            return products(inputs, *kernels, *carried)
        split, gathered, _ = placement
        return on_shards(products, split, (inputs, *kernels, *carried), gathered=gathered)


@dataclasses.dataclass(frozen=True)
class _WideSpec:
    """Static wide-producer call shared by the retained and rematerialized rules."""

    hook: Callable
    epilogue: wide.Gated
    labels: tuple[str, ...]
    dtype: jnp.dtype
    precision: PrecisionLike
    interpret_on_cpu: bool
    backend: str | None
    squares: RmsRead | None = None

    def projections(self, rows, kernel, bias: Hook):
        """The wide product's rounded gate and up, the gate's and up's biases added by `bias`'s sides
        (`epilogue`'s `added`, `_wide_bias`), and their gated product."""
        with self.product_scope():
            rounded, hidden = gemm.gemm(rows, kernel, epilogue=Hook(self.epilogue, bias.sides),
                                        out_dtype=self.dtype, out_dtypes=(self.dtype,) * 2,
                                        precision=self.precision, interpret_on_cpu=self.interpret_on_cpu)
        for label in self.labels:
            rounded = checkpoint_name(rounded, label)
        return rounded, hidden

    def product_scope(self):
        # A checkpoint stages the custom JVP after the MLP's selection scope has exited.
        return chosen(grouped_matmul=self.backend) if self.backend is not None else contextlib.nullcontext()


def _wide_minimal_primal(spec: _WideSpec, rows: jax.Array, combined: jax.Array, down: jax.Array, bias: Hook,
                         down_bias: Hook):
    """Forward-only primal of minimal-remat `wide_products`: writes only the narrowed hidden output, each
    product's biases in its epilogue (`bias`, the gate's and up's, `_wide_bias`; `down_bias`)."""
    with spec.product_scope():
        hidden = wide.gated_product(rows, combined, spec.hook, out_dtype=spec.dtype, saved=False, name=None,
                                    precision=spec.precision, interpret_on_cpu=spec.interpret_on_cpu,
                                    bias=bias)
        return _down_product(hidden, down, down_bias, spec.precision, spec.interpret_on_cpu, spec.squares)


def _wide_minimal_meaning(spec: _WideSpec, rows: jax.Array, combined: jax.Array, down: jax.Array, bias: Hook,
                          down_bias: Hook):
    """Minimal-remat `wide_products` as its derivatives read it: `(rounded, hidden)` written once, `rounded`
    named under `spec.labels`, formed `hidden` fed into `down`, so `jax.checkpoint` keeps `rounded` only; each
    bias's gradient its epilogue's (`gemm.gemm`'s)."""
    rounded, hidden = spec.projections(rows, combined, bias)
    gate, up = wide.deinterleaved(rounded)
    with spec.product_scope():
        return _down_product(gate, down, down_bias, spec.precision, spec.interpret_on_cpu, spec.squares,
                             prologue=Hook(spec.hook, (Side(up, ('rows', 'depth')),)), applied=hidden)


# The forward-only producer bound to its meaning (`derivatives.bind`): every order differentiates the
# meaning, whose value a differentiated call takes too, so the producer runs once there
# (`Realization.differentiated_meaning`).
_wide_minimal_rule = bind(
    Statement("test_a_wide_mlp_holds_every_order", meaning=_wide_minimal_meaning, nondiff_argnums=(0,)),
    Realization(_wide_minimal_primal, kind=KernelGlue(), differentiated_meaning=True))


def _wide_packed_primal(spec, rows, kernel, bias: Hook):
    with spec.product_scope():
        return wide.gated_product(rows, kernel, spec.hook, out_dtype=spec.dtype, precision=spec.precision,
                                  interpret_on_cpu=spec.interpret_on_cpu, bias=bias)


def _wide_packed_product(spec, rows, kernel, bias: Hook):
    """The wide producer's inner product in the operand dtype. Its transpose then also multiplies in
    that dtype, so training a 16-bit layer needs no fp32 products behind upcasts. Its biases are added as
    the epilogue adds them (`bias`'s function, `_wide_bias`), to the product widened to at least fp32, so
    each bias's gradient sums the rows there."""
    from dew.nn.kernels.xla_products import xla_dot

    product = xla_dot(rows, kernel.astype(rows.dtype), precision=spec.precision)
    if bias.fn is None:
        return product.astype(spec.dtype)
    widened = product.astype(jnp.promote_types(product.dtype, jnp.float32))
    return bias.fn(widened, *(side.value for side in bias.sides)).astype(spec.dtype)


def _wide_packed_activated(spec, rounded):
    """The wide producer's outer stage: SwiGLU of its rounded product read in its packed layout."""
    packed = activations.packed_gated_product("swiglu")
    shape = (*rounded.shape[:-1], rounded.shape[-1] // 2)
    return packed(rounded.reshape(*rounded.shape[:-1], -1, 2, wide.GROUP)).reshape(shape)


_wide_packed_rule = bind(
    Statement("test_a_wide_mlp_holds_every_order", nondiff_argnums=(0,),
              law=Staged(_WideSpec.projections, _wide_packed_product, _wide_packed_activated)),
    Realization(_wide_packed_primal, kind=KernelGlue()))
"""The wide producer bound under its staged law: its tangent the dense product's direction through the
SwiGLU at the rounded product the kernel wrote, never formed again."""


def _down_product(rows, matrix, bias, precision, interpret, squares, **options):
    """The same rounded down projection, whether the gate was paired, packed or interleaved."""
    if squares:
        stored = projections.squared_product(rows, matrix, None, squares, precision=precision,
                                             interpret_on_cpu=interpret, epilogue=bias, **options)
        if stored is not None:
            return stored
    return gemm.gemm(rows, matrix, epilogue=bias, out_dtype=rows.dtype, precision=precision,
                     interpret_on_cpu=interpret, **options)


def wide_products(rows: jax.Array, kernels: tuple[jax.Array, jax.Array, jax.Array], activation: str, *,
                  limit: float | None = None, precision=None, names: tuple[str, str, str] | None = None,
                  interpret_on_cpu: bool = False, squares: RmsRead | None = None,
                  biases: tuple[Hook | None, Hook | None, Hook | None] = (None, None, None)):
    """`rows`' output through a gated MLP's kernels (gate, up, down; `[in, hidden]`, `[in, hidden]`,
    `[hidden, out]`), using one wide interleaved gate+up product with a narrowed split-epilogue
    (`wide.gated_product`, formulation (C), docs/design/kernel-templates.md §3) and a plain down product
    (`gemm.gemm`). Recomputes the gate+up residual (`saved=False`) when an enclosing remat rung names
    `Residual.GATE_PROJ` or `Residual.UP_PROJ` (`RECOMPUTED`). When gate/up are saved and
    `Residual.GATED_PRODUCT` is recomputed (e.g. `minimal` remat), or the gate or up adds a bias
    (`_wide_epilogue`), keeps the wide product under its checkpoint names and passes the formed hidden rows
    via `applied` so backward reconstructs the hidden activation from the saved wide product without
    recomputing the wide GEMM. `biases`, each projection's bias as its epilogue adds it (`_bias_epilogues`;
    None, none): the gate's and up's in the wide product's, in turn where they add differently
    (`_wide_bias`), the down's in its own."""
    dtype = rows.dtype
    hook = activations.gated_hook(activation, limit)
    if hook is None:
        raise ValueError(f"gated activation {activation!r} has no elementwise hook for wide_products")
    labels = _wide_labels(names)
    bias = _wide_bias(biases[:2])
    down_bias = NO_HOOK if biases[2] is None else biases[2]
    epilogue = _wide_epilogue(hook, dtype, labels, bias.fn)
    packed_pull = _packed_pull(activation == "swiglu" and limit is None)
    combined = wide.interleaved(kernels[0], kernels[1])
    if packed_pull or epilogue.returned:
        spec = _WideSpec(hook, dataclasses.replace(epilogue, returned=True), labels, dtype, precision,
                         interpret_on_cpu, forced(Choice.GROUPED_MATMUL), squares)
        if packed_pull:
            hidden = _wide_packed_rule(spec, rows, combined, bias)
            # Its down product XLA's beside the packed pullback, but where the call names the kernel.
            with chosen(grouped_matmul=_callers_products() or "xla"):
                out = _down_product(named_gated_product(hidden), kernels[2], down_bias, precision,
                                    interpret_on_cpu, squares)
        else:
            out = _wide_minimal_rule(spec, rows, combined, kernels[2], bias, down_bias)
    else:
        hidden = wide.gated_product(rows, combined, hook, out_dtype=dtype, saved=epilogue.saved, name=labels,
                                    precision=precision, interpret_on_cpu=interpret_on_cpu, bias=bias)
        out = _down_product(named_gated_product(hidden), kernels[2], down_bias, precision,
                            interpret_on_cpu, squares)
    return out if names is None else jax.tree.map(lambda x: checkpoint_name(x, names[2]), out)


def fused_products(rows: jax.Array, kernels: tuple[jax.Array, jax.Array, jax.Array], activation: str, *,
                   limit: float | None = None, precision=None, names: tuple[str, str, str] | None = None,
                   interpret_on_cpu: bool = False, squares: RmsRead | None = None,
                   biases: tuple[Hook | None, Hook | None, Hook | None] = (None, None, None)):
    """`rows`' output through a gated MLP's kernels (gate, up, down; `[in, hidden]`, `[in, hidden]`,
    `[hidden, out]`), via a paired producer (the module's docstring). `names` are the projection outputs'
    checkpoint names. `interpret_on_cpu` is GEMM's interpreter switch. `biases`, each projection's bias as
    its epilogue adds it (`_bias_epilogues`; None, none): the gate's and up's in the paired product's
    (`_PairBiased`), the down's in its own, each one's gradient its epilogue's (`gemm.gemm`'s)."""
    dtype = rows.dtype
    hook = activations.gated_hook(activation, limit)
    down_bias = NO_HOOK if biases[2] is None else biases[2]
    form = _paired_form(rows, kernels[2], dense=True,
                        unclamped_swiglu=activation == "swiglu" and limit is None,
                        biased=any(bias is not None and bias.fn is not None for bias in biases[:2]))
    launch, output_dtypes = _paired_launch(hook, dtype, form, biases)
    retained = form == 'retained'
    pair = gemm.gemm(rows, kernels[0], paired=kernels[1], epilogue=NO_HOOK if launch is None else launch,
                     out_dtype=dtype, out_dtypes=output_dtypes,
                     named=names[:2] if retained and names is not None else (), precision=precision,
                     interpret_on_cpu=interpret_on_cpu)
    options = {}
    if retained:
        hidden = checkpoint_name(pair[0], Residual.GATED_PRODUCT)
    else:
        gate, up = pair[:2]
        if names is not None:
            gate, up = checkpoint_name(gate, names[0]), checkpoint_name(up, names[1])
        if form == 'plain':
            from dew.nn.kernels import xla_products

            # A CPU interpreting the GEMMs (`xla_products.interpreted`) has no Pallas Triton SwiGLU to
            # lower; XLA's product is its arithmetic, every order of its derivative the kernel's.
            implementation = "xla" if xla_products.interpreted(interpret_on_cpu) else "auto"
            hidden = activations.gated_product(activation, implementation=implementation)(gate, up)
        else:
            # The product a retaining rung would keep, the gate's rows as wide (`_paired_form`'s 'retained').
            hidden = _offered_product(gate) if not _recomputes_gate_up() and not any(
                bias is not None and bias.fn is not None for bias in biases[:2]) else gate
            options.update(prologue=Hook(hook, (Side(up, ('rows', 'depth')),)),
                           applied=pair[2], applied_name=kept_gated_product())
    out = _down_product(hidden, kernels[2], down_bias, precision, interpret_on_cpu, squares, **options)
    return out if names is None else jax.tree.map(lambda x: checkpoint_name(x, names[2]), out)


def kept_gated_product(*, explicit: bool = False) -> Residual | None:
    """The formed residual in a retaining rung, optionally requiring a policy's explicit request
    (`retains`)."""
    recomputed = RECOMPUTED.value
    name = Residual.GATED_PRODUCT
    if recomputed is None or name in recomputed or (explicit and not retains(name)):
        return None
    return name


def named_gated_product(hidden: jax.Array) -> jax.Array:
    """The rounded hidden rows at the down-input seam, named only for a retaining rung, offered to a rung
    keeping none (`residuals.offer`, row 19356)."""
    if retains(Residual.GATED_PRODUCT):
        return checkpoint_name(hidden, Residual.GATED_PRODUCT)
    return offer(Residual.GATED_PRODUCT, hidden)


def _offered_product(rows: jax.Array) -> jax.Array:
    """`rows`, the paired product's gate as wide as the gated product it forms in its down product's
    prologue, offered that product (`residuals.offer`) where a rung that keeps no name of it would form it
    retained by an explicit request (`kept_gated_product`): what a planner prices keeping off the step's
    own trace (row 19356)."""
    recomputed = RECOMPUTED.value
    if recomputed is None or Residual.GATED_PRODUCT in recomputed or retains(Residual.GATED_PRODUCT):
        return rows
    return offer(Residual.GATED_PRODUCT, rows)
