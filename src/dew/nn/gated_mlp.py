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

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import Literal

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.linen.dtypes import canonicalize_dtype, promote_dtype
from flax.typing import PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.nn import activations, precision_values
from dew.nn.copies import read_narrow
from dew.nn.dense import _rounds_once
from dew.nn.derivative_kinds import FieldHook
from dew.nn.joined import Leaves, Projections, apart, projection_requirements, projections_of
from dew.nn.kernels import gemm, projections, selection
from dew.nn.kernels._gemm import sides as hook_sides
from dew.nn.kernels._gemm.hooks import ColumnLocal
from dew.nn.kernels.generation import INHERENT, Choice, Route, gpu_target
from dew.nn.kernels.grouped_rows import Gather
from dew.nn.kernels.hooks import NO_HOOK, Hook, Side
from dew.nn.kernels.product import declared
from dew.nn.kernels.selection import Kernel, KernelRefused, Op, Refusal, Requirement, analysed, forced, select
from dew.nn.kernels.split_rows import split_map
from dew.nn.kernels.targets import GpuTarget, pricing_key
from dew.nn.norms import RmsRead
from dew.nn.precision import widened
from dew.nn.residuals import RECOMPUTED, RETAINED, Residual, offer, retains
from dew.nn.sharding import launched_whole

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
    product's elementwise `hook`, whether the call is grouped (`grouped`: expert-sorted rows in
    `moe.gated_experts`), whether the gate and up projections pair (`paired`), and whether the down
    projection accepts a prologue (`down_prologue`)."""

    projections: Projections
    uniform: bool
    rows: jax.ShapeDtypeStruct
    kernels: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct | None] | None
    whole: bool
    precision: PrecisionLike
    hook: Callable[[jax.Array, jax.Array], jax.Array]
    """The gated product's hook (`activations.gated_hook` of the activation and its limit), which the paired
    product's epilogue and the down product's prologue trace."""
    gated: tuple[activations.GatedActivation, float | None]
    """The activation and limit the hook is made from (`activations.gated_hook`), which a price is shared by
    (`priced`)."""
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
    which the base paired product's epilogue does not hold."""
    adapter_b: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct | None, bool] | None = None
    """Abstract `(b_spec, counts_spec_or_none, other_is_gate)` geometry of the adapter `b` `PriorGated`
    launch when `adapted` can fuse the activation into `b`'s `prior=` epilogue and keep the
    down product's gated prologue."""
    down_adapted: bool = False
    """Whether the down projection also carries a live adapter (`adapted.adapts(2)`), in which case execution
    runs an unhooked plain down GEMM over `formed_rows` rather than a gated-prologue down launch."""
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
        if self.kernels is None:
            return Refusal('launched', "the call holds no kernels a launch reads")
        return _paired_refusal(
            self.rows, *self.kernels, self.dtype, self.precision, self.hook, whole=self.whole,
            dense=not self.grouped, group_sizes=self.group_sizes, gather=self.gather,
            scatter=self.scatter, layer=self.layer, unclamped_swiglu=self.unclamped_swiglu,
            biases=self.biases, prologue=self.prologue)

    def adapted_launch_refusal(self) -> Refusal | None:
        """Why the adapted grouped launches (plain base gate/up pair, `PriorGated` adapter `b` epilogue, and
        the plain down launch over the formed rows) do not all run on Rime's GEMMs, None where every launch
        runs."""
        if self.kernels is None or self.hook is None or self.adapter_b is None or not self.grouped:
            return Refusal('launched', "the adapted call holds no grouped kernels, hook, or adapter geometry")
        return _paired_refusal(
            self.rows, *self.kernels, self.dtype, self.precision, self.hook, whole=self.whole,
            dense=False, group_sizes=self.group_sizes, gather=self.gather,
            scatter=self.scatter, layer=self.layer, unclamped_swiglu=self.unclamped_swiglu,
            biases=self.biases, prologue=self.prologue, adapter_b=self.adapter_b)

def _recomputes_gate_up() -> bool:
    """Whether an enclosing remat rung recomputes the gate or up projection (`RECOMPUTED`)."""
    recomputed = RECOMPUTED.value or ()
    return Residual.GATE_PROJ in recomputed or Residual.UP_PROJ in recomputed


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
    # Read at a call: a run configuration imports this module, whose domain imports no launch (test_imports).
    from dew.nn.kernels import grouped_matmul

    return selection.decided(grouped_matmul.GROUPED, case)


def _untaken(route: Route, what: str) -> Refusal | None:
    """Why the GEMM selector's `route` for `what` takes another kernel than Rime's GEMMs, None where it takes
    them: the run naming that other kernel for grouped products (`chosen`); else Rime's own refusal its route
    holds, its detail naming `what`, under the row of the GEMM requirement that gives it
    (`selection.Requirement.check` keeps it); else the selector's preference."""
    from dew.nn.kernels import grouped_matmul

    launched = grouped_matmul.RIME.name
    if route.kernel == launched:
        return None
    if route.forced not in (None, launched):
        return Refusal('named', f"{what}: the run names {route.forced} for grouped products")
    if route.preferred == launched and route.refusal is not None:
        return dataclasses.replace(route.refusal, detail=f"{what}: {route.refusal.detail}")
    return Refusal('launched', f"the GEMM selector prefers {route.kernel} for {what} here")


def _gradients_refusal(rows: jax.ShapeDtypeStruct, hidden: jax.ShapeDtypeStruct, gate_width: int | None,
                       down_width: int, dtype: jnp.dtype, precision: PrecisionLike, *,
                       whole: bool) -> Refusal | None:
    """Why a dense fused MLP's kernel gradients do not run on Rime's GEMMs, None where they do: the gate and
    up projections' (`rows` times their cotangent, `gate_width` wide; none where None, a packed pullback's,
    XLA's) and the down projection's (`hidden` times the output's), as the backward forms them
    (`gemm._gemm_t`). A refusal raises, as the forwards' does."""
    from dew.nn.kernels import grouped_matmul

    product = declared(dtype, precision, outputs=(dtype,), operands=(dtype, dtype))
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    gradients = (((rows, gate_width, "the gate and up kernels' gradient"),) if gate_width is not None else ())
    for lhs, width, what in (*gradients, (hidden, down_width, "the down kernel's gradient")):
        call = grouped_matmul.tgmm_call(lhs, jax.ShapeDtypeStruct((lhs.shape[0], width), dtype), sizes,
                                        out_dtype=dtype, interpret=False, promoted=product.promoted,
                                        dense=True)
        case = grouped_matmul.grouped_case(*call, product=product, whole=whole, derived=True)
        if (refused := _untaken(_route(case), what)) is not None:
            return refused
    return None


@dataclasses.dataclass(frozen=True)
class DownPlan:
    """Single derived down-projection plan shared across admission (`_paired_refusal`), pricing
    (`adapted_plan`), and execution (`moe.gated_experts`): forward always runs a plain down GEMM over
    `hidden_fwd` (`gemm.py` when `applied is not None`); backward retains `applied_name` or recomputes via
    down's prologue only when `uses_down_gemm` and `not retained_hidden`."""

    applied_name: str | None
    uses_down_gemm: bool

    @property
    def retained_hidden(self) -> bool:
        return self.applied_name is not None

    @property
    def backward_prologue(self) -> bool:
        return self.uses_down_gemm and not self.retained_hidden


def down_plan(*, dense: bool, down_adapted: bool, explicit_scatter: bool) -> DownPlan:
    """Derive the shared forward-plain / remat-dependent backward down plan from active remat policy."""
    return DownPlan(
        applied_name=kept_gated_product(explicit=explicit_scatter),
        uses_down_gemm=not dense and not down_adapted,
    )


def _paired_refusal(rows: jax.ShapeDtypeStruct, gate: jax.ShapeDtypeStruct, down: jax.ShapeDtypeStruct | None,
                    dtype: jnp.dtype, precision: PrecisionLike,
                    hook: Callable[[jax.Array, jax.Array], jax.Array], *, whole: bool, dense: bool,
                    group_sizes: jax.ShapeDtypeStruct | None, gather: jax.ShapeDtypeStruct | None,
                    scatter: jax.ShapeDtypeStruct | None, layer: jax.ShapeDtypeStruct | None,
                    unclamped_swiglu: bool,
                    biases: tuple[Hook | None, Hook | None, Hook | None] = (None, None, None),
                    prologue: Hook | None = None,
                    adapter_b: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct | None, bool] | None = None,
                    ) -> Refusal | None:
    """Weigh the same gate/up pair and down call through the GEMM selector, with actual route tables: None
    where each runs on Rime's GEMMs, else the selector's own refusal under its row (`_untaken`). Dense down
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
    if adapter_b is not None:
        launch, output_dtypes = None, (dtype, dtype)
    else:
        launch, output_dtypes = _paired_launch(hook, dtype, form, biases)
    before = None if prologue is None else prologue.fn
    before_sides = hook_sides.split(() if prologue is None else prologue.sides, 'prologue', sizes)
    epilogue = None if launch is None else launch.fn
    pair_sides = hook_sides.split(() if launch is None else launch.sides, 'epilogue', sizes)
    down_bias = NO_HOOK if biases[2] is None else biases[2]
    down_sides = hook_sides.split(down_bias.sides, 'epilogue', sizes)

    def pair_case(lhs: jax.ShapeDtypeStruct, table: jax.ShapeDtypeStruct | None, after, dtypes: tuple):
        call, product = gemm._gemm_call(
            lhs, gate_3d, sizes, before, *before_sides, after, *pair_sides, dtypes,
            several=True, transpose_rhs=False, interpret=False, precision=precision, dense=dense,
            paired=gate_3d, first=first, gather=table, scatter=None, summed_as=())
        return grouped_matmul.grouped_case(*call, product=product, whole=whole)

    def adapter_b_case():
        from dew.nn.expert_low_rank import PriorGated

        assert adapter_b is not None
        b_spec, counts_spec, other_is_gate = adapter_b
        adapter_dense = counts_spec is None
        b_3d = jax.ShapeDtypeStruct((1, *b_spec.shape), dtype) if adapter_dense else b_spec
        b_sizes = jax.ShapeDtypeStruct((1,), jnp.int32) if adapter_dense else counts_spec
        mid = jax.ShapeDtypeStruct((sorted_rows, b_3d.shape[1]), dtype)
        prior_ep = ColumnLocal(PriorGated(hook, dtype, other_is_gate), rows_local=True)
        adapter_sides = hook_sides.split(
            (Side(hidden, ('rows', 'columns')), Side(hidden, ('rows', 'columns'))), 'epilogue', b_sizes)
        call, product = gemm._gemm_call(
            mid, b_3d, b_sizes, None, (), (), prior_ep, *adapter_sides, (dtype, dtype),
            several=True, transpose_rhs=False, interpret=False, precision=precision, dense=adapter_dense,
            paired=None, first=None, gather=None, scatter=None, summed_as=())
        return grouped_matmul.grouped_case(*call, product=product, whole=whole)

    def down_case(table: jax.ShapeDtypeStruct | None):
        # Forward down always runs plain over `applied=hidden_fwd` (`gemm.py:205-207`) regardless of
        # whether backward remat recomputes the hook (`down_plan`, row 21647).
        call, product = gemm._gemm_call(
            hidden, down_3d, sizes, None, (), (), down_bias.fn, *down_sides, (dtype,),
            several=False, transpose_rhs=False, interpret=False, precision=precision, dense=dense,
            paired=None, first=first, gather=None, scatter=table, summed_as=())
        return grouped_matmul.grouped_case(*call, product=product, whole=whole)

    with generation.probing():
        try:
            refused = _untaken(_route(pair_case(rows, gather, epilogue, output_dtypes)), "the paired product")
            if refused is None and isinstance(epilogue, _RetainedPair):
                refused = _untaken(_route(pair_case(rows, None, epilogue.unsaved(),
                                                    output_dtypes[epilogue.residuals:])),
                                   "the paired product's recomputed form")
            if refused is None and adapter_b is not None:
                refused = _untaken(_route(adapter_b_case()), "the adapted gated product")
            if refused is None and down_3d is not None:
                refused = _untaken(_route(down_case(scatter)), "the down product")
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
    'activation', lambda case: not separate_activation(case.gated[0]),
    "a named SwiGLU implementation requires a separate activation, incompatible with a fused gated MLP",
    row=INHERENT)


def _common_supports(kind: Literal['capability', 'handoff']) -> tuple[Requirement[GatedCase], ...]:
    """Shared gated-MLP requirements: `handoff` for `fused` (legacy whole-model pins hand off incompatible
    sites), `capability` for `adapted_fused` (explicit pins refuse incompatible or unpaired sites)."""
    return (
        _ACTIVATION,
        *projection_requirements(lambda case: case.projections, "the fused MLP"),
        Requirement('uniform', lambda case: case.uniform,
                    "the projections differ in dtype, precision or promotion", row=INHERENT, kind=kind),
        _BIAS_ADDED,
        Requirement('paired', lambda case: case.paired,
                    "the gate and up projections cannot run as one paired product (apart, or of another "
                    "layer stack than the down projection's)", row=INHERENT, kind=kind),
        Requirement('down_prologue', lambda case: case.down_prologue or case.down_adapted,
                    "the down projection takes no prologue (a run's recipe taking the experts)",
                    row=RECIPE_DOWN_ROW, kind=kind),
    )


FUSED_SUPPORTS: tuple[Requirement[GatedCase], ...] = (
    # First, so a fused MLP named over an adapted call is refused whatever else hands it off.
    Requirement('unadapted', lambda case: not case.adapted,
                "an adapter's update adds to each projection's output, which neither the paired product's "
                "epilogue nor the down product's prologue holds", row='ledger 19313'),
    *_common_supports('handoff'),
    analysed('launched', lambda case: case.launch_refusal(), INHERENT, kind='handoff'),
)
"""What the fused MLP needs to stand in for the projections' own calls: but an adapter's update (a
capability, which a named fused MLP is refused for), each a handoff, so a call outside them runs its
projections apart even where the fused MLP is named."""

ADAPTED_FUSED_SUPPORTS: tuple[Requirement[GatedCase], ...] = (
    Requirement('adapted', lambda case: case.adapted and case.adapter_b is not None,
                "the adapted fused form requires gate or up `prior=` adapter updates",
                row=INHERENT),
    *_common_supports('capability'),
    analysed('launched', lambda case: case.adapted_launch_refusal(), INHERENT),
)

FUSED = Kernel[GatedCase]('fused', FUSED_SUPPORTS, rime=True)
"""The three products on Rime's GEMMs' hooks (`fused_products`), which run nowhere else (`_untaken`)."""

ADAPTED_FUSED = Kernel[GatedCase]('adapted_fused', ADAPTED_FUSED_SUPPORTS, rime=True)
"""Grouped adapted experts fusing the gated activation into adapter `b`'s `PriorGated` epilogue and
keeping the down product's gated prologue, on Rime's GEMMs."""

@dataclasses.dataclass(frozen=True)
class AdaptedPlan:
    """Priced `adapted_fused` vs `apart` plan derived from `GatedCase` and active `kept_gated_product`."""

    retained_hidden: bool
    down_adapted: bool
    fused_seconds: float | None
    unfused_seconds: float | None
    wins: bool


def adapted_plan(case: GatedCase) -> AdaptedPlan | None:
    """Derive and price the actual `adapted_fused` plan (`PriorGated` adapter `b` + `down_adapted` or
    recomputed down-prologue under active `kept_gated_product`) for `case`; None if not an adapted grouped
    pair."""
    operands = _price_operands(case)
    if operands is None or not case.adapted or not case.grouped or case.adapter_b is None:
        return None
    gated, _, _, rows, _, hidden, groups, dtype, precision, target = operands
    b_spec, counts_spec, _ = case.adapter_b
    b_rank = b_spec.shape[-2]
    b_groups = 1 if counts_spec is None else b_spec.shape[0]
    down_width = None if case.kernels is None or case.kernels[1] is None else case.kernels[1].shape[-1]
    plan = down_plan(dense=not case.grouped, down_adapted=case.down_adapted,
                     explicit_scatter=case.scatter is not None)
    fused_s, unfused_s, wins = _adapted_price(
        gated, plan, rows, b_rank, hidden, b_groups, down_width, groups or 1, dtype, precision, target)
    return AdaptedPlan(plan.retained_hidden, not plan.uses_down_gemm, fused_s, unfused_s, wins)


def priced(case: GatedCase) -> str:
    """The fused MLP's preference (`GATED_MLP`): `adapted_fused` for adapted grouped experts whose
    `adapted_plan` prices below `apart` and runs on Rime; `fused` where the cost model prices the paired gate
    and up product below the products apart and the gated product after them; `apart` else."""
    if case.adapted:
        plan = adapted_plan(case)
        if plan is None or not plan.wins:
            return 'apart'
        return 'adapted_fused' if case.adapted_launch_refusal() is None else 'apart'
    operands = _price_operands(case)
    if operands is None or not _paired_price(*operands):
        return 'apart'
    return 'fused' if case.launch_refusal() is None else 'apart'


@functools.lru_cache(maxsize=256)
def _adapted_price(gated: tuple[activations.GatedActivation, float | None], plan: DownPlan,
                   rows: int, b_rank: int, hidden: int, b_groups: int, down_width: int | None, groups: int,
                   dtype: jnp.dtype, precision: jax.lax.PrecisionLike,
                   target: GpuTarget) -> tuple[float | None, float | None, bool]:
    """Seconds on `target` for `adapted_fused` (`PriorGated` adapter `b` + shared `DownPlan`) versus `apart`
    (`prior_product` + standalone gated activation + plain down): when `not plan.uses_down_gemm`,
    `_down_apart(hidden)` reads materialized `hidden` for base down and the down adapter; when
    `plan.backward_prologue`, recomputed down fuses the activation into down's prologue."""
    from dew._rime import facts as cost, op_work, pricing

    if cost.rates(target, device=True).tensor is None:
        return None, None, False
    hook = activations.gated_hook(*gated)
    rounded = activations.rounded_gated(hook, dtype)
    paired = jax.ShapeDtypeStruct((rows, 2 * hidden), dtype)
    consumers = jax.make_jaxpr(lambda pair: rounded(pair[:, :hidden], pair[:, hidden:]))(paired).jaxpr
    act_work = pricing.priced(consumers, target).work.replace(device_bytes=0, device_reads=(), kernels=0)
    elem = jnp.dtype(dtype).itemsize
    h_bytes = float(rows * hidden * elem)
    b_op = float((rows + b_groups * hidden) * b_rank * elem)
    b_prod = op_work.product_work(rows, b_rank, hidden, dtype=dtype, precision=precision, on=target)
    b_fused = b_prod + act_work + cost.Work(device_bytes=b_op + 4.0 * h_bytes)
    b_plain = b_prod + cost.Work(device_bytes=b_op + 2.0 * h_bytes)
    act_apart = act_work + cost.Work(device_bytes=3.0 * h_bytes, kernels=1.0)
    floor = 0.0 if target.copy_latency is None else target.copy_latency[0]
    fused_s = cost.seconds(b_fused, target)
    unfused_s = cost.seconds(b_plain, target) + max(cost.Fused(target)(act_apart), floor)
    fused_unpriced = b_fused.unpriced_operations
    unfused_unpriced = (b_plain + act_apart).unpriced_operations
    if down_width is not None:
        down_prod = op_work.product_work(rows, hidden, down_width, dtype=dtype, precision=precision,
                                         on=target)
        down_common = float((groups * hidden * down_width + rows * down_width) * elem)
        # When `down_adapted`, `_down_apart(hidden)` reads materialized `hidden` for base down and the down
        # adapter and cannot fuse `hook` into down's prologue; without a down adapter, recomputed down fuses
        # the activation into down's prologue instead of launching a standalone activation on recompute.
        down_read = h_bytes if plan.uses_down_gemm else 2.0 * h_bytes
        down_plain = down_prod + cost.Work(device_bytes=down_common + down_read)
        fused_s += cost.seconds(down_plain, target)
        unfused_s += cost.seconds(down_plain, target)
        if not plan.retained_hidden:
            if not plan.backward_prologue:
                extra = max(cost.Fused(target)(act_apart), floor)
                fused_s += extra
                unfused_s += extra
                fused_unpriced += act_apart.unpriced_operations
                unfused_unpriced += act_apart.unpriced_operations
            else:
                down_prologue = down_prod + act_work + cost.Work(device_bytes=down_common + 2.0 * h_bytes)
                fused_s += cost.seconds(down_prologue, target)
                unfused_s += max(cost.Fused(target)(act_apart), floor) + cost.seconds(down_plain, target)
                fused_unpriced += down_prologue.unpriced_operations
                unfused_unpriced += (act_apart + down_plain).unpriced_operations
    return fused_s, unfused_s, fused_s < unfused_s and fused_unpriced <= unfused_unpriced


def _price_operands(case: GatedCase) -> tuple | None:
    """What a fused MLP's price reads of `case` (`_paired_price`'s arguments), None where it prices none:
    unpaired, of unlike projections or of no kernels a launch reads, each a requirement both fused forms
    state."""
    if case.kernels is None or not _ACTIVATION.holds(case) or not case.uniform or not case.paired:
        return None
    (rows, depth), hidden = case.rows.shape, case.kernels[0].shape[-1]
    # A grouped launch multiplies the rows it gathers from its tokens (each token once a routed expert),
    # reading every bank of its `[..., experts, depth, hidden]` stack, one local expert's too; a dense one its
    # rows and one matrix.
    if case.grouped and case.gather is not None:
        rows = case.gather.shape[0]
    groups = case.kernels[0].shape[-3] if case.grouped else None
    precision = precision_values.effective_precision(case.precision)
    # The epilogue form the call declares under its remat policy and the gate's and up's biases (abstract:
    # their functions and their sides' types), priced as its launch runs them (`_paired_launch`).
    biases = case.biases[:2]
    executed = _paired_form(case.rows, case.kernels[1], dense=not case.grouped,
                            unclamped_swiglu=case.unclamped_swiglu,
                            biased=any(bias is not None and bias.fn is not None for bias in biases))
    return (case.gated, executed, biases, rows, depth, hidden, groups, case.dtype, precision,
            pricing_key(gpu_target()))


@functools.lru_cache(maxsize=256)
def _paired_price(gated: tuple[activations.GatedActivation, float | None], form: str,
                  biases: tuple[Hook | None, ...], rows: int, depth: int, hidden: int, groups: int | None,
                  dtype: jnp.dtype, precision: jax.lax.PrecisionLike, target: GpuTarget) -> bool:
    """Whether the paired product of `rows` over pairs of `[depth, hidden]` kernels (one for a dense MLP,
    `groups` None; each of `groups` experts' for a grouped one, its rows those it gathers) on `target` in its
    executed `form` (`_paired_form`), its gate's and up's `biases` added in its epilogue, its epilogue the
    launch's (`_paired_launch`: one forming `gated`'s product, the rounded pair's,
    `activations.rounded_gated`), prices below the products apart and the gated product after them
    (`fused_gemm.priced`). The plain form's pair is the projections' own launch side by side, so it weighs
    nothing against itself: never fused. Never fused where `target` states no tensor rate, the hook untraced.
    """
    from dew._rime import facts as cost
    from dew.nn.kernels import fused_gemm

    if form == 'plain' or cost.rates(target, device=True).tensor is None:
        return False
    hook = activations.gated_hook(*gated)
    _, output_dtypes = _paired_launch(hook, dtype, form, biases)
    rounded = activations.rounded_gated(hook, dtype)
    paired = jax.ShapeDtypeStruct((rows, 2 * hidden), dtype)
    consumers = jax.make_jaxpr(lambda pair: rounded(pair[:, :hidden], pair[:, hidden:]))(paired).jaxpr
    outputs = len(output_dtypes)
    region = fused_gemm.Region(
        rows=rows, depth=depth, width=2 * hidden, operands=dtype, result=dtype, precision=precision,
        operand_bytes=float((rows + (groups or 1) * 2 * hidden) * depth * dtype.itemsize),
        consumers=consumers, captured_bytes=0.0, output_bytes=float(outputs * rows * hidden * dtype.itemsize))
    return fused_gemm.priced(region, target)[2]


GATED_MLP: Op[GatedCase] = Op(
    Choice.GATED_MLP, (FUSED, ADAPTED_FUSED, Kernel('apart', (), generic=True, portable=True)), priced)
"""The fused MLP's selector: fused where its price wins (`priced`) and its requirements hold, else the
projections apart; a call naming one runs it."""


def gated_case(x: jax.Array, projections_: Sequence[nn.Module], activation: activations.GatedActivation,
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
            tuple(map(_shape_struct, stored)))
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
    operand = jax.ShapeDtypeStruct((), dtype)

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
        return widened(value)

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


def _shape_struct(value: jax.Array | jax.ShapeDtypeStruct | Gather | None,
                  dtype=None) -> jax.ShapeDtypeStruct | None:
    """Normalize an array, `ShapeDtypeStruct`, or `Gather` descriptor for `GatedCase`."""
    if value is None:
        return None
    resolved = (value.table.dtype if isinstance(value, Gather) else value.dtype) if dtype is None else dtype
    return jax.ShapeDtypeStruct(value.shape, resolved)


def grouped_case(rows: jax.Array | jax.ShapeDtypeStruct,
                 kernels: tuple[jax.Array | jax.ShapeDtypeStruct,
                                jax.Array | jax.ShapeDtypeStruct | None] | None,
                 precision: PrecisionLike, gated: tuple[activations.GatedActivation, float | None], *,
                 paired: bool = True, down_prologue: bool = True,
                 whole: bool | None = None,
                 group_sizes: jax.Array | jax.ShapeDtypeStruct | None = None,
                 gather: jax.Array | jax.ShapeDtypeStruct | Gather | None = None,
                 scatter: jax.Array | jax.ShapeDtypeStruct | None = None,
                 layer: int | jax.Array | jax.ShapeDtypeStruct | None = None,
                 prologue: Hook | None = None, adapted: bool = False,
                 adapter_b: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct | None, bool] | None = None,
                 down_adapted: bool = False,
                 ) -> GatedCase:
    """The `GatedCase` of a grouped gated expert MLP (`moe.gated_experts`, row 12847) over `rows` in its
    compute dtype and `(gate, down)` expert kernel shapes (`[experts, in, hidden]` / `[experts, hidden, out]`
    or stacked `[layers, experts, ...]` with `layer`, None where unavailable; the down's None where it is a
    packed bank's launch over formed rows, alike fused or apart, unweighed), its gated product `gated`'s
    (the activation and the limit its hook is made from, `activations.gated_hook`), plus optional
    `group_sizes`, `gather`, `scatter`, `layer` and `prologue` (the rows' scaling the pair's launch reads them
    through) launch descriptors, and whether an adapter's update adds to each projection (`adapted`). `whole`,
    whether the launches read their operands whole on every device (`launched_whole`); unnamed, as these
    describe them, which a caller holding the operands themselves names from theirs (`moe.gated_experts`)."""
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
        hook=activations.gated_hook(*gated),
        gated=gated,
        grouped=True,
        paired=paired,
        down_prologue=down_prologue,
        group_sizes=_shape_struct(group_sizes, jnp.int32),
        gather=_shape_struct(gather, jnp.int32),
        scatter=_shape_struct(scatter, jnp.int32),
        layer=None if layer is None else jax.ShapeDtypeStruct((), jnp.int32),
        unclamped_swiglu=gated == ("swiglu", None), adapted=adapted, adapter_b=adapter_b,
        down_adapted=down_adapted,
        prologue=None if prologue is None else Hook(prologue.fn, tuple(
            Side(_shape_struct(side.value), side.axes) for side in prologue.sides)))


def fuses_grouped(rows: jax.Array | jax.ShapeDtypeStruct,
                  kernels: tuple[jax.Array | jax.ShapeDtypeStruct,
                                 jax.Array | jax.ShapeDtypeStruct | None] | None,
                  precision: PrecisionLike, gated: tuple[activations.GatedActivation, float | None], *,
                  paired: bool = True, down_prologue: bool = True,
                  whole: bool | None = None,
                  group_sizes: jax.Array | jax.ShapeDtypeStruct | None = None,
                  gather: jax.Array | jax.ShapeDtypeStruct | Gather | None = None,
                  scatter: jax.Array | jax.ShapeDtypeStruct | None = None,
                  layer: int | jax.Array | jax.ShapeDtypeStruct | None = None,
                  prologue: Hook | None = None, adapted: bool = False,
                  adapter_b: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct | None, bool] | None = None,
                  down_adapted: bool = False,
                  ) -> bool:
    """Whether a grouped gated expert MLP (`moe.gated_experts`) runs fused (`fused` or `adapted_fused`) on
    the GEMM template's hooks, as `GATED_MLP` selects it (`grouped_case`'s arguments)."""
    return select(GATED_MLP, grouped_case(
        rows, kernels, precision, gated, paired=paired, down_prologue=down_prologue, whole=whole,
        group_sizes=group_sizes, gather=gather, scatter=scatter, layer=layer,
        prologue=prologue, adapted=adapted, adapter_b=adapter_b, down_adapted=down_adapted)).kernel != 'apart'


def gated_mlp(x: jax.Array, projections_: Sequence[nn.Module], activation: activations.GatedActivation, *,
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
    matrices, stored = leaves.operands()
    kernels = tuple(jnp.asarray(read_narrow(projection, 'kernel', kernel, case.dtype), dtype=case.dtype)
                    for projection, kernel in zip(leaves.layers, matrices, strict=True))
    # Each bias's side widened before the map (`_bias_sides`), so its gradient leaves each shard unrounded.
    sides = _bias_sides(stored, case.roundings, case.dtype)
    carried = tuple(side for side in sides if side is not None)

    def products(inputs, gate, up, down, *held_sides):
        # Each bias as its projection's own call adds it, in the epilogue of that projection's product.
        held = iter(held_sides)
        epilogues = _bias_epilogues(tuple(None if side is None else next(held) for side in sides),
                                    case.roundings, case.dtype)
        rows = inputs.reshape(-1, inputs.shape[-1])
        out = fused_products(rows, (gate, up, down), activation, limit=limit, precision=case.precision,
                             names=names, biases=epilogues, squares=squares)
        return jax.tree.map(lambda a: a.reshape(*inputs.shape[:-1], a.shape[-1]), out)

    # Each device reads its own rows and gathers the kernels and biases, so gradients are reduce-scattered
    # back, a bias's summed over the devices where a gathered loop holds it replicated.
    placement = case.placement
    if placement is None:
        return products(inputs, *kernels, *carried)
    split, gathered, _ = placement
    # Any recipe product of the chain splitting its rows as the map does (`split_map`).
    return split_map(products, split, (inputs, *kernels, *carried), gathered=gathered)


def _down_product(rows, matrix, bias, precision, interpret, squares, **options):
    """The same rounded down projection."""
    product = functools.partial(gemm.gemm, rhs=matrix, epilogue=bias, out_dtype=rows.dtype,
                                precision=precision, interpret_on_cpu=interpret, **options)
    if not squares:
        return product(rows)
    stored = projections.squared_product(rows, matrix, None, squares, precision=precision,
                                         interpret_on_cpu=interpret, epilogue=bias, **options)
    return apart(product, rows) if stored is None else stored


def fused_products(rows: jax.Array, kernels: tuple[jax.Array, jax.Array, jax.Array],
                   activation: activations.GatedActivation, *, limit: float | None = None, precision=None,
                   names: tuple[str, str, str] | None = None, interpret_on_cpu: bool = False,
                   squares: RmsRead | None = None,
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
