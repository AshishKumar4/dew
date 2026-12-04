"""The one rule an equation's work is priced in (`operation_work`), Dew's units (`templates.cost.Work`) on
a target: an elementwise operation's, a reduction's, a special function's in its form, a conversion's, a
product's in its mode (`templates.product_modes`), a correctly rounded division's stated software form
(`SOFTWARE_DIVISION`). The kernels' counter prices a kernel body's equations by it
(`templates.emission.emitted`) and the algebra a term (`dew.algebra.cost`). A leaf: the target is a value
its caller resolves, and nothing here reads a device, a trace or the kernels' dispatch, so a derivation's
code digest holds this rule alone (`dew._code`)."""

import math
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import ad_util, core as jax_core, pjit
from jax._src.pallas import primitives as pallas
from jax._src.pallas.mosaic import primitives as tpu
from jax._src.pallas.mosaic_gpu import core as gpu_core, primitives as gpu
from jax._src.state import primitives as state

from dew.nn.division_primitive import correctly_rounded_divide_p
from dew.nn.kernels import targets
from dew.nn.kernels.templates.cost import Work, multiplied, repeated
from dew.nn.kernels.templates.product_modes import product_mode

OPERATIONS = frozenset({
    lax.abs_p, lax.add_p, lax.and_p, lax.ceil_p, lax.clamp_p, lax.div_p, lax.eq_p, lax.floor_p, lax.ge_p,
    lax.gt_p, lax.le_p, lax.lt_p, lax.max_p, lax.min_p, lax.mul_p, lax.ne_p, lax.neg_p, lax.not_p, lax.or_p,
    lax.rem_p, lax.select_n_p, lax.shift_left_p, lax.shift_right_logical_p, lax.shift_right_arithmetic_p,
    lax.sign_p, lax.sub_p, lax.xor_p, lax.integer_pow_p, lax.square_p, lax.round_p,
    lax.one_minus_square_p, ad_util.add_jaxvals_p, lax.clz_p, lax.is_finite_p, lax.erf_p, lax.expm1_p,
    lax.nextafter_p, correctly_rounded_divide_p})
"""Elementwise operations of the CUDA cores, one an output element (a cotangent's sum, `add_any`, among
them; a leading-zero count, `clz`, an integer instruction the finish's exponent reads a subnormal's by,
`dew.nn.float_bits.binade_of`). A finiteness test is a magnitude's comparison (XLA's elemental emitter: fabs
and an fcmp), an erf XLA's own rational polynomial (xla/codegen/intrinsic/erf.cc: FMAs and a divide), and an
expm1 CUDA's expm1f, whose fp32 SASS issues FMAs alone, no MUFU (sm80, probe FS-LIBM2: ten FFMAs and three
FADDs, where an expf issues a MUFU.EX2); a float's neighbour (`nextafter`) an integer step of its bits; a
correctly rounded fp32 division (`precision.correctly_rounded_divide`) PTX's `div.rn.f32`, a division's."""


REDUCTIONS = frozenset({lax.reduce_max_p, lax.reduce_min_p, lax.reduce_sum_p, lax.reduce_prod_p,
                         lax.reduce_and_p, lax.reduce_or_p, lax.reduce_xor_p})
"""Reductions of one operation an input element: an extreme, a sum or a product, and the bitwise and, or and
xor (a mask's all, any and parity), so a producer's row value of any of them is priced (a fused region's
prologue sides, `fused_gemm._split`). An extreme's index (argmax, argmin) carries its index beside each
step's value, a compare and two selects as lowered: no rule here, its count its lowering's when a kernel
reaches one."""


APPROXIMATED = frozenset({lax.exp_p, lax.exp2_p, lax.log_p, lax.log2_p, lax.log1p_p, lax.tanh_p,
                          lax.logistic_p, lax.sin_p, lax.cos_p, lax.sqrt_p, lax.rsqrt_p, lax.pow_p})
"""The operations Mosaic GPU computes in the hardware's approximate forms under `approx_math`
(`mosaic.compiler_params`; its lowering's exp, exp2, log, log2, tanh, sin, cos, sqrt and rsqrt; jax's
logistic, log1p and pow lower through them)."""


SPECIAL_FUNCTIONS = APPROXIMATED
"""The special-function units' operations, one an output element, the one rule Dew counts them by: those
Mosaic GPU lowers to the hardware's approximate forms, or through them (`APPROXIMATED`), square roots among
them. An fp32 sqrt and rsqrt issue one MUFU each an element on sm80, sm90 and sm100 alike, beside two FMULs
and an FSETP scaling a subnormal: Mosaic GPU's `sqrt.approx.f32` a MUFU.SQRT and `rsqrt.approx.f32` a
MUFU.RSQ, and XLA's `sqrt.rn.f32` a MUFU.RSQ refined on the FMA pipe (ptxas 13.0's SASS, probes FS-SQRT2 and
FS-SQRT4, 2026-11-16), as an exp's MUFU.EX2 is one beside its scaling FMUL."""


MOSAIC_DIVISION = Work(exponentials=1, operations=7)
"""An fp32 division in a Mosaic GPU kernel, an element: `div.full.f32`, with or without `approx_math`, its
MUFU.RCP beside five FMULs and two FSETPs (sm90's SASS, FS-DIV-SASS1 and FS-DIV-SASS5)."""


POLYNOMIAL_FORMS: Mapping = {
    lax.erf_p: Work(exponentials=1, operations=21, integer_operations=2),
    lax.atan2_p: MOSAIC_DIVISION + Work(exponentials=1, operations=30, integer_operations=3)}
"""The polynomials a Mosaic GPU kernel issues an element for an fp32 erf and atan2 (fp32 alone: an fp64 one
lowers to libdevice's `__nv_erf`, `__nv_atan2`) whatever `approx_math`
(math.erf's and math.atan2's lowering, from the PTX of a warpgroup kernel of one fp32 tile on sm90,
FS-ERF-FORMS1): an erf one ex2.approx beside 21 fp32 instructions (seven FMAs, nine selects, a multiply, a
subtraction, an absolute value, a negation and a compare) and two integer ones; an atan2 of two operands a
reciprocal's MUFU and an fp32 division (`MOSAIC_DIVISION`) beside 30 fp32 instructions and three integer
ones. Both forms tables of a kernel hold them (row 12426)."""


APPROXIMATE_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=1), lax.exp2_p: Work(exponentials=1),
    lax.log_p: Work(exponentials=1, operations=1), lax.log2_p: Work(exponentials=1),
    lax.tanh_p: Work(exponentials=1), lax.sin_p: Work(exponentials=1), lax.cos_p: Work(exponentials=1),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3),
    lax.logistic_p: Work(exponentials=2, operations=3), lax.div_p: MOSAIC_DIVISION, **POLYNOMIAL_FORMS}
"""Each special function's issue an element in a Mosaic GPU kernel compiled with `approx_math` (attention's):
the hardware's approximate form, one MUFU (an exp's and a log's beside the multiply scaling it to base 2; a
logistic's two, its exp and its reciprocal, beside a negation, a multiply and an add), counted from the PTX
of a warpgroup kernel of one fp32 tile on sm90 and sm100 alike (FS-APPROX-FORMS3, row 10824); a square root's
and its reciprocal's MUFU beside two FMULs and an FSETP scaling a subnormal, in their SASS (FS-SQRT2,
FS-SQRT4); an fp32 division its one form (`MOSAIC_DIVISION`). log1p and pow have none: Mosaic GPU lowers
neither."""


ACCURATE_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=7, conversions=1, integer_operations=1),
    lax.exp2_p: Work(exponentials=1),
    lax.log_p: Work(operations=21, conversions=1, integer_operations=4),
    lax.log2_p: Work(operations=23, conversions=1, integer_operations=4),
    lax.tanh_p: Work(exponentials=2, operations=13, integer_operations=3),
    lax.logistic_p: Work(exponentials=2, operations=9, conversions=1, integer_operations=1),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3),
    lax.div_p: MOSAIC_DIVISION, **POLYNOMIAL_FORMS}
"""Each special function's issue an element in a Mosaic GPU kernel compiled without `approx_math` (every
GEMM launch's), from the same PTX (FS-APPROX-FORMS3, sm90 and sm100): an exp the MUFU beside seven fp32
instructions (its range reduction's four FMAs, an add, a negation and a multiply), a saturating convert and a
shift; a logistic the exp's beside an add, a negation and its reciprocal's MUFU; a tanh two MUFU (an exp and
a reciprocal) beside thirteen fp32 instructions and three integer ones; a log and a log2 no MUFU at all, a
polynomial of 21 and 23 fp32 instructions (its FMAs, selects and compares) beside four integer ones and a
convert; exp2, sqrt and rsqrt their approximate forms. A sin's and a cos's accurate form branches to a slow
reduction for large arguments, which a static count misstates: unpriced, with log1p and pow, which Mosaic
GPU lowers in neither form. An fp32 division its one form (`MOSAIC_DIVISION`)."""


_F32, _BF16, _F16, _E4M3, _S32 = (np.dtype(jnp.float32), np.dtype(jnp.bfloat16), np.dtype(jnp.float16),
                                   np.dtype(jnp.float8_e4m3fn), np.dtype(jnp.int32))


CONVERSION_FORMS: Mapping = {
    (_F32, _BF16): Work(conversions=0.5), (_F32, _F16): Work(conversions=0.5),
    (_F32, _E4M3): Work(conversions=0.5),
    (_BF16, _F32): Work(integer_operations=1), (_F16, _F32): Work(operations=1),
    (_E4M3, _F32): Work(conversions=0.5, operations=1), (_F32, _S32): Work(conversions=1, operations=2),
    (_S32, _F32): Work(conversions=1), (_BF16, _F16): Work(integer_operations=1, conversions=0.5)}
"""An element type conversion's issue an element in a Mosaic GPU kernel, by its source's and its target's
exact dtypes, from sm90's SASS of a kernel of one
(FS-CONV-SASS1): a narrowing to a 16- or 8-bit float one F2FP a packed pair (`cvt.rn.bf16x2.f32`,
`cvt.rn.f16x2.f32`, `cvt.rn.satfinite.e4m3x2.f32`); a bf16 widened by its bits, a PRMT and an IMAD.U32 a
pair; an fp16 by an HADD2.F32 an element; an e4m3 unpacked to fp16 pairs (F2FP.UNPACK_B) and widened alike;
an fp32 to an int32 an F2I beside its saturating clamp's two FMNMX; an int32 to an fp32 an I2FP; a bf16 to
an fp16 through fp32. One to its own dtype nothing, anywhere (FS-CONV-SASS2); any other pair a
conversion an element, unmeasured."""


KERNEL_FORMS: Mapping = {"approximate": APPROXIMATE_FORMS, "accurate": ACCURATE_FORMS}
"""A Mosaic GPU kernel's two forms tables by name, which a kernel's forms are by equality (a copy of one
alike), so a price cached by name (`_software_division`) reads the same table."""


IEEE_DIVISION = Work(exponentials=1, operations=6)
"""An fp32 division as PTX's `div.rn.f32` lowers on sm90, an element: on its common path a MUFU.RCP beside
five FFMAs and an FCHK, its slow path, a subnormal's or an extreme's, a call a count takes as not run (the
SASS of a hand-written kernel of one, FS-DIV-SASS5). XLA's own fp32 division is it (M-FS-77: plain LLVM
`fdiv`, PTX `div.rn.f32`)."""


XLA_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=6, integer_operations=1),
    lax.exp2_p: Work(exponentials=1, operations=7, integer_operations=1),
    lax.log_p: Work(operations=19, conversions=1, integer_operations=4),
    lax.log2_p: Work(operations=20, conversions=1, integer_operations=4),
    lax.log1p_p: Work(operations=19, conversions=1, integer_operations=6),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3)}
"""Each fp32 special function's issue an element in XLA's own fusions (a program's, `forms` None), from their
SASS for an H100 and an A100 alike (ptxas 13.0 of the PTX a compile-only client dumps, M-FS-78): an exp and
an exp2 libdevice's MUFU.EX2 beside its range reduction's six or seven fp32 instructions and a shift; a log,
a log2 and a log1p no MUFU at all, a polynomial of 19 or 20 fp32 instructions (its FFMAs, multiplies, selects
and compares) beside an I2F and four or six integer ones; a sqrt and an rsqrt a MUFU.RSQ beside two FMULs
and an FSETP. A tanh, a logistic, a sin, a cos and a pow branch to slow paths or call a division's, which a
static count misstates: one exponential an element, as before any was measured."""


FREE = frozenset({
    lax.axis_index_p, gpu.barrier_arrive_p, gpu.barrier_wait_p, lax.bitcast_convert_type_p,
    lax.broadcast_in_dim_p, gpu.commit_smem_p, gpu.commit_tmem_p, gpu.fresh_axis_index_p,
    gpu.griddepcontrol_launch_dependents_p, gpu.griddepcontrol_wait_p, lax.iota_p, gpu_core.layout_cast_p,
    lax.optimization_barrier_p, gpu.set_max_registers_p, lax.slice_p, lax.squeeze_p, lax.reshape_p,
    lax.transpose_p, gpu.tcgen05_commit_arrive_p, gpu.wgmma_wait_p, gpu.wait_smem_to_gmem_p,
    gpu.wait_load_tmem_p, gpu.wgmma_accumulator_deref_p, gpu.wgmma_accumulator_store_p, gpu.load_p,
    gpu.store_p, state.swap_p, gpu.async_load_tmem_p, gpu.async_store_tmem_p, state.get_p,
    pallas.program_id_p, tpu.dma_wait_p, gpu.wait_gmem_to_smem_p, pjit.reshard_p, lax.gather_p,
    lax.dynamic_slice_p, lax.dynamic_update_slice_p, lax.concatenate_p, lax.pad_p, lax.rev_p, lax.split_p,
    lax.stack_p, lax.tile_p, lax.unstack_p, gpu.commit_group_p, ad_util.stop_gradient_p, jax_core.pvary_p,
    jax_core.reduced_vary_cast_p, pallas.get_global_p, gpu.async_prefetch_p})
"""What moves no data between memories and computes nothing a unit's rate prices: synchronization, layouts,
a value's type cast along manual mesh axes (to vary, or from reduced: no value changes), a global
allocation's ref (`pl.get_global`: its semaphores' and flags' uses count where they move data), a prefetch
into the L2 (the copies after it read the bytes it warms and count them, the device traffic it moves early
the launch's statement's, `Stated`),
indices, a value's elements rearranged among a role's registers (a gather's, a slice's, a concatenation's;
every layout move the Pallas fuser tiles: a dynamic slice and its update, whose index arithmetic is scalar,
which nothing counts, a split, a stack, a tile and an unstack, so a fused prologue's stage holds no
operation the counter cannot price, `fused_gemm._split`), its reads and writes between its registers and
its scoped refs, which its products' operands and its copies count, and a stopped gradient, its operand."""


def elements_of(aval) -> int:
    return math.prod(getattr(aval, "shape", ()))


def _fp32_on_cuda(outputs: Sequence, target: targets.GpuTarget, fp32: bool | None = None) -> bool:
    """Whether an operation of results `outputs` is an fp32 one on a CUDA multiprocessor (`target`), whose
    forms Dew measured (a division's, XLA's special functions'): `_fp32`, on a CUDA target."""
    return target.architecture.multiprocessor is not None and _fp32(outputs, fp32)


def _fp32(outputs: Sequence, fp32: bool | None = None) -> bool:
    """Whether an operation of results `outputs` is an fp32 one: by `fp32` where a caller states it (the
    algebra's evidence, whose terms hold no dtype), else by its results' dtypes; fp64's and narrower floats'
    unmeasured. A kernel's own forms are a CUDA kernel's whatever process counts them."""
    return all(aval.dtype == jnp.float32 for aval in outputs) if fp32 is None else fp32


def _operated(primitive, inputs: Sequence, outputs: Sequence) -> Work:
    """An elementwise operation's work, one an output element, a clamp's two (a maximum and a minimum: no
    instruction bounds a value on both sides, and every lowering, XLA's, Mosaic GPU's and Triton's, issues
    both): on the integer units where its operands are integers or predicates (logic, shifts, integer
    arithmetic and comparisons: the ALU's LOP3, SHF, IADD3, ISETP and PLOP3, `Work.integer_operations`; a
    multiply the FMA pipe's IMAD, `Work.integer_multiply_adds`, as a bit form's are, `bits.BitForm.work`),
    else on the fp32 lanes. Its last operand's type is its operands' (a select's arms', its predicate
    first)."""
    count = sum(elements_of(aval) for aval in outputs) * (2 if primitive is lax.clamp_p else 1)
    dtype = jnp.dtype(inputs[-1].dtype)
    if not (jnp.issubdtype(dtype, jnp.integer) or dtype == jnp.bool_):
        return Work(operations=count)
    if primitive is lax.mul_p:
        return Work(integer_multiply_adds=count)
    return Work(integer_operations=count)


def operation_work(primitive, inputs: Sequence, outputs: Sequence, params: Mapping,
                   target: targets.GpuTarget, *, forms: Mapping | None = None,
                   fp32: bool | None = None) -> Work:
    """What one equation of `primitive` computes over operands and results of the avals `inputs` and
    `outputs` (each its shape and dtype), with `params`, on `target` (a caller's, resolved where it is
    placed: the counter's `generation.gpu_target`, the algebra's pass): the one rule the counter prices a
    kernel body's elementwise arithmetic by (`emission.emitted`) and the algebra a term
    (`dew.algebra.cost.work`). An elementwise
    operation's work (`_operated`); a reduction's one operation an input element; a special function's
    exponentials and a conversion's conversions, one an output element; a product's `2 m n k`, its output's
    elements over its contracted ones, in the mode and passes XLA multiplies it in on `target`
    (`product_modes.product_mode`: on a TPU, an fp32 product's bfloat16 passes); what moves and computes
    nothing nothing (`FREE`: a layout change, a barrier); any other primitive's output elements unpriced
    (`Work.unpriced_operations`). With `forms` (a kernel's: `APPROXIMATE_FORMS`, `ACCURATE_FORMS`), a special
    function issues its form an output element, one with none unpriced; without, an fp32 one on a CUDA
    target XLA's own (`XLA_FORMS`, M-FS-78), any other one exponential an element. An fp32 division on a
    CUDA target issues its kernel's form (`MOSAIC_DIVISION`), XLA's own `div.rn.f32`'s (`IEEE_DIVISION`,
    M-FS-77); other widths' and a TPU's, unmeasured, an operation an element. A correctly rounded one issues
    its native form where a kernel's forms state one (a Triton kernel's, `TRITON_FORMS`), else the software
    division it lowers to (XLA's and Mosaic GPU's, `division.software_divide`), as its stated count
    (`SOFTWARE_DIVISION`, row 12886). An integer power issues its repeated squaring's
    multiplies, a negative one beside the division of one by them (row 12948). A kernel's fp32 erf and atan2
    issue the polynomials its forms state (`POLYNOMIAL_FORMS`); another's erf one operation and atan2
    unpriced, unmeasured (an fp64 one lowers to libdevice's own). Whether an operation is fp32 its results'
    dtypes say, or `fp32` where a caller states it (the algebra's terms hold no dtype)."""
    if primitive is correctly_rounded_divide_p:
        if (native := (forms or {}).get(primitive)) is not None:
            return repeated(native, sum(elements_of(aval) for aval in outputs))
        return _software_division(inputs, outputs, target, forms)
    if primitive is lax.div_p and _fp32_on_cuda(outputs, target, fp32) and (
            (form := IEEE_DIVISION if forms is None else forms.get(primitive)) is not None):
        return repeated(form, sum(elements_of(aval) for aval in outputs))
    if primitive is lax.integer_pow_p:
        # Repeated squaring's multiplies, as jax lowers it, and a negative power's reciprocal of them.
        power = abs(params["y"])
        squared = _operated(lax.mul_p, inputs, outputs)
        squarings = repeated(squared, max(power.bit_length() + power.bit_count() - 2, 0))
        return squarings if params["y"] >= 0 else squarings + operation_work(
            lax.div_p, [*inputs, *inputs], outputs, {}, target, forms=forms, fp32=fp32)
    if (primitive in POLYNOMIAL_FORMS and (form := (forms or {}).get(primitive)) is not None
            and _fp32(outputs, fp32)):
        return repeated(form, sum(elements_of(aval) for aval in outputs))
    if primitive in OPERATIONS:
        return _operated(primitive, inputs, outputs)
    if primitive in REDUCTIONS:
        return Work(operations=elements_of(inputs[0]))
    if primitive in SPECIAL_FUNCTIONS:
        elements = sum(elements_of(aval) for aval in outputs)
        if forms is None:
            measured = XLA_FORMS.get(primitive) if _fp32_on_cuda(outputs, target, fp32) else None
            return Work(exponentials=elements) if measured is None else repeated(measured, elements)
        form = forms.get(primitive)
        return Work(unpriced_operations=elements) if form is None else repeated(form, elements)
    if primitive is lax.convert_element_type_p:
        elements = sum(elements_of(aval) for aval in outputs)
        # Its target the dtype it names (`new_dtype`), which the algebra's terms, every value priced at fp32
        # (`cost.VALUE`), state where their avals do not.
        source, made = np.dtype(inputs[0].dtype), np.dtype(params.get("new_dtype") or outputs[0].dtype)
        if source == made:
            # Its own dtype (a weak type made strong): no instruction (FS-CONV-SASS2's fp32 to fp32).
            return Work()
        if forms in KERNEL_FORMS.values():
            form = CONVERSION_FORMS.get((source, made))
            if form is not None:
                return repeated(form, elements)
        return Work(conversions=elements)
    if primitive is lax.dot_general_p:
        (contracted, _), _ = params["dimension_numbers"]
        lhs, rhs = inputs[:2]
        field, passes = product_mode(params.get("precision"), lhs.dtype, rhs.dtype, target)
        flops = 2 * elements_of(outputs[0]) * math.prod(lhs.shape[dimension] for dimension in contracted)
        return multiplied(field, flops * passes)
    if primitive in FREE:
        return Work()
    return Work(unpriced_operations=sum(elements_of(aval) for aval in outputs))

SOFTWARE_DIVISION: Mapping[tuple[bool, str | None], Work] = {
    (True, None): Work(conversions=6, exponentials=3, fused_multiply_adds=10, integer_operations=95,
                       operations=82),
    (False, None): Work(conversions=6, integer_operations=95, operations=76),
    (True, "approximate"): Work(conversions=6, exponentials=3, fused_multiply_adds=10, integer_operations=95,
                                operations=89),
    (False, "approximate"): Work(conversions=6, integer_operations=95, operations=81),
    (True, "accurate"): Work(conversions=6, exponentials=3, fused_multiply_adds=10, integer_operations=95,
                             operations=89),
    (False, "accurate"): Work(conversions=6, integer_operations=95, operations=81),
}
"""A correctly rounded division's software form (`division.software_divide`, XLA's and Mosaic GPU's lowering)
a quotient of two fp32 operands, as the kernels' counter counts its traced program (`emission.emitted`, its
protected and marked calls through): by whether its target's forms are a CUDA multiprocessor's
(`_fp32_on_cuda`'s, an exponential and its division measured there) and by a Mosaic GPU kernel's forms
(`KERNEL_FORMS`' name, or None). Its operands broadcast first, so every step is one a quotient; a narrower
operand converts to fp32 on its own elements first (`_software_division`). Stated, not traced, so a
price of it reads this table alone (the algebra's keyed derivation, `dew._code`); the witness
(`test_emission`) counts the traced program at every target, form, dtype and broadcast it prices, and fails
on any difference (row 12886)."""

_DIVIDED_DTYPES = frozenset(np.dtype(name) for name in ("float32", "bfloat16", "float16"))
"""The operand dtypes `SOFTWARE_DIVISION` prices a division of: fp32 and the 16-bit floats it widens."""


def _software_division(inputs: Sequence, outputs: Sequence, target: targets.GpuTarget,
                       forms: Mapping | None) -> Work:
    """A correctly rounded division's software form over operands of avals `inputs` into `outputs` on
    `target`, with a Mosaic GPU kernel's `forms` or none: `SOFTWARE_DIVISION` a quotient, beside each operand
    narrower than fp32 its conversion to fp32 on its own elements (`operation_work`'s). An operand dtype, a
    kernel's forms or a target class the table does not state raises, priced nowhere silently."""
    kind = None if forms is None else next((name for name, table in KERNEL_FORMS.items() if forms == table),
                                           "unstated")
    stated = SOFTWARE_DIVISION.get((target.architecture.multiprocessor is not None, kind))
    dtypes = {np.dtype(aval.dtype) for aval in inputs}
    if stated is None or not dtypes <= _DIVIDED_DTYPES:
        raise ValueError(f"no stated software division for forms {kind!r} on {target.generation} over "
                         f"{sorted(str(dtype) for dtype in dtypes)}")
    widened = sum((operation_work(lax.convert_element_type_p, [aval],
                                  [jax.ShapeDtypeStruct(tuple(aval.shape), np.float32)],
                                  {"new_dtype": np.dtype(np.float32)}, target, forms=forms)
                   for aval in inputs if np.dtype(aval.dtype) != np.float32), Work())
    return repeated(stated, sum(elements_of(aval) for aval in outputs)) + widened
