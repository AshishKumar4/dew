"""The one rule pricing an equation's work (`operation_work`) in `templates.cost.Work` on a caller-resolved
target: elementwise operations, reductions, special functions in their form, conversions, products per mode
(`templates.product_modes`), correctly rounded division in its software form (`SOFTWARE_DIVISION`), for kernel
bodies' equations (`templates.emission.emitted`) and algebra terms (`dew.algebra.cost`). A leaf: nothing reads
a device or kernel dispatch, so a derivation's code digest (`dew._code`) holds this rule alone."""

import functools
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
from jax.experimental.mosaic.gpu import fragmented_array as fragments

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
"""Elementwise operations of the CUDA cores, one an output element (`add_any`, a cotangent's sum, among them;
`clz`, the integer instruction `dew.nn.float_bits.binade_of` reads a subnormal's exponent by). A finiteness
test is fabs and an fcmp, an erf a rational polynomial, an expm1 CUDA's expm1f (fp32 arithmetic in sm80
SASS, no MUFU); `nextafter` an integer step of the bits; `precision.correctly_rounded_divide` PTX's
`div.rn.f32`."""


REDUCTIONS = frozenset({lax.reduce_max_p, lax.reduce_min_p, lax.reduce_sum_p, lax.reduce_prod_p,
                         lax.reduce_and_p, lax.reduce_or_p, lax.reduce_xor_p})
"""Reductions of one operation an input element (an extreme, a sum, a product, bitwise and, or, xor), so a
producer's row value of any of them is priced (a fused region's prologue sides, `fused_gemm._split`). An
extreme's index (argmax, argmin), a compare and two selects a step as lowered, has no rule here: its count
is its lowering's when a kernel reaches one."""


APPROXIMATED = frozenset({lax.exp_p, lax.exp2_p, lax.log_p, lax.log2_p, lax.log1p_p, lax.tanh_p,
                          lax.logistic_p, lax.sin_p, lax.cos_p, lax.sqrt_p, lax.rsqrt_p, lax.pow_p})
"""The operations Mosaic GPU computes in the hardware's approximate forms under `approx_math`
(`mosaic.compiler_params`; jax's logistic, log1p and pow count because they lower through the others)."""


SPECIAL_FUNCTIONS = APPROXIMATED
"""The special-function units' operations, one an output element, the one rule Dew counts them by: those
Mosaic GPU lowers to the hardware's approximate forms, or through them (`APPROXIMATED`), square roots among
them. An fp32 sqrt and rsqrt issue one MUFU each an element on sm80, sm90 and sm100 alike: Mosaic GPU's
`sqrt.approx.f32` a MUFU.SQRT and `rsqrt.approx.f32` a MUFU.RSQ, and XLA's `sqrt.rn.f32` a MUFU.RSQ refined
on the FMA pipe, as an exp's MUFU.EX2 is one."""


MOSAIC_DIVISION = Work(exponentials=1, operations=7)
"""An fp32 division in a Mosaic GPU kernel, an element: `div.full.f32`, with or without `approx_math`, its
MUFU.RCP beside five FMULs and two FSETPs (sm90's SASS)."""


POLYNOMIAL_FORMS: Mapping = {
    lax.erf_p: Work(exponentials=1, operations=21, integer_operations=2),
    lax.atan2_p: MOSAIC_DIVISION + Work(exponentials=1, operations=30, integer_operations=3)}
"""The polynomials a Mosaic GPU kernel issues an element for an fp32 erf and atan2, whatever `approx_math`
(fp32 alone: an fp64 one lowers to libdevice's `__nv_erf`, `__nv_atan2`): an erf one ex2.approx beside 21
fp32 and two integer instructions; an atan2 of two operands a reciprocal's MUFU and an fp32 division
(`MOSAIC_DIVISION`) beside 30 fp32 and three integer ones. Both forms tables of a kernel hold them."""


APPROXIMATE_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=1), lax.exp2_p: Work(exponentials=1),
    lax.log_p: Work(exponentials=1, operations=1), lax.log2_p: Work(exponentials=1),
    lax.tanh_p: Work(exponentials=1), lax.sin_p: Work(exponentials=1), lax.cos_p: Work(exponentials=1),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3),
    lax.logistic_p: Work(exponentials=2, operations=3), lax.div_p: MOSAIC_DIVISION, **POLYNOMIAL_FORMS}
"""Each special function's issue an element in a Mosaic GPU kernel compiled with `approx_math` (attention's):
the hardware's approximate form, one MUFU (an exp's and a log's beside the multiply scaling it to base 2; a
logistic's two, its exp and its reciprocal, beside a negation, a multiply and an add), on sm90 and sm100
alike; a square root's and its reciprocal's MUFU beside two FMULs and an FSETP scaling a subnormal; an fp32
division its one form (`MOSAIC_DIVISION`). log1p and pow have none: Mosaic GPU lowers neither."""


ACCURATE_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=7, conversions=1, integer_operations=1),
    lax.exp2_p: Work(exponentials=1),
    lax.log_p: Work(operations=21, conversions=1, integer_operations=4),
    lax.log2_p: Work(operations=23, conversions=1, integer_operations=4),
    lax.tanh_p: Work(exponentials=2, operations=13, integer_operations=3),
    lax.logistic_p: Work(exponentials=2, operations=9, conversions=1, integer_operations=1),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3),
    lax.div_p: MOSAIC_DIVISION, **POLYNOMIAL_FORMS}
"""Each special function's issue an element in a Mosaic GPU kernel compiled without `approx_math`, alike on
sm90 and sm100: an exp the MUFU beside fp32 range reduction, a saturating convert and a shift; a logistic
the exp's beside an add, a negation and a reciprocal's MUFU; a tanh two MUFU; a log and a log2 no MUFU, an
fp32 polynomial beside integer instructions and a convert; exp2, sqrt and rsqrt their approximate forms.
Unpriced: sin and cos (whose accurate form branches to a slow reduction for large arguments, misstated by a
static count), log1p and pow (lowered in neither form). An fp32 division its one form (`MOSAIC_DIVISION`)."""


_F32, _BF16, _F16, _E4M3, _S32 = (np.dtype(jnp.float32), np.dtype(jnp.bfloat16), np.dtype(jnp.float16),
                                   np.dtype(jnp.float8_e4m3fn), np.dtype(jnp.int32))


CONVERSION_FORMS: Mapping = {
    (_F32, _BF16): Work(conversions=0.5), (_F32, _F16): Work(conversions=0.5),
    (_F32, _E4M3): Work(conversions=0.5),
    (_BF16, _F32): Work(integer_operations=1), (_F16, _F32): Work(operations=1),
    (_E4M3, _F32): Work(conversions=0.5, operations=1), (_F32, _S32): Work(conversions=1, operations=2),
    (_S32, _F32): Work(conversions=1), (_BF16, _F16): Work(integer_operations=1, conversions=0.5)}
"""A dtype conversion's issue an element in a Mosaic GPU kernel, by exact source and target dtype, per sm90's
SASS: a narrowing to a 16- or 8-bit float one F2FP a packed pair; a bf16 widened by a PRMT and an IMAD.U32
a pair; an fp16 by an HADD2.F32 an element; an e4m3 unpacked to fp16 pairs and widened alike; fp32 to int32
an F2I beside its saturating clamp's two FMNMX; int32 to fp32 an I2FP; bf16 to fp16 through fp32.
One to its own dtype nothing; any other pair a conversion an element, unmeasured."""


KERNEL_FORMS: Mapping = {"approximate": APPROXIMATE_FORMS, "accurate": ACCURATE_FORMS}
"""A Mosaic GPU kernel's two forms tables by name, which a kernel's forms are by equality (a copy of one
alike), so a price cached by name (`_software_division`) reads the same table."""


IEEE_DIVISION = Work(exponentials=1, operations=6)
"""An fp32 division as PTX's `div.rn.f32` lowers on sm90, an element: on its common path a MUFU.RCP beside
five FFMAs and an FCHK; its slow path, a subnormal's or an extreme's, a call a count takes as not run. XLA's
own fp32 division is it (plain LLVM `fdiv`, PTX `div.rn.f32`)."""


XLA_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=6, integer_operations=1),
    lax.exp2_p: Work(exponentials=1, operations=7, integer_operations=1),
    lax.log_p: Work(operations=19, conversions=1, integer_operations=4),
    lax.log2_p: Work(operations=20, conversions=1, integer_operations=4),
    lax.log1p_p: Work(operations=19, conversions=1, integer_operations=6),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3)}
"""Each fp32 special function's issue an element in XLA's own fusions (a program's, `forms` None), from their
SASS for an H100 and an A100 alike: an exp and an exp2 a MUFU.EX2 beside its range reduction's fp32
instructions and a shift; a log, a log2 and a log1p no MUFU, a polynomial beside an I2F and integer ones; a
sqrt and an rsqrt a MUFU.RSQ beside two FMULs and an FSETP. A tanh, a logistic, a sin, a cos and a pow branch
to slow paths or call a division's, which a static count misstates: one exponential an element."""


ELEMENTWISE = (OPERATIONS | SPECIAL_FUNCTIONS
               | {lax.convert_element_type_p, lax.reduce_precision_p, lax.atan2_p, lax.erfc_p})
"""Elementwise work, including exact GELU's erfc. Its unmeasured form counts as unpriced
per output element so a hook cannot claim a saving from it."""


FREE = frozenset({
    lax.axis_index_p, gpu.barrier_arrive_p, gpu.barrier_wait_p, lax.bitcast_convert_type_p,
    lax.broadcast_in_dim_p, gpu.commit_smem_p, gpu.commit_tmem_p, gpu.griddepcontrol_launch_dependents_p,
    gpu.griddepcontrol_wait_p, lax.iota_p, gpu_core.layout_cast_p,
    lax.optimization_barrier_p, gpu.set_max_registers_p, lax.slice_p, lax.squeeze_p, lax.reshape_p,
    lax.transpose_p, gpu.tcgen05_commit_arrive_p, gpu.wgmma_wait_p, gpu.wait_smem_to_gmem_p,
    gpu.wait_load_tmem_p, gpu.wgmma_accumulator_deref_p, gpu.wgmma_accumulator_store_p, gpu.load_p,
    gpu.store_p, state.swap_p, gpu.async_load_tmem_p, gpu.async_store_tmem_p, state.get_p,
    pallas.program_id_p, tpu.dma_wait_p, gpu.wait_gmem_to_smem_p, pjit.reshard_p, lax.gather_p,
    lax.dynamic_slice_p, lax.dynamic_update_slice_p, lax.concatenate_p, lax.pad_p, lax.rev_p, lax.split_p,
    lax.copy_p,
    lax.stack_p, lax.tile_p, lax.unstack_p, gpu.commit_group_p, ad_util.stop_gradient_p, jax_core.pvary_p,
    jax_core.reduced_vary_cast_p, pallas.get_global_p, gpu.async_prefetch_p})
"""What moves no data between memories and computes nothing a unit's rate prices: synchronization, layouts,
a type cast along manual mesh axes (to vary or from reduced), a global allocation's ref (`pl.get_global`;
its uses count where they move data), an L2 prefetch (the bytes it warms count in later copies, its early
device traffic in the launch's statement, `Stated`), indices, a value's elements rearranged among a role's
registers (every layout move the Pallas fuser tiles, so a fused prologue's stage holds no operation the
counter cannot price, `fused_gemm._split`), its reads and writes between its registers and scoped refs
(counted by its products' operands and copies), and a stopped gradient."""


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
    instruction bounds a value on both sides, and every lowering issues both): on the integer units where
    its operands are integers or predicates (the ALU's, `Work.integer_operations`; a multiply the FMA pipe's
    IMAD, `Work.integer_multiply_adds`, as in `bits.BitForm.work`), else on the fp32 lanes. Its last
    operand's type is its operands' (a select's arms', its predicate first)."""
    count = sum(elements_of(aval) for aval in outputs) * (2 if primitive is lax.clamp_p else 1)
    dtype = jnp.dtype(inputs[-1].dtype)
    if not (jnp.issubdtype(dtype, jnp.integer) or dtype == jnp.bool_):
        return Work(operations=count)
    if primitive is lax.mul_p:
        return Work(integer_multiply_adds=count)
    return Work(integer_operations=count)


def reduced_precision(x, *, exponent_bits: int, mantissa_bits: int):
    """GPU kernel form of lax.reduce_precision, following XLA's mhlo::reducePrecision. Keep the
    original NaN word, which a narrowing cast can change. Round first, so a carry into the
    exponent can reach the smallest normal or overflow the requested format."""
    fmt = jnp.finfo(x.dtype)
    dropped = fmt.nmant - mantissa_bits
    if dropped <= 0 and exponent_bits >= fmt.nexp:
        return x
    word = np.dtype(f"uint{fmt.bits}").type
    sign = 1 << (fmt.bits - 1)
    infinity = word(((1 << fmt.nexp) - 1) << fmt.nmant)
    original = bits = lax.bitcast_convert_type(x, word)
    if dropped > 0:
        # Add just under half a unit, including the tie only when the retained bit is odd.
        odd = lax.bitwise_and(lax.shift_right_logical(bits, word(dropped)), word(1))
        bias = lax.add(odd, word((1 << (dropped - 1)) - 1))
        bits = lax.bitwise_and(lax.add(bits, bias), ~word((1 << dropped) - 1))
    if exponent_bits < fmt.nexp:
        center = (1 << (fmt.nexp - 1)) - 1
        span = (1 << (exponent_bits - 1)) - 1
        exponent = lax.bitwise_and(bits, infinity)
        zero = lax.bitwise_and(bits, word(sign))
        bits = lax.select(lax.gt(exponent, word((center + span) << fmt.nmant)),
                          lax.bitwise_or(zero, infinity), bits)
        bits = lax.select(lax.le(exponent, word((center - span) << fmt.nmant)), zero, bits)
    nan = lax.gt(lax.bitwise_and(original, word(sign - 1)), infinity)
    return lax.bitcast_convert_type(lax.select(nan, original, bits), x.dtype)


@functools.cache
def _rounding(dtype, exponent_bits: int, mantissa_bits: int) -> Work:
    """One element's integer work from the lowering itself. Only the two bitcasts are free."""
    rounded = functools.partial(reduced_precision, exponent_bits=exponent_bits, mantissa_bits=mantissa_bits)
    body = jax.make_jaxpr(rounded)(jax.ShapeDtypeStruct((), dtype)).jaxpr
    return sum((_operated(eqn.primitive, [atom.aval for atom in eqn.invars], [v.aval for v in eqn.outvars])
                for eqn in body.eqns if eqn.primitive not in FREE), Work())


def operation_work(primitive, inputs: Sequence, outputs: Sequence, params: Mapping,
                   target: targets.GpuTarget, *, forms: Mapping | None = None,
                   fp32: bool | None = None) -> Work:
    """What one equation of `primitive` computes over avals `inputs` and `outputs`, with `params`, on a
    caller's `target`: the one rule the counter (`emission.emitted`) and the algebra
    (`dew.algebra.cost.work`) price by. An elementwise operation's work (`_operated`); a reduction's one
    operation an input element; a conversion's one conversion an output element; a product's `2 m n k`, its
    output's elements over its contracted ones, in the mode and passes XLA multiplies it in on `target`
    (`product_modes.product_mode`); what moves and computes nothing nothing (`FREE`); any other primitive's
    output elements unpriced (`Work.unpriced_operations`). With `forms` (a kernel's), a special function
    issues its form an output element, one with none unpriced; without, an fp32 one on a CUDA target XLA's
    own (`XLA_FORMS`), any other one exponential an element. An fp32 division on a CUDA target issues its
    kernel's form (`MOSAIC_DIVISION`), XLA's own (`IEEE_DIVISION`); other widths' and a TPU's an operation
    an element. A correctly rounded one issues its native form where a kernel's forms state one, else the
    software division it lowers to (`SOFTWARE_DIVISION`). An integer power issues its repeated squaring's
    multiplies, a negative one beside the division of one by them. A kernel's fp32 erf and atan2 issue the
    polynomials its forms state (`POLYNOMIAL_FORMS`); another's erf one operation and atan2 unpriced. Whether
    an operation is fp32 its results' dtypes say, or `fp32` where a caller states it."""
    if primitive is lax.reduce_precision_p:
        return repeated(_rounding(inputs[0].dtype, **params), elements_of(outputs[0]))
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
            # Its own dtype (a weak type made strong): no instruction.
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
    (False, None): Work(conversions=6, integer_operations=95, operations=77),
    (True, "approximate"): Work(conversions=6, exponentials=3, fused_multiply_adds=10, integer_operations=95,
                                operations=89),
    (False, "approximate"): Work(conversions=6, integer_operations=95, operations=81),
    (True, "accurate"): Work(conversions=6, exponentials=3, fused_multiply_adds=10, integer_operations=95,
                             operations=89),
    (False, "accurate"): Work(conversions=6, integer_operations=95, operations=81),
}
"""A correctly rounded fp32 quotient's software form (`division.software_divide`, XLA's and Mosaic GPU's
lowering) as `emission.emitted` counts it through protected and marked calls, keyed by whether the target's
forms are a CUDA multiprocessor's (`_fp32_on_cuda`'s) and by a Mosaic GPU kernel's (`KERNEL_FORMS`' name or
None). Operands broadcast first, so every step is one a quotient; a narrower operand converts to fp32 on its
own elements first (`_software_division`). Stated, not traced: a price reads this table alone (`dew._code`);
`test_emission` fails on any difference from the trace at every priced target, form, dtype and broadcast."""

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


def _redux(primitive, dtype, capability: tuple[int, int] | None) -> bool:
    """Whether Mosaic GPU lowers a reduction across all of a warp's lanes by `redux.sync`, no shuffle
    (`FragmentedArray.reduce`'s `redux_op`): a 32-bit integer's sum, maximum or minimum, and an fp32 maximum
    or minimum where the kernel lowers for compute `capability` 10.x (`generation.lowering_capability`;
    a datacenter Blackwell alone has the float form)."""
    if np.dtype(dtype).itemsize == 4 and np.issubdtype(dtype, np.integer):
        return primitive in (lax.reduce_sum_p, lax.reduce_max_p, lax.reduce_min_p)
    blackwell = capability is not None and capability[0] == 10
    return blackwell and np.dtype(dtype) == np.float32 and primitive in (lax.reduce_max_p, lax.reduce_min_p)


def laid_reduction(layout: fragments.TiledLayout, value, axes: Sequence[int], threads: int,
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
