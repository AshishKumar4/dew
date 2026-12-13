"""The one rule an XLA product's work is priced in (`product_mode`): the `templates.cost.Work` field its
mode's FLOPs are told in and the passes it multiplies in, by its operands' dtypes, its declared precision
and its target (a TPU's bfloat16 passes, `TPU_PASSES`, `TPU_ALGORITHMS`). A leaf: the target's facts
(`dew.nn.kernels.targets`), JAX's precision values (`dew.nn.precision_values`) and the dot algorithms JAX
lowers (`dew.nn.programs`), so a derivation priced by it (`dew.algebra.cost`) is keyed by these alone."""
import jax
import jax.numpy as jnp

from dew.nn import programs
from dew.nn.kernels import targets
from dew.nn.precision_values import asks_default_precision, effective_precision, precision_names


def _floating_bits(dtype) -> int | None:
    """`dtype`'s bits where it is a floating dtype (`jnp.finfo`'s), None where it is not."""
    dtype = jnp.dtype(dtype)
    return jnp.finfo(dtype).bits if jnp.issubdtype(dtype, jnp.floating) else None


def half(dtype) -> bool:
    """Whether `dtype` is a 16-bit float (bfloat16, float16), whose products the kernels multiply exactly
    into fp32."""
    return _floating_bits(dtype) == 16


def eight(dtype) -> bool:
    """Whether `dtype` is an 8-bit float, an FP8 operand (testing.md, FP8 products): each code exact in
    bfloat16, so its products exact as a 16-bit operand's, its running sum promoted into fp32 every depth
    step (`Product.promoted`), as Hopper's FP8 tensor cores sum within a step in a narrower accumulator.
    Which formats a family's products read is its own fact (`mosaic.Issuer.fp8_formats`)."""
    return _floating_bits(dtype) == 8


_MODES = {"16bit": "flops", "tf32": "tf32_flops", "8bit": "fp8_flops", "fp32": "operations"}
"""The `templates.cost.Work` field a product's mode's FLOPs are told in (`targets.Architecture`'s modes;
IEEE fp32 is the CUDA cores')."""


TPU_PASSES = {"DEFAULT": 1, "HIGH": 3, "HIGHEST": 6}
"""The bfloat16 passes a TPU's matrix units multiply fp32 operands in, by precision (`jax.lax.Precision`'s own
statement: "On TPU: performs float32 computations in bfloat16", "in 3 bfloat16 passes", "in 6 bfloat16")."""


TPU_ALGORITHMS = {jax.lax.DotAlgorithmPreset.BF16_BF16_F32: "DEFAULT",
                  jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3: "HIGH",
                  jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6: "HIGHEST"}
"""The dot algorithms XLA:TPU compiles, each as the precision it lowers to (`TPU_PASSES`'): over fp32
operands on a v5e, the bfloat16 preset as the default's one pass, X3 as `operand_precision={high,high}` and
X6 as `{highest,highest}`. It refuses every other preset, F16's, BF16_BF16_BF16, X9, TF32's, F32_F32_F32 and
F64's ("UNIMPLEMENTED: Dot algorithm ... is not supported"; row 10845), and compiles no other but the FP8
splits Dew takes none of (`TPU_UNTAKEN`)."""


TPU_UNTAKEN = frozenset({jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3,
                         jax.lax.DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4})
"""The dot algorithms libtpu compiles for fp32 operands on a v5e that Dew takes neither of: libtpu 0.0.53
(jax 0.12.1's) compiles both FP8 splits, whose lowering and rate there are unmeasured, a v5e having no FP8
matrix units; run as bfloat16 passes, BF16_BF16_F32_X3 holds more bits at no more passes, so neither is ever
the cheapest an admission keeps. Absent from `TPU_ALGORITHMS`, each is priced at no rate (`_UNRUN`)."""


_UNRUN = "unpriced_operations"
"""The `Work` field an algorithm its target does not run is told in (`TPU_ALGORITHMS`): work at no rate, so
no form is cheaper for taking it (`dew.algebra.cost.cheaper`), its price never a TPU's zero seconds."""


def product_mode(precision: jax.lax.PrecisionLike, lhs_dtype, rhs_dtype,
                 target: targets.GpuTarget) -> tuple[str, int]:
    """The `Work` field a product of operands of those dtypes at `precision` on `target` is told in
    (`_MODES`), and the passes it multiplies in: where `precision` names a dot algorithm, on a TPU its
    bfloat16 passes where XLA:TPU compiles it, else none it runs (`TPU_ALGORITHMS`, `_UNRUN`), elsewhere
    that algorithm's as JAX lowers it (`programs.dot_arithmetic`: TF32's, a 16-bit or an 8-bit precision's
    whatever the operands' storage, each over its primitive operations, an X3's three; any other on the CUDA
    cores); else the
    operands': 16-bit operands' 16-bit mode, FP8 operands' 8-bit mode (`eight`), fp32 operands' on a TPU its
    matrix units' bfloat16 passes (`TPU_PASSES`, a pair of precisions at its higher's), elsewhere TF32 at the
    default precision (the product declaration's, `declared`) and at HIGH (XLA's GPU TF32, the fast forms'
    `precision.exact_float32`), IEEE fp32 above it; any other operand's on
    the CUDA cores. The one rule an XLA product's work is priced by: a term's (`dew.algebra.cost.work`,
    through `operation_work.operation_work`) and a chunk form's (`dew.algebra.cost.product_work`); a TPU
    kernel body's product is its counter's own (`emission._Counting`), whose passes Mosaic TPU's lowering
    decides."""
    arithmetic = programs.dot_arithmetic(precision, lhs_dtype, rhs_dtype)
    if arithmetic is not None and targets.tpu(target):
        named = programs.canonical_precision(precision)
        taken = TPU_ALGORITHMS.get(named) if isinstance(named, jax.lax.DotAlgorithmPreset) else None
        return (_MODES["16bit"], TPU_PASSES[taken]) if taken is not None else (_UNRUN, 1)
    if arithmetic is not None:
        bits = set(arithmetic.operand_bits)
        mode = "tf32" if arithmetic.tf32 else "16bit" if bits == {16} else "8bit" if bits == {8} else "fp32"
        return _MODES[mode], arithmetic.operations
    dtypes = {jnp.dtype(lhs_dtype), jnp.dtype(rhs_dtype)}
    if all(half(dtype) for dtype in dtypes):
        return _MODES["16bit"], 1
    if all(eight(dtype) for dtype in dtypes):
        return _MODES["8bit"], 1
    if dtypes == {jnp.dtype(jnp.float32)} and targets.tpu(target):
        named = precision_names(effective_precision(precision)) or {"DEFAULT"}
        return _MODES["16bit"], max(TPU_PASSES[name] for name in named)
    tf32 = precision_names(effective_precision(precision)) == {"HIGH"}
    if dtypes == {jnp.dtype(jnp.float32)} and (tf32 or asks_default_precision(precision, configured=True)):
        return _MODES["tf32"], 1
    return _MODES["fp32"], 1
