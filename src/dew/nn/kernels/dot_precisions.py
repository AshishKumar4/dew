"""The dot algorithm a product runs in for the accuracy its site asks (docs/design/algebra.md §1.5): the
cheapest algorithm its lowering runs as named that is at least as exact as the site asks (`product_precision`,
`at_least`), and the Triton and Mosaic TPU sites' own (`triton_dot`, `mosaic_tpu_dot_precision`)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import jax
import jax.numpy as jnp

from dew._rime import facts, op_work as product_modes
from dew.nn import programs
from dew.nn.kernels import generation, targets


def at_least(asked: jax.lax.DotAlgorithmPreset, dtype) -> Callable[[jax.lax.DotAlgorithmPreset], bool]:
    """A site's gate for `product_precision` stated as an algorithm: it admits a product of `dtype` operands
    in a preset at least as exact as `asked` in them, by what each states of its arithmetic
    (`dew.nn.programs.dot_arithmetic`): as many significand digits of each operand
    (`DotArithmetic.digits`), as wide an accumulation, an imprecise one only where `asked`'s is, and parts
    of as wide a range as `asked`'s hold of the operands (`DotArithmetic.largest`: a part whose format's
    largest is beneath rounds an operand near the dtype's largest to an infinity, row 11878: BF16x6 and x9
    of fp32 operands near float32's largest overflow where IEEE fp32's products are finite). So a
    port states the algorithm its upstream runs and takes the cheapest its backend runs that keeps as much,
    not a precision picked by hand (row 5473). `asked` names an algorithm: the default preset, which names
    none, is refused."""
    operand = jax.numpy.dtype(dtype)
    floor = programs.dot_arithmetic(asked, operand, operand)
    if floor is None:
        raise ValueError(f"{asked} names no dot algorithm for a product to be at least as exact as")

    reach = min(*floor.largest, float(jax.numpy.finfo(operand).max))

    def admits(preset: jax.lax.DotAlgorithmPreset) -> bool:
        arithmetic = programs.dot_arithmetic(preset, operand, operand)
        return (arithmetic is not None and arithmetic.digits >= floor.digits
                and arithmetic.accumulation_bits >= floor.accumulation_bits
                and (floor.imprecise or not arithmetic.imprecise) and min(arithmetic.largest) >= reach)
    return admits


def product_precision(rows: int, depth: int, columns: int, dtype, *,
                      admits: Callable[[jax.lax.DotAlgorithmPreset], bool],
                      stated: Iterable[jax.lax.DotAlgorithmPreset]
                      | Mapping[jax.lax.DotAlgorithmPreset, jax.lax.PrecisionLike] | None = None,
                      ) -> jax.lax.DotAlgorithmPreset:
    """The dot algorithm a `[rows, depth] @ [depth, columns]` product of `dtype` operands runs in for the
    accuracy its site asks: of the algorithms JAX runs operands of that dtype in as they are stored
    (`dew.nn.programs.dot_algorithms`, JAX's own conversion; no list of them here), first those its lowering
    runs as named (`_lowered`: `stated`, its own table, Pallas's Triton lowering's, or a mapping of each to
    the precision it runs it as, Mosaic TPU's; XLA's where not given: every one, on a TPU target XLA:TPU's
    alone, `product_modes.TPU_ALGORITHMS`), an algorithm it refuses never taken (row 11738); then the
    cheapest of those on the process's target (`op_work.product_work` under XLA's schedule, each at the
    precision its lowering runs it as, one whose work no rate prices after every priced one, row 10845) that
    `admits` holds: the
    site's gate run on its own family at that algorithm (as exact as the accuracy asked, from the float64
    truth), or `at_least` the algorithm its upstream runs. So a site states an accuracy and takes whatever
    product meets it at the best rate: three TF32 passes where one is not enough and IEEE fp32 costs more,
    one where it is (row 5473; docs/design/algebra.md §1.5). None admitted is refused: the site asked more
    than any stated algorithm gives, and no cheaper one is taken in its place."""
    operand = jax.numpy.dtype(dtype)
    target = generation.priced_target()
    runs_as = _lowered(programs.dot_algorithms(operand), stated, target)
    schedule = facts.Fused(target)

    def seconds(preset: jax.lax.DotAlgorithmPreset) -> tuple[float, float]:
        # Work no rate prices last, as Rime's comparison of two schedules' seconds weighs it: no seconds
        # price it, so none makes its algorithm cheaper.
        work = product_modes.product_work(rows, depth, columns, dtype=operand, precision=runs_as[preset],
                                          on=target)
        return sum(schedule.unpriced(work)), schedule(work)

    for preset in sorted(runs_as, key=seconds):
        if admits(preset):
            return preset
    raise ValueError(f"no dot algorithm JAX states for {operand} operands that its lowering runs meets the "
                     f"accuracy asked (of {[preset.name for preset in runs_as]})")


def _lowered(found: Sequence[jax.lax.DotAlgorithmPreset],
             stated: Iterable[jax.lax.DotAlgorithmPreset]
             | Mapping[jax.lax.DotAlgorithmPreset, jax.lax.PrecisionLike] | None,
             target) -> dict[jax.lax.DotAlgorithmPreset, jax.lax.PrecisionLike]:
    """Each of `found` a product's lowering runs as named, by what it runs it as, which prices it: `stated`'s
    table (an algorithm, run as named) or mapping (each to the precision it runs it as: Mosaic TPU's, which
    takes no algorithm itself); else XLA's own, every algorithm, but on a TPU target XLA:TPU's alone
    (`product_modes.TPU_ALGORITHMS`), which refuses every other at its compile."""
    if stated is None:
        runs = product_modes.TPU_ALGORITHMS if targets.tpu(target) else found
        return {preset: preset for preset in found if preset in runs}
    named = stated if isinstance(stated, Mapping) else {preset: preset for preset in stated}
    return {preset: named[preset] for preset in found if preset in named}


def triton_dot_precision(rows: int, depth: int, columns: int, dtype, *,
                         ieee: bool = False) -> jax.lax.DotAlgorithmPreset:
    """Cheapest Triton dot algorithm (`programs.TRITON_ALGORITHMS`) at least as exact as the dtype's native
    16-bit product or fp32's TF32 / IEEE (`ieee`) product (`at_least`, `product_precision`, rows 5473,
    11878)."""
    operand = jnp.dtype(dtype)
    if operand == jnp.float32:
        asked = (jax.lax.DotAlgorithmPreset.F32_F32_F32 if ieee
                 else jax.lax.DotAlgorithmPreset.TF32_TF32_F32)
    else:
        asked = programs.own_preset(operand)
        if asked is None:
            raise ValueError(f"Triton dot products take fp32 or 16-bit float operands, not {operand}")
    return product_precision(rows, depth, columns, operand, admits=at_least(asked, operand),
                             stated=programs.TRITON_ALGORITHMS)


def triton_dot(a: jax.Array, b: jax.Array, *, ieee: bool = False) -> jax.Array:
    """`a @ b` accumulated in fp32 with its explicit Triton dot algorithm (`triton_dot_precision`)."""
    precision = triton_dot_precision(a.shape[-2], a.shape[-1], b.shape[-1], a.dtype, ieee=ieee)
    return jnp.dot(a, b, preferred_element_type=jnp.float32, precision=precision)


def mosaic_tpu_fp32_precision(m: int = 64, k: int = 64, n: int = 64) -> jax.lax.Precision:
    """Cheapest Mosaic TPU fp32 dot precision (`programs.MOSAIC_TPU_ALGORITHMS`) at least as exact as IEEE
    fp32 (`at_least`, `product_precision`, rows 5473, 11879)."""
    wide = jnp.dtype(jnp.float32)
    chosen = product_precision(
        m, k, n, wide,
        admits=at_least(jax.lax.DotAlgorithmPreset.F32_F32_F32, wide),
        stated=programs.MOSAIC_TPU_ALGORITHMS)
    return programs.MOSAIC_TPU_ALGORITHMS[chosen]


def mosaic_tpu_dot_precision(lhs_dtype, rhs_dtype, m: int, k: int, n: int) -> jax.lax.Precision:
    """Mosaic TPU dot precision for `mosaic_tpu._product` and `splash._dot` (row 11970):
    `mosaic_tpu_fp32_precision(m, k, n)` when both operands are float32, else `lax.Precision.DEFAULT`."""
    if jnp.dtype(lhs_dtype) == jnp.float32 and jnp.dtype(rhs_dtype) == jnp.float32:
        return mosaic_tpu_fp32_precision(m, k, n)
    return jax.lax.Precision.DEFAULT
