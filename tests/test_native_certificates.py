"""Check 2's native certificates for the fused template kernels (ledger row 2084, kernel-templates.md §9):
each native kernel's output held element by element to the exact products of its operands, on the GPU that
compiles it, never to another implementation's error. Link 1: the grouped GEMM template's plain forward and
input gradient, each a sum of exact 16-bit products a tensor core accumulates in fp32 by truncating adds and
rounds once to its output (`native_dot_holds`). Link 2: the rest of the template's native launches, Mosaic
GPU's and Triton's, and the vendored CUTLASS grouped GEMM's products on Hopper (the dew-cutlass wheel's, row
2084 (a)): the kernel gradient; fp32 operands at the default precision, whose products are of their TF32
values (`tf32_operand`); and the exact sums a precision above the default declares for an fp32 output, held a
depth step at a time (`promoted_step_holds`), each step's output the launch's own on its operands zeroed from
the next step on. The rule's validation: its nulls (Gaussian and same-sign draws certify) and its faults, each
refused where it lands: a lost block of products, a row read under the wrong group, a partial sum rounded to
bf16 mid-depth; bf16 products where TF32 is declared and the reverse, and operands truncated to TF32 where the
tensor cores round them; and a step's partial added by the tensor cores' truncating adds where IEEE sums are
declared. Link 3: the recurrence template's gated delta rule with a decay a head, each record its launches
store between them held inside its launch step's enclosure on the native records the step reads
(`recurrence_witness`), its faults a dropped carry, a state rounded to bf16 where fp32 is held, the decay from
rounded cumulative sums and an off-by-one chunk boundary. Link 4: the attention template's Mosaic forward,
each online-softmax state its certify launch stores after a key tile and its output held inside one plain
step's enclosure on the state before it (`attention_witness`), full, causal, windowed, over packed documents
and capped, its faults a dropped rescale, a maximum from the wrong tile, sums rounded to bf16, a mask off by
one key, a window's or the documents' records held as one undivided call's and a cap's read; and its fast
backward's gradients held to their enclosures from the forward's stored residuals, capped too, its faults a
wrong scale, a sixty-fourth off, a mask and a cap."""

import functools
import os

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import recurrence_witness as rw
import tier_wire
from attention_witness import (
    ACCURATE_FORMS,
    FORMS,
    assert_backward_faults_refused,
    assert_backward_witnessed,
    assert_contracted_row_held,
    assert_faults_refused,
    assert_logit_past_its_maximum_held,
    assert_witnessed,
)
from gpu_flow import RUNNING, Cell, in_parts, run_cells
from interval_certificates import Lane, exp2_reach, exp_reach, tanh_reach
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from native_certificates import (
    LOST_SHARE,
    MOVED_SHARE,
    NARROW_SHARE,
    PTX_EX2,
    SUBNORMAL_CASE,
    TF32_SHARES,
    TRUNCATED_SHARE,
    assert_refused,
    forward_products,
    groups,
    input_gradient_products,
    kernel_gradient_holds,
    kernel_gradient_products,
    narrow_partial_ends,
    native_dot_ends,
    native_dot_holds,
    promoted_step_ends,
    promoted_step_holds,
    rows_products,
    separated,
    spans,
    truncating_step_ends,
)
from op_certificates import BFLOAT16, FLOAT16, FLOAT32, TFLOAT32, Format, tf32_operand, truncated
from reference_error import ahead_arm

from dew.nn.kernels import gemm, generation, grouped_matmul, grouped_triton, tuning
from dew.nn.kernels.templates.recurrence import mainloop

pytestmark = pytest.mark.gpu(reason="a native kernel, certified on the GPU that compiles it")

SIZES = (0, 70, 1, 129, 100, 0)
ROWS, DEPTH, WIDTH = sum(SIZES), 128, 128
SHIFTED = (0, 71, 0, 129, 100, 0)
"""`SIZES` with group 2's one row read under group 1: a misrouted row."""
LOST = slice(136, 152)
"""Sixteen of group 3's rows, all in its second depth step on either kernel: a lost block."""
SEEDS = 4
"""The draws each certificate holds: check 2 is per element, so a draw is a thirty-thousand-element witness
and a few cover the kernel's tiles, group boundaries and both signs."""
FALL = 2.0 ** -12
"""How far a falling draw's operand sits below its first depth step past it (`scaled`): each later step's
partial a few thousandths of the accumulator, so the exact-sums witness of its add, whose partial's
allowance (γ of a step's 64 products at 2^-23, of their magnitudes) falls below the accumulator's last
place, decides the add's rounding."""


def launches(*pairs) -> list[tuple[str, str]]:
    """`(kernel, generation)` pairs, each a cell's launch and the generation it runs under (`gpu_flow`)."""
    return list(pairs)


PLAIN = launches(*((kernel, name) for kernel in ("mosaic", "triton") for name in ("sm80", "sm90")))
"""The template's native launches of 16-bit products on the lanes' GPUs, each forced (`generation.chosen`),
refusing rather than falling back to another route."""
TRITON = launches(("triton", "sm80"), ("triton", "sm90"))
"""The launches of fp32 operands, Triton's alone (Mosaic GPU's take 16-bit ones), and of a forward's exact
sums (Mosaic GPU's forward takes none)."""
EXACT = launches(("mosaic", "sm90"), ("triton", "sm80"), ("triton", "sm90"))
"""The launches of a kernel gradient's exact sums: Triton's, and Mosaic GPU's on Hopper alone (Ampere's
bundle counts no running sum in its registers, `mosaic.Family.counts_sums`, so it refuses them)."""
CUTLASS = launches(("cutlass", "sm90"))
"""The vendored CUTLASS grouped GEMM's launch (`grouped_cutlass.CutlassGmm`, the dew-cutlass wheel's): bf16
operands on Hopper, its one tile, no exact sums or steps of its own, so its products' cell alone (row 2084
(a)); a GPU whose installed wheel holds no sm90 kernels refuses it."""
GRADIENTS = {"mosaic": grouped_matmul.MosaicTgmm, "triton": grouped_triton.Tgmm}
"""Each kernel's kernel-gradient launch."""
STEP_WIDTH = {grouped_matmul.MosaicTgmm: "block_k", grouped_triton.Tgmm: "block_m",
              grouped_triton.Gmm: "block_k"}
"""The selected launch tile's contraction axis, in rows for a kernel gradient and columns for a forward."""


def bf16(array) -> np.ndarray:
    """`array`'s nearest bf16 values, as float64."""
    return np.asarray(np.asarray(array).astype(ml_dtypes.bfloat16), np.float64)


def draw(seed: int, signed: bool, dtype=ml_dtypes.bfloat16):
    """Rows, each group's matrix and an output cotangent, every value one of `dtype`'s: Gaussian, or of one
    sign, whose truncating adds all err one way."""
    rng = np.random.default_rng([2084, seed])

    def held(array):
        return np.asarray(np.asarray(array).astype(dtype), np.float64)

    def values(shape):
        return held(rng.normal(size=shape) if signed else rng.uniform(0.5, 2.0, size=shape))

    # The matrices and the cotangent scaled before they are rounded: the products certified are of the values
    # the kernel reads, and their grid is finer than the rows', so no sum of one sign is exact by the grids
    # alone (rows and cotangent of [0.5, 2) sum a kernel gradient's products exactly in fp32).
    return (values((ROWS, DEPTH)), held(values((len(SIZES), DEPTH, WIDTH)) / np.sqrt(DEPTH)),
            held(values((ROWS, WIDTH)) / np.sqrt(WIDTH)))


def kernel_gradient_ends(products: list) -> tuple[np.ndarray, np.ndarray]:
    """`[groups, depth, width]`: the least and the greatest fp32 value of each element of a kernel gradient
    its groups' exact `products` admit (`native_dot_ends`)."""
    ends = [native_dot_ends(group, FLOAT32, flushes=False) for group in products]
    return np.stack([low for low, _ in ends]), np.stack([high for _, high in ends])


def products_apart(declared, given, out) -> np.ndarray:
    """Where the native-dot intervals in `out` (`native_dot_ends`) of a call's `declared` products and of the
    products a kernel run around a defect was `given` are separated (`separated`)."""
    return separated(*(native_dot_ends(products, out, flushes=False) for products in (declared, given)))


def _native(fn, kind: str, *operands) -> np.ndarray:
    """`fn` (jitted) on `operands` (host arrays) as a GPU tier part runs a computation with no check-1 site
    (`reference_error.ahead_arm`): compiled in the part's prepare at their shapes, that program in its run,
    `fn` itself outside a part; as float64. Its label a program, as the recurrence and attention witnesses'
    are: the running test's and cell's (`gpu_flow.RUNNING`), the call's kind, which names every option `fn`
    closes over, and the operands' shapes and dtypes, never their values, which `fn` takes as its arguments
    (a closed-over array is a program of its own, refused under one label): a cell's calls at one program,
    each draw's and depth step's, compile once in a prepare and run that executable in its run. A cell makes
    its native calls before it asserts anything of one, so a prepare, whose calls give zeros its certificates
    refuse, reaches them all, and a program it does not reach runs unprepared, recorded (a raw jit was
    compiled in no prepare: 45 sites unprepared on a GH200 tier, row 8497's class)."""
    test = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]
    cell = RUNNING.get()
    shapes = ", ".join(f"{np.dtype(x.dtype).name}{list(np.shape(x))}" for x in operands)
    label = f"{test}{'' if cell is None else f', {cell}'}: a native {kind}, {shapes}"
    return np.asarray(ahead_arm(fn, label)(*operands), np.float64)


def forward_of(x, w, sizes, out_dtype=jnp.bfloat16, *, dtype=jnp.bfloat16, precision=None) -> np.ndarray:
    """The template's native forward of the rows and matrices in `dtype`, its output in `out_dtype`, its
    product declared at `precision`, traced at JAX's own default precision as a model runs it (`as_run`)."""
    def forward(rows, matrices):
        return gemm.gemm(rows, matrices, jnp.asarray(sizes, jnp.int32), out_dtype=out_dtype,
                         precision=precision)

    with as_run():
        return _native(jax.jit(forward), f"forward of {sizes} to {np.dtype(out_dtype).name} at {precision}",
                       np.asarray(x, dtype), np.asarray(w, dtype))


def as_run():
    """JAX's own default matmul precision, as a model calls the template: the test lane sets 'highest' for
    every product that states none, at which the template takes no fp32 output, and the certificate is of
    the kernel a model runs."""
    return jax.default_matmul_precision(None)


def input_gradient_of(x, w, dy, sizes, *, dtype=jnp.bfloat16) -> np.ndarray:
    """The template's native input gradient of the cotangent in `dtype`, through its own derivative."""
    def pulled(rows, matrices, cotangent):
        _, pull = jax.vjp(lambda rows: gemm.gemm(rows, matrices, jnp.asarray(sizes, jnp.int32),
                                                     out_dtype=dtype),
                          rows)
        return pull(cotangent)[0]

    with as_run():
        return _native(jax.jit(pulled), f"input gradient of {sizes}", np.asarray(x, dtype),
                       np.asarray(w, dtype), np.asarray(dy, dtype))


def kernel_gradient(sizes, out_dtype=jnp.bfloat16, *, dtype=jnp.bfloat16, precision=None):
    """The template's kernel gradient of rows and a cotangent in `dtype`, through its own derivative: of a
    matrix in `out_dtype`, the gradient's (an fp32 master's of 16-bit products), the product declared at
    `precision` (above the default, an fp32 gradient's exact sums)."""
    def pulled(rows, cotangent):
        matrices = jnp.zeros((len(sizes), rows.shape[1], cotangent.shape[1]), out_dtype)
        _, pull = jax.vjp(lambda matrices: gemm.gemm(rows, matrices, jnp.asarray(sizes, jnp.int32),
                                                         out_dtype=dtype, precision=precision), matrices)
        return pull(cotangent)[0]

    return pulled


def kernel_gradient_of(x, dy, sizes, out_dtype=jnp.bfloat16, *, dtype=jnp.bfloat16,
                       precision=None) -> np.ndarray:
    """The template's native kernel gradient (`kernel_gradient`) of `x` and `dy`, traced as a model runs it
    (`as_run`)."""
    with as_run():
        return _native(jax.jit(kernel_gradient(sizes, out_dtype, dtype=dtype, precision=precision)),
                       f"kernel gradient of {sizes} to {np.dtype(out_dtype).name} at {precision}",
                       np.asarray(x, dtype), np.asarray(dy, dtype))


def natives_of(x, w, dy, outputs: tuple) -> tuple:
    """The native forward and kernel gradient of `x`, `w` and `dy` in each of `outputs` (a dtype and its
    format, the first the operands' own), each with its format, and the input gradient in the operands' own:
    a cell's native calls, made before any is asserted of (`_native`)."""
    dtype = outputs[0][0]
    return ([(forward_of(x, w, SIZES, out_dtype, dtype=dtype),
              kernel_gradient_of(x, dy, SIZES, out_dtype, dtype=dtype), out) for out_dtype, out in outputs],
            input_gradient_of(x, w, dy, SIZES, dtype=dtype), outputs[0][1])


def assert_products_certify(x, w, dy, read, fmt: Format, made: tuple, label) -> None:
    """Every element of `made` (`natives_of`'s: the native forward and kernel gradient of `x`, `w` and `dy`
    in each of its outputs, and the input gradient) is a value the exact products of the operands' values as
    the tensor cores read them (`read`, values of `fmt`) admit (`native_dot_holds`)."""
    natives, pulled, own = made
    rx, rw, rdy = (read(value) for value in (x, w, dy))
    forward, gradient = forward_products(rx, rw, SIZES, fmt), kernel_gradient_products(rx, rdy, SIZES, fmt)
    for native_forward, native_gradient, out in natives:
        assert np.all(native_dot_holds(native_forward, forward, out, flushes=False)), (label, out.name)
        assert np.all(kernel_gradient_holds(native_gradient, gradient, out)), (label, out.name)
    assert np.all(native_dot_holds(pulled, input_gradient_products(rdy, rw, SIZES, fmt), own,
                                   flushes=False)), label


def depth_step(launch: type, fn, *operands) -> tuple[int, int]:
    """The observed exact-sums launch's step width and the alignment of its first step. Triton starts
    at each group's own first row. Mosaic rounds that row down to the family's copy origin, not to a
    whole step: the ordinary bf16 Hopper TGMM here has an 8-row origin and a 64-row contraction."""
    from dew.nn.kernels.templates.gemm import pricing, row_tiles
    from dew.nn.kernels.templates.gemm.boundaries import step_origin

    with as_run(), tuning.seen() as launches:
        jax.jit(fn).trace(*operands)
    [observed] = [item for item in launches if isinstance(item.op, launch)]
    tile = observed.config
    width = getattr(tile, STEP_WIDTH[launch])
    assert width >= 16 and width & (width - 1) == 0 and getattr(tile, "splits", 1) == 1, tile
    if isinstance(observed.op, grouped_matmul.MosaicTgmm):
        dtype = operands[0].dtype
        family = pricing.family_of(tile, dtype)
        return width, step_origin(family, row_tiles.row_unit(family, dtype), width, whole=False)
    return width, 1


def steps_of(sizes, width: int, origin: int) -> list[list[slice]]:
    """Clip each launch step to the group. Its start is aligned once, then advances by the full width."""
    return [[slice(max(start, at), min(end, at + width))
             for at in range(start // origin * origin, end, width)]
            if end > start else [] for start, end in spans(sizes)]


def gradient_steps(kernel: str, precision="highest") -> list[list[slice]]:
    """Each group's depth steps (`steps_of`) of the fp32 kernel gradient `kernel` launches on `SIZES` at
    `precision` (above the default, of exact sums)."""
    def rows(width):
        return jax.ShapeDtypeStruct((ROWS, width), jnp.bfloat16)

    gradient = kernel_gradient(SIZES, jnp.float32, precision=precision)
    return steps_of(SIZES, *depth_step(GRADIENTS[kernel], gradient, rows(DEPTH), rows(WIDTH)))


def scaled(x, steps, first: int, factor: float) -> np.ndarray:
    """`x` with each group's operand from its depth step `first` on (`steps`: each group's steps' indices into
    it) scaled by `factor`, exactly: to +0, or by a power of two (`FALL`)."""
    x = x.copy()
    for taken in steps:
        for step in taken[first:]:
            x[step] = x[step] * factor if factor else 0.0
    return x


def states_of(run, x, steps) -> list[np.ndarray]:
    """The native outputs after each group's first j depth steps, from j = 0 (zeros) to the most any group
    takes (the output): `run` of `x` with each group's operand from its step j on zeroed, the same launch on
    the same shapes, as a step of exact zeros leaves its accumulator bit-identical
    (`test_a_depth_step_of_exact_zeros_leaves_the_native_accumulator_bit_identical`)."""
    outputs = [run(scaled(x, steps, j, 0.0)) for j in range(1, max(map(len, steps)) + 1)]
    return [np.zeros_like(outputs[-1]), *outputs]


def kernel_gradient_states(x, dy, steps, *, sizes=SIZES, precision="highest") -> list[np.ndarray]:
    """The native fp32 kernel gradient of `x` and `dy` launched on `sizes` at `precision` after each depth
    step of `steps` (`states_of`)."""
    def run(rows):
        return kernel_gradient_of(rows, dy, sizes, jnp.float32, precision=precision)

    return states_of(run, x, steps)


def stepped_products(x, dy):
    """A kernel gradient's depth step's exact products, of the rows of `x` and `dy` it sums
    (`rows_products`), by the step's group and rows."""
    return lambda _, rows: rows_products(x[rows], dy[rows])


def stepwise(states, steps, contract) -> list[list[np.ndarray]]:
    """[group][step]: `contract(before, after, group, j, step)` at each group's depth step j,
    `states[j][group]` the output after its first j steps (`states_of`)."""
    return [[contract(states[j][group], states[j + 1][group], group, j, step) for j, step in enumerate(taken)]
            for group, taken in enumerate(steps)]


def witnessed(states, steps, products_of) -> list[list[np.ndarray]]:
    """[group][step]: whether each element of the native output after the group's depth step is the IEEE sum
    of the one before it and the step's own partial (`promoted_step_holds`), `products_of(group, step)` the
    step's exact products."""
    return stepwise(states, steps, lambda before, after, group, _, step: promoted_step_holds(
        before, after, products_of(group, step), flushes=False))


def apart_from(states, steps, products_of, fault_ends) -> list[list[np.ndarray]]:
    """[group][step]: where the step witness's interval on the call's products (`products_of(group, step)`,
    `promoted_step_ends`) is separated from a fault's, `fault_ends(before, group, j, step)` (`separated`)."""
    return stepwise(states, steps, lambda before, _, group, j, step: separated(
        promoted_step_ends(before, before, products_of(group, step), flushes=False),
        fault_ends(before, group, j, step)))


def forward_states(x, w, steps) -> list[np.ndarray]:
    """The native fp32 forward of `x` and `w` with exact sums after each depth step of `steps` (`states_of`,
    one group's, of the whole depth)."""
    def run(rows):
        return forward_of(rows, w, SIZES, jnp.float32, precision="highest")[None]

    return states_of(run, x, steps)


def forward_witnessed(states, x, w, steps) -> list:
    """The step witness (`witnessed`) of the native forward's `states` (`forward_states`) of `x` and `w`,
    against the exact products of each depth step's columns."""
    return witnessed(states, steps, lambda _, step: forward_products(x[step], w[:, step[1]], SIZES))


def flat(lists, first: int = 0) -> np.ndarray:
    """[group][step] arrays as one, each group's from its step `first` on."""
    return np.concatenate([step.ravel() for taken in lists for step in taken[first:]])


def everywhere(held, but=()) -> bool:
    """Whether every witness of `held` ([group][step]) holds at every element but those at `but`'s steps."""
    return all(np.all(step) for group, taken in enumerate(held) for j, step in enumerate(taken)
               if (group, j) not in but)


def the_grouped_gemm_templates_products_certify_natively(kernel, generation_name, signed):
    """Every element of the native forward, input gradient and kernel gradient of 16-bit operands is a value
    its exact products admit (`native_dot_holds`), the forward's and the kernel gradient's in bf16 and in
    fp32: the null of row 2084's links 1 and 2."""
    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        made = [natives_of(*draw(seed, signed), ((jnp.bfloat16, BFLOAT16), (jnp.float32, FLOAT32)))
                for seed in range(SEEDS)]
        for seed, natives in enumerate(made):
            assert_products_certify(*draw(seed, signed), lambda value: value, BFLOAT16, natives, seed)


def fp32_operands_certify_natively_as_products_of_their_tf32_values(kernel, generation_name, signed):
    """At the default precision an fp32 product is TF32 (src/dew/nn/kernels/templates/product.py): every
    element of the native forward, input gradient and kernel gradient of fp32 operands is a value the exact
    products of their TF32 values admit (`tf32_operand`, `native_dot_holds`)."""
    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        made = [natives_of(*draw(seed, signed, np.float32), ((jnp.float32, FLOAT32),))
                for seed in range(SEEDS)]
        for seed, natives in enumerate(made):
            assert_products_certify(*draw(seed, signed, np.float32), tf32_operand, TFLOAT32, natives, seed)


def a_depth_step_of_exact_zeros_leaves_the_native_accumulator_bit_identical(kernel, generation_name):
    """What `states_of` reads each step's output by: group 3's native exact-sums kernel gradient with its rows
    from a depth step on zeroed is bit for bit its gradient with the group ending at that step (the rows past
    it read under group 4), the same launch on the same shapes, at each of its later steps."""
    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        steps = gradient_steps(kernel)
        x, _, dy = draw(0, signed=True)
        start, end = spans(SIZES)[3]
        pairs = []
        for step in steps[3][1:]:
            ending = (*SIZES[:3], step.start - start, SIZES[4] + end - step.start, SIZES[5])
            zeroed = scaled(x, [[slice(step.start, end)]], 0, 0.0)
            pairs.append((step, *(kernel_gradient_of(rows, dy, sizes, jnp.float32, precision="highest")[3]
                                  for rows, sizes in ((zeroed, SIZES), (x, ending)))))
        for step, native, ended in pairs:
            assert np.array_equal(np.float32(native).view(np.uint32), np.float32(ended).view(np.uint32)), step


def the_kernel_gradients_exact_sums_certify_natively_a_step_at_a_time(kernel, generation_name, signed):
    """Above the default precision an fp32 kernel gradient's sums are exact (product.py's `promoted`): each
    group's native gradient after each depth step is the IEEE sum of the one before and the step's own partial
    (`promoted_step_holds`), at the step the launch takes (64 rows on both kernels), on draws at one scale and
    falling past each group's first step (`FALL`), where the witness decides each add's rounding."""
    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        steps = gradient_steps(kernel)
        made = [(seed, rows, dy, kernel_gradient_states(rows, dy, steps))
                for seed in range(SEEDS) for x, _, dy in [draw(seed, signed)]
                for rows in (x, scaled(x, steps, 1, FALL))]
        for seed, rows, dy, states in made:
            assert everywhere(witnessed(states, steps, stepped_products(rows, dy))), seed


def the_forwards_exact_sums_certify_natively_a_depth_step_at_a_time(kernel, generation_name, signed):
    """Triton's forward takes exact sums too: each native fp32 output after each depth step (64 of the depth)
    is the IEEE sum of the one before and the step's own partial, on draws at one scale and falling past the
    first step."""
    def forward(x, w):
        return gemm.gemm(x, w, jnp.asarray(SIZES, jnp.int32), out_dtype=jnp.float32, precision="highest")

    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        width, _ = depth_step(grouped_triton.Gmm, forward, jax.ShapeDtypeStruct((ROWS, DEPTH), jnp.bfloat16),
                              jax.ShapeDtypeStruct((len(SIZES), DEPTH, WIDTH), jnp.bfloat16))
        steps = [[np.s_[:, at:at + width] for at in range(0, DEPTH, width)]]
        made = [(seed, rows, w, forward_states(rows, w, steps))
                for seed in range(SEEDS) for x, w, _ in [draw(seed, signed)]
                for rows in (x, scaled(x, steps, 1, FALL))]
        for seed, rows, w, states in made:
            assert everywhere(forward_witnessed(states, rows, w, steps)), seed


def the_kernel_gradients_certificate_refuses_a_lost_block_and_a_misrouted_row(kernel, generation_name):
    """The kernel gradient's faults, in an fp32 output, whose grid shows them, each the native kernel run
    around a defect, certified against the true operands and refused where it lands (`assert_refused`): a
    lost block of sixteen of group 3's rows, at more than `LOST_SHARE` of that group's gradient, and a row
    read under its neighbour group, at more than `MOVED_SHARE` of both groups' gradients; every other group's
    holds."""
    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        x, _, dy = draw(0, signed=True)
        products = kernel_gradient_products(x, dy, SIZES)
        cases = [(ran, sizes, faulty, share, kernel_gradient_of(ran, dy, sizes, jnp.float32))
                 for ran, sizes, faulty, share in ((scaled(x, [[LOST]], 0, 0.0), SIZES, [3], LOST_SHARE),
                                                   (x, SHIFTED, [1, 2], MOVED_SHARE))]
        for ran, sizes, faulty, share, native in cases:
            held = kernel_gradient_holds(native, products, FLOAT32)
            apart = separated(kernel_gradient_ends(products),
                              kernel_gradient_ends(kernel_gradient_products(ran, dy, sizes)))
            assert_refused(held[faulty], apart[faulty], share)
            assert np.all(np.delete(held, faulty, axis=0))


def the_step_witness_refuses_a_truncating_add_a_lost_block_and_a_misrouted_row(kernel, generation_name):
    """The exact-sums witness's faults, each the native kernel gradient run around a defect, witnessed a step
    at a time against the true operands and refused where it lands (`assert_refused`): the default launch,
    whose tensor cores add each step's products into the accumulator itself by truncating adds
    (`truncating_step_ends`), where exact sums are declared, on a falling draw of one sign (`FALL`), at more
    than `TRUNCATED_SHARE` of the elements past each group's first step, about those whose exact sum lies
    past the midpoint between two fp32 values, which a truncation leaves below and a rounding above; a lost
    block of sixteen of group 3's rows, at more than `LOST_SHARE` of the step that loses them, and nowhere
    else; and a row read under its neighbour group, at more than `MOVED_SHARE` of both groups' first steps
    (its groups each summing their own rows, in whatever steps, within the native-dot contract, exact sums'
    adds within its truncating ones), and nowhere past those groups."""
    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        steps = gradient_steps(kernel)
        # The default launch takes the same steps, so its outputs a step at a time are its accumulator's.
        assert gradient_steps(kernel, precision=None) == steps
        x, _, dy = draw(0, signed=False)
        falling = scaled(x, steps, 1, FALL)
        signed_x, _, signed_dy = draw(0, signed=True)
        lost = scaled(signed_x, [[LOST]], 0, 0.0)
        # The cell's native calls, each made before any is asserted of (`_native`).
        truncating = kernel_gradient_states(falling, dy, steps, precision=None)
        losing_states = kernel_gradient_states(lost, signed_dy, steps)
        shifted = kernel_gradient_states(signed_x, signed_dy, steps, sizes=SHIFTED)
        products_of = stepped_products(falling, dy)
        states = truncating
        held = witnessed(states, steps, products_of)
        apart = apart_from(states, steps, products_of, lambda before, group, _, step: truncating_step_ends(
            before, products_of(group, step), flushes=False))
        assert not np.any(flat(held) & flat(apart))
        assert_refused(flat(held, 1), flat(apart, 1), TRUNCATED_SHARE)
        x, dy = signed_x, signed_dy
        products_of = stepped_products(x, dy)
        states = losing_states
        held = witnessed(states, steps, products_of)
        apart = apart_from(states, steps, products_of, lambda before, group, _, step: promoted_step_ends(
            before, before, stepped_products(lost, dy)(group, step), flushes=False))
        [losing] = [j for j, step in enumerate(steps[3])
                    if step.start <= LOST.start and LOST.stop <= step.stop]
        assert_refused(held[3][losing], apart[3][losing], LOST_SHARE)
        assert everywhere(held, but={(3, losing)})
        states = shifted
        held = witnessed(states, steps, products_of)
        kept = [kernel_gradient_products(scaled(x, steps, j, 0.0), dy, SHIFTED)
                for j in range(1, len(states))]
        apart = apart_from(states, steps, products_of, lambda _, group, j, __: native_dot_ends(
            kept[j][group], FLOAT32, flushes=False))
        assert not np.any(flat(held) & flat(apart))
        assert_refused(np.stack([held[1][0], held[2][0]]), np.stack([apart[1][0], apart[2][0]]), MOVED_SHARE)
        assert everywhere(held[3:])


def the_tf32_certificate_refuses_bf16_products_and_a_truncated_read(
        kernel, generation_name, signed):
    """The TF32 contract's faults, each the native forward of fp32 operands certified against products the
    call does not take and refused where it lands (`assert_refused`, `TF32_SHARES`): the operands rounded to
    bf16 first (bf16 products where TF32 is declared); the operands themselves (TF32 products) against their
    bf16 values' products, which a bf16 product declares (`gemm`'s `compute`, the MoE projection's); and the
    operands truncated to TF32 first, where the tensor cores round them to nearest. bf16 moves a product by
    up to 2^-8 of it, either way, and a truncation by up to 2^-10 of it toward zero, where the allowance is
    γ_128 at 2^-23 of the products' magnitudes: on draws of one sign, whose errors all go one way, the
    truncation is refused nearly everywhere."""
    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        x, w, _ = draw(0, signed, np.float32)

        def forward(*operands):
            return forward_of(*operands, SIZES, jnp.float32, dtype=jnp.float32)

        def read(left, right):
            """The products the kernel takes of operands it is given: of their TF32 values."""
            return forward_products(tf32_operand(left), tf32_operand(right), SIZES, TFLOAT32)

        tf32, wide = read(x, w), forward_products(bf16(x), bf16(w), SIZES)
        cases = (((bf16(x), bf16(w)), tf32), ((x, w), wide),
                 ((truncated(x, TFLOAT32), truncated(w, TFLOAT32)), tf32))
        natives = [forward(*operands) for operands, _ in cases]
        for (operands, declared), native, share in zip(cases, natives, TF32_SHARES[signed], strict=True):
            held = native_dot_holds(native, declared, FLOAT32, flushes=False)
            assert_refused(held, products_apart(declared, read(*operands), FLOAT32), share)


def the_native_certificate_refuses_a_lost_block_a_misrouted_row_and_a_narrow_partial(generation_name):
    """The rule's faults, each the native kernel run around a defect, certified against the true operands
    and refused where it lands (`assert_refused`): a lost block of sixteen products (one MMA's depth) in one
    group's rows, at more than `LOST_SHARE` of those rows, every other row holding; a row read under its
    neighbour group's matrix, at more than `MOVED_SHARE` of that row alone; and, in an fp32 output, whose
    grid shows it, a partial sum over half the depth rounded to bf16 before the rest is added, at more than
    `NARROW_SHARE` of the elements of Gaussian draws, wherever that rounding outweighs the sum's own."""
    # The Mosaic template itself, refusing rather than falling back to another route.
    with generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"):
        x, w, _ = draw(0, signed=True)
        products = forward_products(x, w, SIZES)
        rows = groups(SIZES) == 3
        lost = x.copy()
        lost[np.ix_(rows, np.arange(32, 48))] = 0
        halves = tuple(np.concatenate([x[:, :64] * keep, x[:, 64:] * (1 - keep)], axis=1)
                       for keep in (1.0, 0.0))
        native_lost, native_moved = forward_of(lost, w, SIZES), forward_of(x, w, SHIFTED)
        first, rest = (forward_of(half, w, SIZES, jnp.float32) for half in halves)
        held = native_dot_holds(native_lost, products, BFLOAT16, flushes=False)
        assert_refused(held[rows], products_apart(products, forward_products(lost, w, SIZES), BFLOAT16)[rows],
                       LOST_SHARE)
        assert np.all(held[~rows])
        held = native_dot_holds(native_moved, products, BFLOAT16, flushes=False)
        moved = groups(SIZES) != groups(SHIFTED)
        apart = products_apart(products, forward_products(x, w, SHIFTED), BFLOAT16)
        assert moved.sum() == 1 and np.all(held[~moved])
        assert_refused(held[moved], apart[moved], MOVED_SHARE)
        narrow = np.asarray(np.float32(bf16(first)) + np.float32(rest), np.float64)
        held = native_dot_holds(narrow, products, FLOAT32, flushes=False)
        narrowed = narrow_partial_ends(*(forward_products(half, w, SIZES) for half in halves), flushes=False)
        truth = native_dot_ends(products, FLOAT32, flushes=False)
        assert_refused(held, separated(truth, narrowed), NARROW_SHARE)


SUBNORMAL_CELLS = [
    (jnp.float16, "triton", "sm80"), (jnp.float16, "triton", "sm90"), (jnp.float16, "mosaic", "sm90"),
    (jnp.bfloat16, "mosaic", "sm80"), (jnp.bfloat16, "mosaic", "sm90"),
    (jnp.bfloat16, "triton", "sm80"), (jnp.bfloat16, "triton", "sm90")]
"""The template's launches of 16-bit products by dtype on the lanes' GPUs (Mosaic GPU's mma.sync bundle takes
no fp16)."""


def subnormal_operands_certify_natively_at_their_formats_least_normal(dtype, kernel, generation_name):
    """A subnormal 16-bit operand's products, which the tensor cores align by its exponent field
    (`aligned`): the native forward's element summing `SUBNORMAL_CASE`'s five fp16 products, and
    every element of a forward of rows a quarter of whose values are subnormals of `dtype` (Gaussian draws
    beside them), holds with each such operand counted at its format's least normal."""
    fmt = FLOAT16 if dtype == jnp.float16 else BFLOAT16
    values = np.float16 if dtype == jnp.float16 else ml_dtypes.bfloat16
    rng = np.random.default_rng([2084, 3, 7])
    x, w, _ = draw(0, signed=True, dtype=values)
    least = 2.0 ** fmt.emin
    subnormal = rng.random(x.shape) < 0.25
    x = np.where(subnormal, np.asarray((rng.uniform(-1, 1, x.shape) * least).astype(values), np.float64), x)
    with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
        whole = forward_of(x, w, SIZES, jnp.float32, dtype=dtype)
        if dtype == jnp.float16:
            left, right, _ = SUBNORMAL_CASE
            case = np.zeros((ROWS, DEPTH))
            case[0, :5] = left
            matrices = np.zeros((len(SIZES), DEPTH, WIDTH))
            matrices[:, :5, 0] = right
            native = forward_of(case, matrices, SIZES, jnp.float32, dtype=dtype)
        assert np.all(native_dot_holds(whole, forward_products(x, w, SIZES, fmt), FLOAT32, flushes=False))
        if dtype == jnp.float16:
            products = forward_products(case, matrices, SIZES, fmt)
            assert np.all(native_dot_holds(native, products, FLOAT32, flushes=False))


def mosaic_exp2(semantics: str, function=jnp.exp2, approx: bool = True):
    """Mosaic GPU's `function` (`exp2`) on fp32 operands, a multiple of 128 of them, in a kernel lowered with
    `semantics` (`plgpu.LoweringSemantics`' name: Lane, mma.sync's bundle's; Warpgroup, wgmma's) under
    `approx_math` where `approx` (a launch of no hook its approximation refuses, `approximate`; a capped
    score's tanh takes none), beside each operand's product with 2^-100 (whether a product below the normal
    range flushes)."""
    def body(x_ref, out_ref, tiny_ref):
        span = pl.ds(jax.lax.axis_index("x") * 128, 128)
        value = x_ref[span]
        out_ref[span] = function(value)
        tiny_ref[span] = value * np.float32(2.0 ** -100)

    def run(x):
        f32 = jax.ShapeDtypeStruct(np.shape(x), jnp.float32)
        params = plgpu.CompilerParams(approx_math=approx,
                                      lowering_semantics=getattr(plgpu.LoweringSemantics, semantics))
        kernel = plgpu.kernel(body, out_type=(f32, f32), grid=(np.size(x) // 128,), grid_names=("x",),
                              compiler_params=params)
        # Compiled in a tier's prepare and run in its run, one label a shape (`ahead_arm`, row 8497).
        named = f"Mosaic GPU's {function.__name__}{'' if approx else ', exact'}, {semantics}"
        ran = ahead_arm(jax.jit(kernel), f"{named}, {np.size(x)} operands")
        return tuple(np.asarray(out, np.float64) for out in ran(np.asarray(x, np.float32)))

    return run


@functools.cache
def mosaic_lane() -> Lane:
    """The arithmetic the recurrence mainloop's launches run in on this GPU, probed natively in each lowering
    its bundles take: `exp2`'s reach (`interval_certificates.exp2_reach`), approximated or not, at most
    PTX's (`PTX_EX2`, past it a finding); `tanh`'s unapproximated (`interval_certificates.tanh_reach`, a
    capped attention score's); `exp`'s unapproximated (`interval_certificates.exp_reach`, an accurate
    backward's weights', `attention_gradient.below`), which keeps every subnormal weight (its probe refusing
    a flushed one: no lowering under test grants itself the flush); and whether an fp32 product below the
    normal range
    flushes (2^-30 times 2^-100); a 16-bit call's. Its fp32 adds, multiplies, contractions and casts to bf16
    and fp16 round to nearest, subnormals kept (row 2084's link 3 probe, both GPUs and lowerings)."""
    reaches, flushes, tanh_reaches, exp_reaches = [], False, [], []
    for semantics in ("Lane", "Warpgroup"):
        for approx in (True, False):
            run = mosaic_exp2(semantics, approx=approx)
            reaches.append(exp2_reach(lambda x, run=run: run(x)[0]))
            flushes |= bool(np.any(run(np.full(128, 2.0 ** -30, np.float32))[1] == 0))
        tanh_run = mosaic_exp2(semantics, jnp.tanh, approx=False)
        tanh_reaches.append(tanh_reach(lambda x, run=tanh_run: run(x)[0]))
        exp_run = mosaic_exp2(semantics, jnp.exp, approx=False)
        exp_reaches.append(exp_reach(lambda x, run=exp_run: run(x)[0], flushes=False))
    # The witness takes the ISA's stated reach, the probes within it, not the sampled one; tanh's and exp's,
    # which no instruction states (LLVM's expansions, taking no approximation), their sampled ones.
    assert max(reaches) <= PTX_EX2, reaches
    return Lane(PTX_EX2, flushes, mainloop.block_of(mainloop.family_of(jnp.bfloat16)),
                tanh_reach=max(tanh_reaches), exp_reach=max(exp_reaches), exp_flushes=False)


def the_recurrence_templates_records_certify_natively_a_step_at_a_time(generation_name, regime):
    """Every record of the recurrence template's native bf16 call of three chunks and two value heads on one
    key head, forced (`generation.chosen`, `recurrence_witness.recorded`), lies inside its launch step's
    enclosure on the native records the step reads, each chunk's from the fp32 memory it enters, under each
    regime of decay (`REGIMES`): its inverses, weighted keys, corrected values, outputs, and stored and fp32
    memories; the certify build is the production program bit for bit, and each chunk's stored entering
    memory is the fp32 memory the chunks before it leave, rounded as stored (end_j == start_{j+1})."""
    with generation.assumed(generation_name):
        run = rw.recorded(*rw.draw(0, regime, heads=2))
    # Its one run recorded: a GPU tier's prepare gives it zeros, which judge nothing (as the attention
    # witness's, row 9546); judged there, the cell went unprepared, its run compiling on its GPU (row 7882).
    if tier_wire.preparing():
        return
    held = rw.witness(run, mosaic_lane())
    for name in rw.RECORDS:
        assert np.all(held[name]), (name, np.mean(held[name]))


def the_recurrence_step_witness_refuses_a_dropped_carry_and_a_state_rounded_to_bf16_natively(
        generation_name):
    """The native step witness's carry faults, each refused where it lands
    (`recurrence_witness.assert_carry_faults_refused`): a dropped carry and a state rounded to bf16 where
    fp32 is held."""
    with generation.assumed(generation_name):
        rw.assert_carry_faults_refused(mosaic_lane(), heads=2)


def the_recurrence_witness_refuses_rounded_cumulative_sums_and_an_off_by_one_boundary(
        generation_name):
    """The native step witness's step faults, each refused where it lands
    (`recurrence_witness.assert_step_faults_refused`): decays from a difference of fp32 cumulative sums
    (row 2066's defect) and each chunk's boundary a token early."""
    with generation.assumed(generation_name):
        rw.assert_step_faults_refused(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_a_write_gate_on_the_keys_side_natively(generation_name):
    """The native step witness where the write gate takes the keys' side
    (`recurrence_witness.assert_keys_gated_witnessed`, Mamba2's SSD under the fast forms): a native bf16 call
    of two value heads, every record it keeps inside its step's enclosure, and a kernel reading every write
    gate as one refused."""
    with generation.assumed(generation_name):
        rw.assert_keys_gated_witnessed(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_values_passed_in_parts_natively(generation_name):
    """The native step witness where the launches hold the values they pass in parts
    (`recurrence_witness.assert_parts_witnessed`): native fp32 calls with the delta rule and without it, and a
    bf16 call without it unrounded, of two value heads, every record inside its step's enclosure, and the fp32
    call run in bf16 refused."""
    with generation.assumed(generation_name):
        rw.assert_parts_witnessed(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_the_inference_forward_natively(generation_name):
    """The native step witness of a bf16 forward no gradient follows
    (`recurrence_witness.assert_inference_witnessed`): with the delta rule and without it, two value heads,
    its states then output launches at its own tiles (`Tiles.forward`), its native configurations' records
    each inside its step's enclosure, as the interpreted witness holds them (row 10665)."""
    with generation.assumed(generation_name):
        rw.assert_inference_witnessed(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_the_delta_rules_fast_backward_natively(generation_name):
    """The native step witness of the delta rule's fast backward
    (`recurrence_witness.assert_backward_witnessed`): every record each launch keeps, for a native bf16 call
    of two value heads, inside its step's enclosure."""
    with generation.assumed(generation_name):
        rw.assert_backward_witnessed(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_a_decay_a_key_dimensions_fast_backward_natively(generation_name, heads):
    """The native step witness of a decay a key dimension's fast backward
    (`recurrence_witness.assert_key_backward_witnessed`): every record each launch keeps, for a native bf16
    call of `heads` value heads on one key head, inside its step's enclosure: two, whose finished queries'
    and keys' gradients land fp32 for their key head's sum, and one, Kimi Linear's, whose land in bf16
    (`mainloop.finished_form`, row 11954)."""
    with generation.assumed(generation_name):
        rw.assert_key_backward_witnessed(mosaic_lane(), heads=heads)


def the_recurrence_witness_holds_a_decay_a_key_dimension_natively(generation_name, width):
    """The native step witness under a decay a key dimension
    (`recurrence_witness.assert_key_decays_witnessed`): a native bf16 call of two value heads, every record
    inside its step's enclosure, and a kernel reading each token's mean decay for all its keys refused, at
    `width` keys (128 its prefix a running sum down each column, 64 the doubling scan)."""
    with generation.assumed(generation_name):
        rw.assert_key_decays_witnessed(mosaic_lane(), heads=2, width=width)


def the_attention_templates_states_certify_natively_a_step_at_a_time(generation_name, form):
    """Every online-softmax state the attention template's certify launch stores after a key tile, and its
    output, lies inside its step's enclosure on the state before it, under `form`: full, causal, windowed or
    over packed documents (`attention_witness.assert_witnessed`), at this GPU's `ex2` (PTX's reach)."""
    with generation.assumed(generation_name):
        assert_witnessed(0, form, interpret=False, lane=mosaic_lane())


def the_attention_backwards_gradients_certify_natively(generation_name, form, backward):
    """Every gradient of the attention template's `backward` ('fast', or 'accurate': two launches) under
    `form` lies inside its enclosure from the forward's stored residuals
    (`attention_witness.assert_backward_witnessed`), at this GPU's `ex2` (PTX's reach)."""
    with generation.assumed(generation_name):
        assert_backward_witnessed(0, form, interpret=False, lane=mosaic_lane(),
                                  accurate=backward == "accurate")


def the_attention_backward_witness_refuses_its_faults_natively(generation_name):
    """The backward witness's faults, each refused where it lands natively
    (`attention_witness.assert_backward_faults_refused`)."""
    with generation.assumed(generation_name):
        assert_backward_faults_refused(interpret=False, lane=mosaic_lane())


def the_attention_backward_holds_its_logits_past_their_maximum_natively(generation_name):
    """The backward witness holds a native call's weights past one: a full row whose fold's FMA keeps its
    product's residual past the stored maximum (`attention_witness.assert_contracted_row_held`), and two
    launches over a row whose recomputed logit passes it (`assert_logit_past_its_maximum_held`, the GPU
    tier's deterministic ops)."""
    with generation.assumed(generation_name):
        assert_contracted_row_held(interpret=False, lane=mosaic_lane())
        assert_logit_past_its_maximum_held(interpret=False, lane=mosaic_lane())


def the_attention_witness_refuses_its_faults_natively(generation_name):
    """The attention step witness's faults, each refused where it lands natively
    (`attention_witness.assert_faults_refused`): a dropped rescale, a maximum from the wrong tile, sums
    rounded to bf16, a mask off by one key, and a window's or the documents' records held as one undivided
    call's."""
    with generation.assumed(generation_name):
        assert_faults_refused(interpret=False, lane=mosaic_lane())


GENERATIONS = ("sm80", "sm90")
"""The lanes' GPU generations, each cell run under its own (`gpu_flow.Cell`)."""
RECURRENCE_GENERATIONS = (*GENERATIONS, "sm100")
"""The recurrence template's: the lanes' and a B200's, whose tcgen05 launches a native window certifies."""
SIGNED = (True, False)
SIGNS = {True: "gaussian", False: "same sign"}


def cell(check, *args) -> Cell:
    """`check` on `args` as one cell of the flow, labelled by its name and arguments, run under the
    generation among them (`gpu_flow.Cell`), its kernels Mosaic GPU's but where it forces Triton's (every
    other check certifies the Mosaic GPU template's)."""
    shown = [SIGNS[arg] if isinstance(arg, bool) else getattr(arg, "__name__", str(arg)) for arg in args]
    generation = next((arg for arg in args if arg in RECURRENCE_GENERATIONS), None)
    return Cell(f"{check.__name__.replace('_', ' ')}: {' '.join(shown)}", functools.partial(check, *args),
                generation, mosaic="triton" not in args)


def signed_cells(check, kernel: str, generation_name: str) -> list[Cell]:
    """`check`'s cells of one launch, one a draw's signs (SIGNED)."""
    return [cell(check, kernel, generation_name, signed) for signed in SIGNED]


FLOWS = {
    "gemm products": lambda: [
        *(cell(the_grouped_gemm_templates_products_certify_natively, k, g, s)
          for k, g in (*PLAIN, *CUTLASS) for s in SIGNED),
        *(cell(fp32_operands_certify_natively_as_products_of_their_tf32_values, k, g, s)
          for k, g in TRITON for s in SIGNED)],
    "gemm exact zeros": lambda: [
        cell(a_depth_step_of_exact_zeros_leaves_the_native_accumulator_bit_identical, k, g)
        for k, g in EXACT],
    # A launch's exact sums its own flow, each a check's two draws: the thirteen cells together outlasted a
    # prepare's group cap on sm90 with seven left (train 20261204T213508Z's task 2061, 790 CPU-s).
    **{f"gemm exact kernel gradients {k} {g}": functools.partial(
        signed_cells, the_kernel_gradients_exact_sums_certify_natively_a_step_at_a_time, k, g)
       for k, g in EXACT},
    **{f"gemm exact forwards {k} {g}": functools.partial(
        signed_cells, the_forwards_exact_sums_certify_natively_a_depth_step_at_a_time, k, g)
       for k, g in TRITON},
    "gemm faults": lambda: [
        *(cell(the_kernel_gradients_certificate_refuses_a_lost_block_and_a_misrouted_row, k, g)
          for k, g in PLAIN),
        *(cell(the_step_witness_refuses_a_truncating_add_a_lost_block_and_a_misrouted_row, k, g)
          for k, g in EXACT),
        *(cell(the_tf32_certificate_refuses_bf16_products_and_a_truncated_read, k, g, s)
          for k, g in TRITON for s in SIGNED),
        *(cell(the_native_certificate_refuses_a_lost_block_a_misrouted_row_and_a_narrow_partial, g)
          for g in GENERATIONS),
        *(cell(subnormal_operands_certify_natively_at_their_formats_least_normal, d, k, g)
          for d, k, g in SUBNORMAL_CELLS)],
    # The recurrence's cells three flows: together they outlasted a prepare's group cap on sm90 (564 to 667 s
    # a train, then past the cap's 794 s at main 44d36fe6a06, its task 1524 interrupted with no report).
    "recurrence records": lambda: [
        cell(the_recurrence_templates_records_certify_natively_a_step_at_a_time, g, r)
        for g in RECURRENCE_GENERATIONS for r in rw.REGIMES],
    "recurrence witnesses": lambda: [
        *(cell(the_recurrence_step_witness_refuses_a_dropped_carry_and_a_state_rounded_to_bf16_natively, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_refuses_rounded_cumulative_sums_and_an_off_by_one_boundary, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_holds_a_decay_a_key_dimension_natively, g, w)
          for g in RECURRENCE_GENERATIONS for w in (64, 128)),
        *(cell(the_recurrence_witness_holds_a_write_gate_on_the_keys_side_natively, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_holds_values_passed_in_parts_natively, g)
          for g in RECURRENCE_GENERATIONS)],
    "recurrence passes": lambda: [
        *(cell(the_recurrence_witness_holds_the_inference_forward_natively, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_holds_the_delta_rules_fast_backward_natively, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_holds_a_decay_a_key_dimensions_fast_backward_natively, g, heads)
          for g in RECURRENCE_GENERATIONS for heads in (1, 2))],
    # The attention template's forward and backward cells a flow each: together a prepare's compile of them
    # set a train's wall (row 15253).
    "attention": lambda: [
        *(cell(the_attention_templates_states_certify_natively_a_step_at_a_time, g, form)
          for g in GENERATIONS for form in FORMS),
        *(cell(the_attention_witness_refuses_its_faults_natively, g)
          for g in GENERATIONS)],
    "attention backward": lambda: [
        *(cell(the_attention_backwards_gradients_certify_natively, g, form, "fast")
          for g in GENERATIONS for form in FORMS),
        *(cell(the_attention_backwards_gradients_certify_natively, g, form, "accurate")
          for g in GENERATIONS for form in ACCURATE_FORMS),
        *(cell(the_attention_backward_witness_refuses_its_faults_natively, g)
          for g in GENERATIONS),
        *(cell(the_attention_backward_holds_its_logits_past_their_maximum_natively, g)
          for g in GENERATIONS)],
}
"""The flows the native cells run in (`gpu_flow.run_cells`), a family's links each: a GPU part runs each
flow's cells in one batch, and a prepare's compile of one flow is a task of its own, the whole module's one
outlasting a prepare's task timeout (Train 1247's P01b, 27 minutes on sm90)."""


@in_parts(FLOWS)
def test_the_native_kernels_certify_on_this_gpu(part):
    """Check 2's native certificates of the template kernels on this GPU, a part a family (`gpu_flow`:
    no unit tests on GPUs; `in_parts` by name): every cell of `part` on each generation this
    device runs, its products admitted, its exact sums a depth step at a time, and each injected fault
    refused, each cell's failure kept and all raised together (row 12845: the flow's one way to split)."""
    run_cells(FLOWS[part]())
