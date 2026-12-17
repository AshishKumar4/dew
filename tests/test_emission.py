"""A launch's work counted from its kernel's emission (`templates.emission`, row 5895): a step of its walk
counted from its body, as each warpgroup runs it."""


import dataclasses
import functools
import operator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from kernel_compile import lowered_for, triton_kernel
from reference_error import ahead_arm

from dew._rime import facts as cost, op_work as operation_work
from dew._rime.facts import Chain, Stated, Work
from dew.nn import division, programs
from dew.nn.division_primitive import correctly_rounded_divide_p
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import (
    emission,
    emitted,
    mosaic,
    mosaic_sm80,
    scan_counts,
    swizzling,
    synchronous,
)
from dew.nn.nested import nested

_ROW = jax.ShapeDtypeStruct((128,), jnp.float32)
_SWIZZLED = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(128))
_TILE = jax.ShapeDtypeStruct((64, 64), jnp.float32)


def _operations(work: Work) -> float:
    return work.operations


def _walked(work):
    """A walk its data decides the trips of, each step marked and doing `work` to the row."""
    def step(index, row):
        mosaic.step_index(index)
        return work(row)

    return lambda row, trips: lax.fori_loop(0, trips, step, row)


def _emitted(fn, *args) -> emitted.Emitted:
    """`fn` counted as each of two warpgroups along `wg` runs it."""
    return emission.emitted(jax.make_jaxpr(fn, axis_env=[("wg", 2)])(*args), 2, "wg")


def _semantics(predicate) -> plgpu.CompilerParams:
    """The lowering a kernel holding `predicate` takes: Warpgroup's, Dew's own kernels', unless an operation
    of it states an output dtype, which Warpgroup refuses and Lane alone holds, typing it by rules of its own
    (`kernel_folds.typed_alike`)."""
    index = jax.ShapeDtypeStruct((), jnp.int32)
    stated = any(equation.params.get("out_dtype") is not None
                 for equation in programs.equations(jax.make_jaxpr(predicate)(index).jaxpr))
    return plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Lane if stated
                                else plgpu.LoweringSemantics.Warpgroup)


def _predicate_row(predicate, *, taken=True):
    def walk(row):
        wg = lax.axis_index("wg").astype(jnp.int32)
        arms = (jnp.exp, lambda value: value)
        return lax.cond(predicate(wg), *(arms if taken else arms[::-1]), row)
    return walk


def _kernel(predicate):
    def body(x_ref, o_ref, row):
        row[...] = _predicate_row(predicate)(row[...])

    launch = plgpu.kernel(body, out_type=_ROW, num_threads=2, thread_name="wg",
                          scratch_types=[plgpu.SMEM(_ROW.shape, _ROW.dtype)],
                          compiler_params=_semantics(predicate))
    lowered_for(launch, (_ROW,), "sm90")
    return launch


@pytest.mark.parametrize("operation", [jnp.exp, jnp.log, jnp.tanh, jax.nn.sigmoid], ids=lambda f: f.__name__)
def test_a_kernel_counts_a_special_function_in_the_form_its_approx_math_lowers_it_to(operation):
    """A special function counts as its compile lowers it: approximate where the kernel asks `approx_math`
    (an exp one MUFU and its scaling multiply), accurate elsewhere, every GEMM launch's (an exp a MUFU and
    seven fp32 instructions, a convert and a shift; a log a polynomial; row 10824, sm90 and sm100 alike)."""
    def work(*, approx: bool):
        def body(row, out, staged):
            staged[...] = operation(row[...])
            out[...] = staged[...]

        launch = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                              scratch_types=[plgpu.SMEM((128,), jnp.float32)],
                              compiler_params=plgpu.CompilerParams(approx_math=approx))
        return emission.work_of(_costed_kernel(launch, _ROW))

    approximate, accurate = work(approx=True), work(approx=False)
    assert accurate.operations > approximate.operations, (accurate, approximate)
    assert approximate.unpriced_operations == accurate.unpriced_operations == 0, (accurate, approximate)


def test_a_fused_product_rounds_its_accumulator_without_changing_storage():
    """A rank-64 projection rounds to bf16 in fp32, including ties and the original NaN bits."""
    from dew.nn.kernels import fused_gemm, norm_swiglu
    from dew.nn.precision import rounded_to

    def region(x, weight):
        return rounded_to(fused_gemm.product(x, weight, out_dtype=jnp.float32), jnp.bfloat16)

    operands = (jax.ShapeDtypeStruct((512, 64), jnp.bfloat16), jax.ShapeDtypeStruct((64, 256), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(gemm_epilogue="fused"):
        price = fused_gemm.analysis(region, *operands)
        assert price.fused_seconds is not None and price.fused_seconds > 0, price
    rounded = functools.partial(rounded_to, dtype=jnp.bfloat16)
    assert norm_swiglu.elementwise(rounded, _ROW.shape)
    with generation.chosen(grouped_matmul="mosaic", gemm_epilogue="fused"):
        lowered_for(functools.partial(fused_gemm.fused, region), operands, "sm90").compile()

    lowered_for(triton_kernel(rounded, _ROW, "rounded"), (_ROW,), "sm90").compile()
    # The adjacent halfway cases round in opposite directions. Include the narrower exponent's
    # overflow and signed underflow, a subnormal and a NaN whose low bits a cast would discard.
    words = np.array([0x3F808000, 0x3F818000, 0x47800000, 0xB8000000, 0x00018000, 0x7FC12345], np.uint32)
    values = jnp.asarray(words.view(np.float32))
    for exponent, mantissa in ((8, 7), (5, 23), (5, 10), (8, 23)):
        bits = {"exponent_bits": exponent, "mantissa_bits": mantissa}
        primitive = functools.partial(lax.reduce_precision, **bits)
        kernel = functools.partial(operation_work.reduced_precision, **bits)
        np.testing.assert_array_equal(np.asarray(kernel(values)).view(np.uint32),
                                      np.asarray(primitive(values)).view(np.uint32))
        work = _emitted(primitive, _ROW).roles[0].fixed
        assert work == _emitted(kernel, _ROW).roles[0].fixed
        assert (work.integer_operations > 0) == ((exponent, mantissa) != (8, 23))


def _converted(row, index):
    mosaic.step_index(index)
    return row.astype(jnp.bfloat16).astype(jnp.float32)


SCALAR_PREDICATES = [
    # An integer quotient truncates toward zero: -1 over 2 is 0 at every warpgroup.
    (lambda wg: lax.div(1 - lax.clamp(2, wg, 3), 2) == 0, [128, 128]),
    # By a negative divisor too: 7 over -2 is -3 at the first warpgroup, 8 over -2 -4 at the second.
    (lambda wg: lax.div(7 + wg, -2) == -3, [128, 0]),
    # A remainder takes its dividend's sign: -7 rem 2 is -1, -6 rem 2 is 0.
    (lambda wg: lax.rem(wg - 7, 2) == -1, [128, 0]),
    # int8 wraps 128 to -128 at the second warpgroup.
    (lambda wg: (wg + 127).astype(jnp.int8) < 0, [0, 128]),
    # A logical shift of -1 by 31 is 1; of 0, 0.
    (lambda wg: lax.shift_right_logical(wg - 1, 31) == 1, [128, 0]),
    # A shift past the width is poison where Mosaic GPU computes it (MLIR's `shli` and `shrsi`), whatever
    # XLA's saturating fold would give. Count both branches at every warpgroup.
    (lambda wg: lax.shift_left(wg + 1, 32) == 0, [128, 128]),
    (lambda wg: lax.shift_right_arithmetic(wg - 1, 40) == -1, [128, 128]),
    # A 4-bit integer's shift within its width folds at its own width (ml_dtypes' int4, which NumPy's
    # iinfo refuses): 1 << 1 is 2 at the first warpgroup, 2 << 1 is 4 at the second.
    (lambda wg: lax.shift_left((wg + 1).astype(jnp.int4), jnp.int4(1)) == jnp.int4(4), [0, 128]),
    # A float predicate is no warpgroup arithmetic the fold computes: both branches at every warpgroup.
    (lambda wg: wg.astype(jnp.float32) == jnp.float32(0), [128, 128]),
    # A quotient by zero is undefined on the GPU (LLVM's `sdiv`): unknown, both branches at every warpgroup,
    # where the host's XLA defines it -1 and would count neither.
    (lambda wg: lax.div(wg + 1, wg * 0) == 0, [128, 128]),
    # A remainder by zero, an unsigned quotient by zero and a signed least integer's quotient and remainder
    # by -1 are undefined too, each where the host's value would take neither branch.
    (lambda wg: lax.rem(wg + 1, wg * 0) == 0, [128, 128]),
    (lambda wg: lax.div(wg.astype(jnp.uint32) + 1, wg.astype(jnp.uint32) * 0) == 0, [128, 128]),
    (lambda wg: lax.div(wg * 0 + jnp.int32(-2 ** 31), wg * 0 - 1) == 0, [128, 128]),
    (lambda wg: lax.rem(wg * 0 + jnp.int32(-2 ** 31), wg * 0 - 1) == 1, [128, 128]),
    # A minimum stating a dtype apart from its operands' is one Mosaic GPU types by rules of its own: unknown,
    # both branches at every warpgroup.
    (lambda wg: lax.min_p.bind(wg, jnp.int32(-1), out_dtype=jnp.dtype(jnp.uint32)).astype(jnp.int32) >= 0,
     [128, 128]),
    # A maximum at the stated dtype its operands hold folds (Mosaic Lane's guard): 1 at both warpgroups.
    (lambda wg: lax.max_p.bind(wg, jnp.int32(1), out_dtype=jnp.dtype(jnp.int32)) == 0, [0, 0]),
    # A maximum at its operands' width converted to a narrower one: int16's 255 at the second warpgroup is
    # int8's -1.
    (lambda wg: lax.max((wg * 254).astype(jnp.int16) + jnp.int16(1), jnp.int16(1)).astype(jnp.int8) == -1,
     [0, 128]),
    # A clamp of a minimum stated unsigned of signed operands, between unsigned bounds: its minimum unknown,
    # so count both branches. Lane takes the upper bound at both warpgroups.
    (lambda wg: lax.clamp((wg - 5).astype(jnp.uint32),
                          lax.min_p.bind(wg - 2, jnp.int32(2 ** 30), out_dtype=jnp.dtype(jnp.uint32)),
                          (wg - 4).astype(jnp.uint32)) == (wg - 4).astype(jnp.uint32),
     [128, 128]),
    # A weak literal beside an int16 operand: Lane materializes it at int16, XLA's fold at int32. Unknown,
    # so count both branches.
    (lambda wg: lax.mul_p.bind(256, (wg + 256).astype(jnp.int16), out_dtype=jnp.dtype(jnp.int16))
     == jnp.int16(0), [128, 128]),
    # A select of a known arm and a minimum stated unsigned of signed operands: the minimum unknown, so the
    # select is too, and both warpgroups take the exponential.
    (lambda wg: lax.select_n(wg != 0, jnp.uint32(3),
                             lax.min_p.bind(wg - 1, jnp.int32(2 ** 30), out_dtype=jnp.dtype(jnp.uint32)))
     >= jnp.uint32(2), [128, 128]),
    # Maxima stated boolean of integer operands are integers to Lane (wg + 1's with 2 and with 3, never
    # equal). The predicate is unknown and the count includes both branches.
    (lambda wg: lax.ne(lax.max_p.bind(wg + 1, jnp.int32(2), out_dtype=jnp.dtype(jnp.bool_)),
                       lax.max_p.bind(wg + 1, jnp.int32(3), out_dtype=jnp.dtype(jnp.bool_))), [128, 128]),
]
"""Integer and boolean predicates on a warpgroup's index, each with the exponentials each of two warpgroups'
programs prices where its row is exponentiated as it holds (`emission.emitted`)."""


SCALAR_IDS = ["truncated-quotient", "negative-divisor", "remainder-sign", "int8-wrap", "logical-shift",
        "shift-past-width", "arithmetic-shift-past-width", "int4-shift", "float-unknown",
        "quotient-by-zero-unknown",
        "remainder-by-zero-unknown", "unsigned-quotient-by-zero-unknown",
        "least-quotient-by-minus-one-unknown", "least-remainder-by-minus-one-unknown",
        "min-at-another-signedness", "max-at-its-own-dtype", "max-converted-narrower",
        "clamp-of-a-signed-minimum", "weak-literal-product", "select-of-a-stated-minimum",
        "stated-boolean-maxima"]

UNDEFINED = frozenset({"shift-past-width", "arithmetic-shift-past-width", "quotient-by-zero-unknown",
                       "remainder-by-zero-unknown", "unsigned-quotient-by-zero-unknown",
                       "least-quotient-by-minus-one-unknown", "least-remainder-by-minus-one-unknown"})
"""The `SCALAR_IDS` whose predicate LLVM leaves undefined (a shift past its width, a quotient by zero or of
the least integer by -1): lowered and folded alone, run in no kernel beside others, whose stores they would
leave undefined too."""


@pytest.mark.parametrize("predicate, exponentials", SCALAR_PREDICATES, ids=SCALAR_IDS)
def test_scalar_arithmetic_on_the_warpgroup_folds_as_the_program_computes_it(predicate, exponentials):
    _kernel(predicate)
    counted = _emitted(_predicate_row(predicate), _ROW)
    assert [role.fixed.exponentials for role in counted.roles] == exponentials


def _known(predicate) -> list[bool | None]:
    """A priced exponential in both polarities means the predicate could not be folded."""
    def priced(taken):
        return [role.fixed.exponentials > 0 for role in _emitted(_predicate_row(predicate, taken=taken),
                                                                 _ROW).roles]

    return [None if held and other else held
            for held, other in zip(priced(taken=True), priced(taken=False), strict=True)]


@pytest.mark.gpu(reason="runs each predicate on the warpgroups of this GPU")
@pytest.mark.generations("sm90", "sm100")
@pytest.mark.parametrize("semantics", [plgpu.LoweringSemantics.Lane, plgpu.LoweringSemantics.Warpgroup],
                         ids=["lane", "warpgroup"])
def test_a_folds_known_predicates_are_those_each_warpgroup_computes(semantics):
    """Each predicate the fold knows at a warpgroup (`_known`) is the one that warpgroup computes on this GPU,
    every predicate a semantics lowers in one kernel: the fold priced against the GPU, not hand-stated
    expectations (row 8799). An unknown predicate holds whatever the GPU
    computes; an undefined one (`UNDEFINED`) runs in none."""
    named = zip(SCALAR_IDS, (predicate for predicate, _ in SCALAR_PREDICATES), strict=True)
    held = [(name, predicate, _known(predicate)) for name, predicate in named
            if name not in UNDEFINED and _semantics(predicate).lowering_semantics == semantics]
    size = 256 * len(held)

    def body(out_gmem, staged):
        wg = lax.axis_index("wg").astype(jnp.int32)
        for row, (_, predicate, _) in enumerate(held):
            staged[pl.ds(row * 256 + wg * 128, 128)] = jnp.full((128,), predicate(wg).astype(jnp.int32))
        plgpu.commit_smem()
        for row in range(len(held)):
            at = pl.ds(row * 256 + wg * 128, 128)
            plgpu.copy_smem_to_gmem(staged.at[at], out_gmem.at[at])
        plgpu.wait_smem_to_gmem(0)

    launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((size,), jnp.int32), num_threads=2,
                          thread_name="wg", scratch_types=[plgpu.SMEM((size,), jnp.int32)],
                          compiler_params=plgpu.CompilerParams(lowering_semantics=semantics))
    computed = ahead_arm(jax.jit(launch), f"warpgroups' predicates: {semantics.name}")()
    on_the_gpu = np.asarray(computed).reshape(len(held), 2, 128)[:, :, 0].astype(bool)
    wrong = []
    for (name, _, known), gpu in zip(held, on_the_gpu, strict=True):
        if not all(fold is None or fold == bool(value) for fold, value in zip(known, gpu, strict=True)):
            wrong.append((name, known, gpu.tolist()))
    assert held and not wrong, wrong


@pytest.mark.parametrize("predicate, exponentials", [
    # A minimum stated unsigned of signed operands is one Mosaic GPU types by rules of its own: unknown, both
    # branches at both warpgroups. Lane keeps its -1 signed.
    (lambda wg: lax.ge(lax.min_p.bind(wg - 1, jnp.int32(2 ** 30), out_dtype=jnp.dtype(jnp.uint32)),
                       jnp.uint32(2)), 256),
    # The second warpgroup's 10 wraps to int4's -6.
    (lambda wg: (wg * 10).astype(jnp.int4) == -6, 128),
    # A float predicate counts both branches at both warpgroups.
    (lambda wg: wg.astype(jnp.float32) == jnp.float32(2.0 ** -140), 256),
], ids=["minimum-at-another-signedness", "int4-wrap", "float-unknown"])
def test_a_launchs_cost_counts_a_scalar_predicate_as_the_gpu_computes_it(predicate, exponentials):
    """Count the exponentials in each warpgroup's branch without compiling. Float predicates
    charge both branches. The register count is available separately from the launch's price."""
    from dew.telemetry.compiles import Compiles

    launch = _kernel(predicate)
    assert emission.launched_of(_native(launch, _ROW)).live
    jax.clear_caches()
    with Compiles(None) as compiles:
        kernel = _costed_kernel(launch, _ROW, steps=1)
    assert kernel.params["cost_estimate"].transcendentals == exponentials
    assert compiles.count == 0, compiles.programs


def _native(launch, *args):
    traced = jax.make_jaxpr(launch)(*args)
    [kernel] = [eq for eq in programs.equations(traced.jaxpr) if eq.primitive in programs.NATIVE_KERNELS]
    return kernel


def _kernel_counted(body, *scratch, warpgroups: int = 1, out_type=_ROW, alike=None):
    """Count the device body at each warpgroup index, including branches issuing and waiting separately."""
    kernel = plgpu.kernel(body, out_type=out_type, num_threads=warpgroups, thread_name="wg",
                          scratch_types=list(scratch))
    return emission.emitted(emission._body(_native(kernel)), warpgroups, "wg", alike=alike)


def _costed_kernel(launch, *args, steps=0):
    return _native(emission.costed(launch, Stated(steps=steps, bytes_accessed=0)), *args)


def _waits(body, *scratch, **counted) -> tuple:
    """The paths a kernel of `body` over `scratch` waits through, each warpgroup's work outside its walks."""
    return tuple(role.fixed.chains for role in _kernel_counted(body, *scratch, **counted).roles)


def _indexed(o_ref, tile):
    del o_ref
    tile[...] = tile[...] + 1.0


def _loaded(o_ref, tile):
    del o_ref
    plgpu.store(tile, plgpu.load(tile) + 1.0)


@pytest.mark.parametrize("body", [_indexed, _loaded], ids=["indexed", "loaded"])
def test_a_kernels_reads_and_writes_of_shared_memory_move_their_bytes_through_it(body):
    """A warpgroup's read of a shared tile into registers and its write back each move the tile's bytes
    through shared memory (`Work.shared_bytes`) and issue each thread's instructions (`Work.control`): an
    A100 walk of narrow tiles, bound by its fragment reads, priced none of them."""
    (role,) = _kernel_counted(body, plgpu.SMEM(_ROW.shape, _ROW.dtype)).roles
    assert (role.fixed.shared_bytes, role.fixed.control) == (2 * 128 * 4, 2 * 128), role.fixed


def test_an_mma_sync_product_issues_its_warps_instructions():
    """A 64 x 64 bf16 mma.sync product issues 128 m16n8k16 instructions over its warps (`Work.control`), a
    second product exactly as many again: uncounted, an A100 walk issued far fewer than its kernels did."""
    def issued(count: int) -> float:
        def body(o_ref, a, b):
            del o_ref
            left, right, acc = a[...], b[...], jnp.zeros((64, 64), jnp.float32)
            for _ in range(count):
                acc = plgpu.mma(acc, left, right)
            a[...] = acc.astype(a.dtype)

        with generation.assumed("sm80"):
            (role,) = _kernel_counted(body, *[plgpu.SMEM((64, 64), jnp.bfloat16)] * 2).roles
        return role.fixed.control

    assert issued(2) - issued(1) == 64 * 64 * 64 / (16 * 8 * 16) * 32


def _chained_products(a, b):
    """Two mma.sync products, the second reading the first's accumulator, its result stored: two waits."""
    acc = plgpu.mma(jnp.zeros((64, 64), jnp.float32), a[...], b[...])
    a[...] = plgpu.mma(acc, a[...], b[...]).astype(a.dtype)


def _apart_products(a, b):
    """Two mma.sync products of their own operands, read together: the later one's wait, the earlier
    complete by then."""
    first, second = (plgpu.mma(jnp.zeros((64, 64), jnp.float32), a[...], b[...]) for _ in range(2))
    a[...] = (first + second).astype(a.dtype)


def _restaged(a, b):
    """Warpgroup products whose accumulator is restaged through shared memory as the next one's right
    operand, fenced for it (`commit_smem`), the measured step: three products waited, two fences waited by
    the products reading what they fenced, each of the 64 x 64 bf16 tile stored."""
    def scope(acc):
        for restaged in (True, True, False):
            plgpu.wgmma(acc, a, b)
            plgpu.wgmma_wait(0)
            if restaged:
                b[...] = acc[...].astype(b.dtype)
                plgpu.commit_smem()

    pl.run_scoped(scope, plgpu.ACC((64, 64), jnp.float32))


def _epilogue(a, b):
    """A product's result stored and fenced for a copy to global memory, which no product of the
    warpgroup reads: its fence waits on none of the path."""
    b[...] = plgpu.mma(jnp.zeros((64, 64), jnp.float32), a[...], b[...]).astype(b.dtype)
    plgpu.commit_smem()


@pytest.mark.parametrize("body, chain", [
    (_chained_products, Chain(mma_products=2, mma_columns=128)),
    (_apart_products, Chain(mma_products=1, mma_columns=64)),
    (_restaged, Chain(products=3, columns=192, fences=2, fence_bytes=2 * 64 * 64 * 2)),
    (_epilogue, Chain(mma_products=1, mma_columns=64)),
], ids=["chained", "apart", "restaged", "epilogue"])
def test_a_warpgroup_waits_each_synchronous_product_it_reads_and_each_fence_its_products_read(body, chain):
    """An mma.sync product waits on no primitive of its own: the equation reading its result waits it
    (`Chain.mma_products`, each 64 x 64 bf16 product 64 columns at a warp's 16 rows), the products before
    it complete by then. A shared-memory fence waits on the bytes stored since the last where a warpgroup
    product next reads them (`Chain.fences`, `fence_bytes`), not before a copy out. Uncounted, an H100's
    solve on mma.sync priced its dependent merges at nothing, and on warpgroup MMA its restaged merges'
    fences."""
    def kernel(o_ref, a, b):
        del o_ref
        body(a, b)

    # A warpgroup product's operands swizzled as it reads them; an mma.sync product's loaded plainly.
    tile = plgpu.SMEM((64, 64), jnp.bfloat16, transforms=_SWIZZLED if body is _restaged else ())
    assert _waits(kernel, tile, tile) == ((chain,),)


def _staged_walk(o_ref, a, b):
    """A walk of six stages, each the same two-trip scan of mma.sync products into a register sum and a
    row added in shared memory, beside a first stage's prologue, a last stage's epilogue, a guard every
    other stage, and a scan reading the stage's own index: what a short conv's backward walks."""
    def stage(index, acc):
        def step(_, carried):
            a[...] = a[...] + 1.0
            return plgpu.mma(carried, a[...].astype(jnp.bfloat16), b[...])

        acc = lax.fori_loop(0, 2, step, acc)

        @pl.when(index == 0)
        def _():
            a[...] = jnp.exp(a[...])

        @pl.when(index == 5)
        def _():
            o_ref[...] = a[...]

        @pl.when(index % 2 == 0)
        def _():
            a[...] = a[...] * 2.0

        def indexed(at, carried):
            return carried + (at + index).astype(jnp.float32)

        return lax.fori_loop(0, 2, indexed, acc)

    a[...] = lax.fori_loop(0, 6, stage, jnp.zeros((64, 64), jnp.float32)).astype(a.dtype)


def test_a_scan_counted_again_at_its_key_replays_its_count_as_its_trips_count_it():
    """A walk's stages each running the same scan at the same values in the same state: the count replays
    each such scan's count after its first (`scan_counts`), its whole emission (every role's work, walks,
    their ends, paths and peak) as counting every trip afresh makes it, the prologue, epilogue and every
    other stage's guard and a scan reading its stage's index each counted where it runs. Each stage's scan
    counted trip by trip, a short conv's backward ran 17,986 bodies, its count 7.9 s of a cold start."""
    tile = plgpu.SMEM((64, 64), jnp.float32)
    right = plgpu.SMEM((64, 64), jnp.bfloat16)
    with generation.assumed("sm80"):
        with scan_counts.replays() as replayed:
            counted = _kernel_counted(_staged_walk, tile, right, out_type=_TILE)
        with scan_counts.afresh():
            trip_by_trip = _kernel_counted(_staged_walk, tile, right, out_type=_TILE)
    assert counted == trip_by_trip
    assert replayed and len(set(map(id, replayed))) < len(replayed), replayed


def test_a_warpgroups_synchronous_state_keys_and_copies_whatever_its_fields_hold():
    """A warpgroup's synchronous state with a field holding a dictionary of lists beside its own (a load
    model's pending loads, as one composes it): its state is a key a scan's count is held by
    (`scan_counts.key`), its dictionary's items in their order, and its copy's dictionary its own. Its key
    held the dictionary itself, which no dictionary of scans can hold (`TypeError`)."""
    @dataclasses.dataclass
    class Loading(synchronous.Synchronous):
        loads: dict = dataclasses.field(default_factory=dict)

    held = Loading(loads={"first": [1.0], "second": [2.0]})
    scans = {held.state(): "counted"}
    assert scans[Loading(loads={"first": [1.0], "second": [2.0]}).state()] == "counted"
    assert Loading(loads={"second": [2.0], "first": [1.0]}).state() not in scans
    copied = held.copied()
    copied.loads["third"] = []
    assert type(copied) is Loading and "third" not in held.loads


def _landing_stages(o_ref, tile, half, barrier):
    """A walk of four stages, each the same two-trip scan whose trips may copy half a tile onto a barrier
    (an arm of a predicate its count cannot read), the second stage's arm copying the whole tile onto it
    after its scan, and a wait on the barrier past the walk that none of its own copies answers: what it
    waits is what the stages' arms left (`count_refs.Arrivals`)."""
    def stage(index, carried):
        def step(_, inner):
            @pl.when(tile[0, 0] > 0.0)
            def _():
                plgpu.copy_gmem_to_smem(o_ref.at[:32], half, barrier)

            return inner

        carried = lax.fori_loop(0, 2, step, carried)

        @pl.when(index == 1)
        def _():
            @pl.when(tile[0, 0] > 0.0)
            def _():
                plgpu.copy_gmem_to_smem(o_ref, tile, barrier)

        return carried

    lax.fori_loop(0, 4, stage, 0)
    plgpu.barrier_wait(barrier)


def test_a_replayed_scans_landings_join_what_was_left_since_its_count():
    """A scan counted again at its key after another arm left a longer path on the barrier its trips land
    on: its replay joins the paths its count left with that one (`count_refs.Arrivals.joined`), so the wait
    past the walk waits the whole tile's copy, as counting every trip afresh does. Its replay set the
    barrier's paths back to its count's, the half tile's alone."""
    tile = plgpu.SMEM((64, 64), jnp.float32)
    half = plgpu.SMEM((32, 64), jnp.float32)
    with generation.assumed("sm80"):
        with scan_counts.replays() as replayed:
            counted = _kernel_counted(_landing_stages, tile, half, plgpu.Barrier(num_arrivals=1),
                                      out_type=_TILE)
        with scan_counts.afresh():
            trip_by_trip = _kernel_counted(_landing_stages, tile, half, plgpu.Barrier(num_arrivals=1),
                                           out_type=_TILE)
    assert replayed
    assert counted == trip_by_trip
    (role,) = trip_by_trip.roles
    assert any(chain.whole_copy_bytes == 64 * 64 * 4 for chain in role.fixed.chains), role.fixed.chains


def _storing_stages(o_ref, tile):
    """A walk of four stages, each storing a tile by TMA and then running the same two-trip scan whose trips
    add to it and store it again, and draining every store (`plgpu.wait_smem_to_gmem(0)`): its stores in
    flight before each scan wait past the scan's work, and those it issues are drained after it."""
    def stage(index, carried):
        plgpu.copy_smem_to_gmem(tile, o_ref)

        def step(_, inner):
            tile[...] = tile[...] + 1.0
            plgpu.copy_smem_to_gmem(tile, o_ref)
            return inner

        carried = lax.fori_loop(0, 2, step, carried)
        plgpu.wait_smem_to_gmem(0)
        return carried

    lax.fori_loop(0, 4, stage, 0)


def test_a_replayed_scans_tma_stores_wait_as_its_trips_counted_them():
    """An H100's walk storing a tile by TMA before each stage's scan, the scan storing it again each trip, and
    every store drained after: a replay of the scan's count leaves its stores in flight (`StoreGroups`) as
    its count left them, the store before it waiting past its work and its own enqueued, so the drain waits
    as counting every trip afresh does. Its replay left the stores in flight as they stood before it (row
    16937)."""
    tile = plgpu.SMEM((64, 64), jnp.float32)
    with generation.assumed("sm90"):
        with scan_counts.replays() as replayed:
            counted = _kernel_counted(_storing_stages, tile, out_type=_TILE)
        with scan_counts.afresh():
            trip_by_trip = _kernel_counted(_storing_stages, tile, out_type=_TILE)
    assert replayed
    assert counted == trip_by_trip


def test_a_short_convs_backward_count_replays_its_stages_scans_as_its_trips_count_them():
    """Qwen3.5-4B's short conv's backward (its query, key and value pieces, 2,048, 2,048 and 4,096 channels
    of four taps, the first two l2-normalised) over a row of 1,024 tokens on an H100: its count replays its
    stages' scans (`scan_counts`), its emission what counting every trip afresh makes it."""
    from dew.nn.kernels import short_conv

    parts = ((2048, 128), (2048, 128), (4096, None))
    x = jax.ShapeDtypeStruct((1, 1024, 8192), jnp.bfloat16)
    taps = jax.ShapeDtypeStruct((8192, 4), jnp.bfloat16)
    cotangents = tuple(jax.ShapeDtypeStruct((1, 1024, width), jnp.bfloat16) for width, _ in parts)

    def backward(x, taps, *cotangents):
        return short_conv._backward(x, taps, None, None, None, cotangents, parts, activation=True, eps=1e-6,
                                    interpret=False)

    with generation.assumed("sm90"):
        kernel = _native(backward, x, taps, *cotangents)
        with scan_counts.replays() as replayed:
            counted = emission.emitted_of(kernel, Stated(steps=0))
        with scan_counts.afresh():
            trip_by_trip = emission.emitted_of(kernel, Stated(steps=0))
    assert replayed and counted == trip_by_trip


def test_products_a_loops_trips_only_carry_crowd_out_no_product_its_caller_reads():
    """A product issued, then a loop of forty trips each issuing a product its trip only carries, then the
    first product's result read: the read waits the first product, the loop's products retired as each
    trip's body ends (`synchronous.Synchronous.retired`), none read past it. Held, they crowded the first
    out of the products a count keeps in flight (`IN_FLIGHT`), and its wait priced at nothing."""
    def kernel(o_ref, a, b):
        del o_ref
        first = plgpu.mma(jnp.zeros((64, 64), jnp.float32), a[...], b[...])
        carried = lax.fori_loop(0, 40, lambda _, acc: plgpu.mma(acc, a[...], b[...]),
                                jnp.zeros((64, 64), jnp.float32))
        a[...] = (first + carried).astype(a.dtype)

    tile = plgpu.SMEM((64, 64), jnp.bfloat16)
    assert _waits(kernel, tile, tile) == ((Chain(mma_products=1, mma_columns=64),),)


def test_a_cp_async_wait_prices_the_groups_it_drains_and_a_partial_one_none():
    """A wait for every cp.async group (`plgpu.wait_gmem_to_smem(0)`) waits out its one slot's copy whole,
    its bytes; a wait leaving the newest group in flight (`wait_gmem_to_smem(1)`, a prefetching walk's) prices
    none. The pending group's landing remains outstanding."""
    def drained(o_ref, tile):
        plgpu.copy_gmem_to_smem(o_ref, tile, None)
        plgpu.wait_gmem_to_smem(0)

    def partial(o_ref, ring):
        plgpu.copy_gmem_to_smem(o_ref, ring.at[0], None)
        plgpu.copy_gmem_to_smem(o_ref, ring.at[1], None)
        plgpu.wait_gmem_to_smem(1)

    whole = Chain(whole_copies=1, whole_copy_bytes=512)
    assert _waits(drained, plgpu.SMEM((128,), jnp.float32)) == ((whole,),)
    assert _waits(partial, plgpu.SMEM((2, 128), jnp.float32)) == ((),)


def test_a_tma_stores_wait_prices_the_groups_it_drains_whole_or_for_their_reads():
    """A wait for every TMA store group (`plgpu.wait_smem_to_gmem(0)`) waits out its stores on the path, their
    bytes, a reduction's apart (`reduced_stores`), whole or for their shared-memory reads alike (an H100 waits
    either out in one step; its query/key gradient's awaited tile reductions priced none of their
    round trips: 399 us against 801 measured); a wait leaving the newest group in flight prices the older
    alone; a store under its own predicate is waited out where a drain after it waits, and one its predicate
    skips waits out nothing."""
    def drained(o_ref, tile, *, read_only: bool, reduce: bool):
        plgpu.copy_smem_to_gmem(tile, o_ref, reduction_op="add" if reduce else None)
        plgpu.wait_smem_to_gmem(0, wait_read_only=read_only)

    def partial(o_ref, tile):
        plgpu.copy_smem_to_gmem(tile, o_ref)
        plgpu.copy_smem_to_gmem(tile, o_ref)
        plgpu.wait_smem_to_gmem(1)

    def branched(o_ref, tile):
        @pl.when(tile[0] > 0)
        def _():
            plgpu.copy_smem_to_gmem(tile, o_ref)

        plgpu.wait_smem_to_gmem(0)

    def skipped(o_ref, tile):
        plgpu.copy_smem_to_gmem(tile, o_ref, predicate=jnp.zeros((), jnp.bool_))
        plgpu.wait_smem_to_gmem(0)

    tile = plgpu.SMEM((128,), jnp.float32)
    # A store under its own predicate, drained after it, waited out as the most its arms left; one its
    # predicate is known to skip, none.
    assert _waits(branched, tile) == ((Chain(stores=1, store_bytes=512),),)
    assert _waits(skipped, tile) == ((),)
    for read_only in (False, True):
        assert _waits(functools.partial(drained, read_only=read_only, reduce=False), tile) == (
            (Chain(stores=1, store_bytes=512),),)
        assert _waits(functools.partial(drained, read_only=read_only, reduce=True), tile) == (
            (Chain(reduced_stores=1, reduced_store_bytes=512),),)
    assert _waits(partial, tile) == ((Chain(stores=1, store_bytes=512),),)


def test_a_predicate_of_a_stated_share_charges_each_arm_its_share_of_the_steps():
    """A walk's first step storing its tile and every later step adding into it, each under a predicate its
    launch states the share of (`derivative_kinds.Taken`), counts each arm at its share of the steps and its
    negation's at the rest, where both were charged every step (an H100 query/key gradient's adds counted
    once a step, its first's store beside them: 2 GB of reductions where its walk adds 0.2)."""
    from dew.nn import derivative_kinds, derivatives

    def body(o_ref, tile):
        first = derivatives.marked(derivative_kinds.Taken(0.25), lambda value: value > 0)(tile[0])
        pl.when(first)(lambda: plgpu.copy_smem_to_gmem(tile, o_ref))
        pl.when(jnp.logical_not(first))(lambda: plgpu.copy_smem_to_gmem(tile, o_ref, reduction_op="add"))

    (role,) = _kernel_counted(body, plgpu.SMEM((128,), jnp.float32)).roles
    assert (role.fixed.bulk_reductions, role.fixed.device_bytes) == (0.75 * 512, 512), role.fixed


def _one_slot(body, warpgroups: int = 1, alike=None) -> tuple:
    """The paths each warpgroup of a kernel of `body` waits through outside its walks, as an A100 counts them:
    over a one-slot ring of 16384 floats (its output's size, which a copy refills it from) and two 64 x 64
    operand tiles; its warpgroups in classes `alike` counted once a class (`emission.emitted`)."""
    copied = jax.ShapeDtypeStruct((16384,), jnp.float32)
    tile = plgpu.SMEM((64, 64), jnp.bfloat16)
    with generation.assumed("sm80"):
        return _waits(body, plgpu.SMEM(copied.shape, copied.dtype), tile, tile, warpgroups=warpgroups,
                      out_type=copied, alike=alike)


def _producted(a, b, products: int):
    return lax.fori_loop(0, products, lambda _, acc: plgpu.mma(acc, a[...], b[...]),
                         jnp.zeros((64, 64), jnp.float32))


def _refilled(products: int):
    """A one-slot ring's copy committed, `products` products issued, then the copy waited: a walk's refill
    issued as its step releases its last stream, before the step's last products (`rings.ReleasedSlots`)."""
    def body(o_ref, slot, a, b):
        plgpu.copy_gmem_to_smem(o_ref, slot, None)
        acc = _producted(a, b, products)
        plgpu.wait_gmem_to_smem(0)
        a[...] = acc.astype(a.dtype)
    return body


def _stored_under(products: int):
    """A TMA store committed, `products` products issued, then the store waited."""
    def body(o_ref, slot, a, b):
        plgpu.copy_smem_to_gmem(slot, o_ref)
        acc = _producted(a, b, products)
        plgpu.wait_smem_to_gmem(0)
        a[...] = acc.astype(a.dtype)
    return body


def test_a_tma_store_waits_out_only_what_it_outlasts_the_work_issued_before_its_wait():
    """A TMA store runs under the work issued past its commit, so its wait exposes only what its latency
    outlasts that work by (`Chain.exposed`), as a cp.async copy's does: an H100's keys-first fused backward,
    reducing each step's dQ strips under its next products, priced each reduction whole and ranked below its
    queries-first launch."""
    def waits(products: int) -> tuple:
        copied = jax.ShapeDtypeStruct((16384,), jnp.float32)
        tile = plgpu.SMEM((64, 64), jnp.bfloat16)
        with generation.assumed("sm90"):
            return _waits(_stored_under(products), plgpu.SMEM(copied.shape, copied.dtype), tile, tile,
                          out_type=copied)

    ((one,),), ((many,),) = waits(1), waits(64)
    assert one.exposed > 0 and not one.stores, one
    assert many == Chain(), many


def test_a_one_slot_copy_waits_out_only_what_it_outlasts_the_work_issued_before_its_wait():
    """A one-slot cp.async copy runs under the products issued past its commit, so its wait exposes only
    what its latency outlasts them by (`Chain.exposed`): an A100 walk refilling under its step's last
    products, priced whole, paid a copy's latency every step where it waited almost none."""
    ((one,),), ((many,),) = _one_slot(_refilled(1)), _one_slot(_refilled(64))
    assert one.exposed > 0 and not one.whole_copies, one
    assert many == Chain(), many

    def waited(o_ref, slot, a, b):
        del a, b
        plgpu.copy_gmem_to_smem(o_ref, slot, None)
        plgpu.wait_gmem_to_smem(0)

    assert _one_slot(waited) == ((Chain(whole_copies=1, whole_copy_bytes=16384 * 4),),)


def test_a_walk_refilling_its_one_slot_waits_its_own_last_copy_and_not_its_prologues():
    """A walk waiting its slot atop each trip and refilling it under a conditional after a prologue that
    fills it (as `mosaic_sm80._Walk.prologue`): each trip's wait reads its own loop's last copy, never the
    prologue's, which put an A100's one-stage walk on a path of copies waited whole."""
    def body(o_ref, slot, a, b):
        def filled(_, carry):
            plgpu.copy_gmem_to_smem(o_ref, slot, None)
            return carry

        def step(index, acc):
            plgpu.wait_gmem_to_smem(0)

            # Refilled where a next trip reads it, as a walk refills its slot (`pl.when`).
            @pl.when(index + 1 < trips + 8)
            def _():
                plgpu.copy_gmem_to_smem(o_ref, slot, None)

            return acc + _producted(a, b, 64)

        # Trips the program reads (its warpgroup's index), so each loop is a while loop's, as a walk over
        # traced trips is.
        trips = lax.axis_index("wg")
        lax.fori_loop(0, trips + 2, filled, 0)
        a[...] = lax.fori_loop(0, trips + 8, step, jnp.zeros((64, 64), jnp.float32)).astype(a.dtype)

    ((*chains,),) = _one_slot(body)
    assert all(not chain.whole_copies and not chain.exposed for chain in chains), chains


def test_one_warpgroups_wait_drains_none_of_anothers_cp_async_groups():
    """cp.async groups are a thread's own: a warpgroup waiting where another commits drains nothing (read as
    one kernel's groups, it waited on the other's copies). Stated alike (`Stated.alike`), the two count as
    the first, so a class whose places count apart misprices, which counting every place shows."""
    def body(o_ref, slot, a, b):
        del a, b

        def step(_, carry):
            plgpu.wait_gmem_to_smem(0)

            @pl.when(lax.axis_index("wg") == 0)
            def _():
                plgpu.copy_gmem_to_smem(o_ref, slot, None)

            return carry

        # Trips the program reads, as a walk over traced trips does: a while loop's.
        lax.fori_loop(0, lax.axis_index("wg") + 4, step, 0)

    first, second = _one_slot(body, warpgroups=2)
    assert any(chain.whole_copies or chain.exposed for chain in first), first
    assert not any(chain.whole_copies or chain.exposed or chain.copies for chain in second), second
    assert _one_slot(body, warpgroups=2, alike=((0, 1),)) == (first, first)


def test_a_one_slot_block_its_consumers_copy_in_shares_waits_out_each_share_whole():
    """Two consumers copying a one-slot block in shares (`gathered.BlockCopies`) and waiting alone
    (`gathered.WaitGroup(0)`), as an A100's walk does, each wait out their share whole.
    The first stands for both when they count alike. Classes partitioning no places are refused."""
    from dew.nn.kernels.templates import gathered, swizzling

    block = jax.ShapeDtypeStruct((64, 64), jnp.bfloat16)
    staged = plgpu.SMEM(block.shape, block.dtype, transforms=swizzling.swizzle_transforms(block.dtype, 128))

    def shared(o_ref, slot):
        rows = pl.ds(pl.multiple_of(lax.axis_index("wg") * 32, 32), 32)
        gathered.BlockCopies(128).copied(o_ref.at[rows], slot.at[rows])
        plgpu.inline_mgpu()(gathered.WaitGroup(0))()

    def alone(o_ref, slot):
        plgpu.copy_gmem_to_smem(o_ref, slot, None)
        plgpu.wait_gmem_to_smem(0)

    each = _kernel_counted(shared, staged, warpgroups=2, out_type=block)
    share = Chain(whole_copies=1, whole_copy_bytes=4096)
    assert tuple(role.fixed.chains for role in each.roles) == ((share,),) * 2
    assert _kernel_counted(shared, staged, warpgroups=2, out_type=block, alike=((0, 1),)) == each
    with pytest.raises(ValueError):
        _kernel_counted(shared, staged, warpgroups=2, out_type=block, alike=((0,),))
    assert _waits(alone, staged, out_type=block) == ((Chain(whole_copies=1, whole_copy_bytes=8192),),)


@pytest.mark.parametrize(("part", "overlapped"),
                         [("NVIDIA GH200 480GB", False), ("NVIDIA A100-SXM4-40GB", True)])
def test_a_serial_launchs_programs_overlap_their_turns_only_on_a_die_that_measured_it(part, overlapped):
    """A serial launch prices two resident programs below twice one only on a die that measured their overlap
    (`Clocked.copy`, an A100's): a Hopper's WGMMA forward at two programs priced at half its floor,
    unmeasured."""
    from dew._rime import facts as cost

    target = generation.gpu_target(part)
    programs = 2 * target.multiprocessors
    work = Work(flops=programs * 4e9, operations=programs * 8e7)
    one, two = (cost.launch_seconds(work, programs, target, resident=resident, serial=cost.Serial())
                for resident in (1, 2))
    assert (two < one, two == one) == (overlapped, not overlapped)


def test_a_launch_its_multiprocessors_take_unevenly_streams_at_its_busiest_ones_share_of_the_device():
    """A B200's memory-bound launch of 192 programs, two on some of its 148 multiprocessors and one on the
    rest: its busiest multiprocessor streams its two programs' bytes at its share of the device's rate, a
    half again past the whole launch's bytes at the device's rate, where 296 programs, two on every one, take
    the device's (a decode step at 3 slices, 192 programs, ran 200 us where 4, 256, ran 164, priced alike at
    the device bound)."""
    target = generation.gpu_target("NVIDIA B200")
    traffic = Work(device_bytes=1e9)
    whole = cost.seconds(traffic, target)
    uneven, even = (cost.launch_seconds(traffic, programs, target) for programs in (192, 296))
    assert uneven > 1.5 * whole and whole <= even < 1.05 * whole, (uneven, even, whole)


def test_an_h100_launchs_device_traffic_and_its_reductions_into_l2_take_their_sum():
    """A launch's device traffic and its TMA reductions into tiles L2 holds share L2's slices: an H100 doing
    both from every multiprocessor took near the sum of either's time alone, where a launch priced the
    longer (a gated delta query/key gradient's 0.40 GB of adds beside its 0.42 GB of device traffic at half
    the time it ran)."""
    target = generation.gpu_target("NVIDIA H100 80GB HBM3")
    traffic, reduced = Work(device_bytes=4e8), Work(bulk_reductions=4e8)
    alone = cost.seconds(traffic, target), cost.seconds(reduced, target)
    assert cost.seconds(traffic + reduced, target) == alone[0] + alone[1], alone


@pytest.mark.parametrize("part", ["NVIDIA H100 80GB HBM3", "NVIDIA B200"])
def test_a_one_warpgroup_program_waits_out_its_path_after_its_own_issue(part):
    """A program of one warpgroup, no more warps than its multiprocessor's schedulers, has no warp of its own
    to issue while its dependent path waits: each wave its own issue and then its path (an H100's gated delta
    solve, 241 us measured where the longer of them priced 157), where a program of two warpgroups hides the
    path behind its other warps' issue; a B200's alike, whose walks priced no latency, its solve's issuer
    ranked by throughput where mma.sync's ran it in a third of tcgen05's time."""
    target = generation.gpu_target(part)
    programs = 2 * target.multiprocessors
    own = Work(operations=4e7, span=200)
    walked = cost.path(own, target)
    issue = cost.latency_bound(own, cost.core_rates(target), target, held=4)
    launch = Work(operations=programs * own.operations, span=own.span)
    lone, wide = (cost.launch_seconds(launch, programs, target, resident=2, warps=warps) for warps in (4, 8))
    assert 0 < walked < issue, (walked, issue)
    assert lone >= issue + walked > wide, (lone, issue, walked, wide)


def test_a_b300s_walk_prices_its_dependent_path_as_a_b200s_does():
    """A B300's walk waits out its dependent steps and its waited copies as a B200's does, its
    multiprocessors Blackwell's alike: unstated, every walk's path on it priced nothing (a gated delta
    solve's issuer ranked by its throughput alone)."""
    walk = Work(span=200, chains=(Chain(whole_copies=4, whole_copy_bytes=4 * 32768),))
    assert cost.path(walk, generation.gpu_target("NVIDIA B300")) > 0


def test_an_a100s_resident_programs_hide_a_sixth_of_each_others_issue_intervals():
    """Two programs on an A100 multiprocessor hide part of each other's issue intervals at their calibrated
    share (`Multiprocessor.resident_issue_share`): less than twice one, where none was hidden, and more than
    an H100's, which, unmeasured, hide them whole."""
    from dew._rime import facts as cost

    def held_over_alone(part: str) -> float:
        target = generation.gpu_target(part)
        programs = 2 * target.multiprocessors
        work = Work(operations=programs * 4e8)
        alone, two = (cost.launch_seconds(work, programs, target, resident=resident, warps=4)
                      for resident in (1, 2))
        return two / alone

    a100, h100 = held_over_alone("NVIDIA A100-SXM4-40GB"), held_over_alone("NVIDIA H100 80GB HBM3")
    # Two held programs hide part of each other's intervals on an A100, all of them on an H100.
    assert h100 < a100 < 1, (a100, h100)


def _read_twice(product, z):
    """`product + z` times `product`: one multiply's output read by an add and by a multiply."""
    return (product + z) * product


def test_an_attention_forwards_walk_issues_its_row_reductions_butterflies():
    """The attention forward's walk, for an H100 at 64 x 128 with two consumers and an A100 at 64 x 64,
    issues 12 shuffles a thread a step as their SASS does: three row reductions, two rows a thread, two rounds
    each, the scaled kernel's repeated max and sum merged as the lowering's CSE does (the rescue of a call
    stating the accurate form in the folded one, `attention_mosaic.rescues`)."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention as template, attention_mosaic, attention_route

    spans = template.spans(2048, 2048, 1)
    for gen, tiles in (("sm90", attention_mosaic.Tiles(64, 128, 2, 2, family="wgmma")),
                       ("sm80", attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync"))):
        operand = jax.ShapeDtypeStruct((1, 2048, 8, 64), jnp.bfloat16)

        def forward(q, k, v, tiles=tiles):
            with tuning.pinned({attention_mosaic.MosaicForward: tiles}):
                return attention_route.attend(q, k, v, spans, natural=False, accurate=True)

        with generation.assumed(gen):
            traced = jax.make_jaxpr(forward)(operand, operand, operand)
            (scaled,) = [equation for equation in programs.equations(traced.jaxpr)
                         if equation.primitive in programs.NATIVE_KERNELS
                         and str(equation.params.get("name", "")).startswith("attention_forward_scaled")]
            mesh = scaled.params.get("mesh")
            forms = emission.forms_of(scaled.params["compiler_params"])
            counted = (emission.emitted(emission._body(scaled), mesh.num_threads or 1, mesh.thread_name,
                                        forms=forms) if mesh is not None
                       else emission.emitted(emission._body(scaled), 1, None, forms=forms))
        assert counted.roles[0].step(lambda work: work.shuffles) == 12 * 128, gen


@pytest.mark.parametrize(("platform", "operations"), [("sm90", 0), ("cpu", 128), ("v5e", 256)])
def test_a_platform_choice_counts_the_branch_its_target_runs(platform, operations):
    """`lax.platform_dependent` counts the branch the priced platform takes."""
    def chosen(row):
        return lax.platform_dependent(row, cuda=lambda row: row, cpu=lambda row: row * 2.0,
                                      default=lambda row: row * 2.0 + 1.0)

    with generation.assumed(platform):
        fixed = _emitted(chosen, _ROW).roles[0].fixed
    assert fixed.operations == operations, fixed


@pytest.mark.parametrize(("body", "fused"), [
    (lambda x, y, z: x * y + z, 128), (lambda x, y, z: jnp.maximum(x * y, z), 0),
    (lambda x, y, z: _read_twice(x * y, z), 0), (lambda x, y, z: lax.add(lax.mul(x[0, 0], y[0, 0]), z), 0),
    (lambda x, y, z: (x * y + z) * (x * y), 128)],
    ids=["multiply-add", "maximum", "product-read-twice", "scalar-product-into-a-row", "product-repeated"])
def test_an_fp32_multiply_whose_one_use_is_an_add_counts_as_one_fused_instruction(body, fused):
    """Only a multiply whose sole use is a matching add counts as an FFMA. A repeated use
    keeps the multiply. Computing the product twice allows the first one to fuse."""
    row = jax.ShapeDtypeStruct((1, 128), jnp.float32)
    role = _emitted(body, row, row, row).roles[0]
    assert role.fixed.fused_multiply_adds == fused, role.fixed


def test_a_launch_can_hold_as_many_programs_as_its_registers_blocks_and_threads_allow():
    """A launch compiled for one program a multiprocessor can hold as many as its registers, blocks and
    threads allow at the most registers its compile lets a thread take (`emission.held_of`), so a plan's two
    programs price at two for the first and one for the second (`emission.resident_at`, row 14308: an H100's
    d64 forward planned at two compiled to one)."""
    def doubled(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2.0

    def launched(warpgroups: int):
        threads = {} if warpgroups == 1 else {"num_threads": warpgroups, "thread_name": "wg"}
        launch = plgpu.kernel(doubled, out_type=_ROW, grid=(4,), grid_names=("p",),
                              compiler_params=mosaic.compiler_params(), **threads)
        return _costed_kernel(launch, _ROW)

    one, three = launched(1), launched(3)
    a100, h100 = generation.gpu_target("sm80"), generation.gpu_target("sm90")
    assert (emission.held_of(one, a100), emission.resident_at(one, 2, a100)) == (2, 2)
    assert (emission.held_of(three, h100), emission.resident_at(three, 2, h100)) == (1, 1)


def test_a_triton_launch_issues_over_its_warps_and_is_held_by_them():
    """A Pallas Triton program issues over its warps (`emission.triton_warps`): one warp's chain prices
    slower than eight's, whose intervals hide each other, and fewer eight-warp programs fit a multiprocessor,
    on an H100 (row 15429: counted as no backend's, its warps were none). At its register peak
    (`emission.live_points`) it holds its row, twice the registers at twice the row (`liveness.Held.at`)."""
    from jax.experimental.pallas import triton as pltriton

    row = jax.ShapeDtypeStruct((1024,), jnp.float32)

    def chained(x_ref, o_ref):
        x = x_ref[...]
        for _ in range(64):
            x = x * x + 1.0
        o_ref[...] = x

    def launched(warps: int):
        return pl.pallas_call(chained, out_shape=row, grid=(1,),
                              compiler_params=pltriton.CompilerParams(num_warps=warps))

    def priced(kernel) -> tuple[float, int]:
        work, held = emission.work_of(kernel), emission.held_of(kernel, target)
        assert work is not None and held is not None, (work, held)
        warps = emission.launched_of(kernel).warps
        return cost.launch_seconds(work, 1, target, resident=held, warps=warps), held

    with generation.assumed("sm90"):
        target = generation.gpu_target()
        single = launched(1)
        kernel, other = _costed_kernel(single, row), _costed_kernel(launched(8), row)
        (one, held_one), (eight, held_eight) = priced(kernel), priced(other)
        plain = jax.make_jaxpr(single)(row).jaxpr
        assert emission.launched_kernels(plain) is None
        [points] = emission.live_points(kernel)
    assert one > eight, (one, eight)
    assert held_eight < held_one, (held_one, held_eight)
    peak = max(points, key=lambda point: point.words)
    assert peak.words == max(emission.launched_of(kernel).live), peak
    rows = [each for each in peak.held if each.aval.shape == row.shape and each.aval.dtype == row.dtype]
    assert rows and all(each.at((2 * row.shape[0],)) == 2 * each.words for each in rows), peak


def test_a_barriered_tiles_atomic_add_counts_as_the_tiles_own():
    """An optimization barrier preserves the tile layout and the price of its atomic add."""
    tile = jax.ShapeDtypeStruct((64, 64), jnp.float32)

    def work(barriered: bool):
        def body(x_ref, o_ref):
            value = x_ref[...]
            plgpu.atomic_add(o_ref, lax.optimization_barrier(value) if barriered else value)

        launch = plgpu.kernel(body, out_type=tile, compiler_params=plgpu.CompilerParams())
        return emission.work_of(_costed_kernel(launch, tile))

    barriered, plain = work(barriered=True), work(barriered=False)
    reductions = ("global_reductions", "partial_reductions", "whole_reductions", "pair_reductions",
                  "quad_reductions")
    assert [getattr(barriered, name) for name in reductions] == [getattr(plain, name) for name in reductions]
    assert any(getattr(plain, name) for name in reductions)


def test_a_static_masks_work_counts_each_value_a_thread_holds_once():
    """A doubling solve's static masks (`recurrence_algebra.doubled_level`'s, of a tile's row and column
    indices) count as the compile issues them, each value a thread holds once (`_Counting.distinct`,
    `provenance.thread_extents`): in an mma.sync accumulator's `[64, 64]` a thread holds two rows of sixteen
    columns, so a row index's shift is two values a thread, a column index's sixteen and their comparison
    its 32 elements, 6400 of the warpgroup's integer operations where its elements were 12,288 (an sm90 GDN
    solve's doubling masks: 1600 integer operations a thread by its elements, about 280 in its SASS)."""
    from dew.nn.kernels import recurrence_algebra

    tile = jax.ShapeDtypeStruct((64, 64), jnp.float32)

    def integers(masked: bool) -> float:
        def body(x_ref, o_ref):
            x = plgpu.layout_cast(x_ref[...], plgpu.Layout.WGMMA)
            rows, cols = recurrence_algebra.tile_indices(x.shape)
            o_ref[...] = jnp.where((rows >> 1) == (cols >> 1), x, 0.0) if masked else x

        launch = plgpu.kernel(body, out_type=tile, compiler_params=plgpu.CompilerParams())
        return emission.work_of(_costed_kernel(launch, tile)).integer_operations

    assert integers(masked=True) - integers(masked=False) == (2 + 16 + 32) * 128


def _thread_hash(i, rounds: int = 6):
    """Integer arithmetic of a thread's index alone (`emission._static`): `rounds` of a hash's multiply-xor,
    each round's two operations reading the round before's value."""
    for k in range(rounds):
        i = ((i * jnp.int32(0x45D9F3B + k)) ^ (i >> 7)) & jnp.int32(0x7FFFFFFF)
    return (i & jnp.int32(0xFF)).astype(jnp.float32)


@pytest.mark.parametrize("rounds", [6, 40])
@pytest.mark.parametrize("nesting", ["inline", "nested"])
def test_a_helpers_static_work_counts_once_for_each_value_it_computes(nesting, rounds):
    """A helper's static work counts as the compile computes it: twice on one index once (CSE, row 15676), in
    a loop's every trip once (hoisted), on two indices twice, inline or nested; at 40 rounds as at 6, its
    numbering keyed shallow."""
    hashed = functools.partial(_thread_hash, rounds=rounds)
    helper = nested(hashed) if nesting == "nested" else hashed

    def counted(arm: str) -> float:
        def body(x_ref, y_ref, o_ref):
            i = lax.broadcasted_iota(jnp.int32, (128,), 0)
            x, y = x_ref[...], y_ref[...]
            if arm == "one":
                o_ref[...] = x + helper(i)
            elif arm == "equal":
                o_ref[...] = x + helper(i) + y + helper(i)
            elif arm == "distinct":
                o_ref[...] = x + helper(i) + y + helper(i ^ jnp.int32(5))
            else:
                o_ref[...] = lax.fori_loop(0, 16, lambda _, acc: acc + x + helper(i) + y + helper(i),
                                           jnp.zeros_like(x))

        return _integer_cost(body, _ROW, _ROW)

    one = counted("one")
    assert counted("equal") == counted("looped") == one < counted("distinct"), (nesting, one)


def _integer_cost(body, *args):
    launch = plgpu.kernel(body, out_type=_ROW, compiler_params=plgpu.CompilerParams())
    return emission.work_of(_costed_kernel(launch, *args)).integer_operations


def _low_and_high(x):
    """A word's low byte and high bits: two fields from one read, each a mask or a shift of its bits."""
    bits = lax.bitcast_convert_type(x, jnp.uint32)
    return bits & jnp.uint32(0xFF), bits >> jnp.uint32(8)


@pytest.mark.parametrize("nesting", ["inline", "nested"])
def test_a_helpers_folded_and_unread_work_counts_none(nesting):
    """What the compile drops of a helper counts none, inline or nested: work on a literal alone, which it
    folds (row 15676), and a field its caller never reads."""
    helper = nested(_thread_hash) if nesting == "nested" else _thread_hash
    fields = nested(_low_and_high) if nesting == "nested" else _low_and_high

    def counted(arm: str) -> float:
        def body(x_ref, o_ref):
            x = x_ref[...]
            if arm == "literal":
                o_ref[...] = x + helper(jnp.int32(3))
            else:
                # One caller discards the high field. The next invocation of the same body needs both.
                low = (fields(x)[0] if arm.startswith("called") else
                       lax.bitcast_convert_type(x, jnp.uint32) & jnp.uint32(0xFF))
                y = x + low.astype(jnp.float32)
                if arm.endswith("twice"):
                    a, b = (fields if arm.startswith("called") else _low_and_high)(y)
                    y = y + (a ^ b).astype(jnp.float32)
                o_ref[...] = y

        return _integer_cost(body, _ROW)

    assert counted("literal") == 0, nesting
    once = counted("direct")
    assert counted("called") == once > 0, nesting
    assert counted("called twice") == counted("direct twice") > once, nesting


@pytest.mark.parametrize(("staging", "tiled"), [(64, False), (128, False), (64, True)],
                         ids=["chunked", "whole", "tiled"])
def test_an_sm80_accumulators_adds_through_shared_memory_request_half_the_sectors(staging, tiled):
    """An sm80 accumulator's atomic adds through a shared staging (`mosaic_sm80.CpAsync.added`), by column
    chunks or 8 x 8 tiles, request half the 32-byte sectors its fragments' own adds do, each filled whole
    (`Work.partial_reductions`), and compile for an A100."""
    fragments, staged = (_sm80_added_work(choice, staging, tiled) for choice in (False, True))
    assert fragments.global_reductions == fragments.partial_reductions == 2 * staged.global_reductions > 0, (
        fragments, staged)
    assert staged.partial_reductions == fragments.whole_reductions == 0, (fragments, staged)
    assert staged.whole_reductions == staged.global_reductions, staged
    lowered_for(_sm80_added(staged=True, staging=staging, tiled=tiled), (), "sm80").compile()


def test_an_sm80_conditionals_adds_price_as_its_costlier_arm():
    """An undecided conditional between staged and fragment adds prices as its costlier arm (`cost.most`), not
    one arm's whole requests beside the other's half-filled ones."""
    a100 = cost.rates(generation.gpu_target("sm80"), device=False)
    seconds = [cost.units(_sm80_added_work(choice, 64, tiled=False), a100)[0].reductions
               for choice in (False, True, None)]
    assert seconds[2] == max(seconds[:2]) > 0, seconds


def _sm80_added(staged: bool | None, staging: int, tiled: bool):
    """An sm80 accumulator (64 x 128 fp32) added into global memory through a staging `staging` columns wide
    (in `ADDED_TILE`s where `tiled`) where `staged`, else from its fragments; None, a conditional between the
    two on a float predicate."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=4)
    shape = (64, 128)
    kind = plgpu.SMEM((shape[0], staging), jnp.float32, transforms=(
        plgpu.TilingTransform(mosaic_sm80.ADDED_TILE),) if tiled else ())

    def body(o_ref):
        def adds(smem):
            value = plgpu.layout_cast(jnp.zeros(shape, jnp.float32), family.layout)
            through = functools.partial(family.added, value, o_ref, interpret=False)
            if staged is None:
                lax.cond(lax.axis_index("p").astype(jnp.float32) > 0.5, lambda: through(smem=smem),
                         lambda: through(smem=None))
            else:
                through(smem=smem if staged else None)

        # Allocated as a family's body allocates it, its staging noted (`swizzling.staging_of`).
        swizzling.run_scoped(adds, kind)

    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(shape, jnp.float32), grid=(2,), grid_names=("p",),
                        compiler_params=plgpu.CompilerParams())


def _sm80_added_work(staged: bool | None, staging: int, tiled: bool) -> Work:
    """`_sm80_added`'s kernel's count, as an A100 lowers its adds: scalar adds a lane (global f32 adds take
    vectors from sm90)."""
    with generation.assumed("sm80"):
        return emission.work_of(_costed_kernel(_sm80_added(staged, staging, tiled)))


def test_a_correctly_rounded_divisions_stated_price_is_its_software_forms_count():
    """Compare every target and form to the traced division, including widening and broadcast on
    CUDA and TPU (row 12886). Each operand pair needs only one trace per target."""
    spec = jax.ShapeDtypeStruct
    row = spec((8,), np.float32)
    wide = spec((4, 8), np.float32)
    scalar = spec((), np.float32)
    rows = [row, spec((8,), jnp.bfloat16), spec((8,), np.float16)]
    pairs = [(a, b) for a in rows for b in rows]
    pairs.extend([(row, scalar), (scalar, row), (wide, spec((1, 8), np.float32)),
                  (rows[1], scalar), (wide, spec((1, 8), np.float16))])
    gpu = targets.TARGETS["sm90"]

    def price(target, inputs, forms):
        result = spec(np.broadcast_shapes(*(arg.shape for arg in inputs)), np.float32)
        return operation_work.operation_work(correctly_rounded_divide_p, inputs, [result], {}, target,
                                              forms=forms)

    for target in targets.TARGETS.values():
        with generation.assumed(target):
            for inputs in pairs if target is gpu or target is targets.TARGETS["v5e"] else [(row, row)]:
                body = jax.make_jaxpr(division.software_divide)(*inputs).jaxpr
                for forms in (None, *operation_work.KERNEL_FORMS.values()):
                    counted = emission.emitted(body, 1, None, forms=forms).roles[0]
                    expected = counted.fixed + sum(counted.walks, Work())
                    assert price(target, inputs, forms) == expected, (target.generation, inputs)
    with pytest.raises(ValueError):
        price(gpu, (row, row), {lax.exp_p: Work(exponentials=1)})
    with pytest.raises(ValueError):
        price(gpu, (spec((8,), np.int32), row), None)


KEPT_COUNTS = """
import json, sys
import jax, jax.numpy as jnp
from dew.nn import programs
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation, tuning, verdict_store
from dew.nn.kernels.templates import attention_mosaic, emission
from dew.nn.kernels.templates.hooks import Hook
from dew.nn.numerics import Numerics

counting, counted = emission._launched, []
def launched(*arguments):
    counted.append(arguments[0].params.get("name"))
    return counting(*arguments)
emission._launched = launched

def forward(q, k, v, hook=None):
    tiles = attention_mosaic.Tiles(64, 128, 2, 2, family="wgmma")
    with tuning.pinned({attention_mosaic.MosaicForward: tiles}):
        return scaled_dot_product_attention(q, k, v, implementation="template", output_hook=hook)

operand = jax.ShapeDtypeStruct((1, 1536, 4, 64), jnp.bfloat16)
with (verdict_store.verdicts_kept_in(sys.argv[1]), generation.assumed("sm90"),
      generation.run_precision(Numerics(forms="accurate"))):
    def variants(q, k, v):
        return forward(q, k, v), forward(q, k, v, Hook(lambda tile: tile * 0.25))
    traced = jax.make_jaxpr(variants)(operand, operand, operand)
estimates = sorted((equation.params["name"], str(equation.params.get("cost_estimate")))
                   for equation in programs.equations(traced.jaxpr)
                   if equation.primitive in programs.NATIVE_KERNELS)
kept = {"counted": list(counted), "estimates": estimates}

import tempfile
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu_triton
from dew._rime.facts import Stated

row = jax.ShapeDtypeStruct((128,), jnp.float32)
def doubled(x_ref, o_ref):
    o_ref[...] = x_ref[...] * 2.0
def only(launch):
    (found,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(row).jaxpr)
                if equation.primitive in programs.NATIVE_KERNELS]
    return emission._counted_once(found, Stated(steps=0, bytes_accessed=0))
with (tempfile.TemporaryDirectory() as apart, verdict_store.verdicts_kept_in(apart),
      generation.assumed("sm90")):
    warps = [only(pl.pallas_call(doubled, out_shape=row, grid=(1,), name="warped",
                                 compiler_params=plgpu_triton.CompilerParams(num_warps=warps))).warps
             for warps in (1, 8)]
print(json.dumps({**kept, "warps": warps}))
"""
"""Counted in a fresh process over a tuning store held in the directory argv[1]: an H100's attention forward
traced in the accurate forms (its walk and the scaled op rescuing it, `attention_mosaic.rescues`), the kernels
it counted (`emission._launched`, by name) and the estimates its kernels carry; then one
Pallas Triton body of one name at one warp and at eight, the warps each count issues over (`warps`)."""


def test_a_launchs_count_is_kept_for_the_next_start_by_its_kernels_identity(tmp_path):
    """An H100 attention forward's counts are kept in the tuning store by each kernel's identity
    (`launch_names.kernel_identity`), so a next start reads them, counting none (row 15557); a Triton launch's
    warps keep two counts of one name and body apart."""
    from process_support import fresh

    first, second = fresh(KEPT_COUNTS, str(tmp_path)), fresh(KEPT_COUNTS, str(tmp_path))
    assert len(set(first["counted"])) >= 2 and len(first["estimates"]) >= 2, first
    assert (second["counted"], second["estimates"]) == ([], first["estimates"]), second
    assert first["warps"] == second["warps"] == [1, 8], (first, second)


def test_a_launch_stating_its_producers_streamed_steps_reads_and_issues_its_stream_that_often():
    """A role-placed walk's producer streams the steps its launch states (`Stated.streamed`), however many of
    its warpgroups walk them (an issuer walking beside two consumers read a third of the stream its consumers
    read), in its device reads and its issued work alike; unstated, a walking consumer's share of its steps,
    as consumers sharing one ring each read every step it loads."""
    stream, step = Work(device_reads=(4096.0,), control=8.0), Work(flops=1.0)
    counted = emitted.Emitted((emitted.Role(Work(), (), streamed=stream),
                               *(emitted.Role(Work(), (step,)) for _ in range(3))))
    for stated, streams in ((Stated(steps=24), 8), (Stated(steps=24, streamed=12), 12)):
        read, issued = counted.read(0, stated, 2), counted.issued(operator.attrgetter("control"), stated, 2)
        assert (read, issued) == (4096 * streams, 8 * streams), stated
