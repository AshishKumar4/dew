"""A launch's work counted from its kernel's emission (`templates.emission`, row 5895): a step of its walk
counted from its body, as each warpgroup runs it."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from kernel_compile import lowered_for
from reference_error import ahead_arm

from dew.nn import division, programs
from dew.nn.division_primitive import correctly_rounded_divide_p
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import cost, emission, emitted, mosaic, mosaic_sm80, operation_work, swizzling
from dew.nn.kernels.templates.cost import Chain, Stated, Work
from dew.nn.nested import nested

_ROW = jax.ShapeDtypeStruct((128,), jnp.float32)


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
    (`emission._typed_alike`)."""
    index = jax.ShapeDtypeStruct((), jnp.int32)
    stated = any(equation.params.get("out_dtype") is not None
                 for equation in programs.equations(jax.make_jaxpr(predicate)(index).jaxpr))
    return plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Lane if stated
                                else plgpu.LoweringSemantics.Warpgroup)


def _kernel(body, predicate):
    """`body` as a kernel of two warpgroups along `wg`, lowered as one holding `predicate` is
    (`_semantics`)."""
    return plgpu.kernel(body, out_type=_ROW, num_threads=2, thread_name="wg",
                        scratch_types=[plgpu.SMEM((128,), jnp.float32)],
                        compiler_params=_semantics(predicate))


@pytest.mark.parametrize("operation", [jnp.exp, jnp.log, jnp.tanh, jax.nn.sigmoid], ids=lambda f: f.__name__)
def test_a_kernel_counts_a_special_function_in_the_form_its_approx_math_lowers_it_to(operation):
    """A kernel's special function counts as its compile lowers it: the hardware's approximate form where
    the kernel asks `approx_math` (an exp one MUFU beside its scaling multiply), and the accurate form
    elsewhere, every GEMM launch's (an exp the MUFU beside seven fp32 instructions, a saturating convert and
    a shift; a log a polynomial with no MUFU; row 10824, sm90 and sm100 alike). The accurate form issues
    more fp32 work an element than the approximate one."""
    def work(*, approx: bool):
        def body(row, out, staged):
            staged[...] = operation(row[...])
            out[...] = staged[...]

        launch = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                              scratch_types=[plgpu.SMEM((128,), jnp.float32)],
                              compiler_params=plgpu.CompilerParams(approx_math=approx))
        traced = jax.make_jaxpr(launch)(_ROW).jaxpr
        (kernel,) = [equation for equation in programs.equations(traced)
                     if equation.primitive.name in ("mpmd_map", "pallas_call")]
        return emission.launch_work(kernel, Stated(steps=0, bytes_accessed=0))

    approximate, accurate = work(approx=True), work(approx=False)
    assert accurate.operations > approximate.operations, (accurate, approximate)
    assert approximate.unpriced_operations == accurate.unpriced_operations == 0, (accurate, approximate)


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
    # XLA's saturating fold would give: unknown, both branches at every warpgroup (base review bb25f261d F1).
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
    # A clamp of a product stated unsigned of signed operands, between unsigned bounds: its product unknown,
    # both branches (Lane's own typing takes the upper bound at both warpgroups, base review 117cc9088 F1).
    (lambda wg: lax.clamp((wg - 5).astype(jnp.uint32),
                          lax.mul_p.bind(wg - 2, jnp.int32(1), out_dtype=jnp.dtype(jnp.uint32)),
                          (wg - 4).astype(jnp.uint32)) == (wg - 4).astype(jnp.uint32),
     [128, 128]),
    # A weak literal beside an int16 operand: Lane materializes it at int16, XLA's fold at int32. Unknown,
    # both branches (base review 7e470364e F1).
    (lambda wg: lax.mul_p.bind(256, (wg + 256).astype(jnp.int16), out_dtype=jnp.dtype(jnp.int16))
     == jnp.int16(0), [128, 128]),
    # A select of a known arm and a product stated unsigned of signed operands: the product unknown, so the
    # select is too, and both warpgroups take the exponential, as Lane's does (base review 7e470364e F2).
    (lambda wg: lax.select_n(wg != 0, jnp.uint32(3),
                             lax.mul_p.bind(wg - 1, jnp.int32(1), out_dtype=jnp.dtype(jnp.uint32)))
     >= jnp.uint32(2), [128, 128]),
    # Products stated boolean of integer operands are integers to Lane (2 and 3 times wg + 1, never equal),
    # not booleans: unknown, both branches, as the GPU's inequality takes it (base review 7e470364e F3).
    (lambda wg: lax.ne(lax.mul_p.bind(wg + 1, jnp.int32(2), out_dtype=jnp.dtype(jnp.bool_)),
                       lax.mul_p.bind(wg + 1, jnp.int32(3), out_dtype=jnp.dtype(jnp.bool_))), [128, 128]),
]
"""Integer and boolean predicates on a warpgroup's index, each with the exponentials each of two warpgroups'
programs prices where its row is exponentiated as it holds (`emission.emitted`)."""


SCALAR_IDS = ["truncated-quotient", "negative-divisor", "remainder-sign", "int8-wrap", "logical-shift",
        "shift-past-width", "arithmetic-shift-past-width", "int4-shift", "float-unknown",
        "quotient-by-zero-unknown",
        "remainder-by-zero-unknown", "unsigned-quotient-by-zero-unknown",
        "least-quotient-by-minus-one-unknown", "least-remainder-by-minus-one-unknown",
        "min-at-another-signedness", "max-at-its-own-dtype", "max-converted-narrower",
        "clamp-of-a-signed-product", "weak-literal-product", "select-of-a-stated-product",
        "stated-boolean-products"]

UNDEFINED = frozenset({"shift-past-width", "arithmetic-shift-past-width", "quotient-by-zero-unknown",
                       "remainder-by-zero-unknown", "unsigned-quotient-by-zero-unknown",
                       "least-quotient-by-minus-one-unknown", "least-remainder-by-minus-one-unknown"})
"""The `SCALAR_IDS` whose predicate LLVM leaves undefined (a shift past its width, a quotient by zero or of
the least integer by -1): lowered and folded alone, run in no kernel beside others, whose stores they would
leave undefined too."""


@pytest.mark.parametrize("predicate, exponentials", SCALAR_PREDICATES, ids=SCALAR_IDS)
def test_scalar_arithmetic_on_the_warpgroup_folds_as_the_program_computes_it(predicate, exponentials):
    """A conditional on integer arithmetic over the warpgroup's index (a quotient by either sign, a
    remainder, a narrower integer's wrap, shifts within the width) counts the branch each warpgroup's program
    takes, folded as `lax` computes it at its own dtype, where Python's arithmetic floored
    an integer quotient (base review 951e3f9e7 F3); a float predicate, which no warpgroup's index arithmetic
    is, counts both branches at every warpgroup, never one dropped: the fold computes integers and booleans
    alone, where IEEE semantics' edges (subnormals, signed zeros, float64, a complex value) were where its
    defects lived (base reviews 127d2d95c to edd99fc1d)."""
    def walk(row):
        wg = lax.axis_index("wg").astype(jnp.int32)
        return lax.cond(predicate(wg), jnp.exp, lambda row: row, row)

    def body(x_ref, o_ref, row):
        row[...] = walk(row[...])

    lowered_for(_kernel(body, predicate), (_ROW,), "sm90")
    assert [role.fixed.exponentials for role in _emitted(walk, _ROW).roles] == exponentials


def _known(predicate) -> list[bool | None]:
    """Each of two warpgroups' predicate as the fold knows it (`emission.emitted`): true where only its
    branch is priced, false where only the other's is, None where both are (an unknown predicate)."""
    def priced(*, taken: bool) -> list[bool]:
        def walk(row):
            wg = lax.axis_index("wg").astype(jnp.int32)
            exponentiated = (jnp.exp, lambda value: value) if taken else (lambda value: value, jnp.exp)
            return lax.cond(predicate(wg), *exponentiated, row)

        return [role.fixed.exponentials > 0 for role in _emitted(walk, _ROW).roles]

    return [None if held and other else held
            for held, other in zip(priced(taken=True), priced(taken=False), strict=True)]


@pytest.mark.gpu(reason="runs each predicate on the warpgroups of this GPU")
@pytest.mark.generations("sm90", "sm100")
@pytest.mark.parametrize("semantics", [plgpu.LoweringSemantics.Lane, plgpu.LoweringSemantics.Warpgroup],
                         ids=["lane", "warpgroup"])
def test_a_folds_known_predicates_are_those_each_warpgroup_computes(semantics):
    """Each predicate the fold knows at a warpgroup (`_known`: its branch alone priced, or the other's alone)
    is the one that warpgroup computes on this GPU, every predicate a semantics lowers (`_semantics`) in one
    kernel, each warpgroup writing each predicate to its own part of the predicate's row of the output:
    the fold priced against the GPU, not against expectations stated by hand (base review 117cc9088 F4, row
    8799). An unknown predicate, both branches priced, holds whatever the GPU computes; an undefined one
    (`UNDEFINED`) runs in none, its lowering compiled by
    `test_scalar_arithmetic_on_the_warpgroup_folds_as_the_program_computes_it`. Its program compiled in a
    tier's prepare (`ahead_arm`), one a semantics where each predicate compiled one of its own."""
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
    # A product stated unsigned of signed operands is one Mosaic GPU types by rules of its own: unknown, both
    # branches at both warpgroups (Lane keeps its -1 signed, base review 68aa03836 F2).
    (lambda wg: lax.ge(lax.mul_p.bind(wg - 1, jnp.int32(1), out_dtype=jnp.dtype(jnp.uint32)), jnp.uint32(2)),
     256),
    # The second warpgroup's 10 wraps to int4's -6.
    (lambda wg: (wg * 10).astype(jnp.int4) == -6, 128),
    # A float predicate counts both branches at both warpgroups.
    (lambda wg: wg.astype(jnp.float32) == jnp.float32(2.0 ** -140), 256),
], ids=["product-at-another-signedness", "int4-wrap", "float-unknown"])
def test_a_launchs_cost_counts_a_scalar_predicate_as_the_gpu_computes_it(predicate, exponentials):
    """A kernel of two warpgroups exponentiating its row where a predicate on the warpgroup's index holds:
    its launch's cost (`emission.costed`, the estimate XLA and Dew's FLOP count read) states the
    exponentials of the warpgroups an integer predicate holds for, folded as the GPU computes it (a product
    at the output dtype it names, base review f9953e23a F1; int4's wrap, 0f72bd41c F1), and both branches of
    each warpgroup where the predicate is a float's, which the fold computes none of. Each kernel lowered for
    a GPU: a uint64's wrap (edd99fc1d F1) is no cell, as Mosaic GPU lowers no uint64 arithmetic of a
    warpgroup's index (std::bad_cast, Lane's and Warpgroup's alike). Its cost, JAX's in-memory caches
    cleared before it, compiles no program (`Compiles`: no backend compile within its trace; row 8707, the
    fold proved through the launch that consumes it, not its helper alone). Traced uncosted (a launch stating
    no walk: a spans call's), its registers are counted where they are read (`launched_of`,
    `lowered.kernels_live`)."""
    from dew.telemetry.compiles import Compiles

    def body(x_ref, o_ref, row):
        wg = lax.axis_index("wg").astype(jnp.int32)
        row[...] = lax.cond(predicate(wg), jnp.exp, lambda value: value, row[...])

    launch = _kernel(body, predicate)
    lowered_for(launch, (_ROW,), "sm90")
    plain = jax.make_jaxpr(launch)(_ROW)
    [kernel] = [each for each in programs.equations(plain.jaxpr) if each.primitive in programs.NATIVE_KERNELS]
    assert emission.launched_of(kernel).live
    jax.clear_caches()
    with Compiles(None) as compiles:
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=1, bytes_accessed=0)))(_ROW)
    assert [equation.params["cost_estimate"].transcendentals for equation in programs.equations(traced.jaxpr)
            if "cost_estimate" in equation.params] == [exponentials]
    assert compiles.count == 0, compiles.programs


def _waits(body, *scratch, warpgroups: int = 1) -> tuple:
    """The paths a kernel of `body` over `scratch` waits through, each warpgroup's work outside its walks."""
    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=warpgroups, thread_name="wg",
                          scratch_types=list(scratch))
    return tuple(role.fixed.chains for role in emission.emitted(jax.make_jaxpr(kernel)(), warpgroups,
                                                                 "wg").roles)


def _indexed(o_ref, tile):
    del o_ref
    tile[...] = tile[...] + 1.0


def _loaded(o_ref, tile):
    del o_ref
    plgpu.store(tile, plgpu.load(tile) + 1.0)


@pytest.mark.parametrize("body", [_indexed, _loaded], ids=["indexed", "loaded"])
def test_a_kernels_reads_and_writes_of_shared_memory_move_their_bytes_through_it(body):
    """A warpgroup's read of a shared-memory tile into registers and its write of one back (`tile[...]`,
    `plgpu.load` and `plgpu.store`: an mma.sync operand's fragments as ldmatrix reads them, a relay's stores)
    each move the tile's bytes through shared memory (`Work.shared_bytes`), as a copy's do, and issue each
    thread's instructions, its 4 bytes one (`Work.control`). They moved and issued none: an A100 walk of
    narrow tiles, bound by its fragment reads and their issue, priced none of them."""
    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM(_ROW.shape, _ROW.dtype)])
    (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg").roles
    assert (role.fixed.shared_bytes, role.fixed.control) == (2 * 128 * 4, 2 * 128), role.fixed


def test_an_mma_sync_product_issues_its_warps_instructions():
    """An mma.sync product (`plgpu.mma`) of a 64 x 64 bf16 tile by another issues 128 `mma.sync` m16n8k16
    instructions over its warpgroup's warps, each its warp's 32 threads' (`Work.control`): a second product
    on the same operands adds exactly those. Uncounted, an A100 walk issued far fewer instructions than its
    kernels did, a product each."""
    def issued(count: int) -> float:
        def body(o_ref, a, b):
            del o_ref
            left, right, acc = a[...], b[...], jnp.zeros((64, 64), jnp.float32)
            for _ in range(count):
                acc = plgpu.mma(acc, left, right)
            a[...] = acc.astype(a.dtype)

        kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                              scratch_types=[plgpu.SMEM((64, 64), jnp.bfloat16)] * 2)
        with generation.assumed("sm80"):
            (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg").roles
        return role.fixed.control

    assert issued(2) - issued(1) == 64 * 64 * 64 / (16 * 8 * 16) * 32


def test_a_cp_async_wait_prices_the_groups_it_drains_and_a_partial_one_none():
    """A wait for every cp.async group (`plgpu.wait_gmem_to_smem(0)`) waits out its one slot's copy whole,
    its bytes; a wait leaving the newest group in flight (`wait_gmem_to_smem(1)`, a prefetching walk's) prices
    none, never the pending group's landing as waited (the head review of fd38c0da6a9)."""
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


def _one_slot(body, warpgroups: int = 1) -> tuple:
    """The paths each warpgroup of a kernel of `body` waits through outside its walks, as an A100 counts them:
    over a one-slot ring of 16384 floats (its output's size, which a copy refills it from) and two 64 x 64
    operand tiles."""
    copied = jax.ShapeDtypeStruct((16384,), jnp.float32)
    tile = plgpu.SMEM((64, 64), jnp.bfloat16)
    kernel = plgpu.kernel(body, out_type=copied, num_threads=warpgroups, thread_name="wg",
                          scratch_types=[plgpu.SMEM(copied.shape, copied.dtype), tile, tile])
    with generation.assumed("sm80"):
        # Its kernel's own body, counted at each warpgroup's place along its threads' axis.
        (launched,) = [equation for equation in programs.equations(jax.make_jaxpr(kernel)().jaxpr)
                       if equation.primitive in programs.NATIVE_KERNELS]
        return tuple(role.fixed.chains
                     for role in emission.emitted(emission._body(launched), warpgroups, "wg").roles)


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


def test_a_one_slot_copy_waits_out_only_what_it_outlasts_the_work_issued_before_its_wait():
    """A one-slot ring's cp.async copy runs under the products the warpgroup issues past its commit, so its
    wait exposes only what its latency outlasts them by (`Chain.exposed`): an A100's 64 KiB copy past one
    64 x 64 product some of it, past 64 products none; waited at once, its latency whole. Priced whole past
    any work, an A100 walk refilling its one slot under its step's last products paid each copy's latency
    every step, where it waited almost none."""
    ((one,),), ((many,),) = _one_slot(_refilled(1)), _one_slot(_refilled(64))
    assert one.exposed > 0 and not one.whole_copies, one
    assert many == Chain(), many

    def waited(o_ref, slot, a, b):
        del a, b
        plgpu.copy_gmem_to_smem(o_ref, slot, None)
        plgpu.wait_gmem_to_smem(0)

    assert _one_slot(waited) == ((Chain(whole_copies=1, whole_copy_bytes=16384 * 4),),)


def test_a_walk_refilling_its_one_slot_waits_its_own_last_copy_and_not_its_prologues():
    """A walk that waits its one slot's copy atop each trip and refills it under a conditional before the
    trip's products, after a prologue that fills it (a loop of copies alone, as `mosaic_sm80._Walk.prologue`
    fills a ring over traced trips): each trip's wait reads its own loop's last copy, which ran under those
    products, and none of the prologue's, which ran under nothing. Read beside its own, the prologue's fills
    put every trip's wait on a path of copies waited whole: an A100's walk of one stage priced each step a
    copy's latency."""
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
    """Two warpgroups walking alike, the first refilling a one-slot ring at each trip's end and waiting it
    atop the next, the second waiting at the same place and committing none: cp.async groups are a thread's
    own, so the second's wait drains nothing and waits on no copy, where the first waits on its own. Read
    as one kernel's groups, the second waited on the first's copies."""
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


def test_a_one_slot_block_its_consumers_copy_in_shares_waits_out_each_share_whole():
    """A one-slot block two consumers copy in shares by Dew's own swizzled copies (`gathered.BlockCopies`,
    each share its group) and wait on alone before they meet (`gathered.WaitGroup(0)`), as an A100's walk of
    several consumers does: each consumer waits out its share's copy whole, as one consumer's native copy of
    the block waits out the block's (the head review of fd38c0da6a9)."""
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

    def waits(body, warpgroups):
        kernel = plgpu.kernel(body, out_type=block, num_threads=warpgroups, thread_name="wg",
                              scratch_types=[staged])
        return tuple(role.fixed.chains
                     for role in emission.emitted(jax.make_jaxpr(kernel)(), warpgroups, "wg").roles)

    assert waits(shared, 2) == ((Chain(whole_copies=1, whole_copy_bytes=4096),),) * 2
    assert waits(alone, 1) == ((Chain(whole_copies=1, whole_copy_bytes=8192),),)


@pytest.mark.parametrize(("part", "overlapped"),
                         [("NVIDIA GH200 480GB", False), ("NVIDIA A100-SXM4-40GB", True)])
def test_a_serial_launchs_programs_overlap_their_turns_only_on_a_die_that_measured_it(part, overlapped):
    """A serial launch (its products and its issue in turn) prices two programs held on a multiprocessor below
    the same two one at a time only on a die that measured their overlap (`Clocked.copy`, on an A100);
    elsewhere each its turns as before (a Hopper's WGMMA forward at two resident programs priced at half its
    floor, unmeasured)."""
    from dew.nn.kernels.templates import cost

    target = generation.gpu_target(part)
    programs = 2 * target.multiprocessors
    work = Work(flops=programs * 4e9, operations=programs * 8e7)
    one, two = (cost.launch_seconds(work, programs, target, resident=resident, serial=True)
                for resident in (1, 2))
    assert (two < one, two == one) == (overlapped, not overlapped)


def test_an_a100s_resident_programs_hide_a_sixth_of_each_others_issue_intervals():
    """A launch whose issue slots wait out its warps' intervals (one warp a scheduler, `cost.latency_bound`)
    prices two programs held on an A100 multiprocessor at their calibrated hiding: another program's warps
    hide part of a program's intervals (`Multiprocessor.resident_issue_share`), so two held together take
    less than two one at a time, where the parent priced them at no hiding, and more than an H100's, whose
    programs, unmeasured, hide them whole."""
    from dew.nn.kernels.templates import cost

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
    """The attention forward's walk, traced for an H100 at 64 x 128 tiles with two consumers and for an A100
    at 64 x 64 (its scaled kernel, the one each compiles), issues 12 shuffles a thread a step, as their SASS
    does: three distinct row reductions of a product's accumulator (WGMMA's or mma.sync's layout, by
    provenance), two rows a thread, two rounds each, the scaled kernel's repeated max and sum merged as the
    lowering's CSE merges them."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic

    for gen, tiles in (("sm90", attention_mosaic.Tiles(64, 128, 2, 2, family="wgmma")),
                       ("sm80", attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync"))):
        operand = jax.ShapeDtypeStruct((1, 2048, 8, 64), jnp.bfloat16)

        def forward(q, k, v, tiles=tiles):
            with tuning.pinned({attention_mosaic.MosaicForward: tiles}):
                return scaled_dot_product_attention(q, k, v, causal=False, implementation="template")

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
    """A body choosing its work by the platform it lowers for (`lax.platform_dependent`) counts the branch the
    priced platform takes, never the most of the branches: a CUDA GPU's `cuda` branch (none), a CPU's `cpu`
    (one operation an element), a TPU's the default (two) (the reviews of lane/toolkit 2da46a78b and
    28af34cca)."""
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
    """An fp32 multiply whose result an add alone reads is one FFMA with it (ptxas's --fmad, its default):
    the body counts the pair fused (`Work.fused_multiply_adds`), an element each; a maximum of a product, a
    product read twice, or one scalar product added to a row's every element (the review of lane/toolkit
    5cbbe66c586, P1) keeps its multiply an instruction of its own. A product computed twice, once into an add,
    once read alone, is two products, the first fused (the review of lane/toolkit f69e7b74a, P1)."""
    row = jax.ShapeDtypeStruct((1, 128), jnp.float32)
    role = _emitted(body, row, row, row).roles[0]
    assert role.fixed.fused_multiply_adds == fused, role.fixed


def test_a_launch_can_hold_as_many_programs_as_its_registers_blocks_and_threads_allow():
    """A Mosaic GPU launch compiled for one program a multiprocessor (`mosaic.compiler_params`'s default) can
    hold, by its registers, blocks and threads, as many as the target's register file holds at the most
    registers its compile lets a thread take (`emission.held_of`): one warpgroup's 128 threads two on an A100
    even at 255 registers a thread, three warpgroups' 384 one on an H100 (168 registers a thread at most); so
    a plan's two programs a multiprocessor price at two for the first and at one for the second
    (`emission.resident_at`, row 14308: an H100's d64 forward planned at two compiled to one)."""
    from dew.nn.kernels.templates import mosaic as mosaic_templates

    row = jax.ShapeDtypeStruct((128,), jnp.float32)

    def doubled(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2.0

    def launched(warpgroups: int):
        threads = {} if warpgroups == 1 else {"num_threads": warpgroups, "thread_name": "wg"}
        launch = plgpu.kernel(doubled, out_type=row, grid=(4,), grid_names=("p",),
                              compiler_params=mosaic_templates.compiler_params(), **threads)
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(row).jaxpr
        (kernel,) = [equation for equation in programs.equations(traced)
                     if "cost_estimate" in equation.params]
        return kernel

    one, three = launched(1), launched(3)
    a100, h100 = generation.gpu_target("sm80"), generation.gpu_target("sm90")
    assert (emission.held_of(one, a100), emission.resident_at(one, 2, a100)) == (2, 2)
    assert (emission.held_of(three, h100), emission.resident_at(three, 2, h100)) == (1, 1)


def test_a_triton_launch_issues_over_its_warps_and_is_held_by_them():
    """A Pallas Triton program issues its body over its warps (`CompilerParams.num_warps`,
    `emission.triton_warps`): one warp's dependent instructions leave a multiprocessor's schedulers idle
    between them where eight hide each other's intervals, and a multiprocessor holds as many programs as
    its threads leave room for. So one program's chain of work prices slower at one warp than at eight,
    and a multiprocessor holds fewer programs of eight warps than of one, on an H100, whose warps' issue
    interval is measured (the fused norm launches' price against XLA's, row 15429). Counted as no backend's,
    its warps were none and its residency unknown."""
    from jax.experimental.pallas import triton as pltriton

    from dew.nn.kernels.templates import cost

    row = jax.ShapeDtypeStruct((1024,), jnp.float32)

    def chained(x_ref, o_ref):
        x = x_ref[...]
        for _ in range(64):
            x = x * x + 1.0
        o_ref[...] = x

    def launched(warps: int):
        launch = pl.pallas_call(chained, out_shape=row, grid=(1,),
                                compiler_params=pltriton.CompilerParams(num_warps=warps))
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(row).jaxpr
        (kernel,) = [each for each in programs.equations(traced) if "cost_estimate" in each.params]
        return kernel

    def priced(warps: int) -> tuple[float, int]:
        """One program's seconds at `warps` warps, and the programs a multiprocessor holds of it."""
        kernel = launched(warps)
        work, held = emission.work_of(kernel), emission.held_of(kernel, target)
        assert work is not None and held is not None, (work, held)
        counted = emission.launched_of(kernel)
        warps = (None if counted is None else counted.warps) or 0.0
        return cost.launch_seconds(work, 1, target, resident=held, warps=warps), held

    with generation.assumed("sm90"):
        target = generation.gpu_target()
        (one, held_one), (eight, held_eight) = priced(1), priced(8)
    assert one > eight, (one, eight)
    assert held_eight < held_one, (held_one, held_eight)


def test_a_barriered_tiles_atomic_add_counts_as_the_tiles_own():
    """A loaded tile ordered by an optimization barrier before its atomic add into global memory keeps the
    load's layout through the barrier (`provenance`: a barrier holds its operands as they are), so its add
    makes the requests the unbarriered tile's does, at whatever width its layout's reductions take (Train
    1536's review, F5: unlaid past the barrier, an sm80 accumulator's sum raised `Unpriced`)."""
    tile = jax.ShapeDtypeStruct((64, 64), jnp.float32)

    def work(barriered: bool):
        def body(x_ref, o_ref):
            value = x_ref[...]
            plgpu.atomic_add(o_ref, lax.optimization_barrier(value) if barriered else value)

        launch = plgpu.kernel(body, out_type=tile, compiler_params=plgpu.CompilerParams())
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(tile)
        (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                     if "cost_estimate" in equation.params]
        return emission.work_of(kernel)

    barriered, plain = work(barriered=True), work(barriered=False)
    reductions = ("global_reductions", "partial_reductions", "whole_reductions", "pair_reductions",
                  "quad_reductions")
    assert [getattr(barriered, name) for name in reductions] == [getattr(plain, name) for name in reductions]
    assert any(getattr(plain, name) for name in reductions)


def _thread_hash(i, rounds: int = 6):
    """Integer arithmetic of a thread's index alone (`emission._static`): `rounds` of a hash's multiply-xor,
    each round's two operations reading the round before's value."""
    for k in range(rounds):
        i = ((i * jnp.int32(0x45D9F3B + k)) ^ (i >> 7)) & jnp.int32(0x7FFFFFFF)
    return (i & jnp.int32(0xFF)).astype(jnp.float32)


@pytest.mark.parametrize("rounds", [6, 40])
@pytest.mark.parametrize("nesting", ["inline", "nested"])
def test_a_helpers_static_work_counts_once_for_each_value_it_computes(nesting, rounds):
    """A helper's static work (of a thread's index alone) counted as an A100's compile computes it: called
    twice on the same index, once, its second call's merged with its first (the compile's CSE: an A100's
    SASS of the two calls held one call's integer instructions, row 15676), inline or as a nested program,
    and in a loop's every trip once for the launch (hoisted); called on two indices, twice (the SASS twice
    one call's); at 40 rounds as at 6, its numbering keyed shallow (each round's two operations read the
    round before's value, which a key naming its operands' whole keys would repeat twice a round)."""
    hashed = functools.partial(_thread_hash, rounds=rounds)
    helper = nested(hashed) if nesting == "nested" else hashed
    vector = jax.ShapeDtypeStruct((128,), jnp.float32)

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

        launch = plgpu.kernel(body, out_type=vector, compiler_params=plgpu.CompilerParams())
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(vector, vector)
        (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                     if "cost_estimate" in equation.params]
        return emission.work_of(kernel).integer_operations

    one = counted("one")
    assert counted("equal") == counted("looped") == one < counted("distinct"), (nesting, one)


def _low_and_high(x):
    """A word's low byte and high bits: two fields from one read, each a mask or a shift of its bits."""
    bits = lax.bitcast_convert_type(x, jnp.uint32)
    return bits & jnp.uint32(0xFF), bits >> jnp.uint32(8)


@pytest.mark.parametrize("nesting", ["inline", "nested"])
def test_a_helpers_folded_and_unread_work_counts_none(nesting):
    """What an A100's compile drops of a helper counts none, inline or as a nested program, as it inlines the
    nested one into its caller: its work on a literal alone, which the compile folds (the SASS of such a
    call held a bare kernel's, row 15676), and a field its caller reads none of (a nested call's body
    counted toward the outputs its caller reads, as an inline one's dead code is dropped)."""
    helper = nested(_thread_hash) if nesting == "nested" else _thread_hash
    fields = nested(_low_and_high) if nesting == "nested" else _low_and_high
    vector = jax.ShapeDtypeStruct((128,), jnp.float32)

    def counted(arm: str) -> float:
        def body(x_ref, o_ref):
            x = x_ref[...]
            if arm == "literal":
                o_ref[...] = x + helper(jnp.int32(3))
            elif arm == "low":
                o_ref[...] = x + fields(x)[0].astype(jnp.float32)
            else:
                bits = lax.bitcast_convert_type(x, jnp.uint32)
                o_ref[...] = x + (bits & jnp.uint32(0xFF)).astype(jnp.float32)

        launch = plgpu.kernel(body, out_type=vector, compiler_params=plgpu.CompilerParams())
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(vector)
        (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                     if "cost_estimate" in equation.params]
        return emission.work_of(kernel).integer_operations

    assert counted("literal") == 0, nesting
    assert counted("low") == counted("direct") > 0, nesting


@pytest.mark.parametrize(("staging", "tiled"), [(64, False), (128, False), (64, True)],
                         ids=["chunked", "whole", "tiled"])
def test_an_sm80_accumulators_adds_through_shared_memory_request_half_the_sectors(staging, tiled):
    """An sm80 accumulator's atomic adds into global memory (`mosaic_sm80.CpAsync.added`) through a shared
    staging of its rows, a chunk of its columns at a time or all of them, plain or in 8 x 8 tiles
    (`mosaic_sm80.ADDED_TILE`): a warp's add reads a row's consecutive floats, or a tile's 4 rows of 8,
    half the 32-byte sectors the accumulator's own fragments request (8 rows of 4 lanes' adjacent pairs a
    warp's add), each filled whole where each of theirs is filled in half (`Work.partial_reductions`), and
    the staged kernel compiles for an A100."""
    fragments, staged = (_sm80_added_work(choice, staging, tiled) for choice in (False, True))
    assert fragments.global_reductions == fragments.partial_reductions == 2 * staged.global_reductions > 0, (
        fragments, staged)
    assert staged.partial_reductions == fragments.whole_reductions == 0, (fragments, staged)
    assert staged.whole_reductions == staged.global_reductions, staged
    lowered_for(_sm80_added(staged=True, staging=staging, tiled=tiled), (), "sm80").compile()


def test_an_sm80_conditionals_adds_price_as_its_costlier_arm():
    """A conditional the count cannot decide between an sm80 accumulator's adds through a staging (whole
    sectors) and its fragments' own (twice the sectors, each filled in half) prices its reductions on an
    A100 as its costlier arm's, where pricing each arm's whole and half-filled requests apart would add the
    one arm's whole ones to the other's half-filled ones (`cost.most`'s envelope of a total and its part)."""
    a100 = cost.rates(generation.gpu_target("sm80"), device=False)
    seconds = [cost.units(_sm80_added_work(choice, 64, tiled=False), a100)[0].reductions
               for choice in (False, True, None)]
    assert seconds[2] == max(seconds[:2]) > 0, seconds


def _sm80_added(staged: bool | None, staging: int, tiled: bool):
    """A kernel adding an sm80 accumulator (`mosaic_sm80.Mma`'s layout, 64 x 128 fp32) into global memory
    (`mosaic_sm80.CpAsync.added`) through a shared staging `staging` columns wide (in `ADDED_TILE`s where
    `tiled`) where `staged`, else from its fragments; where `staged` is None, a conditional between the two
    on a float predicate of its program's index, which the count takes both arms of."""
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
        traced = jax.make_jaxpr(emission.costed(_sm80_added(staged, staging, tiled),
                                                Stated(steps=0, bytes_accessed=0)))()
        (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                     if "cost_estimate" in equation.params]
        return emission.work_of(kernel)


def _counted_division(target, operands, forms) -> Work:
    """The kernels' counter's count of software division's traced program (`division.software_divide`) over
    operands of `(shape, dtype)` `operands` for `target`, with a Mosaic GPU kernel's `forms` or none."""
    with generation.assumed(target):
        traced = jax.make_jaxpr(division.software_divide)(
            *(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in operands))
        counted = emission.emitted(traced.jaxpr, 1, None, forms=forms).roles[0]
    return counted.fixed + sum(counted.walks, Work())


def _stated_division(target, operands, forms) -> Work:
    """A correctly rounded division's price over operands of `(shape, dtype)` `operands` on `target`, by the
    one rule (`operation_work`), its stated software form."""
    avals = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in operands]
    made = jax.ShapeDtypeStruct(np.broadcast_shapes(*(shape for shape, _ in operands)), np.float32)
    return operation_work.operation_work(correctly_rounded_divide_p, avals, [made], {}, target, forms=forms)


_DIVISION_FORMS = (None, *operation_work.KERNEL_FORMS.values())
_NARROW = ("float32", "bfloat16", "float16")
_BROADCASTS = (((8,), ()), ((4, 8), (1, 8)), ((), (8,)), ((8,), (8,)))


def test_a_correctly_rounded_divisions_stated_price_is_its_software_forms_count():
    """`operation_work.SOFTWARE_DIVISION`, the price of a correctly rounded division's software form the
    algebra's keyed derivation reads without tracing it, is the kernels' counter's count of that form's traced
    program (row 12886): at every target, with each form a kernel's division takes (none, or a Mosaic GPU
    kernel's approximate or accurate forms), over fp32 operands of one shape; and, at a CUDA target and a TPU
    (the table's two classes), over every pair of the fp32 and 16-bit operands it widens and every broadcast
    it takes, a narrower operand widened on its own elements. A division the table states no price for raises:
    an unstated kernel's forms, an operand it does not widen."""
    for target in targets.TARGETS.values():
        operands = (((8,), np.dtype(np.float32)), ((8,), np.dtype(np.float32)))
        for forms in _DIVISION_FORMS:
            stated = _stated_division(target, operands, forms)
            assert stated == _counted_division(target, operands, forms), (target.generation, forms is None)
    for target in (targets.TARGETS["sm90"], targets.TARGETS["v5e"]):
        cases = [(((8,), np.dtype(top)), ((8,), np.dtype(bottom))) for top in _NARROW for bottom in _NARROW]
        cases += [((top_shape, np.dtype(np.float32)), (bottom_shape, np.dtype(np.float32)))
                  for top_shape, bottom_shape in _BROADCASTS]
        cases += [(((8,), np.dtype(jnp.bfloat16)), ((), np.dtype(np.float32))),
                  (((4, 8), np.dtype(np.float32)), ((1, 8), np.dtype(np.float16)))]
        for operands in cases:
            for forms in _DIVISION_FORMS:
                stated = _stated_division(target, operands, forms)
                assert stated == _counted_division(target, operands, forms), (target.generation, operands)
    fp32 = (((8,), np.dtype(np.float32)), ((8,), np.dtype(np.float32)))
    with pytest.raises(ValueError):
        _stated_division(targets.TARGETS["sm90"], fp32, {lax.exp_p: Work(exponentials=1)})
    with pytest.raises(ValueError):
        _stated_division(targets.TARGETS["sm90"], (((8,), np.dtype(np.int32)), fp32[1]), None)


KEPT_COUNTS = """
import json, sys
import jax, jax.numpy as jnp
from dew.nn import programs
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import attention_mosaic, emission

counting, counted = emission._launched, []
def launched(*arguments):
    counted.append(arguments[0].params.get("name"))
    return counting(*arguments)
emission._launched = launched

def forward(q, k, v):
    tiles = attention_mosaic.Tiles(64, 128, 2, 2, family="wgmma")
    with tuning.pinned({attention_mosaic.MosaicForward: tiles}):
        return scaled_dot_product_attention(q, k, v, causal=False, implementation="template")

operand = jax.ShapeDtypeStruct((1, 1536, 4, 64), jnp.bfloat16)
with tuning.verdicts_kept_in(sys.argv[1]), generation.assumed("sm90"):
    traced = jax.make_jaxpr(forward)(operand, operand, operand)
estimates = sorted(str(equation.params.get("cost_estimate")) for equation in programs.equations(traced.jaxpr)
                   if equation.primitive in programs.NATIVE_KERNELS)
kept = {"counted": list(counted), "estimates": estimates}

import dataclasses, tempfile
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import utils as mgpu_utils
from jax.experimental.pallas import mosaic_gpu as plgpu, triton as plgpu_triton
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith, memref
from dew.nn.kernels.templates import report
from dew.nn.kernels.templates.cost import Stated

@dataclasses.dataclass(frozen=True)
class Scaled:
    times: int = dataclasses.field(repr=False)

    def __call__(self, ctx, ref):
        del ctx
        word = memref.load(ref, [arith.index_cast(ir.IndexType.get(), mgpu_utils.thread_idx())])
        for _ in range(self.times):
            word = arith.mulf(word, arith.constant(ir.F32Type.get(), 2.0))
        memref.store(word, ref, [arith.index_cast(ir.IndexType.get(), mgpu_utils.thread_idx())])

def kernel(times):
    def body(out, staged):
        del out
        plgpu.inline_mgpu(arg_types=(plgpu.RefType(),))(Scaled(times))(staged)
    launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((128,), jnp.float32), num_threads=1,
                          thread_name="wg", kernel_name="alike",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32)])
    (found,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)().jaxpr)
                if equation.primitive in programs.NATIVE_KERNELS]
    return found

report.named_here = lambda name: True
works = {}
with tuning.verdicts_kept_in(sys.argv[1]), generation.assumed("sm90"):
    bodies = {times: kernel(times) for times in (1, 3)}
    assert len({str(found) for found in bodies.values()}) == 1
    for times, found in bodies.items():
        emission._COUNTED.clear()
        works[times] = tuning.encoded(emission._counted_once(found, Stated(steps=0, bytes_accessed=0)).work)

row = jax.ShapeDtypeStruct((128,), jnp.float32)
def doubled(x_ref, o_ref):
    o_ref[...] = x_ref[...] * 2.0
def only(launch):
    (found,) = [equation for equation in programs.equations(jax.make_jaxpr(launch)(row).jaxpr)
                if equation.primitive in programs.NATIVE_KERNELS]
    return emission._counted_once(found, Stated(steps=0, bytes_accessed=0))
with tempfile.TemporaryDirectory() as apart, tuning.verdicts_kept_in(apart), generation.assumed("sm90"):
    warps = [only(pl.pallas_call(doubled, out_shape=row, grid=(1,), name="warped",
                                 compiler_params=plgpu_triton.CompilerParams(num_warps=warps))).warps
             for warps in (1, 8)]
print(json.dumps({**kept, "alike": works, "warps": warps}))
"""
"""Counted in a fresh process over a tuning store held in the directory argv[1]: an H100's attention forward
traced, the kernels it counted (`emission._launched`, by name) and the estimates its kernels carry; then two
kernels of one name and one printed body, each inlining a Mosaic GPU function whose hidden state (a field no
text shows) multiplies its word once or three times, each a first count in its process: the work each
counted (`alike`); and one Pallas Triton body of one name at one warp and at eight, the warps each count
issues over (`warps`)."""


def test_a_counted_kernels_body_is_encoded_where_its_lowering_reads_it(tmp_path):
    """An H100's attention forward traced, its template kernel counted as it is and its count kept by its
    body's encoding (`emission._encoded_body`): the Pallas lowering cache then holds the placed encoding of
    the body itself, the one a lowering of a kernel that reads its mesh keys on (`lowering_cache._key`), so
    such a body is encoded once (a copy renamed apart for its count was encoded, and the body again by its
    lowering)."""
    from jax._src.pallas.mosaic_gpu import lowering_cache

    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic

    def forward(q, k, v):
        tiles = attention_mosaic.Tiles(64, 128, 2, 2, family="wgmma")
        with tuning.pinned({attention_mosaic.MosaicForward: tiles}):
            return scaled_dot_product_attention(q, k, v, causal=False, implementation="template")

    operand = jax.ShapeDtypeStruct((1, 1024, 4, 64), jnp.bfloat16)
    with tuning.verdicts_kept_in(str(tmp_path)), generation.assumed("sm90"):
        emission._COUNTED.clear()
        traced = jax.make_jaxpr(forward)(operand, operand, operand)
    bodies = [emission._body(equation) for equation in programs.equations(traced.jaxpr)
              if equation.primitive in programs.NATIVE_KERNELS]
    assert any(True in lowering_cache._ENCODED_JAXPRS.get(body, {}) for body in bodies), len(bodies)


def test_a_launchs_count_is_kept_for_the_next_start_by_its_bodys_structure(tmp_path):
    """The kernels an H100's attention forward names and counts as it traces are kept in the tuning store for
    what decides each count: a next start, a process of its own over the same store, traces the forward
    again and reads each count from the store, counting none, its kernels' estimates those the first start
    counted (row 15557: a GEMM-heavy model's start counted its kernels afresh). Its kernels' bodies hold the
    Mosaic GPU functions their stores inline, which a count runs. Two kernels whose names and printed bodies
    agree but whose inlined Mosaic GPU function emits other instructions (a hidden field multiplies its word
    once or three times) each count their own work, and the next start reads each its own: a kept count is
    keyed on the body's structure and every callable it runs (`emission._kept_key`), never on the body's
    text, which keyed the second kernel on the first's count. A Triton launch's warps, its parameters' and no
    part of its body, keep two counts of one name and body apart. One process pair holds them all."""
    from process_support import fresh

    first, second = fresh(KEPT_COUNTS, str(tmp_path)), fresh(KEPT_COUNTS, str(tmp_path))
    assert first["counted"] and first["estimates"], first
    assert (second["counted"], second["estimates"]) == ([], first["estimates"]), second
    assert first["alike"]["1"] != first["alike"]["3"], first
    assert second["alike"] == first["alike"], (first, second)
    assert first["warps"] == second["warps"] == [1, 8], (first, second)
