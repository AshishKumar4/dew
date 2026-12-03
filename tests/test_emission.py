"""A launch's work counted from its kernel's emission (`templates.emission`, row 5895): a step of its walk
counted from its body, as each warpgroup runs it."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from kernel_compile import lowered_for
from reference_error import ahead_arm

from dew.nn import programs
from dew.nn.kernels import generation
from dew.nn.kernels.templates import cost, emission, emitted, mosaic, mosaic_sm100, swizzling
from dew.nn.kernels.templates.cost import Stated, Work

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
    a shift; a log a polynomial with no MUFU; row 10824, FS-APPROX-FORMS3, sm90 and sm100 alike). The
    accurate form issues more fp32 work an element than the approximate one."""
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
@pytest.mark.parametrize("predicate, exponentials", SCALAR_PREDICATES, ids=SCALAR_IDS)
def test_a_folds_known_predicate_is_the_one_each_warpgroup_computes(predicate, exponentials):
    """Each predicate the fold knows at a warpgroup (`_known`: its branch alone priced, or the other's alone)
    is the one that warpgroup computes on this GPU, the kernel lowered by the semantics holding it
    (`_semantics`), each warpgroup writing its predicate to its own part of the output: the fold priced
    against the GPU, not against expectations stated by hand (base review 117cc9088 F4, row 8799). An
    unknown predicate, both branches priced, holds whatever the GPU computes. Its program compiled in a
    tier's prepare (`ahead_arm`)."""
    del exponentials

    def body(out_gmem, staged):
        wg = lax.axis_index("wg").astype(jnp.int32)
        at = pl.ds(wg * 128, 128)
        staged[at] = jnp.full((128,), predicate(wg).astype(jnp.int32))
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(staged.at[at], out_gmem.at[at])
        plgpu.wait_smem_to_gmem(0)

    named = SCALAR_IDS[[each[0] for each in SCALAR_PREDICATES].index(predicate)]
    launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((256,), jnp.int32), num_threads=2,
                          thread_name="wg", scratch_types=[plgpu.SMEM((256,), jnp.int32)],
                          compiler_params=_semantics(predicate))
    computed = ahead_arm(jax.jit(launch), f"a warpgroup's predicate: {named}")()
    on_the_gpu = [bool(value) for value in np.asarray(computed).reshape(2, 128)[:, 0]]
    known = _known(predicate)
    assert all(held is None or held == gpu for held, gpu in zip(known, on_the_gpu, strict=True)), (
        known, on_the_gpu)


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
    fold proved through the launch that consumes it, not its helper alone)."""
    from dew.telemetry.compiles import Compiles

    def body(x_ref, o_ref, row):
        wg = lax.axis_index("wg").astype(jnp.int32)
        row[...] = lax.cond(predicate(wg), jnp.exp, lambda value: value, row[...])

    launch = _kernel(body, predicate)
    lowered_for(launch, (_ROW,), "sm90")
    jax.clear_caches()
    with Compiles(None) as compiles:
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=1, bytes_accessed=0)))(_ROW)
    assert [equation.params["cost_estimate"].transcendentals for equation in programs.equations(traced.jaxpr)
            if "cost_estimate" in equation.params] == [exponentials]
    assert compiles.count == 0, compiles.programs


@pytest.mark.parametrize("reduced", [jnp.prod, jnp.all, jnp.any], ids=lambda f: f.__name__)
def test_a_product_or_a_masks_reduction_counts_one_operation_an_input_element_as_a_sum_does(reduced):
    """A row value of a [64, 128] tile reduced by a product, or a mask's all or any, counts one operation an
    input element, as a sum does (`emission._REDUCTIONS`): a producer scaling its rows by their product
    (`x * prod(x, axis=1)`, a fused prologue's row value) is counted, where it was refused unpriced (base
    review of 045f07e31, F1)."""
    tile = jax.ShapeDtypeStruct((64, 128), jnp.float32)

    def counted(reduce):
        masked = reduced in (jnp.all, jnp.any)
        return _emitted(lambda x: reduce(x > 0 if masked else x, axis=1), tile).roles[0]

    assert counted(reduced).fixed.operations == counted(jnp.sum).fixed.operations, counted(reduced).fixed


@pytest.mark.parametrize("move", [
    lambda x: lax.concatenate([x[:, 64:], x[:, :64]], 1), lambda x: lax.dynamic_slice(x, (0, 0), (1, 64)),
    lambda x: lax.dynamic_update_slice(x, x[:, :64], (0, 64)), lambda x: lax.split(x, [64, 64], axis=1)[1],
    lambda x: lax.stack([x], axis=0), lambda x: lax.tile(x, (1, 2)),
    lambda x: lax.unstack(x[None], axis=0)[0]],
    ids=["concatenate", "dynamic_slice", "dynamic_update_slice", "split", "stack", "tile", "unstack"])
def test_a_layout_move_counts_nothing_as_a_slice_does(move):
    """Each layout move the Pallas fuser tiles, alone in a body over a [1, 128] row (its slices free beside
    it), counts no operation of any unit, as a slice does (`emission._FREE`): a fused prologue's stage
    holding one is priced, never refused unpriced (rows 7260, 7261)."""
    role = _emitted(move, jax.ShapeDtypeStruct((1, 128), jnp.float32)).roles[0]
    assert role.fixed == Work(), role.fixed


def test_a_prefetch_a_global_ref_and_a_scales_copy_are_priced_as_what_they_move():
    """A GEMM body's prefetch into the L2 (`plgpu.async_prefetch`) moves no bytes a unit counts, the copies
    after it reading them; a global allocation's ref (`pl.get_global`, a flag's semaphore) moves none
    itself; and a block-scaled product's scales copied into tensor memory (`plgpu.async_copy_scales_to_tmem`)
    read their shared tile's bytes, a 128-row tile's four one-byte e8m0 scales a row 512 (row 14181's
    launches)."""
    def body(out_gmem, scales, tensor_scales):
        plgpu.async_prefetch(out_gmem)
        pl.get_global(plgpu.SemaphoreType.REGULAR)
        plgpu.async_copy_scales_to_tmem(scales, tensor_scales)

    tile = mosaic_sm100.scale_tiles(128, 4)
    launch = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM(tile, jnp.float8_e8m0fnu),
                                         plgpu.TMEM(mosaic_sm100.scale_memory(tile, 1), jnp.float8_e8m0fnu,
                                                    layout=plgpu.TMEMLayout.SCALES_LAYOUT)])
    work = emission.emitted(jax.make_jaxpr(launch)(), 1, "wg").roles[0].fixed
    assert (work.shared_bytes, work.device_bytes, work.device_reads) == (128 * 4, 0, ())


def test_a_semaphore_or_a_barrier_stores_no_bytes():
    """A launch's semaphores and barriers (extended dtypes of no data: a GEMM's tail flags, `pl.get_global`)
    store no bytes beside its data's (`cost.stored`), so a launch holding them states and footprints its data
    alone (row 14181's launches)."""
    row = jax.ShapeDtypeStruct((128,), jnp.float32)
    flags = plgpu.SemaphoreType.REGULAR((4,)).get_ref_aval()
    assert cost.stored(row, flags, plgpu.Barrier().get_ref_aval()) == cost.stored(row) == 512


def test_a_barriered_value_holds_its_operands_registers_and_dies_at_its_last_reader():
    """A value an optimization barrier hands on is its operand's registers (`emission._ALIASES`), released at
    the barrier's output's last reader: a 64 x 128 fp32 tile loaded, barriered and stored, then another
    loaded and stored, holds one tile at most, 64 registers a thread, as the same walk unbarriered does (the
    review of K01-95: the operand, read last by the barrier, held to the end beside the next tile); a store's
    old value, which no equation reads, none (row 14187: each store read as a second tile)."""
    def live(barriered: bool) -> int:
        def body(out_gmem, first, second):
            del out_gmem
            tile = first[...]
            second[...] = lax.optimization_barrier(tile) if barriered else tile
            first[...] = second[...] * 2.0

        kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                              scratch_types=[plgpu.SMEM((64, 128), jnp.float32)] * 2)
        with generation.assumed("sm90"):
            (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg",
                                       forms=emission.APPROXIMATE_FORMS).roles
        return role.live

    assert live(barriered=True) == live(barriered=False) == 64 * 128 // 128


def test_a_tiles_slices_are_its_registers_while_it_lives():
    """A 64 x 128 fp32 tile read as four 64 x 32 column slices, each stored after all are taken: Mosaic GPU
    slices a fragmented array by whole tiles of its registers (`FragmentedArray.__getitem__`), so the slices
    hold none of their own while the tile lives and the walk holds one tile, 64 registers a thread (row 14187:
    a fused backward's dQ and its 32-column slices read together, an sm90 d128 dK/dV at 275 registers a
    thread against its consumers' 240)."""
    def body(out_gmem, staged, parts):
        del out_gmem
        tile = staged[...] * 2.0
        chunks = [tile[:, at:at + 32] for at in range(0, 128, 32)]
        for at, chunk in enumerate(chunks):
            parts[at] = chunk

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg", scratch_types=[
        plgpu.SMEM((64, 128), jnp.float32), plgpu.SMEM((4, 64, 32), jnp.float32)])
    with generation.assumed("sm90"):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
    assert role.live == 64 * 128 // 128, role.live


_SWIZZLED = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(128))


def _waits(body, *scratch, warpgroups: int = 1) -> tuple:
    """The paths a kernel of `body` over `scratch` waits through, each warpgroup's work outside its walks."""
    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=warpgroups, thread_name="wg",
                          scratch_types=list(scratch))
    return tuple(role.fixed.chains for role in emission.emitted(jax.make_jaxpr(kernel)(), warpgroups,
                                                                 "wg").roles)


@pytest.mark.parametrize(("depth", "columns", "instructions"), [(64, 128, 4), (128, 128, 8), (64, 256, 4)])
def test_a_warpgroup_products_instructions_each_take_an_issue_slot_of_each_of_its_warps(depth, columns,
                                                                                         instructions):
    """A warpgroup product of 16-bit operands, its sums stored, issues its wgmma instructions, 64 rows, at
    most 256 columns and 16 of its depth each (PTX ISA's `wgmma.mma_async` shapes), every warp of its
    warpgroup each: 128 lanes' issue slots an instruction (`Work.control`; row 14308: M-NA-41's executed
    SASS, 16 HGMMAs a warp a step of a 64 x 128 tile at width 128, as this counts them), beside its tensor
    FLOPs. The kernel lowers for an H100 as counted."""
    out = jax.ShapeDtypeStruct((64, columns), jnp.float32)

    def body(out_gmem, a, b, staged):
        def scope(acc):
            plgpu.wgmma(acc, a, b)
            plgpu.wgmma_wait(0)
            return acc[...]

        staged[...] = swizzling.run_scoped(scope, plgpu.ACC((64, columns), jnp.float32))
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(staged, out_gmem)
        plgpu.wait_smem_to_gmem(0)

    kernel = plgpu.kernel(body, out_type=out, num_threads=1, thread_name="wg", scratch_types=[
        plgpu.SMEM((64, depth), jnp.bfloat16, transforms=_SWIZZLED),
        plgpu.SMEM((depth, columns), jnp.bfloat16, transforms=_SWIZZLED),
        plgpu.SMEM((64, columns), jnp.float32)])
    lowered_for(kernel, (), "sm90")
    (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg").roles
    assert (role.fixed.flops, role.fixed.control) == (2 * 64 * columns * depth, 128 * instructions), role


def _ring_trips(ringed) -> tuple:
    """The paths of one warpgroup's kernel `ringed`, of a ring of three tile slots and their barriers, as a
    launch's work states them (`launch_work`)."""
    kernel = plgpu.kernel(ringed, out_type=_ROW,
                          scratch_types=[plgpu.SMEM((3, 128), jnp.float32), plgpu.Barrier(num_barriers=3)])
    (launched,) = (equation for equation in programs.equations(jax.make_jaxpr(kernel)().jaxpr)
                   if equation.primitive in programs.NATIVE_KERNELS)
    return emission.launch_work(launched, Stated(steps=0, bytes_accessed=0)).chains


def test_a_copy_waited_at_once_on_a_slot_a_captured_scalar_names_waits_whole():
    """A copy and its wait on a ring's slot a captured 0-d NumPy index names, a literal that hashes as none:
    the wait reads the slot the copy named, at once, and waits for the copy whole (row 12369's review: such a
    slot ended the count in a TypeError)."""
    slot = np.array(1, np.int32)

    def ringed(out_gmem, tiles, ready):
        plgpu.copy_gmem_to_smem(out_gmem, tiles.at[slot], ready.at[slot])
        plgpu.barrier_wait(ready.at[slot])

    assert _ring_trips(ringed) == (cost.Chain(whole_copies=1, whole_copy_bytes=512),)


_TRIPLED_ROW: list = []


def _read_twice(product, z):
    """`product + z` times `product`: one multiply's output read by an add and by a multiply."""
    return (product + z) * product


def test_an_attention_forwards_walk_issues_its_row_reductions_butterflies():
    """The attention forward's walk, traced for an H100 at 64 x 128 tiles with two consumers and for an A100
    at 64 x 64 (its scaled kernel, the one each compiles), issues 12 shuffles a thread a step, as their SASS
    does (FS-REDSHFL4): three distinct row reductions of a product's accumulator (WGMMA's or mma.sync's
    layout, by provenance), two rows a thread, two rounds each, the scaled kernel's repeated max and sum
    merged as the lowering's CSE merges them."""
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


def test_a_compile_only_gpu_mesh_lowers_for_cuda_unassumed():
    """A call placed on a compile-only GPU mesh, nothing assumed, lowers for CUDA as its abstract device's
    compute capability states, a registered GPU backend or none, so its platform choice counts its `cuda`
    branch (the review of lane/toolkit ee127f37c)."""
    mesh = jax.sharding.AbstractMesh((1,), ("data",))

    def chosen(row):
        return lax.platform_dependent(row, cuda=lambda row: row, default=lambda row: row * 2.0 + 1.0)

    with jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm90")):
        assert generation.lowering_platform() == "cuda"
        fixed = _emitted(chosen, _ROW).roles[0].fixed
    assert fixed.operations == 0, fixed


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


def test_a_serial_launch_adds_its_tensor_and_issue_seconds_under_a_longer_unit():
    """A serial launch (`cost.launch_seconds`' `serial`: its issue waiting on its products, a step at a
    time) of one program a multiprocessor is priced at its tensor cores' seconds plus its issue slots', where
    another launch takes the longer of the two; a third unit's longer seconds (shared memory's) still bound
    it, serial or not."""
    target = generation.gpu_target("sm90")
    programs, launch = target.multiprocessors, target.launch_seconds or 0.0
    at = cost.rates(target, device=False)
    assert programs is not None and at.tensor is not None and at.issue is not None and at.shared is not None

    def price(work: Work, *, serial: bool = False) -> float:
        # Its warps enough that no issue interval waits.
        return cost.launch_seconds(work, programs, target, warps=64.0, serial=serial)

    flops, shuffles = 4e11, 4e8
    tensor, issue = (flops / programs) / at.tensor, (shuffles / programs) / at.issue
    assert 0 < issue < tensor, (issue, tensor)
    both = Work(flops=flops, shuffles=shuffles, kernels=1.0)
    assert price(both) == tensor + launch
    assert price(both, serial=True) == tensor + issue + launch
    shared_bytes = 1e12
    shared = (shared_bytes / programs) / at.shared
    bound = Work(flops=flops, shuffles=shuffles, shared_bytes=shared_bytes, kernels=1.0)
    assert price(bound, serial=True) == price(bound) == shared + launch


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
    reductions = ("global_reductions", "pair_reductions", "quad_reductions")
    assert [getattr(barriered, name) for name in reductions] == [getattr(plain, name) for name in reductions]
    assert any(getattr(plain, name) for name in reductions)


@pytest.mark.parametrize("memory", ["global", "shared"])
def test_an_atomic_add_counts_the_l2_requests_its_lanes_make_where_global_and_a_gpu_prices_them(memory):
    """A launch of `SMs + 1` programs, each adding a 64 x 64 fp32 tile into memory an element at a time
    (`plgpu.atomic_add` of a loaded tile, which Mosaic GPU lays out strided, two adjacent words a thread):
    into global memory (`red.global`) each program's 128 warp instructions make 8 requests each, a sector a
    row of its lanes' words half filled, so its 16 KiB are 1,024 requests (`Work.global_reductions`), which
    an A100 prices at its fitted rate on its busiest multiprocessor, two programs' worth whatever their
    residency, and an H100 at its own; into shared memory (`red.shared::cta`) none, its bytes shared ones."""
    ampere, hopper = generation.gpu_target("sm80"), generation.gpu_target("sm90")
    assert ampere.multiprocessors is not None
    launched = ampere.multiprocessors + 1
    tile = jax.ShapeDtypeStruct((64, 64), jnp.float32)

    def body(x_ref, o_ref):
        if memory == "global":
            plgpu.atomic_add(o_ref, x_ref[...])
        else:
            def scoped(smem):
                plgpu.atomic_add(smem, x_ref[...])
                o_ref[...] = smem[...]

            swizzling.run_scoped(scoped, plgpu.SMEM((64, 64), jnp.float32))

    launch = plgpu.kernel(body, out_type=tile, grid=(launched,), grid_names=("programs",),
                          compiler_params=plgpu.CompilerParams())
    traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(tile)
    (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                 if "cost_estimate" in equation.params]
    work = emission.work_of(kernel)
    if memory == "shared":
        assert work.global_reductions == 0 and work.shared_bytes == launched * 64 * 64 * 4
        return
    assert work.global_reductions == launched * 1024 and work.pair_reductions == work.quad_reductions == 0
    for gpu in (ampere, hopper):
        reductions = cost.rates(gpu, device=False).reductions
        assert reductions is not None
        assert not any(cost.units(work, cost.rates(gpu, device=False))[1])
    busiest = (2 * ((work.global_reductions / launched) / cost.rates(ampere, device=False).reductions)
               + (ampere.launch_seconds or 0.0))
    for resident in (1, 2):
        priced = cost.launch_seconds(work, launched, ampere, resident=resident)
        assert priced == busiest, (resident, priced, busiest)


def test_a_scan_unrolled_whole_carries_each_trips_layouts_in_turn():
    """A scan its lowering unrolls whole runs its body once a trip, no loop between, so its carries hold
    each trip's layouts in turn (`_looped`): two trips shifting three strided carries along, the last
    taking a one-word stride, leave the first as it entered and the other two at one word."""
    row = jax.ShapeDtypeStruct((256,), jnp.float32)
    narrow = plgpu.Layout.WG_STRIDED((256,), vec_size=1)

    def shifted(a, b, c):
        def trip(carry, _):
            first, second, third = carry
            return (second, third, plgpu.layout_cast(first + 1.0, narrow)), None

        wide = plgpu.Layout.WG_STRIDED((256,), vec_size=2)
        held = tuple(plgpu.layout_cast(each, wide) for each in (a, b, c))
        return lax.scan(trip, held, None, length=2, unroll=True)[0]

    traced = jax.make_jaxpr(shifted)(row, row, row).jaxpr
    laid = emission.layouts(traced)
    assert [laid.get(each) for each in traced.outvars] == [
        plgpu.Layout.WG_STRIDED((256,), vec_size=2).to_mgpu(), narrow.to_mgpu(), narrow.to_mgpu()]


