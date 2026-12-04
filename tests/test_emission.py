"""A launch's work counted from its kernel's emission (`templates.emission`, row 5895): a step of its walk
counted from its body, as each warpgroup runs it."""

import contextlib
import dataclasses
import math
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from kernel_compile import lowered_for
from reference_error import ahead_arm

from dew.nn import precision, programs
from dew.nn.kernels import generation
from dew.nn.kernels.templates import cost, emission, emitted, mosaic, mosaic_sm100, persistent, swizzling
from dew.nn.kernels.templates.cost import Stated, Work

_ROW = jax.ShapeDtypeStruct((128,), jnp.float32)


def _operations(work: Work) -> float:
    return work.operations


def _exponentials(work: Work) -> float:
    return work.exponentials


_TRIPS = jax.ShapeDtypeStruct((), jnp.int32)
"""A walk's trips, which its data decides (a while loop's)."""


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


@pytest.mark.parametrize("operation", [jnp.exp, jnp.sqrt, lax.rsqrt, jnp.tanh], ids=lambda f: f.__name__)
def test_a_square_root_counts_on_the_special_function_units_as_an_exponential_does(operation):
    """A row's sqrt or rsqrt counts one special-function operation an element, as an exp or a tanh does: each
    an fp32 MUFU on sm80, sm90 and sm100 (`emission.SPECIAL_FUNCTIONS`, their SASS; XLA's beside the fp32
    instructions refining it, `XLA_FORMS`), where a square root counted on the CUDA cores alone."""
    role = _emitted(operation, _ROW).roles[0]
    assert role.fixed.exponentials == 128, role.fixed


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


def test_a_step_counts_each_trip_of_a_loop_inside_it():
    """A walk step holding a loop of four trips counts its body four times."""
    walk = _walked(lambda row: lax.scan(lambda row, _: (jnp.exp(row), None), row, length=4)[0])
    assert [role.step(_exponentials) for role in _emitted(walk, _ROW, _TRIPS).roles] == [4 * 128] * 2


def test_a_walk_of_stated_trips_counts_each_trip_where_it_stands():
    """A walk whose trips its jaxpr states (a scan's) counts its body each trip, its work the program's own:
    no step a launch's statement multiplies."""
    def walk(row):
        def step(row, index):
            mosaic.step_index(index)
            return row + 1, None

        return lax.scan(step, row, jnp.arange(4))[0]

    counted = _emitted(walk, _ROW)
    assert [(role.fixed.operations, role.step(_operations)) for role in counted.roles] == [(512, None)] * 2


@pytest.mark.parametrize("device", [True, False], ids=["device", "scoped"])
def test_a_kernels_reads_and_writes_of_a_device_ref_count_their_bytes_as_device_traffic(device):
    """A kernel body's read of a `[4, 8]` fp32 ref and write of an `[8]` fp32 row (`state.get` and `swap`)
    count their 160 bytes as device traffic where its launch states the ref in device memory (`emitted`'s
    `device`: a Triton launch's blocks, the decode merge's), each a step of a walk of its own counted per
    step, and nothing where it states none (a scoped ref's, which its copies price): a block a narrower
    program rereads is traffic a launch's price takes (the merge P0's base review of 05f8cec4d, F8)."""
    def body(source, target, trips):
        def step(index, carry):
            mosaic.step_index(index)
            target[...] = jnp.sum(source[...], axis=0)
            return carry

        lax.fori_loop(0, trips[...], step, 0)

    shapes = (jax.ShapeDtypeStruct((4, 8), jnp.float32), jax.ShapeDtypeStruct((8,), jnp.float32),
              jax.ShapeDtypeStruct((), jnp.int32))
    (state,) = (equation for equation in jax.make_jaxpr(lambda *arrays: _with_refs(body, *arrays))(
        *shapes).jaxpr.eqns if equation.primitive.name == "run_state")
    (role,) = emission.emitted(state.params["jaxpr"], 1, None, device=(0, 1) if device else ()).roles
    assert role.step(lambda work: work.device_bytes) == (4 * 8 * 4 + 8 * 4 if device else 0)


@pytest.mark.parametrize("live", [True, False], ids=["live", "dropped"])
def test_a_swap_of_a_device_ref_reads_its_old_value_where_it_is_live(live):
    """A swap of eight fp32 elements of a device ref counts 64 bytes where its old value feeds an output
    (a load and a store, as Triton lowers it) and 32 where the old value is dropped (a store alone): the
    merge P0's base review of aa990591f, F6."""
    shapes = (jax.ShapeDtypeStruct((8,), jnp.float32),) * 2
    traced = jax.make_jaxpr(lambda *arrays: _with_refs(_swap_body(live), *arrays))(*shapes)
    (state,) = (equation for equation in traced.jaxpr.eqns if equation.primitive.name == "run_state")
    (role,) = emission.emitted(state.params["jaxpr"], 1, None, device=(0,)).roles
    assert role.fixed.device_bytes == (64 if live else 32)


def _swap_body(live: bool):
    """A body swapping eight ones into its first ref, its old value written to its second where `live`."""
    from jax._src.state import primitives as state_primitives

    def body(target, out):
        old = state_primitives.ref_swap(target, (), jnp.ones(8, jnp.float32))
        if live:
            out[...] = old
    return body


def _with_refs(body, *arrays):
    """`body` run over refs of `arrays` (`jax.experimental.pallas`' `run_state`), its jaxpr's operands
    refs as a kernel's are."""
    from jax._src.state.discharge import run_state
    return run_state(lambda refs: body(*refs))(arrays)


def _one(row, index):
    mosaic.step_index(index)
    return jnp.exp(row)


def _two(row, index):
    return _one(_one(row, index), index)


def test_a_step_divides_by_the_steps_its_warpgroups_branch_takes():
    """A trip whose warpgroup's branch takes one step for one warpgroup and two for the other counts each
    one step's work: a step's work over the marks the warpgroup runs, not the most any branch holds."""
    def walk(row, trips):
        def step(index, row):
            return lax.cond(lax.axis_index("wg") == 0, _one, _two, row, index)

        return lax.fori_loop(0, trips, step, row)

    assert [role.step(_exponentials) for role in _emitted(walk, _ROW, _TRIPS).roles] == [128, 128]


def test_a_scoped_bodys_results_resolve_the_roles_after_it():
    """A warpgroup's index a scoped body returns (`pl.run_scoped`'s) resolves the role's branch after it."""
    def walk(row, trips):
        def step(index, row):
            role = swizzling.run_scoped(lambda scratch: lax.axis_index("wg"), plgpu.SMEM((8,), jnp.float32))
            return lax.cond(role == 0, _one, _two, row, index)

        return lax.fori_loop(0, trips, step, row)

    assert [role.step(_exponentials) for role in _emitted(walk, _ROW, _TRIPS).roles] == [128, 128]


def _converted(row, index):
    mosaic.step_index(index)
    return row.astype(jnp.bfloat16).astype(jnp.float32)


def test_a_switch_on_the_warpgroups_role_counts_each_warpgroups_branch_alone():
    """A switch whose index the warpgroup's role decides, as a schedule's exclusive roles take theirs
    (`handoffs.Schedule.run`: the index from the warpgroup through comparisons, a sum and a select, which
    `lax.switch` clamps to its branches): each warpgroup counts its own branch, the producer none of a
    consumer's work. Unfolded, every warpgroup counted every branch's (ET's sm90 forward: a consumer's
    products on its producer too)."""
    def walk(row, trips):
        def walked(step):
            return lambda row: lax.fori_loop(0, trips, lambda index, row: step(row, index), row)

        wg = lax.axis_index("wg")
        role = sum((wg >= bound).astype(jnp.int32) for bound in (1,))
        return lax.switch(jnp.where(wg >= 2, 0, role), [walked(_one), walked(_converted)], row)

    roles = _emitted(walk, _ROW, _TRIPS).roles
    assert [(role.step(_exponentials), role.step(lambda work: work.conversions)) for role in roles] == [
        (128, 0), (0, 2 * 128)]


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


@pytest.mark.parametrize("named", [True, False], ids=["launch-named", "unnamed"])
def test_a_kernel_its_launch_names_is_counted_once_a_target_however_often_it_traces(named):
    """A kernel a launch names (`report.named` within its `launching`: its launch's digest in its name)
    traced again, its launch built afresh as a program traced again builds it (a planner's next candidate, a
    step retraced), reads the count its first trace made: its work the one count's (row 5556: a
    delta-scanned plan counted the same launches 176 times, 60 s of its 868 s); counted for another
    architecture, a count of its own. One no launch names (a test's, a tool's) is counted at each trace, its
    works equal and apart."""
    from dew.nn.kernels.templates import attention, report
    from dew.nn.kernels.templates.attention_mosaic import MosaicForward, Tiles

    name = None
    if named:
        op = MosaicForward()
        q = jax.ShapeDtypeStruct((1, 16, 1, 16), jnp.bfloat16)
        starts = jax.ShapeDtypeStruct((1, 16), jnp.int32)
        bound = op.bind(q, q, q, starts, starts, None, None, (), (), None, residuals=attention.Kept.NONE,
                        interpret=True)
        with generation.assumed("sm90"), report.launching(op, bound, Tiles(16, 16, 2, 1, family="wgmma")):
            name = report.named("counted_once")

    def body(x_ref, o_ref):
        o_ref[...] = jnp.exp(x_ref[...])

    def work(target: str):
        launch = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg", kernel_name=name)
        with generation.assumed(target):
            traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=1, bytes_accessed=0)))(_ROW).jaxpr
        (kernel,) = [equation for equation in programs.equations(traced)
                     if "cost_estimate" in equation.params]
        return emission.work_of(kernel)

    works = [work("sm90") for _ in range(3)]
    assert all(each == works[0] for each in works)
    assert len({id(each) for each in works}) == (1 if named else 3)
    assert work("sm80") is not works[0]


def test_a_launchs_cost_folds_a_bodys_64_bit_arithmetic_at_its_width():
    """A kernel whose body alone traces under x64 (its own `jax.enable_x64`), its warpgroup's index widened to
    int64 and 2**31 added: its launch's cost (`emission.costed`, folded outside that scope) folds the sum at
    int64, where it is no negative number at either warpgroup, and states no exponential, where a fold at
    the ambient width narrowed it to int32's wrap below zero at both (base review 802cf38a0 F1)."""
    def body(x_ref, o_ref, row):
        with jax.enable_x64(new_val=True):
            wg = lax.axis_index("wg").astype(jnp.int64)
            row[...] = lax.cond(wg + jnp.int64(2 ** 31) < 0, jnp.exp, lambda value: value, row[...])

    launch = plgpu.kernel(body, out_type=_ROW, num_threads=2, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128,), jnp.float32)])
    traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=1, bytes_accessed=0)))(_ROW)
    assert [equation.params["cost_estimate"].transcendentals for equation in programs.equations(traced.jaxpr)
            if "cost_estimate" in equation.params] == [0]


def test_an_unknown_branch_counts_the_most_of_each_unit_any_branch_issues():
    """A conditional its data decides counts its conversion-only branch's conversions, though its other
    branch issues nothing."""
    def converted(row, index):
        return lax.switch(index, [lambda row: row, lambda row: row.astype(jnp.bfloat16).astype(jnp.float32)],
                          row)

    index = jax.ShapeDtypeStruct((), jnp.int32)
    assert _emitted(converted, _ROW, index).roles[0].fixed.conversions == 2 * 128


def test_an_unknown_branch_between_walks_steps_the_costliest():
    """A conditional its data decides between a walk of two segments of one exponential a row a step and a
    walk of three a step counts a step of three."""
    once, thrice = _walked(jnp.exp), _walked(lambda row: jnp.exp(jnp.exp(jnp.exp(row))))

    def either(row, index, trips):
        return lax.switch(index, [lambda row: once(once(row, trips), trips), lambda row: thrice(row, trips)],
                          row)

    index = jax.ShapeDtypeStruct((), jnp.int32)
    assert _emitted(either, _ROW, index, _TRIPS).roles[0].step(_exponentials) == 3 * 128


def test_a_split_walks_step_is_its_parts_mean():
    """A walk split into parts, its first step's issuing one ahead and its last none (a pipelined walk's
    opening, steady and closing loops): its first step two exponentials a row, its loop's one, its last none,
    counts one a step, under a guard its data decides too (a program's active tile's)."""
    first, loop, last = _walked(lambda row: jnp.exp(jnp.exp(row))), _walked(jnp.exp), _walked(lambda row: row)

    def split(row, trips):
        return last(loop(first(row, trips), trips), trips)

    def guarded(row, trips, active):
        return lax.cond(active, split, lambda row, trips: row, row, trips)

    active = jax.ShapeDtypeStruct((), jnp.bool_)
    assert [role.step(_exponentials) for role in _emitted(split, _ROW, _TRIPS).roles] == [128, 128]
    assert [role.step(_exponentials) for role in _emitted(guarded, _ROW, _TRIPS, active).roles] == [128, 128]


@pytest.mark.parametrize("start", ["operand", "indices"])
def test_a_walks_guards_on_its_steps_place_count_at_their_trips(start):
    """A walk over a range whose first step takes its own exponential and every step but its last the next
    one's (`index == lo`, `index + 1 < hi`, as a walk reading ahead guards them) counts one a row a step and
    none apart: each guard read at the trips it decides, not taken every step. Its start an operand, or
    computed of the kernel's indices alone (an iota's least), which the count holds by its atom as any
    unknown start (its invariance once hid that identity from the guard, which took both branches every
    step)."""
    def walk(row, lo, hi):
        lo = jnp.min(lax.iota(jnp.int32, 8)) if start == "indices" else lo

        def step(index, row):
            mosaic.step_index(index)
            row = lax.cond(index == lo, jnp.exp, lambda row: row, row)
            return lax.cond(index + 1 < hi, jnp.exp, lambda row: row, row)

        return lax.fori_loop(lo, hi, step, row)

    bound = jax.ShapeDtypeStruct((), jnp.int32)
    counted = _emitted(walk, _ROW, bound, bound)
    assert [(role.step(_exponentials), role.fixed.exponentials) for role in counted.roles] == [(128, 0)] * 2


def test_a_walks_guards_on_its_steps_parity_count_one_branch_a_step():
    """A walk whose step takes one of two exponentials by its parity (`index % 2`, the accumulator of two a
    walk reading ahead issues into) counts one a row a step, not both guards' each step."""
    def walk(row, lo, hi):
        def step(index, row):
            mosaic.step_index(index)
            row = lax.cond(index % 2 == 0, jnp.exp, lambda row: row, row)
            return lax.cond(index % 2 == 1, jnp.exp, lambda row: row, row)

        return lax.fori_loop(lo, hi, step, row)

    bound = jax.ShapeDtypeStruct((), jnp.int32)
    counted = _emitted(walk, _ROW, bound, bound)
    assert [(role.step(_exponentials), role.fixed.exponentials) for role in counted.roles] == [(128, 0)] * 2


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


def test_an_async_smem_to_tmem_copy_charges_shared_bytes_from_its_source_without_device_bytes():
    """`plgpu.async_copy_smem_to_tmem` charges `Work.shared_bytes` from its transformed SMEM source using
    packed byte sizing (`resources.stored_bytes`) and leaves `device_bytes` at 0 (rows 9106, 9476)."""
    def body(out_gmem, smem, tmem):
        del out_gmem
        plgpu.async_copy_smem_to_tmem(smem, tmem)

    def sliced_body(out_gmem, smem, tmem):
        del out_gmem
        plgpu.async_copy_smem_to_tmem(smem.at[:, pl.ds(0, 64)], tmem)

    full = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                        scratch_types=[plgpu.SMEM((128, 256), jnp.bfloat16),
                                       plgpu.TMEM((128, 256), jnp.bfloat16, packed=True)])
    sliced = plgpu.kernel(sliced_body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128, 256), jnp.bfloat16),
                                         plgpu.TMEM((128, 64), jnp.bfloat16, packed=True)])
    packed = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((128, 64), jnp.int4),
                                         plgpu.TMEM((128, 64), jnp.int4, packed=True)])
    full_work = emission.emitted(jax.make_jaxpr(full)(), 1, "wg").roles[0].fixed
    sliced_work = emission.emitted(jax.make_jaxpr(sliced)(), 1, "wg").roles[0].fixed
    packed_work = emission.emitted(jax.make_jaxpr(packed)(), 1, "wg").roles[0].fixed
    assert full_work.shared_bytes == 128 * 256 * 2 and full_work.device_bytes == 0
    assert sliced_work.shared_bytes == 128 * 64 * 2 and sliced_work.device_bytes == 0
    assert packed_work.shared_bytes == 128 * 64 // 2 and packed_work.device_bytes == 0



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


def test_a_high_level_operation_counts_its_expansion_with_its_literal_operands_values():
    """A high-level operation (`generation.linear_map`, a `HiPrim`) counts the program JAX lowers it to
    (`programs.high_expansion`, the one expansion the FLOP count reads too), a literal operand its value: a
    map doubling a 128-wide row over a literal three trips counts three trips' multiplies, 384, where its
    operand's type alone would leave the trips its data's (Train 1512's review)."""
    def doubled(trips, moving):
        return lax.fori_loop(0, trips, lambda step, value: value * 2.0, moving)

    jaxpr = jax.make_jaxpr(lambda row: generation.linear_map(doubled, doubled, 3, row))(_ROW).jaxpr
    assert emission.emitted(jaxpr, 1, None).roles[0].fixed.operations == 3 * 128


def test_a_high_level_operations_constant_is_its_expansions_hoisted_out_of_a_walk():
    """A high-level operation's expansion counts with the constants it closes over (its expansion's own,
    `programs.high_expansion`): a map scaling a 128-wide row by the exponentials of a constant gain inside a
    walk computes them once outside it, as the compiler hoists them, none a step (Train 1512's review)."""
    gain = jnp.arange(128.0)

    def scaled(residuals, moving):
        return moving * jnp.exp(gain)

    def walked(row, trips):
        def step(index, row):
            mosaic.step_index(index)
            return generation.linear_map(scaled, scaled, None, row)

        return lax.fori_loop(0, trips, step, row)

    (role, _) = _emitted(walked, _ROW, _TRIPS).roles
    assert (role.step(_exponentials), role.fixed.exponentials) == (0, 128)


def test_a_persistent_launchs_finishing_role_counts_each_tile_beside_the_walking_role():
    """A persistent launch's role finishing tiles (an epilogue: a 128-wide row's exponentials a tile, its loop
    marked a tile a trip, `persistent.tile_index`, under a conditional its data decides) counts its tile's
    work each tile its programs visit (`Stated.tiles`), one a program where it states none, as before; and its
    path a tile's each tile of its program's share beside the walking role's steps, the roles side by side, a
    tile finished while the next walks (row 14189)."""
    def launch(row, trips):
        def finishing():
            def tile(index, row):
                persistent.tile_index(index)
                return jnp.exp(row)

            lax.fori_loop(0, trips, tile, row)

        def walking():
            def step(index, row):
                mosaic.step_index(index)
                return row * 2.0

            lax.fori_loop(0, trips, step, row)

        lax.cond(lax.axis_index("wg") == 0, lambda: lax.cond(row[0] > 0, finishing, lambda: None), walking)

    counted = _emitted(launch, _ROW, _TRIPS)
    (finisher, walker) = counted.roles
    assert (_exponentials(finisher.tiled), _exponentials(finisher.fixed), walker.tiled) == (128, 0, Work())
    assert counted.issued(_exponentials, 64, 4, tiles=20) == 128 * 20
    assert counted.issued(_exponentials, 64, 4) == 128 * 4


def test_a_warps_tile_visits_are_its_warpgroups_tiles():
    """A tile loop one warp's role runs (`plgpu.warp_map`: a tcgen05 epilogue's) counts as its warpgroup's
    tiles (`Role.tiled`), each visit a 128-wide row's exponentials over the warp's 32 lanes (row 14189's
    review)."""
    def kernel(out_gmem, smem):
        del out_gmem

        @plgpu.warp_map
        def _(warp):
            def visit(index, carry):
                persistent.tile_index(index)
                smem[...] = jnp.exp(smem[...])
                return carry

            @pl.when(warp == 0)
            def _():
                lax.fori_loop(0, smem[0].astype(jnp.int32), visit, 0)

    launched = plgpu.kernel(kernel, out_type=_ROW, num_threads=1, thread_name="wg",
                            scratch_types=[plgpu.SMEM((128,), jnp.float32)])
    (role,) = emission.emitted(jax.make_jaxpr(launched)().jaxpr, 1, "wg").roles
    assert (_exponentials(role.tiled) > 0, _exponentials(role.fixed)) == (True, 0)


def test_a_semaphore_or_a_barrier_stores_no_bytes():
    """A launch's semaphores and barriers (extended dtypes of no data: a GEMM's tail flags, `pl.get_global`)
    store no bytes beside its data's (`cost.stored`), so a launch holding them states and footprints its data
    alone (row 14181's launches)."""
    row = jax.ShapeDtypeStruct((128,), jnp.float32)
    flags = plgpu.SemaphoreType.REGULAR((4,)).get_ref_aval()
    assert cost.stored(row, flags, plgpu.Barrier().get_ref_aval()) == cost.stored(row) == 512


def test_a_walks_serial_loops_compose_their_paths_before_their_mean():
    """A walk's loops (its opening, steady and closing segments) run one after another through one ring: a
    step's path is their paths followed one by the other, then their mean, so two segments of one barrier
    round trip each take one a step (80.1 ns on a GH200), not half of one (base review 1e0a501f0 F2)."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    segment = cost.Work(chains=(cost.Chain(barriers=1),))
    role = emitted.Role(cost.Work(), (segment, segment))
    assert role.step(lambda work: cost.chained(work, target)) == target.barrier_seconds


def test_a_launch_stating_its_walks_segments_takes_each_segments_loops_at_its_share():
    """A walk of two segments, a loop each (a causal walk's tiles it sees whole, then its masked ones), steps
    at the shares of its steps its launch states (`Stated.segments`; row 14308: a causal forward's masked
    loop, a step in 32, was counted as half of its walk): three quarters at one exponential a row and a
    quarter at two, 1.25 a row a step, where unstated their mean is 1.5. Segments its loops do not divide
    into are refused."""
    def segmented(row, trips):
        return _walked(lambda row: jnp.exp(jnp.exp(row)))(_walked(jnp.exp)(row, trips), trips)

    jaxpr = jax.make_jaxpr(segmented, axis_env=[("wg", 2)])(_ROW, _TRIPS)
    stated = emission.emitted(jaxpr, 2, "wg", segments=(0.75, 0.25))
    assert [_exponentials(step) for step in stated.stepped] == [1.25 * 128] * 2
    assert [_exponentials(step) for step in emission.emitted(jaxpr, 2, "wg").stepped] == [1.5 * 128] * 2
    with pytest.raises(ValueError):
        emission.emitted(jaxpr, 2, "wg", segments=(0.5, 0.25, 0.25))


@pytest.mark.parametrize(("name", "measured"), [("sm90", True), ("sm80", False)])
def test_a_walks_control_primitives_issue_as_their_architecture_lowers_them(name, measured):
    """Each control primitive a walk issues takes the instructions a warp its architecture's lowering emits
    (`Architecture.control`, row 14322: a GH200's executed SASS read primitive by primitive), every warp of
    its warpgroup each: a step's wait on the ring slot its counter picks with that slot's turn, its product's
    call with both operands' descriptors formed from their slots and each advanced to its call's three further
    instructions, the product's wait, its slot's release and the loop's trip; the walk's prologue fence and
    a wait on a barrier of its own, no slot picked, at the wait's own instructions. A device whose SASS no
    count has read (an A100's) issues none of them, its products' instructions alone."""
    def body(out_gmem, a, b, full, empty, once):
        del out_gmem
        plgpu.commit_smem()
        plgpu.barrier_wait(once)

        def scope(acc):
            def step(index, carry):
                slot = lax.rem(index, 2)
                plgpu.barrier_wait(full.at[slot])
                plgpu.wgmma(acc, a.at[slot], b.at[slot])
                plgpu.wgmma_wait(0)
                plgpu.barrier_arrive(empty.at[slot])
                return carry

            # Trips its data decides: a while's, whose trip the count takes once where it stands.
            lax.fori_loop(0, lax.axis_index("wg") + 8, step, 0)

        swizzling.run_scoped(scope, plgpu.ACC((64, 128), jnp.float32))

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg", scratch_types=[
        plgpu.SMEM((2, 64, 64), jnp.bfloat16, transforms=_SWIZZLED),
        plgpu.SMEM((2, 64, 128), jnp.bfloat16, transforms=_SWIZZLED),
        plgpu.Barrier(num_barriers=2), plgpu.Barrier(num_arrivals=1, num_barriers=2), plgpu.Barrier()])
    with generation.assumed(name):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
        control = generation.lowering_architecture().control
    products = 128 * 4
    assert (control is not None) == measured
    if control is None:
        assert role.fixed.control == products, role
        return
    step = (control.wait + control.turn + control.product + 2 * (control.descriptor + 3 * control.advance)
            + control.retire + control.arrival + control.trip)
    assert role.fixed.control == products + 128 * (control.commit + control.wait + step), role


@pytest.mark.parametrize(("unroll", "edges"), [(1, 8), (2, 4), (True, 0)])
def test_a_rolled_scans_back_edges_issue_and_a_whole_unrolled_ones_none(unroll, edges):
    """A scan its lowering keeps a loop branches back once a rolled trip (`Control.trip`, Hopper's): eight
    trips one a rolled trip eight back edges, two a rolled trip four, unrolled whole none, every warp of its
    warpgroup each; its body's own work the same however it rolls (the review of K01-95: a scan's back
    edges went uncounted)."""
    def body(out_gmem, staged):
        del out_gmem

        def step(index, carry):
            staged[...] = staged[...] + 1.0
            return carry

        lax.fori_loop(0, 8, step, 0, unroll=unroll)

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((64, 128), jnp.float32)])
    with generation.assumed("sm90"):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
        control = generation.lowering_architecture().control
    assert role.fixed.control == edges * control.trip * 128, role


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


@pytest.mark.parametrize("barriered", [False, True])
def test_a_call_handed_an_operand_and_its_alias_holds_one_value(barriered):
    """A tile passed to a call twice, as itself or beside a barrier of it, and read last there, is one
    value's registers its body frees inside (`_Counting.handed`, each dying owner handed once): the call's
    sum written in place of its first operand holds one 64 x 128 fp32 tile, 64 registers a thread, either
    way (the review of K01-97, row 14431: both positions handed, the body began at two copies)."""
    def body(out_gmem, staged):
        del out_gmem
        tile = staged[...]
        other = lax.optimization_barrier(tile) if barriered else tile
        staged[...] = jax.jit(lambda left, right: left + right)(tile, other)

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((64, 128), jnp.float32)])
    with generation.assumed("sm90"):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
    assert role.live == 64 * 128 // 128, role.live


def test_a_call_reading_its_operands_alias_later_holds_it_until_then():
    """A tile passed to a call as two names, the second read after a product of the first is formed: one
    value live to its last reading under either name (`_Counting.owned`'s alias), so the product and the
    tile are held together, 128 registers a thread at 64 x 128 fp32 (the review of K01-99: the value freed at
    the first name's last read, the second name's reading priced at nothing)."""
    def body(out_gmem, staged):
        del out_gmem
        tile = staged[...]

        def called(left, right):
            doubled = left * 2.0
            return doubled + right

        staged[...] = jax.jit(called)(tile, tile)

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((64, 128), jnp.float32)])
    with generation.assumed("sm90"):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
    assert role.live == 2 * 64 * 128 // 128, role.live


def test_a_loops_constant_that_is_also_its_initial_carry_stays_its_callers():
    """A tile both a loop's constant and its initial carry, read last at the loop: the loop's every trip reads
    the constant, so its caller holds it through the loop beside the carry's own registers, 128 a thread at
    64 x 128 fp32 (the review of K01-99: handed as the carry, the constant priced at nothing past the
    first trip)."""
    def body(out_gmem, staged):
        del out_gmem
        tile = staged[...]
        staged[...] = lax.fori_loop(0, 4, lambda index, carry: carry + tile, tile)

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((64, 128), jnp.float32)])
    with generation.assumed("sm90"):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
    # Two tiles, the constant's and the carry's, and the loop's scalar counters beside them.
    tile = 64 * 128 // 128
    assert 2 * tile <= role.live < 3 * tile, role.live


def test_a_layout_cast_to_its_operands_own_layout_takes_its_registers():
    """A tile cast to the layout it already holds (`plgpu.layout_cast` of a WGMMA-laid tile to WGMMA), read
    no more, is held once: the cast is its operand (`_in_place`), 64 registers a thread for a 64 x 128 fp32
    tile (row 14187: an sm80 d128 forward's fragments read twice); a relayout holds both, which the review
    of K01-99 kept from the credit."""
    def body(out_gmem, staged):
        del out_gmem
        tile = plgpu.layout_cast(staged[...], plgpu.Layout.WGMMA)
        staged[...] = plgpu.layout_cast(tile, plgpu.Layout.WGMMA) * 2.0

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((64, 128), jnp.float32)])
    with generation.assumed("sm90"):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
    assert role.live == 64 * 128 // 128, role.live


def test_a_calls_output_it_returns_as_it_was_given_is_its_operands_registers():
    """A tile passed through a call that returns it as it was given (a checkpoint of the identity, as a walk's
    index passes through its stream's mark, `rings.stream_index`) and summed with itself: the call's output is
    its operand's registers (`liveness.passed`: a call's result that is its program's own parameter is its
    operand's buffer), so the sum, written in place, holds one 64 x 128 fp32 tile, 64 registers a thread (row
    14187: an sm90 fused dK/dV's marked indices and accumulators read as copies, 252 registers a thread at
    d64 against its consumers' 240)."""
    def body(out_gmem, staged):
        del out_gmem
        tile = staged[...]
        staged[...] = tile + jax.checkpoint(lambda value: value)(tile)

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg",
                          scratch_types=[plgpu.SMEM((64, 128), jnp.float32)])
    with generation.assumed("sm90"):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
    assert role.live == 64 * 128 // 128, role.live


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


def test_a_slice_of_a_slice_is_held_past_the_tile_it_views():
    """A 64 x 32 slice of a 64 x 64 slice of a 64 x 128 fp32 tile, read after the tile's last reading while
    another tile is held: a view of a view is backed by the tile (`liveness.Views`), so once the tile dies the
    slice holds its own 16 registers a thread beside the next tile's 64 (the review of K01-102: the nested
    slice was released with neither, read as holding none)."""
    def body(out_gmem, staged, whole, part):
        del out_gmem
        tile = staged[...] * 2.0
        narrow = tile[:, :64][:, :32]
        whole[...] = tile
        staged[...] = staged[...] * 3.0
        part[...] = narrow

    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=1, thread_name="wg", scratch_types=[
        plgpu.SMEM((64, 128), jnp.float32), plgpu.SMEM((64, 128), jnp.float32),
        plgpu.SMEM((64, 32), jnp.float32)])
    with generation.assumed("sm90"):
        (role,) = emission.emitted(jax.make_jaxpr(kernel)(), 1, "wg", forms=emission.APPROXIMATE_FORMS).roles
    assert role.live == (64 * 128 + 64 * 32) // 128, role.live


def test_works_side_by_side_sum_every_unit_keep_the_longer_span_and_the_paths_none_outlasts():
    """Two works side by side (`Work.__add__`, built past its `__init__`), every field of each drawn
    nonzero: each unit the two's sum, field by field as `dataclasses.fields(Work)` lists them, its span the
    longer, its paths those neither side's outlasts (a path outlasted dropped, two apart both kept, one
    side's alone where the other has none), and its reads buffer by buffer, a buffer one side reads none of
    the other's (Train 1520's review, F3); equal to, and hashed as, the work `Work(...)` builds of those
    values, rebuilt through `__init__` (`dataclasses.replace`) and pickled as it is; a unit a subclass holds
    on its class read as any other."""
    rng = np.random.default_rng(14214)
    names = [field.name for field in dataclasses.fields(Work)
             if field.name not in ("span", "chains", "device_reads")]
    barriers, products = cost.Chain(barriers=2), cost.Chain(products=3)
    both = cost.Chain(products=3, barriers=2)
    paths = [((barriers, products), (cost.Chain(barriers=1), both), (both,)),
             ((barriers,), (products,), (barriers, products)),
             ((), (barriers,), (barriers,))]
    for mine, theirs, kept_paths in paths:
        a, b = (Work(**dict(zip(names, rng.uniform(1.0, 9.0, len(names)), strict=True)),
                     span=float(rng.uniform(1.0, 9.0)), chains=chains,
                     device_reads=tuple(rng.uniform(1.0, 9.0, buffers).tolist()))
                for chains, buffers in ((mine, 2), (theirs, 3)))
        summed = a + b
        expected = Work(**{name: getattr(a, name) + getattr(b, name) for name in names},
                        span=max(a.span, b.span), chains=kept_paths,
                        device_reads=(a.device_reads[0] + b.device_reads[0],
                                      a.device_reads[1] + b.device_reads[1], b.device_reads[2]))
        assert summed == expected and hash(summed) == hash(expected)
        assert all(getattr(summed, name) != getattr(a, name) for name in names)
        assert dataclasses.replace(summed) == summed and pickle.loads(pickle.dumps(summed)) == summed

    @dataclasses.dataclass(frozen=True)
    class Fixed(Work):
        """A work of fixed operations, held on the class (no instance's own field)."""

        operations: float = dataclasses.field(init=False, default=7.0)

    assert (Work() + Fixed()).operations == (Fixed() + Work()).operations == 7.0


def test_a_launch_carries_each_warpgroups_paths_its_steps_times():
    """A launch's paths (`Emitted.paths`) are each warpgroup's work outside its walks followed by its walk's
    step its steps' times, the warpgroups side by side: a program waiting on four barriers outside its walk
    keeps them (base review 1e0a501f0 F3)."""
    waits = cost.Chain(barriers=4)
    stepping = cost.Chain(products=1, columns=128)
    roles = (emitted.Role(cost.Work(chains=(waits,)), (cost.Work(chains=(stepping,)),)),)
    assert emitted.Emitted(roles).paths(8) == (cost.Chain(products=8, columns=1024, barriers=4),)


_SWIZZLED = (plgpu.TilingTransform((8, 64)), plgpu.SwizzleTransform(128))


def _waits(body, *scratch, warpgroups: int = 1) -> tuple:
    """The paths a kernel of `body` over `scratch` waits through, each warpgroup's work outside its walks."""
    kernel = plgpu.kernel(body, out_type=_ROW, num_threads=warpgroups, thread_name="wg",
                          scratch_types=list(scratch))
    return tuple(role.fixed.chains for role in emission.emitted(jax.make_jaxpr(kernel)(), warpgroups,
                                                                 "wg").roles)


@pytest.mark.parametrize("allowed, waited", [(0, (cost.Chain(products=1, columns=128),)), (1, ())])
def test_a_warpgroup_waits_on_the_products_it_drains(allowed, waited):
    """A 64 x 128 product of 16-bit operands 64 deep, waited down to `allowed` in flight: drained, the
    warpgroup's path waits on it, its 128 columns (`cost.Chain.columns`); let fly, a later trip waits on it,
    which this one's work hides (row 4123)."""
    def body(out_gmem, a, b):
        del out_gmem

        def scope(acc):
            plgpu.wgmma(acc, a, b)
            plgpu.wgmma_wait(allowed)
            return acc[...]

        swizzling.run_scoped(scope, plgpu.ACC((64, 128), jnp.float32))

    assert _waits(body, plgpu.SMEM((64, 64), jnp.bfloat16, transforms=_SWIZZLED),
                  plgpu.SMEM((64, 128), jnp.bfloat16, transforms=_SWIZZLED)) == (waited,)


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


def test_a_warpgroup_waits_on_a_copy_its_barrier_lands_or_on_another_warpgroups_arrival():
    """A barrier's wait the warpgroup's path runs through: a tile copy landing on it (its bytes), or, where
    none of its copies or products lands on it, another warpgroup's arrival, a round trip (row 4123)."""
    def copied(out_gmem, tile, ready):
        plgpu.copy_gmem_to_smem(out_gmem, tile, ready)
        plgpu.barrier_wait(ready)

    def handed(out_gmem, ready):
        del out_gmem
        plgpu.barrier_wait(ready)

    assert _waits(copied, plgpu.SMEM((128,), jnp.float32), plgpu.Barrier()) == (
        (cost.Chain(whole_copies=1, whole_copy_bytes=512),),)
    assert _waits(handed, plgpu.Barrier()) == ((cost.Chain(barriers=1),),)


def _ring_trips(ringed) -> tuple:
    """The paths of one warpgroup's kernel `ringed`, of a ring of three tile slots and their barriers, as a
    launch's work states them (`launch_work`)."""
    kernel = plgpu.kernel(ringed, out_type=_ROW,
                          scratch_types=[plgpu.SMEM((3, 128), jnp.float32), plgpu.Barrier(num_barriers=3)])
    (launched,) = (equation for equation in programs.equations(jax.make_jaxpr(kernel)().jaxpr)
                   if equation.primitive in programs.NATIVE_KERNELS)
    return emission.launch_work(launched, Stated(steps=0, bytes_accessed=0)).chains


@pytest.mark.parametrize("prefetched, waited", [
    (True, cost.Chain(copies=1, copy_bytes=512, stages=3)),
    (False, cost.Chain(whole_copies=1, whole_copy_bytes=512))], ids=["prefetched", "at-once"])
def test_a_copy_into_a_rings_slot_waits_as_the_ring_hides_it(prefetched, waited):
    """Each trip of a loop waiting on its own slot of a ring of three: a copy it issues two slots ahead, the
    ring's first two filled before the loop, a prefetch as deep as the ring, waits as its three stages hide
    it, where one copy landing on its own barrier hides nothing (row 4123: every copy priced waited whole, its
    ring's depth unread); a copy into its own slot, waited at once, waits whole, the ring's depth no proof of
    turns between (row 12369: an attention consumer's copy and wait on one slot priced a third; its review:
    the prefetch one transfer ahead of three stages, the at-once arm's slot filled twice before a wait)."""
    def ringed(out_gmem, tiles, ready):
        if prefetched:
            for filled in (0, 1):
                plgpu.copy_gmem_to_smem(out_gmem, tiles.at[filled], ready.at[filled])

        def trip(step):
            slot = step % 3
            copied = (step + 2) % 3 if prefetched else slot
            plgpu.copy_gmem_to_smem(out_gmem, tiles.at[copied], ready.at[copied])
            plgpu.barrier_wait(ready.at[slot])
            return step + 1

        lax.while_loop(lambda step: step < 4, trip, 0)

    assert _ring_trips(ringed) == (waited,)


def test_a_copy_waited_at_once_on_a_slot_a_captured_scalar_names_waits_whole():
    """A copy and its wait on a ring's slot a captured 0-d NumPy index names, a literal that hashes as none:
    the wait reads the slot the copy named, at once, and waits for the copy whole (row 12369's review: such a
    slot ended the count in a TypeError)."""
    slot = np.array(1, np.int32)

    def ringed(out_gmem, tiles, ready):
        plgpu.copy_gmem_to_smem(out_gmem, tiles.at[slot], ready.at[slot])
        plgpu.barrier_wait(ready.at[slot])

    assert _ring_trips(ringed) == (cost.Chain(whole_copies=1, whole_copy_bytes=512),)


def test_a_copy_one_warpgroup_issues_waits_in_the_warpgroup_that_reads_it():
    """A tile copy a producer warpgroup issues onto one of a ring's barriers each trip of a loop, which the
    consumer warpgroup waits on: the launch's path waits for the copy as the ring's three stages hide it,
    where the consumer read the wait as another warpgroup's arrival, one barrier round trip, and the copy
    waited on no path (row 4123, the pricing head's review: a GH200's recurrence reverse priced at 0.29 of its
    time, its producer's copies on none of its paths, M-FS-64)."""
    def split(out_gmem, tiles, ready):
        def trip(step):
            @pl.when(lax.axis_index("wg") == 1)
            def _():
                plgpu.copy_gmem_to_smem(out_gmem, tiles.at[1], ready.at[1])

            @pl.when(lax.axis_index("wg") == 0)
            def _():
                plgpu.barrier_wait(ready.at[1])

            return step + 1

        # Trips of a loop the program's walk runs (a while loop's, as a walk's own), the copy one trip's.
        lax.while_loop(lambda step: step < 4, trip, 0)

    kernel = plgpu.kernel(split, out_type=_ROW, num_threads=2, thread_name="wg",
                          scratch_types=[plgpu.SMEM((3, 128), jnp.float32), plgpu.Barrier(num_barriers=3)])
    (launched,) = (equation for equation in programs.equations(jax.make_jaxpr(kernel)().jaxpr)
                   if equation.primitive in programs.NATIVE_KERNELS)
    assert emission.launch_work(launched, Stated(steps=0, bytes_accessed=0)).chains == (
        cost.Chain(copies=1, copy_bytes=512, stages=3),)


def test_an_integer_operation_counts_on_the_integer_units_not_the_fp32_lanes():
    """A row's integer XOR, shift, add and comparison each count one integer operation an element
    (`Work.integer_operations`: the ALU's LOP3, SHF, IADD3 and ISETP, issued every 2 cycles a sub-partition,
    half the fp32 lanes' rate) and none of the fp32 lanes (row 5386)."""
    row = jax.ShapeDtypeStruct((1, 128), jnp.int32)
    operations = (lambda x: x ^ 7, lambda x: x >> 3, lambda x: x + 1, lambda x: (x < 5).astype(jnp.int32))
    for operation in operations:
        role = _emitted(operation, row).roles[0]
        assert (role.fixed.integer_operations, role.fixed.operations) == (128, 0), role.fixed


def test_a_steps_mask_of_its_tiles_indices_issues_nothing_and_one_of_its_place_counts():
    """A walk step's mask of its tile's indices alone (iotas and literals: the recurrence solve's blocks by a
    floor division and a remainder) issues no integer operation a step, the GPU's compile folding it or
    computing it once outside the loop (`emission._INVARIANT`, row 4123: the solve's masks priced at 6.1M
    integer operations a GH200 program against about a thousand integer instructions a thread a trip); a mask
    of the step's place counts its integer operations each step. Its select of the row's data counts on the
    fp32 lanes alike."""
    def walk(placed: bool):
        def step(index, row):
            mosaic.step_index(index)
            columns = lax.iota(jnp.int32, 128) + (index if placed else 0)
            return jnp.where((columns // 4) % 2 == 1, row, 0.0)

        return lambda row, trips: lax.fori_loop(0, trips, step, row)

    def counted(placed: bool) -> tuple:
        role = _emitted(walk(placed), _ROW, _TRIPS).roles[0]
        return role.step(lambda work: work.integer_operations), role.step(_operations)

    (indexed, selected), (placed, selected_placed) = counted(placed=False), counted(placed=True)
    assert indexed == 0 and placed >= 3 * 128, (indexed, placed)
    assert selected == selected_placed == 128, (selected, selected_placed)


def _static_multiply(factor: int) -> jax.Array:
    """`iota * factor` as a row's floats: an integer multiply of iotas and literals alone, 128 of them."""
    return (lax.iota(jnp.int32, 128) * factor).astype(jnp.float32)


def test_static_work_a_loop_reaches_is_hoisted_once_whichever_trips_reach_it():
    """Static work (iotas and literals) inside a loop is computed once outside it, as the compiler hoists
    it, whichever of its trips or arms reach it (row 12767): a walk whose parity picks `iota * 3` or
    `iota * 5` computes both, 256 multiplies; a two-trip scan whose second trip alone takes `iota * 3`
    computes it, 128; a two-trip scan whose arms its data decides computes both, 256."""
    def parity(row, trips):
        def step(index, row):
            mosaic.step_index(index)
            return row + lax.cond(index % 2 == 1, lambda: _static_multiply(3), lambda: _static_multiply(5))

        return lax.fori_loop(0, trips, step, row)

    def later(row):
        def step(index, row):
            return lax.cond(index == 1, lambda row: row + _static_multiply(3), lambda row: row, row)

        return lax.fori_loop(0, 2, step, row)

    def decided(row):
        def step(row, _):
            return lax.cond(row[0] > 0, lambda row: row + _static_multiply(3),
                            lambda row: row + _static_multiply(5), row), None

        return lax.scan(step, row, None, length=2)[0]

    walked = _emitted(parity, _ROW, _TRIPS).roles[0].fixed
    assert walked.integer_multiply_adds == 2 * 128, walked
    assert _emitted(later, _ROW).roles[0].fixed.integer_multiply_adds == 128
    assert _emitted(decided, _ROW).roles[0].fixed.integer_multiply_adds == 2 * 128


def test_static_work_hoisted_from_an_arms_loop_stays_in_its_arm():
    """A one-shot conditional its data decides, each arm a two-trip scan adding `iota * 3` or `iota * 5`:
    hoisting a multiply out of its arm's scan leaves it in its arm, so the conditional's arms' envelope takes
    one arm's, 128 multiplies, never both arms' 256 (the review of lane/toolkit 55ba7911d, P1)."""
    def scanned(factor: int):
        def arm(row):
            return lax.scan(lambda row, _: (row + _static_multiply(factor), None), row, None, length=2)[0]

        return arm

    def body(row):
        return lax.cond(row[0] > 0, scanned(3), scanned(5), row)

    assert _emitted(body, _ROW).roles[0].fixed.integer_multiply_adds == 128


_TRIPLED_ROW: list = []


def _tripled_row():
    """An operation of the construct's own (`scaled.primitive`) whose value adds `iota * 3` to its row: its
    expansion, which a count traces (`emission._expanded`), holds a static multiply."""
    if not _TRIPLED_ROW:
        from dew.algebra import scaled

        _TRIPLED_ROW.append(scaled.primitive(
            "tripled_row", lambda row: row + (lax.iota(jnp.int32, row.shape[0]) * 3).astype(row.dtype),
            lambda row: row))
    return _TRIPLED_ROW[0]


def test_an_expanded_operations_static_work_in_a_loop_is_hoisted_once():
    """A four-trip scan applying an operation the count expands (`scaled.primitive`'s) whose expansion
    multiplies an iota: the multiply hoisted once, 128 multiplies, its expansion's sites one across the
    scan's trips (the review of lane/toolkit 55ba7911d, P2: each visit retraced, its sites new or a freed
    trace's reused)."""
    tripled = _tripled_row()

    def body(row):
        return lax.scan(lambda row, _: (tripled.bind(row), None), row, None, length=4)[0]

    assert _emitted(body, _ROW).roles[0].fixed.integer_multiply_adds == 128


def test_static_work_outside_loops_runs_on_its_path_once_a_call():
    """Static work outside every loop runs where its path does: in a conditional its data decides, its arm's
    under the arms' envelope with the arm's other work (`iota * 3`'s multiply, conversion and add against
    one add: 384 issues; against three adds, 384 too, never 640), and once at each call of a cached jitted
    body (two calls, 256 multiplies) (row 12767)."""
    def chosen(first, other):
        def body(row):
            return lax.cond(row[0] > 0, first, other, row)

        return cost.issued(_emitted(body, _ROW).roles[0].fixed)

    def tripled_row(row):
        return row + _static_multiply(3)

    # The predicate and its branch index alone, which each conditional below issues beside its arms.
    baseline = chosen(lambda row: row, lambda row: row)
    against_one = chosen(tripled_row, lambda row: row + 1.0)
    against_three = chosen(tripled_row, lambda row: ((row + 1.0) + 2.0) + 3.0)
    assert against_one - baseline == against_three - baseline == 3 * 128, (baseline, against_one,
                                                                           against_three)

    tripled = jax.jit(lambda x: x * 3)

    def called(row):
        indices = lax.iota(jnp.int32, 128)
        return row + (tripled(indices) + tripled(indices + 1)).astype(jnp.float32)

    assert _emitted(called, _ROW).roles[0].fixed.integer_multiply_adds == 2 * 128


@pytest.mark.parametrize("held", ["step", "scope", "branch"])
def test_a_steps_mask_of_a_runtime_value_counts_its_integer_operations_each_step(held):
    """A walk step's mask of its tile's indices offset by its parity (`index % 2`, a value the count holds
    concretely at each trip it reads, `ranges.Place`, none of the program's constants) is computed each
    step, its integer operations counted every step: in the step, in a scope's body that captures it
    (`pl.run_scoped`), whose constants are as its operands are, or by the literal offset a branch the parity
    selects returns, whose outputs vary as its selector does."""
    def masked(row, offset):
        columns = lax.iota(jnp.int32, 128) + offset
        return jnp.where((columns // 4) % 2 == 1, row, 0.0)

    def step(index, row):
        mosaic.step_index(index)
        parity = index % 2
        if held == "scope":
            return swizzling.run_scoped(lambda scratch: masked(row, parity), plgpu.SMEM((8,), jnp.float32))
        if held == "branch":
            return masked(row, lax.cond(parity == 0, lambda: 0, lambda: 1))
        return masked(row, parity)

    role = _emitted(lambda row, trips: lax.fori_loop(0, trips, step, row), _ROW, _TRIPS).roles[0]
    assert role.step(lambda work: work.integer_operations) >= 3 * 128, role


def test_a_calls_static_output_beside_a_runtime_one_issues_nothing_a_step():
    """A call returning a mask of its tile's indices beside a value of the step (`jax.jit`) gives each output
    the provenance its body computes: the mask stays static, so its use issues nothing a step, where the
    call's runtime operand once made every output a runtime value."""
    def step(index, row):
        mosaic.step_index(index)
        odd, _ = jax.jit(lambda at: (lax.iota(jnp.int32, 128) % 2 == 1, at + 1))(index)
        return jnp.where(odd & (lax.iota(jnp.int32, 128) < 64), row, 0.0)

    role = _emitted(lambda row, trips: lax.fori_loop(0, trips, step, row), _ROW, _TRIPS).roles[0]
    assert role.step(lambda work: work.integer_operations) < 128, role


def test_an_integer_multiply_counts_on_the_fma_pipe_at_its_own_rate_beside_the_fp32_lanes():
    """A row's integer multiply counts one integer multiply-add an element (`Work.integer_multiply_adds`:
    IMAD, the FMA pipe's, as a bit form's left shifts by a multiply are, `bits.BitForm.work`) and nothing of
    the ALU's or the fp32 lanes'; a launch of them is priced at the target's IMAD rate
    (`Architecture.integer_multiply_adds_per_clock`), its seconds the fp32 lanes' unit's, so an FFMA beside it
    adds to them: on sm90, 64 a clock against the lanes' 128 instructions, where read as fp32 instructions
    they cost half (the review of 3580, F3)."""
    row = jax.ShapeDtypeStruct((1, 128), jnp.int32)
    role = _emitted(lambda x: x * 3, row).roles[0]
    assert (role.fixed.integer_multiply_adds, role.fixed.integer_operations, role.fixed.operations) == (
        128, 0, 0), role.fixed
    target = generation.gpu_target("sm90")
    rates = cost.rates(target, device=False)
    assert rates.multiply_adds == 64 / 128 * rates.cuda
    alone, _ = cost.units(Work(integer_multiply_adds=128), rates)
    beside, _ = cost.units(Work(integer_multiply_adds=128, operations=256), rates)
    assert beside[1] == alone[1] + 256 / rates.cuda


def _read_twice(product, z):
    """`product + z` times `product`: one multiply's output read by an add and by a multiply."""
    return (product + z) * product


@pytest.mark.parametrize(("source", "target", "expected"), [
    (jnp.float32, jnp.bfloat16, Work(conversions=64)),
    (jnp.float32, jnp.float16, Work(conversions=64)),
    (jnp.float32, jnp.float8_e4m3fn, Work(conversions=64)),
    (jnp.bfloat16, jnp.float32, Work(integer_operations=128)),
    (jnp.float16, jnp.float32, Work(operations=128)),
    (jnp.float8_e4m3fn, jnp.float32, Work(conversions=64, operations=128)),
    (jnp.float32, jnp.int32, Work(conversions=128, operations=256)),
    (jnp.int32, jnp.float32, Work(conversions=128)),
    (jnp.bfloat16, jnp.float16, Work(integer_operations=128, conversions=64)),
    (jnp.float32, jnp.float32, Work())],
    ids=["f32-bf16", "f32-f16", "f32-e4m3", "bf16-f32", "f16-f32", "e4m3-f32", "f32-s32", "s32-f32",
         "bf16-f16", "f32-f32"])
def test_a_kernels_conversion_issues_as_its_assembler_lowers_it(source, target, expected):
    """A Mosaic GPU kernel's element type conversion issues what sm90's SASS of one issues, 128 elements
    (FS-CONV-SASS1): a narrowing to a 16- or 8-bit float one packed pair's F2FP, half a conversion an element;
    a bf16 widened by its bits (a PRMT and an IMAD.U32 a pair), an fp16 by an HADD2.F32 an element, an e4m3
    unpacked to fp16 pairs and widened alike; an fp32 to an int32 an F2I beside its saturating clamp's two
    FMNMX; an int32 to an fp32 an I2FP; one to its own dtype nothing, in a kernel or in XLA's program alike.
    XLA's other conversions, unmeasured, stay a conversion an element."""
    row_in, row_out = jax.ShapeDtypeStruct((128,), source), jax.ShapeDtypeStruct((128,), target)
    params = {"new_dtype": target, "weak_type": False, "sharding": None}
    found = emission.operation_work(lax.convert_element_type_p, [row_in], [row_out], params,
                                    generation.gpu_target("sm90"), forms=emission.ACCURATE_FORMS)
    assert found == expected, found
    unchanged = Work() if source == target else Work(conversions=128)
    assert emission.operation_work(lax.convert_element_type_p, [row_in], [row_out], params,
                                   generation.gpu_target("sm90")) == unchanged


def _row_reduced(laid_out, where: str = "inline", shape: tuple[int, int] = (64, 64)) -> Work:
    """A one-warpgroup Mosaic GPU kernel's fixed work: an fp32 tile of `shape` it loads from shared memory
    and lays out as `laid_out` (a `layout_cast`'s, or none), then reduces along its rows, twice: inline, in
    a jitted helper its tile an argument of, or in a scope (`pl.run_scoped`) its tile a constant of."""
    def rows(tile):
        return jnp.max(tile, axis=1) + jnp.max(tile, axis=1)

    def body(out_ref, smem):
        tile = smem[...]
        if laid_out is not None:
            tile = plgpu.layout_cast(tile, laid_out)
        if where == "scoped":
            def scope():
                out_ref[...] = rows(tile)

            swizzling.run_scoped(scope)
        else:
            out_ref[...] = jax.jit(rows)(tile) if where == "called" else rows(tile)

    launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(shape[:1], jnp.float32), num_threads=1,
                          thread_name="wg", scratch_types=[plgpu.SMEM(shape, jnp.float32)])
    traced = jax.make_jaxpr(launch)().jaxpr
    return emission.emitted(traced, 1, "wg", forms=emission.ACCURATE_FORMS).roles[0].fixed


@pytest.mark.parametrize(("laid_out", "rounds", "where"), [
    (plgpu.Layout.WGMMA, 2, "inline"), (plgpu.Layout.WGMMA_TRANSPOSED, 3, "inline"), (None, 0, "inline"),
    (plgpu.Layout.WGMMA, 2, "called"), (plgpu.Layout.WGMMA, 2, "scoped")],
    ids=["wgmma", "transposed", "unknown", "wgmma-in-a-call", "wgmma-in-a-scope"])
def test_a_laid_out_row_reduction_issues_its_butterfly_once(laid_out, rounds, where):
    """A kernel's reduction along a tile's rows, its tile's layout named by its provenance (here a
    `layout_cast`), issues its butterfly across the lanes that layout spreads a row over, as Mosaic GPU
    lowers it: log2 of them rounds of a shuffle and a combine of each 32-bit word of the result's registers
    a thread (WGMMA's four lanes, two rounds; WGMMA_TRANSPOSED's eight, three); none where no provenance
    names the layout (inference's choice). Each thread first combines the values it holds of each of its
    rows, so a reduction combines its elements less the values a thread keeps, then a round's each. The same
    reduction twice issues it once, as the lowering's CSE merges them; a jitted helper's reduction of its
    laid-out argument, and a scope's of its captured tile, alike. Where shuffles went uncounted (row 12889);
    the two maxima's sum 64 more."""
    fixed = _row_reduced(laid_out, where)
    if laid_out is None:
        assert fixed.shuffles == 0 and fixed.operations == 64 * 64 + 64, fixed
        return
    result = laid_out.to_mgpu().reduce((1,))
    # Each fp32 value one 32-bit word, each shuffled once a round, on each of the warpgroup's 128 threads.
    held = math.prod(result.registers_shape((64,))) * result.vector_length * 128
    assert fixed.shuffles == rounds * held, (fixed, held)
    assert fixed.operations == 64 * 64 - held + rounds * held + 64, (fixed, held)


@pytest.mark.parametrize("target", ["sm90", "sm100", "sm100 placed"])
def test_a_replicated_rows_reduction_combines_each_copy(target):
    """A 1 x 64 fp32 row a row at a time (`swizzling._row_layout`: two values a lane, every warp of the
    warpgroup a copy) summed along it: each of the 128 threads combines its two values, then five rounds
    across the warp's 32 lanes, a shuffle and a combine each, 768 combines where the row's 64 elements
    alone counted 576 (the review of lane/toolkit ca6da710b, P2). Its maximum alike on a Hopper, and on a
    datacenter Blackwell by one `redux.sync` across the warp, the elements' price (the review of 8d026cf4a,
    P2; Mosaic GPU's float `redux` is compute capability 10.x's alone, train 1286's review), assumed or
    placed on a compile-only mesh's abstract device unassumed, whose capability Mosaic GPU reads (the
    review of lane/toolkit 4d9a4198c)."""

    def body(out_ref, smem):
        row = plgpu.layout_cast(smem[...], swizzling._row_layout((1, 64), jnp.float32))
        out_ref[...] = reduce(row, axis=1)

    butterfly = Work(operations=128 * (1 + 5), shuffles=128 * 5)
    generation_named = target.split()[0]

    @contextlib.contextmanager
    def placed():
        if target.endswith("placed"):
            # Unassumed, whatever the process assumes around it (a GPU tier's prepare, its own generation).
            abstract = generation.gpu_mesh(jax.sharding.AbstractMesh((1,), ("data",)), generation_named)
            with generation.assumed(None), jax.sharding.use_abstract_mesh(abstract):
                yield
        else:
            with generation.assumed(generation_named):
                yield

    for reduce, work in ((jnp.sum, butterfly),
                         (jnp.max, Work(operations=64) if generation_named == "sm100" else butterfly)):
        launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((1,), jnp.float32), num_threads=1,
                              thread_name="wg", scratch_types=[plgpu.SMEM((1, 64), jnp.float32)])
        traced = jax.make_jaxpr(launch)().jaxpr
        with placed():
            fixed = emission.emitted(traced, 1, "wg", forms=emission.ACCURATE_FORMS).roles[0].fixed
        assert (fixed.operations, fixed.shuffles) == (work.operations, work.shuffles), (reduce, fixed)


def test_a_half_warp_rows_integer_maximum_shuffles_across_its_lanes():
    """A 1 x 16 int32 row over 16 lanes, the warp's two halves each a copy (lane dimensions a replica and
    the row's): its maximum reduces across 16 of the warp's lanes, not all, so Mosaic GPU exchanges by
    shuffles, four rounds, no `redux.sync` (the review of lane/toolkit b4abd20a1, P2)."""
    from jax.experimental.mosaic.gpu import fragmented_array as mgpu_fragments

    halves = plgpu.Layout.TILED(mgpu_fragments.Tiling(((1, 16), (1,))),
                                warp_dims=(mgpu_fragments.Replicated(mgpu_fragments.WARPS_IN_WARPGROUP),),
                                lane_dims=(mgpu_fragments.Replicated(2), -2), vector_dim=-1)

    def body(out_ref, smem):
        out_ref[...] = jnp.max(plgpu.layout_cast(smem[...], halves), axis=1)

    launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((1,), jnp.int32), num_threads=1,
                          thread_name="wg", scratch_types=[plgpu.SMEM((1, 16), jnp.int32)])
    traced = jax.make_jaxpr(launch)().jaxpr
    fixed = emission.emitted(traced, 1, "wg", forms=emission.ACCURATE_FORMS).roles[0].fixed
    assert fixed.shuffles == 4 * 128, fixed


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


def test_a_rocm_gfx_architecture_is_not_a_cuda_generation():
    # PJRT uses compute_capability for gfx architecture too. Neither a marketing name nor
    # the vendor-neutral GPU alias qualifies a CUDA resource model.
    device = jax.sharding.AbstractDevice('gfx942', None, 'gpu', 'gfx942')
    mesh = jax.sharding.AbstractMesh((1,), ('x',), abstract_device=device)
    with jax.sharding.use_abstract_mesh(mesh):
        target = generation.device_target(device)
        assert target.generation == generation.device_generation() == 'rocm'
        assert generation.lowering_capability() is None and generation.family(target.generation) is None


def test_a_devices_lowering_platform_is_one_rule_for_concrete_and_abstract_gpus():
    """The platform JAX lowers for on a GPU device, one rule (`programs.lowering_platform`) the count reads
    too (`generation.lowering_platform`): a client's ROCm, oneAPI or CUDA build's by its version, else `cuda`
    where the device states an NVIDIA compute capability (a compile-only client's, an abstract device's of
    a compile-only mesh, no client) and None where it states none (train 1286's review: generation's own
    rule read a concrete ROCm device as unnamed; the review of lane/toolkit 4d9a4198c: any other client
    read as CUDA's)."""
    from types import SimpleNamespace

    from jax._src.mesh import AbstractDevice

    from dew.nn import programs

    def device(version: str, capability: str | None = None):
        return SimpleNamespace(platform="gpu", client=SimpleNamespace(platform_version=version),
                               device_kind="GPU", compute_capability=capability)

    assert programs.lowering_platform(device("rocm 6.4.1", "gfx942")) == "rocm"
    assert programs.lowering_platform(device("oneapi 2025.1")) == "oneapi"
    assert programs.lowering_platform(device("cuda 12090", "9.0")) == "cuda"
    # A compile-only client's version, its device kind, names no platform: its capability does.
    assert programs.lowering_platform(device("NVIDIA H100", "9.0")) == "cuda"
    assert programs.lowering_platform(device("a GPU")) is None
    assert programs.lowering_platform(AbstractDevice("NVIDIA H100", 132, "gpu", "9.0")) == "cuda"
    assert programs.lowering_platform(AbstractDevice("a GPU", 1, "gpu")) is None


def test_a_walks_platform_chosen_mask_is_static():
    """A walk's step reading a platform-chosen index tile (an iota or its reverse, `lax.platform_dependent`)
    times a literal: the choice is its compile's, a constant, so the multiply is of the program's constants
    and issues nothing a step (the review of lane/toolkit 28af34cca)."""
    def walk(row, trips):
        def step(index, row):
            mosaic.step_index(index)
            indices = lax.platform_dependent(cuda=lambda: lax.iota(jnp.int32, 128),
                                             default=lambda: lax.rev(lax.iota(jnp.int32, 128), (0,)))
            return row + (indices * 3).astype(jnp.float32)

        return lax.fori_loop(0, trips, step, row)

    with generation.assumed("sm90"):
        role = _emitted(walk, _ROW, _TRIPS).roles[0]
    assert role.step(lambda work: work.integer_multiply_adds) == 0, role


def test_a_correctly_rounded_division_prices_as_its_backend_lowers_it():
    """A correctly rounded fp32 division (`precision.correctly_rounded_divide`) prices as each backend lowers
    it (row 12886): in a Pallas Triton kernel, read from the launch's own compiler parameters (a
    `CompilerParams` instance, as `pallas_call` binds it), its native `div.rn.f32`, one MUFU beside five FFMAs
    and an FCHK an element on its common path (FS-DIV-SASS5); in a Mosaic GPU kernel and in XLA's program its
    software division (`division.software_divide`), counted through its protected and marked
    calls: its significands' division beside the plain quotient, two of a Mosaic GPU kernel's divisions an
    element and more, and nothing of it unpriced, where a flat count reached the plain quotient alone."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    hopper = generation.gpu_target("sm90")
    row = jax.ShapeDtypeStruct((128,), jnp.float32)

    def divided(x_ref, y_ref, o_ref):
        o_ref[...] = precision.correctly_rounded_divide(x_ref[...], y_ref[...])

    launch = pl.pallas_call(divided, out_shape=row, compiler_params=pltriton.CompilerParams())
    traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(row, row)
    (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                 if "cost_estimate" in equation.params]
    native = emission.work_of(kernel)
    assert native is not None
    assert (native.exponentials, native.operations) == (128, 6 * 128), native

    def software(forms) -> Work:
        return emission.operation_work(precision.correctly_rounded_divide_p, [row, row], [row], {}, hopper,
                                       forms=forms)

    mosaic, xla = software(emission.ACCURATE_FORMS), software(None)
    assert mosaic.unpriced_operations == xla.unpriced_operations == 0, (mosaic, xla)
    assert mosaic.exponentials >= 2 * 128 and cost.issued(xla) > 2 * 128, (mosaic, xla)


def test_an_fp32_division_in_a_kernel_issues_a_reciprocal_and_its_refinement():
    """An fp32 division in a Mosaic GPU kernel issues a MUFU.RCP beside its refinement, never one instruction
    as a multiply does: `div.full.f32`, with `approx_math` or without, one MUFU, five FMULs and two FSETPs an
    element (ptxas 13.0's sm90 SASS, FS-DIV-SASS1 and FS-DIV-SASS5), so `a / y` prices above `a * r`, which a
    reciprocal held already makes of it. XLA's own fp32 division is IEEE `div.rn.f32` (its PTX for a GH200,
    M-FS-77): a MUFU.RCP beside five FFMAs and an FCHK an element on its common path. Another width's
    (fp64's, bf16's) and a TPU's, unmeasured, stay an operation an element, as an integer division does."""
    hopper, tpu = generation.gpu_target("sm90"), generation.TARGETS["v5e"]

    def priced(dtype, target, forms) -> Work:
        row = jax.ShapeDtypeStruct((128,), dtype)
        return emission.operation_work(lax.div_p, [row, row], [row], {}, target, forms=forms)

    for forms in (emission.ACCURATE_FORMS, emission.APPROXIMATE_FORMS):
        assert priced(jnp.float32, hopper, forms) == Work(exponentials=128, operations=7 * 128)
        assert priced(jnp.float64, hopper, forms) == priced(jnp.bfloat16, hopper, forms) == Work(
            operations=128)
        assert priced(jnp.float32, tpu, forms) == Work(operations=128)
    assert priced(jnp.float32, hopper, None) == Work(exponentials=128, operations=6 * 128)
    assert priced(jnp.float32, tpu, None) == Work(operations=128)
    assert priced(jnp.int32, hopper, emission.ACCURATE_FORMS) == Work(integer_operations=128)


@pytest.mark.parametrize("forms", [None, emission.ACCURATE_FORMS], ids=["xla", "kernel"])
def test_an_integer_power_prices_as_its_multiplies_and_a_negative_ones_division(forms):
    """`x ** y` issues as its lowering does: repeated squaring's multiplies (`x ** 2` one, `x ** 5` three:
    x², x⁴, x⁴·x), and a negative power those beside the reciprocal (`x ** -1` an fp32 division of one by x:
    XLA's div.rn.f32, a kernel's div.full.f32), never one operation whatever its exponent (row 12948)."""
    hopper = generation.gpu_target("sm90")
    row = jax.ShapeDtypeStruct((128,), jnp.float32)

    def priced(primitive, operands, **params) -> Work:
        return emission.operation_work(primitive, [row] * operands, [row], params, hopper, forms=forms)

    multiply, divide = priced(lax.mul_p, 2), priced(lax.div_p, 2)
    assert priced(lax.integer_pow_p, 1, y=2) == multiply
    assert priced(lax.integer_pow_p, 1, y=5) == multiply + multiply + multiply
    assert priced(lax.integer_pow_p, 1, y=-1) == divide
    assert priced(lax.integer_pow_p, 1, y=-2) == multiply + divide


@pytest.mark.parametrize("approx", [False, True], ids=["accurate", "approximate"])
def test_a_kernels_erf_and_atan2_issue_their_polynomials(approx):
    """A Mosaic GPU kernel's fp32 erf issues the polynomial its PTX holds an element whatever `approx_math`
    (math.erf: one ex2.approx beside 21 fp32 instructions, its FMAs, selects and compares, and two integer
    ones), and its atan2 a reciprocal's MUFU and a division's form beside 30 fp32 instructions and three
    integer ones (FS-ERF-FORMS1, sm90's PTX), as a traced kernel's count reads them (`launch_work`): never
    one operation an element, nor unpriced (row 12426, whose fork patch lowers both at warpgroup semantics).
    A bfloat16 one is unmeasured: its erf one operation an element, its atan2 unpriced (the review of
    lane/toolkit 8e40bc612)."""
    def work(operation, dtype) -> Work:
        row = jax.ShapeDtypeStruct((128,), dtype)

        def body(rows, out, staged):
            staged[...] = operation(rows[...])
            out[...] = staged[...]

        launch = plgpu.kernel(body, out_type=row, num_threads=1, thread_name="wg",
                              scratch_types=[plgpu.SMEM((128,), dtype)],
                              compiler_params=plgpu.CompilerParams(approx_math=approx))
        traced = jax.make_jaxpr(launch)(row).jaxpr
        (kernel,) = [equation for equation in programs.equations(traced)
                     if equation.primitive in programs.NATIVE_KERNELS]
        return emission.launch_work(kernel, Stated(steps=0, bytes_accessed=0))

    with generation.assumed("sm90"):
        copied = work(lambda rows: rows, jnp.float32)
        erf = work(lax.erf, jnp.float32)
        atan2 = work(lambda rows: lax.atan2(rows, rows + 1), jnp.float32)
        narrow = {name: work(operation, jnp.bfloat16) for name, operation in (
            ("copied", lambda rows: rows), ("erf", lax.erf), ("atan2", lambda rows: lax.atan2(rows, rows)))}
    added = {unit: (getattr(erf, unit) - getattr(copied, unit), getattr(atan2, unit) - getattr(copied, unit))
             for unit in ("exponentials", "operations", "integer_operations", "unpriced_operations")}
    # atan2's divisor, `rows + 1`, an fp32 add an element beside its form.
    assert added == {"exponentials": (128, 2 * 128), "operations": (21 * 128, (30 + 7 + 1) * 128),
                     "integer_operations": (2 * 128, 3 * 128), "unpriced_operations": (0, 0)}, added
    assert narrow["erf"].operations - narrow["copied"].operations == 128, narrow
    assert narrow["atan2"].unpriced_operations - narrow["copied"].unpriced_operations == 128, narrow


def test_xlas_fp32_log_issues_more_than_its_division_and_its_exponential():
    """XLA's own fp32 logarithm is libdevice's polynomial, no MUFU at all: nineteen fp32 instructions, a
    conversion and four integer ones an element, more issue than its IEEE division's MUFU.RCP and six or its
    exponential's MUFU.EX2, its range reduction's six and a shift, each more than a square root's MUFU.RSQ
    beside two FMULs and an FSETP (the SASS of XLA's fusions for an H100 and an A100 alike, M-FS-78). So the
    algebra takes a log over a division only where it saves one."""
    hopper = generation.gpu_target("sm90")
    row = jax.ShapeDtypeStruct((128,), jnp.float32)

    def issued(primitive, operands) -> float:
        return cost.issued(emission.operation_work(primitive, [row] * operands, [row], {}, hopper))

    assert issued(lax.log_p, 1) > max(issued(lax.div_p, 2), issued(lax.exp_p, 1))
    assert min(issued(lax.div_p, 2), issued(lax.exp_p, 1)) > issued(lax.sqrt_p, 1)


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


def test_a_value_nothing_reads_issues_nothing_and_leaves_the_product_it_read_to_fuse():
    """A pure value no instruction the body keeps reads, through any chain of them (a step's index tiles no
    mask reads; a multiply of its logits no one reads), is none its lowering emits (MLIR's canonicalization
    and LLVM's dead-code elimination; row 14308: none of a GH200 forward's in M-NA-41's executed SASS): it
    issues nothing, and the product it read, read now by an add alone, is one FFMA with it."""
    row = jax.ShapeDtypeStruct((1, 128), jnp.float32)

    def body(x, y, z):
        product = x * y
        unread = (product * 2.0 > z) & (lax.iota(jnp.int32, 128) + 1 < 64)
        del unread
        return product + z

    work = _emitted(body, row, row, row).roles[0].fixed
    assert (work.operations, work.fused_multiply_adds, work.integer_operations) == (128, 128, 0), work


def test_a_walk_issuing_one_warp_a_scheduler_waits_each_instructions_dependent_latency():
    """A GH200 program of one warpgroup, one resident a multiprocessor, issues one warp a scheduler: each of
    its instructions waits the one before it (`Multiprocessor.issue_interval`, 4.6 clocks: M-NA-21's decode
    walk at one warp a scheduler, 4.56, and M-FS-70's KDA intra at two, 57% not issued, 4.65), so its walk
    takes its issue slots 4.6 times over, beyond its ALU's 2; twice the programs of the same work, two
    resident, issue two warps a scheduler and take the same time (M-NA-21: K64 at two resident 309 us
    against K128 at one 346 us, the same bytes in flight). An RTX 3090's interval unmeasured, its walk is
    its units'."""
    hopper, unmeasured = generation.gpu_target("NVIDIA GH200 480GB"), generation.gpu_target("sm86")
    program = Work(integer_operations=128 * 1000)

    def launched(target, count: int, resident: int, warps: float) -> float:
        work = Work(integer_operations=program.integer_operations * count, kernels=1)
        return cost.launch_seconds(work, count, target, resident=resident, warps=warps)

    sms, issue = hopper.multiprocessors, cost.rates(hopper, device=False).issue
    assert sms is not None and issue is not None
    slots, launch = program.integer_operations / issue, hopper.launch_seconds or 0.0
    # One warp a scheduler waits the interval each instruction; two, each its half, a multiprocessor's two.
    assert launched(hopper, sms, 1, 4) == slots * 4.6 + launch
    assert launched(hopper, 2 * sms, 2, 4) == 2 * (slots * (4.6 / 2)) + launch
    # Three a multiprocessor at two resident: a wave of two, then one alone (the review of lane/toolkit
    # 61dd3c7d2).
    assert launched(hopper, 3 * sms, 2, 4) == 2 * (slots * (4.6 / 2)) + slots * 4.6 + launch
    filled = unmeasured.multiprocessors or 1
    assert launched(unmeasured, filled, 1, 4) == launched(unmeasured, filled, 1, 0)


def test_a_walks_issue_latency_follows_the_warps_its_steps_spread_over():
    """A GH200 program of two warpgroups walking a row doubled a step, its trips its data's (a while
    loop's), one program a multiprocessor (`emission.warps_of`, `cost.latency_bound`): one warpgroup walking
    S steps beside an idle one issues over 4 warps; two walking S steps each (S twice over, every consumer's
    steps stated, `cost.Stated.steps`) over 8; two splitting S over 8, each warp's chain half, the least
    bound."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    rates = cost.rates(target, device=False)
    row = jax.ShapeDtypeStruct((128,), jnp.float32)
    trips = jax.ShapeDtypeStruct((1,), jnp.int32)

    def priced(*, both: bool, steps: int) -> tuple[float, float]:
        def body(trips_ref, x_ref, o_ref):
            def step(index, row):
                mosaic.step_index(index)
                return row * 2.0

            def walk():
                o_ref[...] = lax.fori_loop(0, trips_ref[0], step, x_ref[...])

            if both:
                walk()
            else:
                pl.when(lax.axis_index("wg") == 0)(walk)

        launch = plgpu.kernel(body, out_type=row, num_threads=2, thread_name="wg")
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=steps, bytes_accessed=0)))(trips, row)
        (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                     if "cost_estimate" in equation.params]
        warps = emission.warps_of(kernel)
        work = emission.work_of(kernel)
        assert warps is not None and work is not None
        return warps, cost.latency_bound(work, rates, target, held=warps)

    one, alone = priced(both=False, steps=64)
    both, twice = priced(both=True, steps=128)
    split, halved = priced(both=True, steps=64)
    assert (one, both, split) == (4, 8, 8), (one, both, split)
    # Each warpgroup's work outside its walk (a guard's cast) shares its program's warps, so the bounds
    # differ by it; their steps' chains order them (the exact arithmetic, `test_a_walk_issuing_one_warp_*`).
    assert halved < twice and halved < alone, (alone, twice, halved)


def test_a_launch_states_the_residency_its_plan_compiled_it_for():
    """A Mosaic GPU launch compiled for two programs a multiprocessor (`mosaic.compiler_params(resident=2)`,
    its `min_blocks_per_sm`) states it (`emission.resident_of`), at which its launch prices
    (`cost.launch_seconds`): a grid of two programs a GH200 multiprocessor, issue-bound, prices as one wave
    of two, apart from two waves of one; one compiled for none states one (row 4123: the KDA
    recurrence's launches priced at one resident where their plans ran two, M-FS-73b's join median 0.65
    against 0.78 at their plans')."""
    from dew.nn.kernels.templates import mosaic as mosaic_templates

    target = generation.gpu_target("NVIDIA GH200 480GB")
    assert target.multiprocessors is not None
    row = jax.ShapeDtypeStruct((128,), jnp.float32)

    def doubled(x_ref, o_ref):
        o_ref[...] = lax.fori_loop(0, 64, lambda index, value: value * 2.0 + 1.0, x_ref[...])

    def launched(params):
        launch = plgpu.kernel(doubled, out_type=row, grid=(2 * target.multiprocessors,), grid_names=("p",),
                              num_threads=1, thread_name="wg", compiler_params=params)
        counted = emission.costed(launch, Stated(steps=0, bytes_accessed=0))
        (kernel,) = [equation for equation in programs.equations(jax.make_jaxpr(counted)(row).jaxpr)
                     if "cost_estimate" in equation.params]
        return kernel

    kernel = launched(mosaic_templates.compiler_params(resident=2))
    assert emission.resident_of(kernel) == 2
    work = emission.work_of(kernel)
    assert work is not None

    def at(resident: int) -> float:
        return cost.launch_seconds(work, emission.launch_programs(kernel), target, resident=resident,
                                   warps=emission.warps_of(kernel) or 0.0)

    assert at(emission.resident_of(kernel)) == at(2) != at(1), (at(1), at(2))
    assert emission.resident_of(launched(None)) == 1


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


def test_a_programs_launches_are_found_in_sequence_and_an_uncounted_one_leaves_them_unknown():
    """A program of two costed launches (`emission.launched_kernels`) holds each with its own count, which a
    price reads (`cost.launch_seconds` of its work, programs and warps), through a call alike; one launch its
    emission does not count, or launches under a scan (the review of lane/toolkit 61dd3c7d2), leave the
    program's launches unknown, never none."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    row = jax.ShapeDtypeStruct((128,), jnp.float32)

    def doubled(x_ref, o_ref):
        o_ref[...] = lax.fori_loop(0, 8, lambda index, value: value * 2.0, x_ref[...])

    launch = plgpu.kernel(doubled, out_type=row, num_threads=1, thread_name="wg")
    counted = emission.costed(launch, Stated(steps=8, bytes_accessed=1024))
    traced = jax.make_jaxpr(lambda x: counted(counted(x)))(row).jaxpr
    kernels = [equation for equation in programs.equations(traced) if "cost_estimate" in equation.params]
    each = [cost.launch_seconds(emission.work_of(kernel), emission.launch_programs(kernel), target,
                                resident=emission.held_of(kernel, target),
                                warps=emission.warps_of(kernel) or 0.0) for kernel in kernels]
    found = emission.launched_kernels(traced)
    assert found is not None and [equation for equation, _ in found] == kernels, found
    assert [cost.launch_seconds(launched.work, emission.launch_programs(equation), target,
                                warps=launched.warps) for equation, launched in found] == each

    def halved(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 0.5

    # A launch of a body no costed launch traced (one that did answers with its count, `work_of`).
    alone = plgpu.kernel(halved, out_type=row, num_threads=1, thread_name="wg")
    uncounted = jax.make_jaxpr(lambda x: alone(counted(x)))(row).jaxpr
    assert emission.launched_kernels(uncounted) is None
    # Through a call, its launches; under a scan, whose trips no sequence states, unknown.
    called = emission.launched_kernels(jax.make_jaxpr(jax.jit(lambda x: counted(counted(x))))(row).jaxpr)
    assert called is not None and [launched.work for _, launched in called] == [
        launched.work for _, launched in found]
    scanned = jax.make_jaxpr(lambda x: lax.scan(lambda carry, _: (counted(carry), None), x, None,
                                                length=4)[0])(row).jaxpr
    assert emission.launched_kernels(scanned) is None


@pytest.mark.parametrize(("generation_name", "lanes"), [("sm80", 64), ("sm86", 128), ("sm89", 128),
                                                        ("sm90", 128), ("sm100", 128), ("sm120", 128)])
def test_an_fp32_instruction_takes_a_lane_a_clock_a_fused_pair_one(generation_name, lanes):
    """A CUDA multiprocessor's fp32 lanes each run one instruction a clock, an FFMA's two FLOPs or a lone
    add's, maximum's or select's one (`Architecture.vector_per_clock` its lanes' FLOPs, two a lane): 1024
    lone operations take 1024 lane-clocks, and 1024 multiplies with their 1024 fused adds the same, where the
    lanes' FLOP rate priced the lone ones at half (M-FS-70: the KDA intra launch's FMNMX, a quarter of its
    instructions, none fused)."""
    target = generation.gpu_target(generation_name)
    rates = cost.rates(target, device=False)
    alone = cost.units(Work(operations=1024), rates)[0][1]
    paired = cost.units(Work(operations=1024, fused_multiply_adds=1024), rates)[0][1]
    assert alone == paired == 1024 / (lanes * target.loaded_clock_hz), (alone, paired)


def test_a_tpus_vector_units_take_a_fused_pairs_add_as_an_operation_of_its_own():
    """A TPU's VPU rate is calibrated at two operations a multiply-add (`generation._TPUS`), so a pair's add
    (`Work.fused_multiply_adds`) is an operation there beside its multiply, where a CUDA multiprocessor's
    lanes run it within the multiply's FFMA (the review of lane/toolkit 5cbbe66c586, P1)."""
    rates = cost.rates(generation.TARGETS["v5e"], device=False)
    paired = cost.units(Work(operations=1024, fused_multiply_adds=1024), rates)[0][1]
    assert paired == 2048 / rates.cuda, paired


def _multiply_add_or_adds(row, index):
    """A conditional its data decides: a multiply-add an element, or two lone adds an element."""
    return lax.switch(index, [lambda row: row * row + row, lambda row: row + row + row], row)


def test_a_tpu_counts_a_bodys_multiply_adds_as_its_vector_units_run_them():
    """A TPU's VPU runs a multiply and its add as two operations (`generation._TPUS`' calibration), so its
    count fuses none: a conditional of 128 multiply-adds or 256 lone adds keeps 256 operations, where a
    fused branch's credit beside the other's adds priced 384 (the review of lane/toolkit c9307c11146, P1)."""
    with generation.assumed("v5e"):
        fixed = _emitted(_multiply_add_or_adds, _ROW, jax.ShapeDtypeStruct((), jnp.int32)).roles[0].fixed
    assert (fixed.operations, fixed.fused_multiply_adds) == (256, 0), fixed


def _issued_branches(*branches) -> float:
    """The issue slots of a conditional its data decides among `branches`, each of a row and 64 integers."""
    def branched(row, bits, index):
        return lax.switch(index, list(branches), row, bits)

    return cost.issued(_emitted(branched, _ROW, jax.ShapeDtypeStruct((64,), jnp.int32),
                                jax.ShapeDtypeStruct((), jnp.int32)).roles[0].fixed)


def test_an_unknown_branch_takes_the_issue_slots_its_costliest_branch_does():
    """A conditional its data decides, one branch 128 fp32 adds, the other 64 integer xors, issues one
    branch's instructions: the costlier's slots, as a conditional of that branch beside one doing nothing,
    where its units' most taken unit by unit counted both mixes (the review of lane/toolkit c9307c11146,
    P2)."""
    added, xored, kept = (lambda row, bits: (row + row, bits)), (lambda row, bits: (row, bits ^ bits)), (
        lambda row, bits: (row, bits))
    both = _issued_branches(added, xored)
    assert both == max(_issued_branches(added, kept), _issued_branches(kept, xored)), both


def test_an_unknown_branch_prices_the_most_lane_instructions_any_branch_issues():
    """A conditional its data decides, one branch 128 multiply-adds an FFMA each, the other 256 lone adds:
    its lanes run the costlier's 256 instructions, which a credit for the first's pairs, taken unit by unit
    over the branches' most, would cut to 128 (the review of lane/toolkit 5cbbe66c586, P1)."""
    fixed = _emitted(_multiply_add_or_adds, _ROW, jax.ShapeDtypeStruct((), jnp.int32)).roles[0].fixed
    rates = cost.rates(generation.gpu_target("sm90"), device=False)
    assert cost.units(fixed, rates)[0][1] == 256 / rates.cuda, fixed


def test_a_multiprocessor_issues_four_warps_instructions_a_clock_whichever_units_run_them():
    """An H100's four warp schedulers each issue one instruction a clock (CUDA C++ Programming Guide §16.8.1),
    128 threads' a clock: 1024 fp32 operations beside 512 integer ones take 1536 threads' issue slots, 12
    clocks, where each unit alone takes 8 (the lanes' 128 a clock, the ALU's 64); the whole device's schedule
    (XLA's fusion, its units in series) holds no issue slot of its own."""
    target = generation.gpu_target("sm90")
    work = Work(operations=1024, integer_operations=512)
    seconds = cost.units(work, cost.rates(target, device=False))[0]
    assert max(seconds) == 1536 / (128 * target.loaded_clock_hz), seconds
    device = sum(cost.units(work, cost.rates(target, device=True))[0])
    per_device = target.loaded_clock_hz * target.multiprocessors
    assert device == 1024 / (128 * per_device) + 512 / (64 * per_device), device


@pytest.mark.parametrize("generation_name", ["sm75", "sm80", "sm86", "sm89", "sm90", "sm100", "sm120"])
@pytest.mark.parametrize("field", ["integer_operations", "integer_multiply_adds"])
def test_a_gpus_integer_work_is_priced_on_every_cuda_generation(field, generation_name):
    """128 integer operations (the ALU's add, shift, logic and comparison) or integer multiply-adds (the FMA
    pipe's IMAD) cost a multiprocessor time on every CUDA generation from Turing to consumer Blackwell, none
    of them left at no rate: the CUDA C++ Best Practices Guide 13.5's §12.1.1 Table 5 states 64 a clock for
    shift, logic and mad.lo.s32 on compute capabilities 7.5 to 12.1 alike, where a B200's and an RTX PRO
    6000's were unread, their packed NVFP4 decode and integer multiplies priced at nothing (rows 11806,
    11843)."""
    rates = cost.rates(generation.gpu_target(generation_name), device=False)
    seconds, unpriced = cost.units(Work(**{field: 128}), rates)
    assert sum(seconds) > 0 and not any(unpriced), (seconds, unpriced)


@pytest.mark.parametrize("longest, span", [(None, 10 / 3), (4, 4)])
def test_a_launchs_span_is_its_longest_programs_walk_where_its_programs_walk_unequal_shares(longest, span):
    """A launch of three programs walking ten steps among them: its span, the dependent steps on its critical
    path, is the most one program walks where the launch states it (`cost.Stated.longest`: a causal walk's
    tiles split 3, 3 and 4), else their mean, where the mean of unequal walks read 10 / 3 (base review
    14020e321 F3)."""
    def body(x_ref, o_ref):
        o_ref[...] = x_ref[...]

    launch = plgpu.kernel(body, out_type=_ROW, grid=(3,), grid_names=("programs",))
    stated = Stated(steps=10, bytes_accessed=0, longest=longest)
    traced = jax.make_jaxpr(emission.costed(launch, stated))(_ROW)
    (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                 if "cost_estimate" in equation.params]
    assert emission.work_of(kernel).span == span


def test_launch_seconds_shares_sm_units_overlaps_paths_and_prices_integer_work():
    """`cost.launch_seconds` (rows 10793, 10809, 10810):
    1. Integer-only `Work` at `programs = multiprocessors + 1` and `resident = 1` prices launch latency
       plus two waves of per-program integer work at one SM's integer rate.
    2. Co-resident programs (`resident = 2`) share one SM's throughput units (`ceil(n / SMs)` times
       per-program unit time, not divided by `resident`) while overlapping dependent paths (`ceil(n /
       (SMs * resident))` waves of `path`)."""
    target = generation.gpu_target("sm90")
    sms = target.multiprocessors
    assert sms is not None
    launch = target.launch_seconds or 0.0
    sm_rates = cost.rates(target, device=False)
    assert sm_rates.integer is not None and sm_rates.tensor is not None

    # 1. Integer-only work across sms + 1 programs (two waves on the busiest SM).
    total_int = 1e11
    programs = sms + 1
    expected_int = 2 * ((total_int / programs) / sm_rates.integer) + launch
    got_int = cost.launch_seconds(Work(integer_operations=total_int, kernels=1.0), programs, target,
                                  resident=1)
    assert got_int == expected_int, (got_int, expected_int)

    # 2. Throughput-bound work: 176 programs on 132 SMs takes 2 programs on the busiest SM even at
    #    resident=2 (co-resident programs share one SM's tensor cores, not 2x peak).
    total_flops = 1e12
    expected_tput = 2 * ((total_flops / 176) / sm_rates.tensor) + launch
    got_tput_r1 = cost.launch_seconds(Work(flops=total_flops, kernels=1.0), 176, target, resident=1)
    got_tput_r2 = cost.launch_seconds(Work(flops=total_flops, kernels=1.0), 176, target, resident=2)
    assert got_tput_r1 == expected_tput, (got_tput_r1, expected_tput)
    assert got_tput_r2 == expected_tput, (got_tput_r2, expected_tput)

    # 3. Latency/path-bound work: resident=2 overlaps the two programs on the busiest SM into 1 wave.
    path_work = Work(span=1e4, kernels=1.0)
    got_path_r1 = cost.launch_seconds(path_work, 176, target, resident=1)
    got_path_r2 = cost.launch_seconds(path_work, 176, target, resident=2)
    assert got_path_r2 < got_path_r1, (got_path_r2, got_path_r1)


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
    """A launch of `SMs + 1` programs, each adding a 64 x 64 fp32 tile into memory (`plgpu.atomic_add` of a
    loaded tile, which Mosaic GPU lays out strided, two adjacent words a thread): into global memory on an
    A100 (`red.global.add.f32`, a scalar a word) each program's 128 warp instructions make 8 requests each,
    a sector a row of its lanes' words half filled, so its 16 KiB are 1,024 requests
    (`Work.global_reductions`), which an A100 prices at its fitted rate on its busiest multiprocessor, two
    programs' worth whatever their residency; on an H100 (`red.global.add.v2.f32`, the fork's two words a
    lane at once from 0.12.1.post5) half as many instructions of whole sectors, 512 requests
    (`Work.pair_reductions`), priced at its own rate; into shared memory (`red.shared::cta`) none, its bytes
    shared ones."""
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

    def counted(name: str) -> cost.Work:
        with generation.assumed(name):
            traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(tile)
        (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                     if "cost_estimate" in equation.params]
        return emission.work_of(kernel)

    work, paired = counted("sm80"), counted("sm90")
    if memory == "shared":
        assert work.global_reductions == 0 and work.shared_bytes == launched * 64 * 64 * 4
        return
    assert work.global_reductions == launched * 1024 and work.pair_reductions == work.quad_reductions == 0
    assert paired.pair_reductions == launched * 512
    assert paired.global_reductions == paired.quad_reductions == 0
    for gpu, counts in ((ampere, work), (hopper, paired)):
        assert not any(cost.units(counts, cost.rates(gpu, device=False))[1])
    busiest = (2 * ((work.global_reductions / launched) / cost.rates(ampere, device=False).reductions)
               + (ampere.launch_seconds or 0.0))
    for resident in (1, 2):
        priced = cost.launch_seconds(work, launched, ampere, resident=resident)
        assert priced == busiest, (resident, priced, busiest)


def test_a_loop_carry_from_zeros_holds_the_layout_its_trips_yield():
    """A walk's accumulator carried from zeros through a loop of products (an mma.sync walk's dQ tile) holds
    the layout its trips add in, which Mosaic GPU lays the zeros out as (`emission.layouts`), where it held
    none and its atomic adds were priced on no layout (row 14289); a carry its trips yield in another
    layout than it enters holds none, and so does what its body computes of it."""
    tile = jax.ShapeDtypeStruct((64, 128), jnp.float32)

    def walked(x, y):
        def step(_, carry):
            acc, other = carry
            return (acc + plgpu.layout_cast(x, plgpu.Layout.WGMMA),
                    plgpu.layout_cast(other + y, plgpu.Layout.WGMMA_TRANSPOSED))
        return lax.fori_loop(0, 2, step, (jnp.zeros(tile.shape, tile.dtype), plgpu.layout_cast(
            y, plgpu.Layout.WGMMA)))

    traced = jax.make_jaxpr(walked)(tile, tile).jaxpr
    laid = emission.layouts(traced)
    acc, other = traced.outvars
    assert laid[acc] == plgpu.Layout.WGMMA.to_mgpu() and laid.get(other) is None
    (loop,) = [equation for equation in traced.eqns if equation.primitive in (lax.scan_p, lax.while_p)]
    body = (loop.params["jaxpr"] if loop.primitive is lax.scan_p else loop.params["body_jaxpr"]).jaxpr
    *_, entered, entered_other = body.invars
    # Its trials' carries noted nowhere: the body's own at the carries its trips agree on.
    inside = laid.regions[id(loop)]
    assert inside[entered] == plgpu.Layout.WGMMA.to_mgpu() and inside.get(entered_other) is None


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


def _scan_requests(body, row, *inputs):
    launch = plgpu.kernel(body, out_type=row, compiler_params=plgpu.CompilerParams(
        lowering_semantics=plgpu.LoweringSemantics.Lane))
    lowered_for(launch, inputs, "sm90")
    traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(*inputs)
    (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                 if "cost_estimate" in equation.params]
    with generation.assumed("sm90"):
        work = emission.work_of(kernel)
        return work.global_reductions, work.pair_reductions


def test_an_unrolled_scan_prices_each_atomic_add_in_its_own_layout():
    """Two copies of one scan body add the same row, first at two words a lane and then one: on the pin's
    fork the four warps each issue one `.v2.f32` (eight sectors) on the first trip and two scalar `.f32`
    (four sectors each) on the second. The trips contribute to different issue rates."""
    row = jax.ShapeDtypeStruct((256,), jnp.float32)
    wide = plgpu.Layout.WG_STRIDED(row.shape, vec_size=2)
    narrow = plgpu.Layout.WG_STRIDED(row.shape, vec_size=1)

    def body(x_ref, y_ref, o_ref):
        following = plgpu.layout_cast(y_ref[...], narrow)

        def add(value, _):
            plgpu.atomic_add(o_ref, value)
            return following, None

        lax.scan(add, plgpu.layout_cast(x_ref[...], wide), None, length=2, unroll=True)

    assert _scan_requests(body, row, row, row) == (32, 32)


def test_two_calls_of_an_unrolled_scan_keep_their_operand_layouts():
    """Each call adds a row and a splat. Swapping them preserves the row layout at the store;
    neither parameter has a single layout across both calls."""
    row = jax.ShapeDtypeStruct((256,), jnp.float32)
    narrow = plgpu.Layout.WG_STRIDED(row.shape, vec_size=1)

    @jax.jit
    def added(ref, left, right):
        def trip(value, _):
            plgpu.atomic_add(ref, value + right)
            return value, None

        lax.scan(trip, left, None, length=2, unroll=True)

    def body(x_ref, o_ref):
        value = plgpu.layout_cast(x_ref[...], narrow)
        ones = jnp.ones(row.shape, row.dtype)
        added(o_ref, value, ones)
        added(o_ref, ones, value)

    assert _scan_requests(body, row, row) == (4 * 32, 0)


@pytest.mark.parametrize(("start", "requests"), [(0, 32), (2, 36), (None, 36)])
def test_an_atomic_adds_requests_read_its_views_origin_in_a_sector(start, requests):
    """A row of 256 fp32 words added atomically from the strided layout a load takes (two adjacent words a
    lane, one `.v2.f32` add each on a Hopper, the pin's fork) into a view of a 1-D buffer: at its start, 32
    requests, eight a warp's instruction of four; two words in, 36, nine, its lanes' bytes reaching one sector
    more; at a start its program's index sets (any word), the most of the word offsets within a sector it
    may take, 36, a bound (`emission._view`, row 14289); every one a pair's, none a scalar's."""
    row = jax.ShapeDtypeStruct((256,), jnp.float32)

    def body(x_ref, o_ref):
        at = lax.axis_index("programs") if start is None else start
        plgpu.atomic_add(o_ref.at[pl.ds(at, 256)], x_ref[...])

    launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((512,), jnp.float32), grid=(1,),
                          grid_names=("programs",), compiler_params=plgpu.CompilerParams())
    traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(row)
    (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                 if "cost_estimate" in equation.params]
    with generation.assumed("sm90"):
        work = emission.work_of(kernel)
    assert work.pair_reductions == requests and work.global_reductions == work.quad_reductions == 0


def test_a_load_an_inlined_body_takes_holds_the_layout_its_arguments_state():
    """A tile loaded and handed to an inlined body whose arguments state its layout (WGMMA) holds that
    layout, as Mosaic GPU loads it, not the strided one a load nothing states takes (`provenance._stated`;
    row 14289's review)."""
    tile = jax.ShapeDtypeStruct((64, 128), jnp.bfloat16)

    def body(x_ref, o_ref, staged, ready):
        plgpu.copy_gmem_to_smem(x_ref, staged, ready)
        plgpu.barrier_wait(ready)
        loaded = staged[...]
        plgpu.inline_mgpu(arg_types=(plgpu.Layout.WGMMA,))(lambda ctx, x: None)(loaded)
        plgpu.atomic_add(o_ref, loaded.astype(jnp.float32))

    launch = plgpu.kernel(body, out_type=jax.ShapeDtypeStruct((64, 128), jnp.float32), grid=(1,),
                          grid_names=("programs",), compiler_params=plgpu.CompilerParams(),
                          scratch_types=[plgpu.SMEM(tile.shape, tile.dtype), plgpu.Barrier()])
    lowered_for(launch, (tile,), "sm90")
    traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(tile)
    (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                 if "cost_estimate" in equation.params]
    # Each of four warps issues 32 vector stores; its lanes cover eight sectors per `.v2.f32`.
    with generation.assumed("sm90"):
        work = emission.work_of(kernel)
    assert (work.global_reductions, work.pair_reductions) == (0, 32 * 4 * 8)


def test_an_inlined_bodys_results_hold_the_layouts_its_return_types_state():
    """An inlined Mosaic GPU body's results (`plgpu.inline_mgpu`, a recurrence's striped exchange) hold the
    layouts its return types state, so an atomic add of one is priced on its lanes: a row of 256 fp32
    words a word a lane, 32 requests, four a warp's instruction, where the strided layout a load takes
    (two words a lane) makes 64 (row 14289)."""
    row = jax.ShapeDtypeStruct((256,), jnp.float32)
    striped = plgpu.Layout.WG_STRIDED((256,), vec_size=1)

    def body(x_ref, o_ref):
        moved = plgpu.inline_mgpu(arg_types=(striped,),
                                  return_type=plgpu.ShapeDtypeStruct((256,), jnp.float32, layout=striped))(
            lambda ctx, x: x)
        plgpu.atomic_add(o_ref, moved(plgpu.layout_cast(x_ref[...], striped)))

    launch = plgpu.kernel(body, out_type=row, grid=(1,), grid_names=("programs",),
                          compiler_params=plgpu.CompilerParams())
    traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(row)
    (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                 if "cost_estimate" in equation.params]
    with generation.assumed("sm90"):
        assert emission.work_of(kernel).global_reductions == 32


def test_a_tma_reduction_counts_its_bytes_at_l2s_reduction_input():
    """A launch adding a 64 x 64 fp32 tile into global memory by a TMA reduction (`copy_smem_to_gmem`'s
    `reduction_op`) counts its 16 KiB among its bulk reductions (`Work.bulk_reductions`), which an H100
    prices at L2's reduction input's peak (21.7 bytes a multiprocessor a clock, M-NA-67-gh200), so it takes
    longer than the same launch storing its tile plainly, where both had priced alike (row 14290); one its
    predicate skips reduces none (the review of K01-90)."""
    hopper = generation.gpu_target("sm90")
    tile = jax.ShapeDtypeStruct((64, 64), jnp.float32)

    def stored(reduction_op, predicate=None):
        def body(x_ref, o_ref):
            def scoped(smem):
                smem[...] = x_ref[...]
                plgpu.commit_smem()
                plgpu.copy_smem_to_gmem(smem, o_ref, reduction_op=reduction_op, predicate=predicate)
                plgpu.wait_smem_to_gmem(0)

            swizzling.run_scoped(scoped, plgpu.SMEM((64, 64), jnp.float32))

        launch = plgpu.kernel(body, out_type=tile, grid=(1,), grid_names=("programs",))
        traced = jax.make_jaxpr(emission.costed(launch, Stated(steps=0, bytes_accessed=0)))(tile)
        (kernel,) = [equation for equation in programs.equations(traced.jaxpr)
                     if "cost_estimate" in equation.params]
        return emission.work_of(kernel)

    added, plain, skipped = stored("add"), stored(None), stored("add", predicate=False)
    assert (added.bulk_reductions, plain.bulk_reductions, skipped.bulk_reductions) == (64 * 64 * 4, 0, 0)
    assert cost.rates(hopper, device=False).bulk_reductions == 21.7 * hopper.loaded_clock_hz
    assert cost.launch_seconds(added, 1, hopper) > cost.launch_seconds(plain, 1, hopper)
