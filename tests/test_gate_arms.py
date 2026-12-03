"""Check 1's arms beside Dew's and its reference (`assert_as_exact`'s `library_fn` and `also`): each is held
as the reference is."""

import contextlib
import itertools
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import without_ynn
from contract_support import normal_drawn
from reference_error import (
    GateFailure,
    Inconclusive,
    UnpairedDraw,
    ahead_arm,
    as_given,
    assert_as_exact,
    seeds_for,
)
from test_reference_error import exact_rows, noised_draw, stacked_arm, stacked_examples
from test_reference_error_written import _cancelling, _combined, _divided, _dividing
from truths_ahead import UNPREPARED, NotTheLibrary, compiled_truths

from dew.nn.kernels import gemm, generation, tuning
from dew.nn.kernels.templates.hooks import Hook


def noised(scale: float, noise: str, own: float = 0.0):
    """An arm of `noised_draw`'s: the value plus `scale` times the draw's noise named `noise` ("mine",
    "theirs", "other"), and `own` times a noise of the arm's own, another at each call."""
    calls = itertools.count()

    @as_given
    def run(x, mine, theirs, other):
        drawn = {"mine": mine, "theirs": theirs, "other": other}[noise]
        return {"value": x + scale * drawn + own * np.random.default_rng(next(calls)).standard_normal(4096)}
    return run


@as_given
def noiseless(x, *_):
    """`noised`'s truth: the value itself."""
    return {"value": x}


@pytest.mark.parametrize("arm", ["library_fn", "also"])
def test_check_1_refuses_a_library_arm_and_a_further_reference_of_more_than_their_inputs(arm):
    """A library arm and a further reference enter a site's verdict as its reference does, so each is run
    again on the first draw's inputs and refused where it gives another value (`UnpairedDraw`): one adding a
    noise of its own, a millionth of the draw's, at every call. The same arms without that noise pass. The
    replay asked this of Dew's arm and of the reference alone, and judged Dew against the others' draws no
    seed pairs."""
    given = {"library_fn": {"library_row": 1543, "library_leaves": ["['value']"]}, "also": {}}[arm]

    def beside(own: float) -> dict:
        other = noised(1.0, "other", own)
        return {arm: other if arm == "library_fn" else {"another": other}, **given}

    assert_as_exact(noised(1.0, "mine"), noised(1.0, "theirs"), noised_draw, "arms of their inputs", seeds=16,
                    truth_fn=noiseless, **beside(0.0))
    with pytest.raises(UnpairedDraw):
        assert_as_exact(noised(1.0, "mine"), noised(1.0, "theirs"), noised_draw, "an arm of its own noise",
                        seeds=16, truth_fn=noiseless, **beside(1e-13))


def test_a_library_arm_leaves_the_leaves_it_does_not_cover_judged_by_their_examples():
    """At a site whose leaves stack independent examples (`examples`), a leaf a library arm's allowance does
    not cover is judged as it is without the arm: by its examples' paired ratios where its pooled ratio
    cannot size it. Beside a library arm that covers another leaf, an equally exact Dew passes at the count
    the site sizes, and a Dew three times off on a fifth of each draw's examples of the uncovered leaf is
    refused, decided. Under the allowance the examples' evidence was dropped for every leaf, the uncovered
    among them, and the site, that leaf's pooled ratio unresolved, was left undecided."""
    def beside(stacked, arm: int):
        """`stacked`'s leaf of stacked examples beside an even leaf, each value's own rounding of one size,
        arm `arm`'s own."""
        @as_given
        def run(x, scale, sizes):
            rng = np.random.default_rng([arm, 7, int(np.asarray(x).view(np.uint32)[0, 0])])
            return {**stacked(x, scale, sizes),
                    "even": np.asarray(x, np.float64) + 1e-7 * rng.standard_normal(x.shape)}
        return run

    @as_given
    def truth(x, scale, sizes):
        return {**exact_rows(x, scale, sizes), "even": np.asarray(x, np.float64)}

    reference, library = beside(stacked_arm(1), 1), beside(stacked_arm(1), 2)
    seeds = seeds_for(stacked_arm(1), stacked_examples, "stacked", truth_fn=exact_rows, dew_fn=stacked_arm(0),
                      examples=True)
    allowed = {"library_fn": library, "library_row": 1543, "library_leaves": ["['even']"]}
    assert_as_exact(beside(stacked_arm(0), 0), reference, stacked_examples, "stacked beside a library arm",
                    seeds=seeds, truth_fn=truth, examples=True, **allowed)
    with pytest.raises(GateFailure) as failed:
        assert_as_exact(beside(stacked_arm(0, 3.0, every=5), 0), reference, stacked_examples,
                        "a fifth three times off", seeds=seeds, truth_fn=truth, examples=True, **allowed)
    assert not isinstance(failed.value, Inconclusive)


def test_stability_arms_reuse_prepared_computations_not_their_host_draws(tmp_path):
    """Prepare a real stability reference on CPU and call its executable from a fresh process. The
    preparing process has a different tier environment, not a different numerical program. Changing
    the mask without changing any input shape must still be refused."""
    import subprocess
    import sys
    from pathlib import Path

    import tier_wire
    from generation_support import node_topology
    from process_support import fresh_environment

    topology = node_topology(tmp_path / "topology.bin", gpu="sm90")
    env = fresh_environment(platforms="cpu", variables={tier_wire.TOPOLOGY: str(topology),
                                                       tier_wire.PREPARE: "1"})

    code = "from test_gate_arms import _prepared_reference; import sys; _prepared_reference(sys.argv[1])"
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=Path(__file__).parent,
                   env=env, check=True)
    _prepared_reference(tmp_path, consume=True)


def _prepared_reference(directory, *, consume=False):
    import dataclasses

    from test_attention_stability import FAMILIES, _cast, _normalized_first
    from truths_ahead import MissingTruth

    family = FAMILIES["values at fp32's largest over 2 equal keys"]
    q, k, v, extra, _ = _cast(family, family.draw)(0)
    # Use exactly representable, unequal values to distinguish a served executable from prepare's zeros.
    v = np.broadcast_to(np.asarray([0, 2], np.float32)[None, :, None, None], v.shape)
    inputs = (q, k, v, extra)
    with compiled_truths(directory, prepare=not consume, stamp="stability"):
        arm = ahead_arm(jax.jit(_normalized_first(family)), "stored equal-key mean")
        got = arm(*inputs)
        if consume:
            np.testing.assert_array_equal(got, np.ones_like(q))
            changed = dataclasses.replace(family, keep=family.keep & (np.arange(2) == 0))
            other = ahead_arm(jax.jit(_normalized_first(changed)), "stored equal-key mean")
            with pytest.raises(MissingTruth):
                other(*inputs)


def test_a_prepared_sites_arms_report_the_routes_their_unprepared_run_reports(tmp_path):
    """A site whose arms its prepare compiled ahead (`truths_ahead.compiled_truths`, a GPU tier part's)
    reports, as its run calls each arm's program, the routes the arm's trace reported where its prepare traced
    it: those the site run unprepared reports. A run calling its executables traced nothing and reported no
    route, so a matrix cell asserting its routes failed on its GPU (row 8374)."""
    draw = normal_drawn(0x8374, (8, 16), (16, 4))

    def dew(rows, matrix):
        return gemm.gemm(rows, matrix, out_dtype=jnp.float32)

    truth = as_given(lambda rows, matrix: np.asarray(rows, np.float64) @ np.asarray(matrix, np.float64))

    def reported(**store) -> set:
        with contextlib.ExitStack() as stack:
            if store:
                stack.enter_context(compiled_truths(tmp_path, stamp="here", **store))
            found = stack.enter_context(generation.routes())
            assert_as_exact(jax.jit(dew), jax.jit(jnp.dot), draw, "a routed product", seeds=16,
                            truth_fn=truth)
        return {(route.choice, route.kernel) for route in found}

    unprepared = reported()
    reported(prepare=True)
    assert unprepared and reported(prepare=False) == unprepared, unprepared


def test_a_site_past_its_prepares_cap_is_named_unprepared_and_not_compiled(tmp_path, monkeypatch):
    """In a part's prepare past its cap (tests/tier_wire.py's `PREPARE_BY`), a site compiles nothing and is
    named unprepared by its label (where `tier_wire.CAPPED`), so a flow's cell of many sites stops at the cap
    (test_gpu_numerics' norm cell, its configs' sites, outlasted its dry prepare's task)."""
    import json
    import time

    import tier_wire

    label = "a site past its cap"
    monkeypatch.setenv(tier_wire.PREPARE_BY, repr(time.monotonic() - 1.0))
    with compiled_truths(tmp_path, prepare=True, stamp="here"):
        assert_as_exact(_combined, _combined, _cancelling, label, seeds=8)
    held = json.loads((tmp_path / UNPREPARED).read_text())
    assert [(reason["where"], reason["cell"]) for reason in held["reasons"]] == [(tier_wire.CAPPED, label)]
    assert not list(tmp_path.rglob("site.json"))


def test_a_site_its_cap_passes_as_it_draws_is_named_unprepared_and_left_untried(tmp_path, monkeypatch):
    """A dry prepare whose cap passes as a site draws stops at its next draw (`tier_wire.stop_past_cap`), so
    one site's draws (a Gemma-sized vocabulary's logits, drawn and widened on the CPU) never outlast what the
    cap keeps for the process's end: the site is named unprepared by its label, untried (its store's
    `preparing`), and nothing of it is kept."""
    import json
    import time

    import tier_wire

    label = "a site whose cap passes as it draws"
    monkeypatch.setenv(tier_wire.PREPARE_BY, repr(time.monotonic() + 600.0))

    def capping(seed):
        monkeypatch.setenv(tier_wire.PREPARE_BY, repr(time.monotonic() - 1.0))
        return _cancelling(seed)

    with compiled_truths(tmp_path, prepare=True, stamp="here") as store:
        assert_as_exact(_combined, _combined, capping, label, seeds=8)
        assert label not in store.tried
    held = json.loads((tmp_path / UNPREPARED).read_text())
    assert [(reason["where"], reason["cell"]) for reason in held["reasons"]] == [(tier_wire.CAPPED, label)]
    assert not list(tmp_path.rglob("site.json"))


def test_a_prepared_sites_reference_as_written_is_prepared_and_fails_dews_arm_in_its_run(tmp_path):
    """The quotient XLA's simplifier rewrites (`test_reference_error_written._divided`), one function as
    both arms, its site prepared into a store (`truths_ahead.compiled_truths`, a GPU tier part's) and run
    from it: its reference compiled as written (`arm_forms._written_twin`) is prepared beside its arms
    compiled alike (`arm_store.armed`), and the run, calling that program, fails Dew's arm against it as a
    site run unprepared does, nothing of the site run unprepared."""
    label = "a prepared quotient XLA's simplifier rewrites"
    with compiled_truths(tmp_path, prepare=True, stamp="here"):
        assert_as_exact(_divided, _divided, _dividing, label, seeds=8)
    with compiled_truths(tmp_path, prepare=False, stamp="here"), pytest.raises(GateFailure):
        assert_as_exact(_divided, _divided, _dividing, label, seeds=8)
    assert not (tmp_path / UNPREPARED).exists()


def test_a_compile_only_gpu_prepare_holds_a_reference_of_its_own_compiler_options_whole(tmp_path,
                                                                                         monkeypatch):
    """A reference compiled with its own compiler options (`without_ynn`'s, as cuBLASLt's is,
    `generation_support.cublas_compiled`) prepared by a compile-only sm90 GPU-tier part
    (`truths_ahead.prepared`): held whole and read as itself, it prepares, where the store's read of whether
    its program calls the host traced it inside another trace, which its options refuse (row 12062, #8613:
    "`compiler_options` can only be passed to top-level `jax.jit`")."""
    import generation_support
    import model_flows
    import tier_wire
    from truths_ahead import prepared

    monkeypatch.setenv(model_flows.TOPOLOGY, str(generation_support.node_topology(tmp_path / "topology.bin",
                                                                                   gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")

    def product(rows, matrix):
        return jnp.dot(rows, matrix, preferred_element_type=jnp.float32)

    truth = as_given(lambda rows, matrix: np.asarray(rows, np.float64) @ np.asarray(matrix, np.float64))
    reference = without_ynn(product, compiler_options={"xla_gpu_enable_triton_gemm": False})
    with prepared(tmp_path / "store", stamp="whole", target=generation_support.node_target()):
        assert_as_exact(jax.jit(product), reference, normal_drawn(0x12062, (64, 32), (32, 16)),
                        "a reference of its own options", seeds=32, truth_fn=truth)
    assert not (tmp_path / "store" / UNPREPARED).exists(), (tmp_path / "store" / UNPREPARED).read_text()


def test_a_prepared_library_arm_holds_its_call_for_the_run_that_loads_it(tmp_path, monkeypatch):
    """A library reference (`generation_support.cublas_compiled`) prepared by a compile-only sm90 GPU-tier
    part holds the library call its executable must make (`library_call`) beside its program, which the run
    that loads the executable checks it by (`truths_ahead.library_checked`), so no compile of its own beside
    the prepared one checks it (row 14096: its check compiled the arm again, natively, on the GPU)."""
    import generation_support
    import model_flows
    import tier_wire
    from truths_ahead import HELD, prepared

    monkeypatch.setenv(model_flows.TOPOLOGY, str(generation_support.node_topology(tmp_path / "topology.bin",
                                                                                   gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")

    def product(rows, matrix):
        return jnp.dot(rows, matrix, preferred_element_type=jnp.float32)

    draw = normal_drawn(0x14096, (64, 32), (32, 16))
    truth = as_given(lambda rows, matrix: np.asarray(rows, np.float64) @ np.asarray(matrix, np.float64))
    reference = generation_support.cublas_compiled(product, "__cublas$lt$matmul")
    with prepared(tmp_path / "store", stamp="library", target=generation_support.node_target()):
        assert_as_exact(jax.jit(product), reference, draw, "a library reference", seeds=32, truth_fn=truth)
    calls = {record.get("library_call") for held in (tmp_path / "store").glob(f"*/{HELD}")
             for record in pickle.loads(held.read_bytes()).values()}
    assert ("__cublas$lt$matmul", "gpu") in calls, calls


def _lapack_cholesky(matrices):
    """A Cholesky factor's lower triangle, as LAPACK's `potrf` gives it on a CPU (one custom call)."""
    return jnp.linalg.cholesky(matrices)


def _spd(seed):
    """A seed's symmetric positive definite matrix, `a a^T + 8 I` of a standard normal `a`."""
    a = np.random.default_rng(seed).standard_normal((8, 8)).astype(np.float32)
    return (a @ a.T + 8 * np.eye(8, dtype=np.float32),)


def _dot(rows, matrix):
    """`rows @ matrix`, XLA's own dot on a CPU."""
    return jnp.dot(rows, matrix)


def _widened_dot(rows, matrix):
    """`rows @ matrix` in float64."""
    return np.asarray(rows, np.float64) @ np.asarray(matrix, np.float64)


LIBRARY_ARMS = {
    "its call made": (_lapack_cholesky, _spd, "potrf",
                      as_given(lambda m: np.linalg.cholesky(np.asarray(m, np.float64)))),
    "its call not made": (_dot, normal_drawn(0x14096, (16, 8), (8, 4)), "__cublas$lt$matmul",
                          as_given(_widened_dot))}
"""A library arm on this process's CPU, its program, draw, the call it is marked to make (`potrf` LAPACK's,
named by jaxlib for float32) and its truth: one whose executable makes the call, one whose does not."""


@pytest.mark.skipif(jax.default_backend() != "cpu",
                    reason="a store prepares on the process's default devices; these arms' marks are a CPU's")
@pytest.mark.parametrize("reached", [True, False])
@pytest.mark.parametrize("case", LIBRARY_ARMS)
def test_a_library_arm_is_held_to_its_call_on_the_executable_its_run_runs(tmp_path, monkeypatch, case,
                                                                          reached):
    """A library arm marked for a CPU (`truths_ahead.library_arm`), in a process whose devices are a CPU's,
    is held to its call on the executable its run runs: the prepared one as its run loads it (`reached`,
    `CompiledTruths._site`), or, where its prepare stopped past its cap before the site, its run's own
    compile (`arm_store._library_checked`). An arm whose executable makes its call (LAPACK's Cholesky) runs;
    one whose does not (XLA's own dot marked as cuBLAS's) is refused (train 1472's review: an arm at a site
    its prepare did not reach ran unchecked; its check read an executable no run loaded)."""
    import time

    import tier_wire
    from jaxlib.lapack import build_lapack_fn_target
    from truths_ahead import library_arm

    fn, draw, call, truth = LIBRARY_ARMS[case]
    call = build_lapack_fn_target(f"{call}_ffi", np.float32) if call == "potrf" else call
    reference = library_arm(jax.jit(fn), call, platform="cpu")
    label = f"a library arm, {case}"
    with monkeypatch.context() as capped:
        if not reached:
            capped.setenv(tier_wire.PREPARE_BY, repr(time.monotonic() - 1.0))
        with compiled_truths(tmp_path, prepare=True, stamp="here"):
            assert_as_exact(jax.jit(fn), reference, draw, label, seeds=8, truth_fn=truth)
    with compiled_truths(tmp_path, prepare=False, stamp="here"):
        if case == "its call made":
            assert_as_exact(jax.jit(fn), reference, draw, label, seeds=8, truth_fn=truth)
        else:
            with pytest.raises(NotTheLibrary):
                assert_as_exact(jax.jit(fn), reference, draw, label, seeds=8, truth_fn=truth)


def test_a_written_twin_of_a_cublas_reference_keeps_its_compiler_options():
    """A library reference compiled with its caller's `compiler_options`
    (`generation_support.cublas_compiled`'s `CUBLAS`, Triton GEMMs off) keeps them on its twin as written,
    live (`arm_forms._written_twin`) and as a compile-only GPU's prepare compiles a held arm
    (`arm_store._arm_compile`): an sm90 FP8 dot stays cuBLASLt's `__cublas$lt$matmul$f8`, where dropping them
    let XLA's Triton GEMM take it as a split-K fusion (rows 12983, 12984). An arm of no options of its own
    compiles as written alone."""
    import generation_support
    from arm_arithmetic import Unrewritten, Written, as_written
    from arm_forms import _Paired, _written_twin, own_options
    from arm_store import _arm_compile, _arm_program
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import _device

    from dew.telemetry.instrumentation import hlo_instructions

    def fp8_dot(lhs, rhs):
        return jnp.dot(lhs, rhs, precision=jax.lax.Precision.DEFAULT, preferred_element_type=jnp.float32)

    shapes = (jax.ShapeDtypeStruct((256, 128), jnp.float8_e4m3fn),
              jax.ShapeDtypeStruct((128, 256), jnp.float8_e4m3fn))
    drawn = tuple(np.zeros(each.shape, each.dtype) for each in shapes)
    reference = without_ynn(fp8_dot, compiler_options=generation_support.CUBLAS)
    def written(twin) -> Written:
        held = twin.without if isinstance(twin, _Paired) else twin
        assert isinstance(held, Unrewritten) and isinstance(held.wrapped, Written), held
        return held.wrapped

    live = written(_written_twin(jax.jit(fp8_dot), reference))
    plain_live = written(_written_twin(jax.jit(fp8_dot), jax.jit(fp8_dot)))
    assert own_options(jax.jit(fp8_dot)) is None

    mesh = _device("sm90")
    placed = tuple(jax.ShapeDtypeStruct(each.shape, each.dtype, sharding=NamedSharding(mesh, PartitionSpec()))
                   for each in shapes)

    def targets(compiled) -> set[str]:
        with generation.assumed("sm90"), jax.set_mesh(mesh):
            executable = compiled.trace(*placed).lower().compile()
        return {each.target for each in hlo_instructions(executable).values()} - {""}

    def held(arm):
        # The arm as a prepare holds its twin as written (`arm_store._arm_program`) and compiles it.
        programs, holding = {}, {}
        _arm_program(programs, holding, "reference", arm, drawn, reference=True, written=True)
        [(program, _)] = programs.values()
        return _arm_compile(jax.jit, as_written("gpu"))(program, out_shardings=None)

    with generation.assumed("sm90"), jax.set_mesh(mesh):
        live_program, plain_program = live.program("gpu"), plain_live.program("gpu")
    # The live twin's program and a prepare's held arm compile the reference's cuBLASLt FP8 product; the
    # same arm of no options of its own takes XLA's own GEMM as written.
    cublas = {"__cublas$lt$matmul$f8"}
    assert targets(live_program) == targets(held(reference)) == cublas
    assert targets(plain_program) == targets(held(jax.jit(fp8_dot))) != cublas


def test_an_arm_of_the_cpu_lanes_options_is_built_by_where_its_calls_are_placed():
    """`arm_forms.without_ynn` takes XLA:CPU's options (WITHOUT_YNN) where the context places its calls on a
    CPU, and none where it places them on a GPU, whatever the process's default backend: a GPU tier part's
    prepare, a CPU process placing on its compile-only GPU, builds the arm its run on the GPU builds, which
    the gate's statement names alike (`truths_ahead.arm_role`); keyed on the default backend, the prepare's
    arm held YNNPACK's options and its run's none, and the run found no program (MissingTruth, the review of
    row 8075's conversion)."""
    from arm_forms import without_ynn
    from truths_ahead import arm_role

    def scaled(x):
        return x * 2.0

    plain = arm_role("dew", jax.jit(scaled), "a scaled arm")
    with jax.default_device("gpu"):
        on_a_gpu = arm_role("dew", without_ynn(scaled), "a scaled arm")
    with jax.default_device("cpu"):
        on_a_cpu = arm_role("dew", without_ynn(scaled), "a scaled arm")
    assert on_a_gpu == plain != on_a_cpu


def _summed(x, w):
    """A loss whose gradient an arm takes (the library-function arm witness's)."""
    return jnp.sum(x @ w)


def _scaled_sum(x, w):
    """Another loss (the library-function arm witness's)."""
    return jnp.sum(x @ w) * 2.0


def test_an_arm_of_a_librarys_function_over_the_users_is_named_by_the_users_function():
    """An arm that is a library's function over the user's (`jax.grad`'s, its closure the loss) is named by
    what it holds (`truths_ahead.arm_role`): the containers it reads walked through the user's code and the
    library's closures, not the library's module state (its registries, whose entries no statement holds,
    rows 10064 on: every gradient arm ran unprepared), so one loss's arm is named alike twice and another
    loss's apart."""
    from truths_ahead import arm_role

    one = arm_role("dew", jax.jit(jax.grad(_summed, argnums=(0, 1))), "a gradient")
    assert one is not None
    assert arm_role("dew", jax.jit(jax.grad(_summed, argnums=(0, 1))), "a gradient again") == one
    assert arm_role("dew", jax.jit(jax.grad(_scaled_sum, argnums=(0, 1))), "another gradient") != one


def test_the_arms_arithmetic_is_that_of_where_their_calls_are_placed():
    """Check 1 runs its arms in the arithmetic of where the context places their calls
    (`arm_arithmetic.summed_as_run`): placed on the CPU lane, its fp32 sums (`FP32_SUMS`); placed on a GPU,
    whatever the process's default backend, as a GPU tier part's prepare places them on its compile-only GPU,
    the GPU's own, no preset (row 8580: keyed on the default backend, that prepare traced a cuBLASLt FP8
    arm under the CPU's preset, which compiled it without its default fast accumulation)."""
    from arm_arithmetic import summed_as_run

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.precision import FP32_SUMS

    def preset():
        with summed_as_run():
            return jax.config.jax_default_matmul_precision

    with jax.default_device(jax.devices("cpu")[0]):
        on_a_cpu = preset()
    with jax.default_device(compile_only_gpus("sm90", 1)[0]):
        on_a_gpu = preset()
    assert on_a_cpu == FP32_SUMS and on_a_gpu == jax.config.jax_default_matmul_precision


def test_an_arm_ahead_returns_the_launches_of_the_program_it_ran(tmp_path):
    """`ahead_arm(fn, label, launched=True)` outside a part returns its outputs and the launches the program
    it ran took, at every call: its one lowering's, each the launch a trace of the function takes, the second
    call's too, whose program a plain jit would take from its cache and trace no launch for a collector open
    around it (row 9550: a witness retraced a program of its own to see them); a jit of its own compiler
    options (`without_ynn`'s) lowered as itself, never nested in another; and prepared into a store and run
    from it, a plain function's and a whole jit's, its prepare's lowering's launches once, its run's alike (a
    relowering past a spill, a GPU's, keeps its own: `_arm_program`'s `again`, `Whole.lower`)."""
    sizes = np.asarray([128, 128], np.int32)
    rng = np.random.default_rng(9550)
    x = rng.standard_normal((256, 128)).astype(np.float32)
    dy = rng.standard_normal((256, 64)).astype(np.float32)

    def gradient(x, dy):
        return gemm.gemm_t(x.astype(jnp.bfloat16), dy.astype(jnp.bfloat16), jnp.asarray(sizes),
                           out_dtype=jnp.float32, precision="highest", interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="triton"):
        made = [ahead_arm(arm, f"a kernel gradient and its launches, {at}", launched=True)(x, dy)
                for at, arm in enumerate((gradient, gradient, without_ynn(gradient)))]
        with tuning.seen() as traced:
            jax.jit(gradient).trace(x, dy)
        # Prepared and run from its store: the launches its prepare's lowering took, its run's alike.
        stored = []
        for prepare in (True, False):
            with compiled_truths(tmp_path, prepare=prepare, stamp="launched"):
                stored.extend(ahead_arm(arm, f"a stored kernel gradient, {at}", launched=True)(x, dy)[1]
                              for at, arm in enumerate((gradient, without_ynn(gradient))))
    expected = [type(observed.op) for observed in traced]
    assert expected and all([type(observed.op) for observed in launches] == expected
                            for launches in (*(found for _, found in made), *stored))
    np.testing.assert_array_equal(np.asarray(made[0][0]), np.asarray(made[1][0]))


def test_an_arm_whose_launch_takes_a_local_hook_runs_from_its_store(tmp_path):
    """An arm whose launch takes a hook no module holds (a lambda epilogue, which the launch its prepare's
    trace took holds, `tuning.Seen.held`) prepares into its store and runs from it, computing what it does
    outside a part, nothing unprepared: its held record keeps the hook by its name (`truths_ahead.HeldName`),
    which its run never calls (rows 9584, 9600: a held launch refused the store, its arms compiled nothing
    ahead)."""
    from truths_ahead import UNPREPARED

    sizes = np.asarray([128, 128], np.int32)
    rng = np.random.default_rng(9584)
    x = rng.standard_normal((256, 128)).astype(np.float32)
    w = rng.standard_normal((2, 128, 64)).astype(np.float32)

    def doubled(x, w):
        return gemm.gemm(x.astype(jnp.bfloat16), w.astype(jnp.bfloat16), jnp.asarray(sizes),
                         epilogue=Hook(lambda acc: acc * 2), out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm80"), generation.chosen(grouped_matmul="triton"):
        expected = np.asarray(ahead_arm(doubled, "a doubled product")(x, w))
        with compiled_truths(tmp_path, prepare=True, stamp="hooked"):
            ahead_arm(doubled, "a doubled product, stored")(x, w)
        with compiled_truths(tmp_path, prepare=False, stamp="hooked"):
            found = np.asarray(ahead_arm(doubled, "a doubled product, stored")(x, w))
    assert not (tmp_path / UNPREPARED).exists(), (tmp_path / UNPREPARED).read_text()
    np.testing.assert_array_equal(found, expected)


def test_a_held_records_source_traceback_is_held_as_none():
    """A source traceback a site's held record holds (a held launch's equation's, beside its program), which
    pickle refuses, is held as none (`truths_ahead._held_bytes`), never refusing the store (row 12665:
    test_algebra_fusion's normed prologues failed their dry prepare with 'cannot pickle
    jaxlib._jax.Traceback objects')."""
    import truths_ahead
    from jax._src.lib import xla_client

    traceback = xla_client.Traceback.get_traceback()
    assert traceback is not None
    held = pickle.loads(truths_ahead._held_bytes({"launches": [{"where": traceback, "kept": 3}]}))
    assert held == {"launches": [{"where": None, "kept": 3}]}


def test_a_held_function_pickle_refuses_by_its_type_is_held_by_its_name(monkeypatch):
    """A function in a site's held record that pickle refuses with a TypeError (a closure holding a jaxlib
    Traceback, as a fused GEMM's hook does) is held by its name like one pickle cannot name, never refusing
    the store (a dry prepare of tests/test_gpu_gemm.py: its fused cells went unprepared, row 12665)."""
    import copyreg
    import types

    import truths_ahead

    def hook(acc):
        return acc

    def refused(function):
        raise TypeError(function)

    monkeypatch.setitem(copyreg.dispatch_table, types.FunctionType, refused)
    held = pickle.loads(truths_ahead._held_bytes({"hook": hook}))
    assert held == {"hook": truths_ahead.HeldName(f"{hook.__module__}.{hook.__qualname__}")}


def test_an_arm_ahead_called_again_at_its_program_in_a_prepare_reuses_it_and_refuses_another(tmp_path):
    """An arm with no site called twice in one prepare at one program (two draws of one shape): the second
    call gives the first's zeros and launches, compiling nothing again, and a call of its label at other
    inputs' shapes, or placed on the host, is refused; its run executes each call's own inputs (row 9550's
    witness's cache)."""
    def doubled(x):
        return x * 2

    draws = [np.arange(8, dtype=np.float32) + offset for offset in (0, 100)]
    with compiled_truths(tmp_path, prepare=True, stamp="again") as store:
        arm = ahead_arm(doubled, "one program, two draws")
        prepared = [arm(x) for x in draws]
        with pytest.raises(ValueError):
            arm(np.arange(4, dtype=np.float32))
        # The same function and label placed on the host: another program (head review).
        with pytest.raises(ValueError):
            ahead_arm(doubled, "one program, two draws", host=True)(draws[0])
    assert len(store.arms) == 1 and all(not np.any(made) for made in prepared)
    with compiled_truths(tmp_path, prepare=False, stamp="again"):
        ran = [ahead_arm(doubled, "one program, two draws")(x) for x in draws]
    for x, made in zip(draws, ran, strict=True):
        np.testing.assert_array_equal(np.asarray(made), x * 2)



class _Marked:
    """A test's markers as pytest's item reads them (`get_closest_marker`), the conftest's hook's only read
    of it (the prepare skip witnesses'): each name's mark, its reason given."""

    def __init__(self, *names: str):
        self.names = names

    def get_closest_marker(self, name: str):
        return getattr(pytest.mark, name)(reason="the witness's").mark if name in self.names else None


def test_a_gpu_parts_prepare_skips_what_its_run_skips_by_backend(monkeypatch):
    """A GPU tier part's prepare (`tier_wire.preparing`) skips a test its GPU run skips by its backend
    marker, a TPU's or the CPU lane's, and prepares one marked for a GPU or unmarked (tests/conftest.py's
    `pytest_runtest_setup`): prepared where its run skips it, a test computed there and was filed
    unprepared (row 10169's cells, the TPU's ways of test_algebra_scaled)."""
    import lane_environment
    import conftest
    import tier_wire

    monkeypatch.setenv(tier_wire.PREPARE, "1")
    monkeypatch.delenv(lane_environment.USERS_ARITHMETIC, raising=False)
    for backend in ("tpu", "cpu"):
        with pytest.raises(pytest.skip.Exception):
            conftest.pytest_runtest_setup(_Marked(backend))
    conftest.pytest_runtest_setup(_Marked("gpu"))
    conftest.pytest_runtest_setup(_Marked())


def test_a_prepares_check_of_its_own_zeros_judges_nothing(monkeypatch, tmp_path):
    """In a GPU tier part's prepare, a failure a test or a flow's cell raises once every site and arm it
    began finished checks the zeros its prepared arms gave (`reference_error.ahead_arm`), which judge
    nothing: its prepare passes it to its run, by one rule for both (`CompiledTruths.judged_its_zeros`,
    tests/conftest.py's `judged_on_zeros`; rows 10169 on: a cell asserting a product's value failed its
    file's prepare; row 10731: the test's rule took assertions alone, the cell's any error). A missing program
    is no such check, nor is a failure whose arm did not finish, one before any arm, nor one outside a
    prepare."""
    import conftest
    import store_wire
    import tier_wire
    import truths_ahead

    with pytest.raises(AssertionError) as checked:
        raise AssertionError
    with pytest.raises(ValueError) as computed:
        raise ValueError
    with pytest.raises(truths_ahead.MissingTruth) as missing:
        raise truths_ahead.MissingTruth
    store = truths_ahead.CompiledTruths(tmp_path, prepare=True, stamp="a", tried={"an arm"}, done={"an arm"})
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    token = store_wire.COMPILED.set(store)
    try:
        assert conftest.judged_on_zeros(checked) and conftest.judged_on_zeros(computed)
        assert not conftest.judged_on_zeros(missing)
        # A cell's rule reads the sites it tried itself: none since `before`, no check of its zeros.
        assert not store.judged_its_zeros(checked.value, frozenset({"an arm"}))
        store.done = set()
        assert not conftest.judged_on_zeros(checked)
    finally:
        store_wire.COMPILED.reset(token)
    monkeypatch.delenv(tier_wire.PREPARE)
    assert not conftest.judged_on_zeros(checked)


def test_a_gpu_parts_prepare_skips_a_test_declared_to_compile_at_run(monkeypatch):
    """A behavioral GPU test with no check-1 site that declares its programs compiled at its run
    (`compiles_at_run`) is skipped by its part's prepare, which has nothing of it to compile ahead, and run
    outside one (tests/conftest.py's `pytest_runtest_setup`): its first computation in a prepare was filed
    as a check-1 site's prepare missed (rows 8310, 8097)."""
    import lane_environment
    import conftest
    import tier_wire

    monkeypatch.delenv(lane_environment.USERS_ARITHMETIC, raising=False)
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with pytest.raises(pytest.skip.Exception):
        conftest.pytest_runtest_setup(_Marked("gpu", "compiles_at_run"))
    monkeypatch.delenv(tier_wire.PREPARE)
    conftest.pytest_runtest_setup(_Marked("compiles_at_run"))


def _machinery_loaded(code: str) -> list[str]:
    """The truths store's machinery (tests/truths_ahead.py, tests/arm_store.py) a fresh CPU process running
    `code` from the tests' directory loaded."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    code += "\nimport json, sys\nprint(json.dumps(sorted({'truths_ahead', 'arm_store'} & set(sys.modules))))"
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, capture_output=True,
                          text=True, check=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    return json.loads(done.stdout.splitlines()[-1])


def test_a_check_one_site_outside_a_gpu_part_loads_none_of_the_stores_machinery():
    """`reference_error`, every check-1 site's module, loads none of the truths store's machinery
    (tests/truths_ahead.py, tests/arm_store.py) until a store is open (`store_wire.COMPILED`, a GPU tier
    part's prepare or run): the CPU lane's tests, which open none, never load it, so its churn re-keys none
    of their rows (the test cache keys a row on each module its test loads; 359 test files loaded it through
    reference_error)."""
    assert _machinery_loaded("import reference_error") == []


def test_a_gpu_flows_cells_outside_a_prepare_load_none_of_the_stores_machinery():
    """A GPU flow's cells run outside a GPU tier part's prepare (`gpu_flow.run_cells`, the CPU lane's flow
    files') load none of the truths store's machinery: each cell's read of the prepare's tried sites asks the
    store's switch (`store_wire.COMPILED`), where it loaded `truths_ahead` first, so a CPU flow file's row
    re-keyed on its churn (row 10826)."""
    flow = "import gpu_flow\ngpu_flow.run_cells([gpu_flow.Cell('a cell', lambda: None)])"
    assert _machinery_loaded(flow) == []


def test_a_draw_on_the_host_chooses_the_hosts_kernels():
    """A draw made on the host (`arm_arithmetic.drawn_on_the_host`) in a process assuming its node's GPU (a
    GPU tier part's prepare) chooses the kernels of the host it computes on, through the gate's one host
    context (`arm_arithmetic.ahead_on_the_host`; row 11678: the draw's own context kept the GPU's kernel
    choices, which would not run on the host, a second owner)."""
    from arm_arithmetic import drawn_on_the_host

    from dew.nn.kernels import generation

    host = generation.device_generation()
    with generation.assumed("sm90"):
        assert drawn_on_the_host(lambda _: generation.device_generation(), 0) == host


def test_a_prepares_failure_inside_a_site_is_recorded_by_its_label(tmp_path):
    """A prepare that fails inside a Check 1 site before it is kept (its draws, its truth's tracing), its
    failure recorded by the suite's hook (tests/conftest.py's `recorded_unprepared`), names that site by its
    label, never by its call's opening line, which two of a test's sites may share (train 1498's F2); one that
    fails outside any site names the text of its innermost line in the test's file."""
    import json

    import pytest
    from conftest import recorded_unprepared

    def failing(seed):
        raise ValueError("a draw that cannot be made")

    test = "tests/test_gate_arms.py::test_a_prepares_failure_inside_a_site_is_recorded_by_its_label"
    with compiled_truths(tmp_path / "inside", prepare=True, stamp="here"):
        with pytest.raises(ValueError) as inside:
            assert_as_exact(_combined, _combined, failing, "a site whose draw fails", seeds=8)
        recorded_unprepared(tmp_path / "inside", test, inside)
    with compiled_truths(tmp_path / "outside", prepare=True, stamp="here"):
        with pytest.raises(ValueError) as outside:
            failing(0)
        recorded_unprepared(tmp_path / "outside", test, outside)
    (inside_reason,) = json.loads((tmp_path / "inside" / UNPREPARED).read_text())["reasons"]
    (outside_reason,) = json.loads((tmp_path / "outside" / UNPREPARED).read_text())["reasons"]
    assert inside_reason["check"] == "a site whose draw fails" and "check" not in outside_reason
    assert outside_reason["site"] == 'raise ValueError("a draw that cannot be made")'
    # A site's failure caught leaves no label on a later failure outside any site (train 1499's F2).
    with compiled_truths(tmp_path / "later", prepare=True, stamp="here"):
        with pytest.raises(ValueError):
            assert_as_exact(_combined, _combined, failing, "a site whose failure is caught", seeds=8)
        with pytest.raises(ValueError) as later:
            failing(1)
        recorded_unprepared(tmp_path / "later", test, later)
    (later_reason,) = json.loads((tmp_path / "later" / UNPREPARED).read_text())["reasons"]
    assert later_reason["site"] == 'raise ValueError("a draw that cannot be made")'
    assert "check" not in later_reason
    # A site's error caught and raised again later, outside any site, names no site: the label it took was its
    # escape's then, not its traceback's now (train 1503).
    with compiled_truths(tmp_path / "again", prepare=True, stamp="here"):
        try:
            assert_as_exact(_combined, _combined, failing, "a site whose error is kept", seeds=8)
        except ValueError as kept:
            caught = kept
        with pytest.raises(ValueError) as again:
            raise caught.with_traceback(None)
        recorded_unprepared(tmp_path / "again", test, again)
    (again_reason,) = json.loads((tmp_path / "again" / UNPREPARED).read_text())["reasons"]
    assert "check" not in again_reason
