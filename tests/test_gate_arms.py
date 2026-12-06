"""Check 1's arms beside Dew's and its reference (`assert_as_exact`'s `library_fn` and `also`): each is held
as the reference is."""


import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import without_ynn
from reference_error import ahead_arm, as_given, assert_as_exact
from truths_ahead import UNPREPARED, compiled_truths

from dew.nn.kernels import gemm, generation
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


def _spd(seed):
    """A seed's symmetric positive definite matrix, `a a^T + 8 I` of a standard normal `a`."""
    a = np.random.default_rng(seed).standard_normal((8, 8)).astype(np.float32)
    return (a @ a.T + 8 * np.eye(8, dtype=np.float32),)


def _dot(rows, matrix):
    """`rows @ matrix`, XLA's own dot on a CPU."""
    return jnp.dot(rows, matrix)


def test_an_arm_of_the_cpu_lanes_options_is_built_by_where_its_calls_are_placed():
    """`arm_forms.without_ynn` takes XLA:CPU's options (WITHOUT_YNN) where the context places its calls on a
    CPU, and none where it places them on a GPU, whatever the process's default backend: a GPU tier part's
    prepare, a CPU process placing on its compile-only GPU, builds the arm its run on the GPU builds, which
    the gate's statement names alike (`truths_ahead.arm_role`); keyed on the default backend, the prepare's
    arm held YNNPACK's options and its run's none, and the run found no program (MissingTruth, the review of
    row 8075's conversion)."""
    from truths_ahead import arm_role

    def scaled(x):
        return x * 2.0

    plain = arm_role("dew", jax.jit(scaled), "a scaled arm")
    with jax.default_device("gpu"):
        on_a_gpu = arm_role("dew", without_ynn(scaled), "a scaled arm")
    with jax.default_device("cpu"):
        on_a_cpu = arm_role("dew", without_ynn(scaled), "a scaled arm")
    assert on_a_gpu == plain != on_a_cpu


def test_an_arm_the_gate_compiles_takes_the_options_of_where_each_call_is_placed():
    """An arm the gate compiles without YNNPACK's fusions (`arm_forms._compiled`), built first for calls
    placed on a GPU, is built again for calls placed on a CPU, with the CPU lane's options: kept for its
    function alone, the CPU's calls ran the GPU's build, YNNPACK's fusions on (row 15596)."""
    from arm_forms import _compiled, _Paired
    from truths_ahead import arm_role

    def scaled(x):
        return x * 3.0

    with jax.default_device("cpu"):
        expected = arm_role("dew", without_ynn(scaled), "a scaled arm")
    with jax.default_device("gpu"):
        _compiled(scaled, without_ynn)
    with jax.default_device("cpu"):
        paired = _compiled(scaled, without_ynn)
        assert isinstance(paired, _Paired) and arm_role("dew", paired.without, "a scaled arm") == expected


def _summed(x, w):
    """A loss whose gradient an arm takes (the library-function arm witness's)."""
    return jnp.sum(x @ w)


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


def test_an_arm_whose_launch_takes_a_local_hook_runs_from_its_store(tmp_path):
    """An arm whose launch takes a hook no module holds (a lambda epilogue, which the launch its prepare's
    trace took holds, `tuning.Seen.held`) prepares into its store and runs from it, computing what it does
    outside a part, nothing unprepared: its held record keeps the hook by its name (`truths_ahead.HeldName`),
    which its run never calls (rows 9584, 9600: a held launch refused the store, its arms compiled nothing
    ahead)."""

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


def test_a_sites_prepare_draws_each_of_its_seeds_once(tmp_path):
    """A site's prepare learns its draws' shapes by drawing each seed on the host, which a NumPy draw does
    whole even under `jax.eval_shape`: its truths and every arm read that one walk of its draws, each seed
    drawn once (but its first, whose shapes it keeps a draw of, and which a CPU store's arms are tried on),
    where each arm's pass drew every seed again (a Qwen3.5-4B MLP cell's prepare, 348 of its 455 s
    drawing)."""
    import collections

    from arm_arithmetic import drawn_on_the_host

    from dew.parity_stages import staged_units

    drawn = []

    def draw(seed):
        drawn.append(seed)
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.standard_normal((4, 8)), jnp.float32),
                jnp.asarray(rng.standard_normal((8, 3)), jnp.float32))

    with compiled_truths(tmp_path, prepare=True, stamp="drawn"):
        assert_as_exact(jnp.matmul, without_ynn(jnp.matmul), lambda seed: drawn_on_the_host(draw, seed),
                        "a product drawn once a seed", seeds=8)
    counts = collections.Counter(drawn)
    assert {seed: count for seed, count in counts.items() if seed} == dict.fromkeys(
        range(1, staged_units(8)), 1), counts


def test_sites_sharing_their_programs_compile_each_once_in_a_gpu_parts_prepare(tmp_path, monkeypatch):
    """Two check-1 sites of a GPU tier part's prepare whose arms and truth lower to one program each (a
    family's regimes sharing their arms at one shape, each regime's site its own functions) compile each
    program once (`compiling.compiled_once`): the second site compiles nothing, its programs the first's
    executables. JAX keys a compile by its jitted function, so each site compiled every program again (a
    recurrence family's prepare: six of each nine programs alike, about 800 of its 1,300 compile-CPU-s)."""
    import model_flows
    import tier_wire
    from generation_support import node_target, node_topology
    from truths_ahead import prepared

    from dew.telemetry.compiles import Compiles

    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.standard_normal((4, 8)), jnp.float32),
                jnp.asarray(rng.standard_normal((8, 3)), jnp.float32))

    def site(label: str) -> list:
        # Each site its own functions, alike: a regime's arms as the site's wrappers make them.
        with Compiles(None) as compiles:
            assert_as_exact(lambda x, w: x @ w, without_ynn(lambda x, w: x @ w), draw, label, seeds=8)
        return [program for program in compiles.programs if program.kind == "compiled"]

    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        first, second = site("a product, one regime"), site("a product, another regime")
    assert first and not second, (first, second)


def _asked_to_compile(monkeypatch) -> list:
    """Each call of a store's compile (`CompiledTruths._compiled`), the names of the programs it was asked to
    lower and compile, in turn."""
    import truths_ahead

    asked = []
    compile_ = truths_ahead.CompiledTruths._compiled

    def recording(self, programs, *args, **options):
        asked.append(sorted(programs))
        return compile_(self, programs, *args, **options)

    monkeypatch.setattr(truths_ahead.CompiledTruths, "_compiled", recording)
    return asked


def _product_draw(seed):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.standard_normal((4, 8)), jnp.float32),
            jnp.asarray(rng.standard_normal((8, 3)), jnp.float32))


def _scaled_product(x, w, scale):
    return (x @ w) * scale


_SCALED = jax.jit(_scaled_product, static_argnames="scale")
"""A product scaled by `jax.jit`'s static argument `scale`."""


def test_sites_sharing_a_program_lower_it_once_and_each_runs_from_its_store(tmp_path, monkeypatch):
    """Two check-1 sites whose arms, truth and terms are one program each, each site its own functions (a
    family's regimes sharing their arms at one shape), prepare into a store with the second lowering and
    compiling nothing (`arm_store.shared_compile`): its programs are the first's executables, written as its
    own, and each site runs green from its store. JAX keys a trace's lowering by its function, so the second
    lowered every program again (a recurrence stability family's Mosaic kernels, 79 of its 427
    prepare-seconds)."""
    import functools

    asked = _asked_to_compile(monkeypatch)

    def site(label: str):
        assert_as_exact(functools.partial(_SCALED, scale=2.0), functools.partial(_scaled_product, scale=2.0),
                        _product_draw, label, seeds=8)

    with compiled_truths(tmp_path, prepare=True, stamp="shared"):
        site("a product, one regime")
        first = len(asked)
        site("a product, another regime")
    assert first and len(asked) == first, asked
    with compiled_truths(tmp_path, prepare=False, stamp="shared"):
        site("a product, one regime")
        site("a product, another regime")
    assert not (tmp_path / UNPREPARED).exists(), (tmp_path / UNPREPARED).read_text()


def test_sites_whose_arms_differ_in_a_static_argument_keep_their_own_programs(tmp_path, monkeypatch):
    """Two sites whose arms are one function but for a static argument (a product scaled by 2 and by 3, the
    scale `jax.jit`'s static argument) lower and compile each its own program: the scale is in each traced
    program's text (`arm_store._program_key`), so the second takes none of the first's executables, and each
    runs green against its own reference from its store (the first's executable would scale by 2 against a
    reference scaling by 3)."""
    import functools

    asked = _asked_to_compile(monkeypatch)

    def site(scale: float):
        reference = functools.partial(_scaled_product, scale=scale)
        assert_as_exact(functools.partial(_SCALED, scale=scale), reference, _product_draw,
                        f"a product scaled by {scale}", seeds=8)

    with compiled_truths(tmp_path, prepare=True, stamp="static"):
        site(2.0)
        first = len(asked)
        site(3.0)
    assert any(any(name.startswith("dew ") for name in names) for names in asked[first:]), asked
    with compiled_truths(tmp_path, prepare=False, stamp="static"):
        site(2.0)
        site(3.0)
    assert not (tmp_path / UNPREPARED).exists(), (tmp_path / UNPREPARED).read_text()


def test_compiled_once_shares_no_program_another_structure_or_its_constants_tell_apart():
    """Within `compiling.compiled_once`, a lowering of one text whose arguments' structure differs (a pair
    of arrays, or the arrays apart) is compiled again, and so is one closing over other constants, which
    JAX hoists as arguments its executable keeps and its text does not state: each computes its own
    constant, as compiled alone (the first's executable would compute with the first's). Two closing over
    one array share their executable."""
    from dew.nn.kernels.templates import compiling

    # Constants past the size JAX prints in a program's text, which it hoists as arguments instead.
    x = jnp.arange(4096, dtype=jnp.float32)
    first, second = np.arange(4096, dtype=np.float32), np.arange(4096, dtype=np.float32) + 3

    def scaled(constant):
        return jax.jit(lambda x: x * constant).lower(x)

    with compiling.compiled_once():
        apart = compiling.xla_compiled(jax.jit(lambda x, w: x * w).lower(x, x), None)
        paired = compiling.xla_compiled(jax.jit(lambda pair: pair[0] * pair[1]).lower((x, x)), None)
        assert paired is not apart
        np.testing.assert_array_equal(apart(x, x), paired((x, x)))
        one, other = compiling.xla_compiled(scaled(first), None), compiling.xla_compiled(scaled(second), None)
        np.testing.assert_array_equal(one(x), np.asarray(x) * first)
        np.testing.assert_array_equal(other(x), np.asarray(x) * second)
        assert compiling.xla_compiled(scaled(first), None) is one


def test_compiled_once_compiles_a_program_two_workers_ask_for_at_once_once():
    """Two workers of a parallel compile (`compiling.attempts`, the one holder in each's context) asking for
    one program while the first compiles it: the second takes the first's executable, compiled once, where
    each missed the holder and compiled its own (the 06:00 audit's #4); a refused compile is not held, so the
    next ask compiles it afresh."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from dew.nn.kernels.templates import compiling

    holder, compiled, asked, done = compiling.CompiledOnce(), [], threading.Event(), object()

    def compile():
        compiled.append(None)
        # Holding until the second worker asks, and a moment past it, while it reaches the holder.
        asked.wait(timeout=30)
        threading.Event().wait(0.2)
        return done

    def ask():
        asked.set()
        return holder.compiled("a program", compile)

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(holder.compiled, "a program", compile)
        while not compiled:
            threading.Event().wait(0.01)
        second = pool.submit(ask)
        assert first.result() is second.result() is done and len(compiled) == 1

    class Refused(Exception):
        """A compile XLA refused."""

    def refused():
        raise Refused

    with pytest.raises(Refused):
        holder.compiled("another", refused)
    assert holder.compiled("another", lambda: done) is done


def test_a_function_check_1_made_forms_of_is_released_with_them():
    """A function whose forms check 1 made (`arm_arithmetic.once`: its truth, its twin as written) is released
    with them once `SHARED` later functions had forms made, as `shared` releases the functions it hands out:
    its forms hold it (`Truth.fn`), so a cache weakly keyed by it and strongly holding them kept it, its
    closed-over arrays and its compiled programs for the rest of the process."""
    import gc
    import weakref

    from arm_arithmetic import SHARED, Truth, once

    def scaled(factor):
        weights = jnp.full((256,), factor)
        return lambda x: x * weights

    first = scaled(2.0)
    np.testing.assert_array_equal(once(Truth, first, None)(jnp.ones(256)), np.full(256, 2.0))
    held = weakref.ref(first)
    del first
    for factor in range(SHARED):
        once(Truth, scaled(float(factor)), None)
    gc.collect()
    assert held() is None


def test_an_arm_held_for_a_store_is_traced_once_through_its_check_and_first_compile():
    """An arm's program held for a GPU tier's store (`arm_store._arm_program`) is traced once through the
    store's check for host calls (`truths_ahead._calls_the_host`, which reads its first trace) and its first
    compile (whose lowering takes that trace): each traced it again in full, a third of a prepare's arm
    seconds."""
    from arm_store import _arm_program
    from truths_ahead import _calls_the_host, named

    traces = []

    def arm(x):
        traces.append(x)
        return x * 2

    inputs = (np.ones(3, np.float32),)
    programs, held = {}, {}
    _arm_program(programs, held, "dew", arm, inputs, reference=False)
    function, shapes = programs[named("dew", inputs)]
    assert not _calls_the_host(function, shapes)
    jax.jit(function).lower(*shapes)
    assert len(traces) == 1
