"""Check 1's arms beside Dew's and its reference (`assert_as_exact`'s `library_fn` and `also`): each is held
as the reference is."""


import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import without_ynn
from reference_error import as_given, assert_as_exact
from truths_ahead import compiled_truths


def test_layout_parity_checks_the_key_from_the_first_step_even_when_later_steps_agree():
    """A cold placement can start with the wrong key and converge to the right one on replay."""
    from placement_parity import layouts_agree

    def compare(cold_key):
        keys = {"split": cold_key, "whole": jax.random.key(0)}

        def step(placement, x):
            key = keys[placement]
            keys[placement] = jax.random.key(0)
            return x * x, key

        layouts_agree(step, lambda seed: (jnp.asarray([seed + 1.0], jnp.float32),),
                      "first placement", "split", "whole")

    compare(jax.random.key(0))
    with pytest.raises(AssertionError):
        compare(jax.random.key(1))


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


def test_a_held_record_names_a_custom_derivative_of_a_callable_value_by_its_type():
    """A site's held record keeping a custom derivative of a callable value whose function pickle refuses (a
    derivative's span over a local hook, `derivatives.bound_span`: a value, not a function) keeps it by its
    type's name (`truths_ahead.HeldName`), where reading the value's `__qualname__` through the custom
    derivative's forwarded attributes refused the store (an sm90 prepare of a gated projection's check)."""
    import pickle

    from truths_ahead import _held_bytes

    from dew.nn.derivative_kinds import KernelGlue
    from dew.nn.derivatives import bound_span

    def doubled(x):
        return x * 2

    held = pickle.loads(_held_bytes({"span": jax.custom_vjp(bound_span(KernelGlue(), doubled))}))
    assert held["span"].name == "dew.nn.derivatives._BoundSpan", held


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


def test_a_sites_prepare_keeps_one_of_its_concrete_draws_of_each_shapes():
    """A draw that reads a concrete value of what it draws, its shapes decided on the host, is drawn in full
    at every seed (`ConcreteDraws`), and its prepare keeps one draw of each shapes it finds, as it keeps of
    any other draw's (row 15598: every such draw was kept, each input tree live through the prepare at
    once)."""
    from arm_store import ConcreteDraws, _first_draws

    def draw(seed):
        drawn = jax.random.normal(jax.random.key(seed), (4,))
        # Its rows decided by a value it draws: traced abstractly, it reads a concrete one.
        return jnp.zeros((1 + int(drawn[0] > 0), 3), jnp.float32)

    with pytest.warns(ConcreteDraws):
        firsts = _first_draws(draw, range(8), "a concrete draw")
    assert sorted(np.shape(each) for each in firsts) == sorted({np.shape(draw(seed)) for seed in range(8)})


def test_a_draw_shaped_alike_is_drawn_at_its_first_seed_alone_to_learn_its_shapes():
    """A site's prepare learns a draw's shapes from every seed's draw, a NumPy draw run whole each time; a
    draw declared shaped alike (`ShapedAlike`) from its first seed's alone (row 15937: a recurrence site's
    616 draws of one shape)."""
    import collections

    from arm_store import ShapedAlike, _first_draws

    drawn = collections.Counter()

    def draw(seed):
        drawn[seed] += 1
        return (np.random.default_rng(seed).standard_normal((4, 8)),)

    for declared in (False, True):
        drawn.clear()
        firsts = _first_draws(ShapedAlike(draw) if declared else draw, range(40), "a draw of one shape")
        assert len(firsts) == 1
        # Undeclared, its first seed drawn twice (traced for its shapes, then kept); declared, once, kept.
        assert drawn == ({0: 1} if declared else {0: 2, **dict.fromkeys(range(1, 40), 1)}), drawn


def test_a_draw_declared_shaped_alike_wrongly_is_red_at_its_run(tmp_path):
    """A draw declared shaped alike whose later seeds draw other shapes prepares its first seed's programs
    alone, and its run, finding no program for a later seed's shapes, is red (`MissingTruth`), never judged
    on programs it did not prepare."""
    from arm_arithmetic import drawn_on_the_host
    from arm_store import ShapedAlike
    from truths_ahead import MissingTruth

    def draw(seed):
        rng = np.random.default_rng(seed)
        rows = 4 if seed == 0 else 5
        return (jnp.asarray(rng.standard_normal((rows, 8)), jnp.float32),
                jnp.asarray(rng.standard_normal((8, 3)), jnp.float32))

    declared = ShapedAlike(lambda seed: drawn_on_the_host(draw, seed))
    with compiled_truths(tmp_path, prepare=True, stamp="alike"):
        assert_as_exact(jnp.matmul, without_ynn(jnp.matmul), declared, "a product declared alike", seeds=8)
    with compiled_truths(tmp_path, prepare=False, stamp="alike"), pytest.raises(MissingTruth):
        assert_as_exact(jnp.matmul, without_ynn(jnp.matmul), declared, "a product declared alike", seeds=8)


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


def _numpy_arms():
    """Arms that compute in NumPy on a NumPy draw, each a way an arm does: NumPy's own functions, the draw's
    own methods (no NumPy named), and a JAX value handed to NumPy."""
    return {"numpy": lambda x: np.exp(x).sum(axis=0), "methods": lambda x: (x * 2.0).sum(axis=0),
            "handed": lambda x: np.asarray(jnp.exp(x)).sum(axis=0)}


@pytest.mark.parametrize("name", sorted(_numpy_arms()))
@pytest.mark.parametrize("windowed", [False, True], ids=["one draw", "windows"])
def test_an_arm_computing_in_numpy_on_a_numpy_draw_is_refused(name, windowed):
    """An arm the gate would compile that computes in NumPy on its NumPy draw is refused, so no NumPy
    reference is compiled computing in JAX, a window loop's arm on its first window too."""
    from arm_forms import _refuse_numpy_arms, over_windows

    arm = _numpy_arms()[name]
    draw = (lambda seed: (np.ones((2, 3, 4)),)) if windowed else (lambda seed: (np.ones((3, 4)),))
    with pytest.raises(TypeError):
        _refuse_numpy_arms(draw, over_windows(arm) if windowed else arm)


def test_a_jax_arm_on_a_numpy_draw_is_traced_and_not_run():
    """A JAX arm on a NumPy draw passes the refusal, which traces its call and runs none of it: its host
    callback, which any run of it takes, is taken none, and an arm passed as given is not called."""
    from arm_forms import _refuse_numpy_arms, dew_path, over_windows

    ran, traced = [], []

    def arm(x):
        traced.append(x.shape)
        jax.debug.callback(lambda: ran.append("arm"))
        return jnp.exp(x).sum(axis=0)

    # Only the plain arm needs the probe. An invariance comparison over
    # an existing jit must not trace it again, even through a window.
    compiled = jax.jit(arm)
    _refuse_numpy_arms(lambda seed: (np.ones((3, 4)),), arm, as_given(lambda x: ran.append("given")),
                       dew_path(compiled), over_windows(dew_path(compiled)))
    assert traced == [(3, 4)]
    assert ran == []
