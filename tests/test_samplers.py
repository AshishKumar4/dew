"""Sampler tests against an analytic oracle denoiser.

For gaussian data x0 ~ N(0, s^2 I), the optimal denoiser has a closed form:
E[x0 | x_t] = alpha * s^2 / (alpha^2 s^2 + sigma^2) * x_t. A solver
integrating the reverse process with this oracle must produce samples with
mean 0 and std s, and on a variance exploding schedule the probability flow
ODE it integrates, dx/dsigma = x sigma / (s^2 + sigma^2), has the closed
form x(sigma) = x(sigma_max) sqrt(s^2 + sigma^2) / sqrt(s^2 + sigma_max^2).
Each solver's order of accuracy is measured against that closed form.
"""

import concurrent.futures
import dataclasses
import functools
import json
import os
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import dew_programs
from diffusion_support import (
    DATA_STD,
    SourceOracle,
    ZeroEndpoint,
    karras_raw,
    relative_gap,
    scheduler_draw,
    seeded_schedule,
    ve_epsilon,
    vp_epsilon,
    walk,
)
from flax import linen as nn
from reference_error import (
    as_given,
    assert_as_exact,
    assert_computes_the_oracle,
    declared_seeds,
    indexed_recording,
    recording,
)
from sampling_gate import assert_draws_as_declared
from tool_support import run_from

from dew.diffusion import (
    ConsistencyBoundary,
    CosineNoiseScheduler,
    DirectPredictionTransform,
    EDMNoiseScheduler,
    EpsilonPredictionTransform,
    FlowMatchingScheduler,
    FlowMatchPredictionTransform,
    KarrasPredictionTransform,
    KarrasVENoiseScheduler,
    LinearNoiseScheduler,
    Process,
    broadcast_rates,
    expand,
)
from dew.diffusion.discrete import DiscreteProcess, LogLinear
from dew.nn.programs import on_host
from dew.registry import solvers
from dew.sampling import (
    CFG,
    DDIM,
    DDPM,
    DEIS,
    KDPM2,
    LMS,
    PNDM,
    RK4,
    TCD,
    Consistency,
    DPMSolverMultistep,
    DPMSolverSinglestep,
    Euler,
    Heun,
    MultiStepDPM,
    UniPC,
    sample,
)


def solver_id(solver) -> str:
    return repr(solver).replace(" ", "")


def handed_exactly(oracle, x, *handed):
    """`oracle(x, *handed)` evaluated in float64 from the arrays the model is handed (`x` and `handed`,
    each broadcast against `x`, in their own dtypes), each entry rounded once to `x`'s dtype, as a model's
    output is an array whose entries are each rounded once. The oracle is linear in `x`, so its
    vector-Jacobian product is the same map of the cotangent, rounded alike; what the model is handed
    besides `x` (its time) takes none. Diffusers' walks in tools/diffusers_reference.py read their oracles
    so (rows 13662, 13335): an oracle that rounds its own coefficient scales every entry by one error,
    which a walk's conversion of eps to x_0 amplifies past any solver's rounding."""
    handed = tuple(jnp.broadcast_to(value, x.shape) for value in handed)

    def host(value, *rest):
        wide = oracle(np.asarray(value, np.float64), *(np.asarray(item, np.float64) for item in rest))
        return np.asarray(wide, value.dtype)

    def evaluated(value, rest):
        return jax.pure_callback(host, jax.ShapeDtypeStruct(value.shape, value.dtype), value, *rest,
                                 vmap_method="broadcast_all")

    @jax.custom_vjp
    def read(value, rest):
        return evaluated(value, rest)

    def forward(value, rest):
        return evaluated(value, rest), rest

    def backward(rest, cotangent):
        return evaluated(cotangent, rest), jax.tree.map(jnp.zeros_like, rest)

    read.defvjp(forward, backward)
    return read(x, handed)


class VPOracle(nn.Module):
    """Optimal epsilon-predictor for x0 ~ N(0, DATA_STD^2) on a VP schedule (`vp_epsilon`).

    The model is conditioned on the raw timestep for discrete schedules, so
    rates are recomputed from the schedule inside the module. `exact` reads it
    exactly from those rates (`handed_exactly`), as the Diffusers walks read it.
    """
    schedule: CosineNoiseScheduler | LinearNoiseScheduler
    exact: bool = False

    @nn.compact
    def __call__(self, x, temb):
        alpha, sigma = broadcast_rates(self.schedule, temb, x)
        if self.exact:
            return handed_exactly(vp_epsilon, x, alpha, sigma)
        return vp_epsilon(x, alpha, sigma)


class KarrasOracle(nn.Module):
    """Optimal raw-F predictor under the Karras preconditioning (VE, alpha=1; `karras_raw`).

    Receives x * c_in and temb = log(sigma)/4. `exact` reads it exactly from
    those (`handed_exactly`), as the Diffusers walks read it.
    """
    sigma_data: float = 0.5
    exact: bool = False

    @nn.compact
    def __call__(self, x_scaled, temb):
        if self.exact:
            return handed_exactly(lambda x, t: karras_raw(x, np.exp(4.0 * t), self.sigma_data), x_scaled,
                                  expand(temb, x_scaled))
        return karras_raw(x_scaled, expand(jnp.exp(4.0 * temb), x_scaled), self.sigma_data)


def vp_process():
    schedule = CosineNoiseScheduler(1000)
    return Process(schedule, EpsilonPredictionTransform()), VPOracle(schedule=schedule)


def karras_process():
    schedule = KarrasVENoiseScheduler(sigma_max=80, rho=7, sigma_data=0.5)
    return Process(schedule, KarrasPredictionTransform(sigma_data=0.5)), KarrasOracle()


LAW_SEEDS = 4
"""The seeds a Gaussian walk's samples are drawn at against its own law (`assert_walks_its_law`)."""

LAW_DRAWS = 8
"""How many times a walk's draws its float64 twin takes to state a stochastic walk's law: the law's spread
then errs by about 1/sqrt(2 x 8 x 49152), 0.11%, a fourteenth of the narrowing the gate resolves at one
seed's draws; its cutoffs, shared by every seed the gate pools, add about 0.36 to the gate's expected
Pearson statistic. The twin is most of a stochastic walk's check, a hundred float64 steps over its rows
(row 14231: sixteen times the draws took a registered solver's cases 174 s); a deterministic walk's law
takes one walk's draws (`law_spread`)."""

REACH = 0.05
"""How far a walk's law may spread from its data's (`DATA_STD`): a walk over a finite grid takes the
oracle's linear map to its own c (row 13668: DDIM's and Euler's 3-4% narrow at a hundred steps,
sde-dpmsolver++'s 3% wide), its discretization's and no defect's."""


class Walk(NamedTuple):
    """A walk of `steps` steps of `solver` over `process` and its oracle `model`, of samples of `shape`."""

    process: Process
    model: nn.Module
    solver: object
    steps: int
    shape: tuple[int, ...]

    def __call__(self, count: int, seed: int, dtype=None) -> jax.Array:
        """`count` samples walked from the prior's draws at `seed` (`drawn`, `walking`)."""
        return self.walking()(*self.drawn(count, seed, dtype))

    def drawn(self, count: int, seed: int, dtype=None) -> tuple[jax.Array, jax.Array]:
        """The prior's `count` draws at `seed`, in `dtype` where given (a float64 walk from the float32 walk's
        draws widened, each step's innovations too, `_unit_noise`), and the key the walk's innovations
        draw from (`innovations`)."""
        x_T = self.process.noise(jax.random.fold_in(jax.random.PRNGKey(seed), 0), (count, *self.shape))
        return (x_T if dtype is None else x_T.astype(dtype)), self.innovations(seed)

    @staticmethod
    def innovations(seed: int) -> jax.Array:
        """The key a walk at `seed` draws its steps' innovations from, beside its prior's draws (`drawn`)."""
        return jax.random.fold_in(jax.random.PRNGKey(seed), 1)

    def walking(self) -> Callable[[jax.Array, jax.Array], jax.Array]:
        """The walk as one program (`jax.jit`) of a prior's draws and a key, compiled once a shape and dtype,
        so a check walking many seeds compiles it once (row 14231: called eagerly, each walk traced and
        compiled its scan again)."""
        params = self.model.init(jax.random.PRNGKey(1), jnp.ones((1, *self.shape)), jnp.ones((1,)))
        denoise = self.process.denoiser(self.model, params, {})
        return jax.jit(lambda x_T, key: sample(denoise, x_T, self.steps, solver=self.solver, key=key))


def generate(process, model, solver, steps=100, count=256, shape=(8, 8, 3), seed=2):
    return Walk(process, model, solver, steps, shape)(count, seed)


WALKERS = len(os.sched_getaffinity(0))
"""The walks a law check runs side by side, one a core: a CPU walk runs on one, and a CI task's four ran a
stochastic walk's four in a third of their time in turn (row 14231: 6.3 s against 19.7 s)."""


def law_spread(walk: Walk, walked: Sequence[tuple[np.ndarray, np.ndarray]]) -> float:
    """The spread of the Gaussian `walk` takes its prior to (row 13668), from its float64 twin's walks
    (`walked`, each its prior's draws and its samples, `_wide`). The oracle is linear in the sample, so a
    walk's samples are c x_T at its own c, read off its draws by least squares, plus what its innovations
    add, independent of x_T: the law's variance is c^2 times the prior's (`prior_scale`) and the residual's
    mean square."""
    start, ended = (np.concatenate(parts) for parts in zip(*walked, strict=True))
    scale = float(np.dot(ended, start) / np.dot(start, start))
    variance = np.square(scale * float(walk.process.sampler_schedule.prior_scale()))
    return float(np.sqrt(variance + np.mean(np.square(ended - scale * start))))


def _wide(walk: Walk, walking: Callable[[jax.Array, jax.Array], jax.Array], count: int,
          seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The float64 twin's walk (`walking`) of `count` of the prior's draws at `seed`: the draws and the
    samples, flat, its thread's own float64 scope taken (JAX's scopes are a thread's)."""
    with jax.enable_x64(new_val=True):
        x_T, key = walk.drawn(count, seed, np.float64)
        return np.asarray(x_T, np.float64).ravel(), np.asarray(walking(x_T, key), np.float64).ravel()


def assert_walks_its_law(walk: Walk, count: int = 256):
    """`walk`'s samples, each entry a draw of the law the walk takes its prior to (`law_spread`), drawn at
    that law's deciles as a fair draw would (the sampling gate, over LAW_SEEDS seeds), and that law near its
    data's. Its law is read off its float64 twin's walks at seeds of its own: one where its walk of no prior
    draw is zero, exactly, so it draws no innovation, else LAW_DRAWS. Each walk's innovations are its key's,
    as every registered solver's at its defaults are, so the draws are independent (a path a solver's own
    seed pins, `DPMSolverSDE.seed`, is the same under every key, whose pinning its own test holds,
    tests/test_source_schedulers.py). Its walks run side by side (`WALKERS`), each program's first alone, so
    it compiles once: the float32 walk's and the twin's at once, then the gate's walks and the twin's."""
    walking = walk.walking()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WALKERS) as pool:
        still = pool.submit(walking, jnp.zeros((count, *walk.shape), jnp.float32),
                            walk.innovations(LAW_SEEDS + 1))
        first = pool.submit(_wide, walk, walking, count, LAW_SEEDS + 1)
        innovated = bool(np.any(np.asarray(still.result())))
        narrow = [pool.submit(lambda seed: np.asarray(walking(*walk.drawn(count, seed)), np.float64).ravel(),
                              seed) for seed in range(LAW_SEEDS)]
        more = range(LAW_SEEDS + 2, LAW_SEEDS + 1 + LAW_DRAWS) if innovated else ()
        twin = [first.result(), *pool.map(functools.partial(_wide, walk, walking, count), more)]
        samples = [future.result() for future in narrow]
    spread = law_spread(walk, twin)
    assert abs(spread - DATA_STD) < REACH, spread
    edges = np.asarray([statistics.NormalDist(0.0, spread).inv_cdf(decile / 10) for decile in range(1, 10)])

    def counts(seed: int) -> np.ndarray:
        assert np.all(np.isfinite(samples[seed])), "the walk drew non-finite samples"
        return np.bincount(np.searchsorted(edges, samples[seed]), minlength=10)

    assert_draws_as_declared(counts, np.full(10, 0.1), "the Gaussian walk's samples", seeds=LAW_SEEDS)


class EndpointOracle(nn.Module):
    """The probability flow ODE's endpoint from x_t, x_0 = x_t s / sqrt(alpha^2
    s^2 + sigma^2), what a consistency model is distilled to output; the
    posterior mean VPOracle returns shrinks instead, so re-noising it narrows
    the samples (std 0.21 for TCD at eta 1 over a hundred steps)."""
    schedule: CosineNoiseScheduler

    @nn.compact
    def __call__(self, x, temb):
        alpha, sigma = broadcast_rates(self.schedule, temb, x)
        return x * DATA_STD / jnp.sqrt(alpha**2 * DATA_STD**2 + sigma**2)


def endpoint_process():
    schedule = CosineNoiseScheduler(1000)
    return Process(schedule, DirectPredictionTransform()), EndpointOracle(schedule=schedule)


class VEEndpointOracle(nn.Module):
    """EndpointOracle on the variance-exploding path, x_0 = x s / sqrt(s^2 +
    sigma^2), read at c_noise = log(sigma) / 4."""

    @nn.compact
    def __call__(self, x, temb):
        sigma = expand(jnp.exp(4.0 * temb), x)
        return x * DATA_STD / jnp.sqrt(DATA_STD**2 + sigma**2)


def ve_endpoint_process():
    schedule = KarrasVENoiseScheduler(sigma_max=80, rho=7, sigma_data=0.5)
    return Process(schedule, DirectPredictionTransform()), VEEndpointOracle()


def linear_process():
    schedule = LinearNoiseScheduler(1000)
    return Process(schedule, EpsilonPredictionTransform()), VPOracle(schedule=schedule)


class FlowOracle(nn.Module):
    """The velocity E[eps - x_0 | x_t] for x_0 ~ N(0, DATA_STD^2) on the linear
    path x_t = (1 - t) x_0 + t eps, read at the model time 1000 t."""

    @nn.compact
    def __call__(self, x, temb):
        t = expand(temb / 1000, x)
        return x * (t - (1 - t) * DATA_STD**2) / ((1 - t) ** 2 * DATA_STD**2 + t**2)


def flow_process():
    return Process(FlowMatchingScheduler(), FlowMatchPredictionTransform()), FlowOracle()


TOKEN_PROBS = np.array([0.05, 0.1, 0.15, 0.2, 0.2, 0.3])
"""The masked case's data: every token drawn from these alone, the id past them the mask."""


class TokenOracle(nn.Module):
    """A masked token's posterior when every token is drawn from TOKEN_PROBS
    alone: those probabilities, whatever the context. The time is the
    Gaussian oracles' signature, and unread."""

    @nn.compact
    def __call__(self, tokens, time=None):
        logits = jnp.log(jnp.append(jnp.asarray(TOKEN_PROBS, jnp.float32), 1.0))
        return jnp.broadcast_to(logits, (*tokens.shape, logits.shape[0]))


def masked_process():
    return DiscreteProcess(LogLinear(), mask_id=len(TOKEN_PROBS)), TokenOracle()


TOKEN_SEEDS = 4
"""The walks the masked case's frequencies pool, each 256 samples of 16 independent positions."""


def assert_token_frequencies(walk: Walk):
    """Each of `walk`'s positions, a full reveal holding no mask, drawn at TOKEN_PROBS as a fair sampler
    would (the sampling gate, over TOKEN_SEEDS walks)."""
    walking = walk.walking()

    def counts(seed: int) -> np.ndarray:
        drawn = np.asarray(walking(*walk.drawn(256, seed)))
        held = np.bincount(drawn.ravel(), minlength=len(TOKEN_PROBS) + 1)
        assert held[-1] == 0, "a sample kept the mask"
        return held[:-1]

    assert_draws_as_declared(counts, TOKEN_PROBS, "the masked walk's tokens", seeds=TOKEN_SEEDS)




IMAGE = (8, 8, 3)
PROCESS_CASES = {
    "vp": (vp_process, IMAGE, assert_walks_its_law),
    "linear": (linear_process, IMAGE, assert_walks_its_law),
    "endpoint": (endpoint_process, IMAGE, assert_walks_its_law),
    "karras": (karras_process, IMAGE, assert_walks_its_law),
    "ve_endpoint": (ve_endpoint_process, IMAGE, assert_walks_its_law),
    "flow": (flow_process, IMAGE, assert_walks_its_law),
    "masked": (masked_process, (16,), assert_token_frequencies),
}
"""Each process family over an oracle of known data: the process and its
model, the sample shape, and the check a walk's samples pass."""

GAUSSIAN = ("vp", "karras")
"""The cases a solver that integrates any Gaussian process samples."""

FLOATING = ("vp", "linear", "endpoint", "karras", "ve_endpoint", "flow")
"""The cases whose state is continuous, a float array a run holds in its precision."""

FAMILIES = ("vp", "karras", "flow")
"""One case of each continuous process family: variance preserving,
variance exploding, rectified flow."""

INTEGRATES = {
    # Each integrates dx/dsigma = eps, which only holds when alpha is 1. On a
    # VP schedule the step would run and drift the samples narrow (0.275 std
    # for the 0.3 oracle on the cosine schedule, inside the tolerance), so
    # every other schedule is refused by type.
    **dict.fromkeys(("dpmsolver_sde", "euler_ancestral", "kdpm2", "lms", "multistep_dpm", "rk4"),
                    ("karras",)),
    "flow_sde": ("flow",),
    "unmask": ("masked",),
}
"""The cases a solver that integrates one process family samples; it refuses
every other family's (FAMILIES)."""

CONVERGES_ON = {
    # A consistency model is distilled to the endpoint (EndpointOracle).
    "consistency": ("endpoint", "ve_endpoint"),
    # From a posterior mean, TCD's intermediate point at (1 - eta) t_next
    # reaches the data on the VP table at eta 0.3; on the Karras grid that
    # time is far lower in sigma, and the samples narrow to std 0.24.
    "tcd": ("vp",),
    # PNDM's transfer scales x by alpha_s / alpha_t, which is 316 over the
    # first of a hundred intervals on the cosine table from its capped end
    # (alpha 4.9e-5 at index 999, against 2.1 from the index 990 Diffusers'
    # leading grid starts at) and turns the pseudo Runge-Kutta stages'
    # noise-level differences into a 23-fold blow-up. The linear table's
    # ratio there is 1.1, observed std 0.2986.
    "pndm": ("linear",),
}
"""The cases a solver that integrates any Gaussian process reaches the data
on, where that takes its own model or table."""

REFUSES = {
    # PNDM's transfer is DDIM's for a variance-preserving process: with alpha 1
    # its eps term vanishes, and with flow's rates it is another process's.
    "pndm": ("karras", "flow"),
}
"""The families a solver that reaches its data by `CONVERGES_ON` refuses."""


CONFIDENCE = {"confident": "masked"}
"""The solvers that reveal by confidence, a release's own heuristic, by the case they walk: each draws a
position's token from its distribution but reveals the likeliest draws first, which favors likely tokens
by design, so at its defaults it walks its case to a full reveal within the oracle's support, not to the
oracle's frequencies (its parity is with its release's walk, tests/test_blockwise_walk.py); with no
threshold every masked position reveals from its first draw, which samples the oracle exactly."""


def assert_reaches_its_data(case, solver, steps=100):
    build, shape, reaches = PROCESS_CASES[case]
    reaches(Walk(*build(), solver, steps, shape))


@pytest.mark.parametrize("name", sorted(solvers))
def test_every_registered_solver_samples_its_processes_and_refuses_the_rest(name):
    """Each solver `dew.registry.solvers` names, at its defaults, walks every
    process case it integrates from the prior to the oracle's data, a
    confidence reveal its case to a full reveal (`CONFIDENCE`), and a
    solver of one process family refuses every other continuous case."""
    solver = solvers.build(name)
    if name in CONFIDENCE:
        build, shape, _ = PROCESS_CASES[CONFIDENCE[name]]
        counts = np.bincount(np.asarray(generate(*build(), solver, 100, shape=shape)).ravel(),
                             minlength=len(TOKEN_PROBS) + 1)
        assert counts[-1] == 0 and counts.sum() > 0, counts
        assert_reaches_its_data(CONFIDENCE[name], dataclasses.replace(solver, threshold=0.0))
    integrated = INTEGRATES.get(name, (CONFIDENCE[name],) if name in CONFIDENCE else None)
    for case in () if name in CONFIDENCE else integrated or CONVERGES_ON.get(name, GAUSSIAN):
        assert_reaches_its_data(case, solver)
    refused = REFUSES.get(name, ()) if integrated is None else sorted(set(FAMILIES) - set(integrated))
    for case in refused:
        build, shape, _ = PROCESS_CASES[case]
        with pytest.raises(ValueError):
            generate(*build(), solver, shape=shape)


@pytest.mark.mesh(devices=2)
def test_a_walk_over_rows_an_explicit_mesh_splits_keeps_its_solver_state_there():
    """A jitted walk whose rows an Explicit axis splits over two devices builds its solver's state from its
    rows (`MultiStepDPM`'s history, `zeros_like` of the sample) under the caller's mesh, which keeps the
    rows' placement, while its grid's checks run on the host (`on_host`): the walk compiles, and its samples
    stay split as its rows were (its rounding is the split program's, which check 1 holds elsewhere)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    process, model = karras_process()
    params = model.init(jax.random.PRNGKey(1), jnp.ones((1, 8, 8, 3)), jnp.ones((1,)))
    denoise = process.denoiser(model, params, {})
    x_T = process.noise(jax.random.PRNGKey(0), (4, 8, 8, 3))

    def walked(x):
        return sample(denoise, x, 4, solver=MultiStepDPM(), key=jax.random.PRNGKey(1))

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        split = jax.jit(walked)(jax.device_put(x_T, NamedSharding(mesh, PartitionSpec("data"))))
    assert split.sharding.is_equivalent_to(NamedSharding(mesh, PartitionSpec("data")), split.ndim)


@pytest.mark.parametrize("name, case", [
    (name, case) for name in sorted(solvers) if name not in CONFIDENCE
    for case in INTEGRATES.get(name, CONVERGES_ON.get(name, GAUSSIAN)) if case in FLOATING])
def test_every_registered_solver_walks_a_float64_run_in_float64(name, case):
    """Each solver `dew.registry.solvers` names walks a float64 state over float64 times through
    `sample`'s scan in float64 on every continuous case it samples, a multistep history included
    (ledger 2063: their histories were float32 and the scan refused them), so its float64 walk is check
    1's truth for its float32 one: from the same prior draw and key, each step's innovations the float32
    walk's widened (`_unit_noise`), not the float32 walk widened."""
    build, shape, _ = PROCESS_CASES[case]
    process, model = build()
    params = model.init(jax.random.PRNGKey(1), jnp.ones((1, *shape)), jnp.ones((1,)))
    x_T = np.asarray(process.noise(jax.random.PRNGKey(0), (4, *shape)))

    denoise = process.denoiser(model, params, {})

    def walked(dtype):
        return sample(denoise, jnp.asarray(x_T, dtype), solver=solvers.build(name), key=jax.random.PRNGKey(1),
                      times=np.asarray(process.times(8), dtype))

    narrow = walked(np.float32)
    with jax.enable_x64(new_val=True):
        wide = walked(np.float64)
    assert (narrow.dtype, wide.dtype) == (jnp.float32, jnp.float64)
    assert np.all(np.isfinite(wide)) and not np.array_equal(np.asarray(wide), np.asarray(narrow, np.float64))


@pytest.mark.parametrize("case, solver, steps", [
    ("vp", DDPM(), 1000),
    ("vp", DDIM(eta=0.5), 100),
    ("vp", DPMSolverMultistep(lower_order_final=False), 100),
    ("vp", DPMSolverMultistep(3, "dpmsolver"), 100),
    ("vp", DPMSolverMultistep(2, "sde-dpmsolver++"), 100),
    ("vp", DPMSolverSinglestep(3, lower_order_final=True), 100),
    ("vp", TCD(eta=0.0), 100),
    ("endpoint", TCD(eta=1.0), 8),
    ("ve_endpoint", TCD(eta=1.0), 8),
    ("linear", PNDM(skip_prk_steps=True), 100),
    ("karras", KDPM2(ancestral=True), 100),
    ("karras", DPMSolverMultistep(lower_order_final=False), 100),
], ids=lambda value: solver_id(value) if not isinstance(value, (str, int)) else str(value))
def test_a_solvers_settings_reach_the_data(case, solver, steps):
    """Settings past a solver's defaults, on the case their update reads:
    DDPM over its whole table, the other DPM-Solver algorithms and orders,
    TCD at its two ends, PLMS without the Runge-Kutta warmup, KDPM2's
    ancestral step. At eta 1 TCD goes through the schedule's clean end and
    is the consistency walk up to that end's residual noise, on a variance
    exploding grid too, where re-noising by 1 - ratio^2 added none (TCD at
    eta 0.3 drew std 0.0 against 0.3 on the Karras grid)."""
    assert_reaches_its_data(case, solver, steps)


FLAXDIFF = Path(__file__).resolve().parent / "fixtures" / "flaxdiff_solvers" / "solvers.npz"


@functools.cache
def writer(name: str):
    """tools/`name`.py, whose seeded draw a recording's inputs are drawn again by, loaded as a script
    from its directory."""
    with run_from(name, "tools") as module:
        return module


@dataclass(frozen=True)
class StandIn:
    """The FlaxDiff fixture's stand-in denoiser, the Gaussian-data optimum
    bent by a tanh, read through the process's own sigma."""

    process: Process

    def __call__(self, x, t):
        _, sigma = self.process.rates(t, like=x)
        bent = 0.25 * x + sigma * 0.5 * jnp.tanh(x / 0.5)
        x_0 = bent / (0.25 + sigma**2)
        return x_0, (x - x_0) / sigma


def flaxdiff_start(solver, x_T):
    """`solver`'s state before its first step, built on Dew's twelve-point grid on the host, where a
    multistep solver checks its gaps: what `sample` takes beside a traced grid (`initial`). A draw's
    grid is that grid moved within a hundredth of a spacing (the writer's JITTER), which these solvers'
    states start no different on."""
    process, _ = karras_process()
    with jax.ensure_compile_time_eval():
        # The grid in the walk's precision, as `flaxdiff_walk` and `flaxdiff_closed` cast it, so the state
        # starts in the dtype the walk carries it in.
        return solver.init(x_T, np.asarray(process.times(12), x_T.dtype), process, key=jax.random.key(0))


def flaxdiff_walk(solver, x_T, times):
    """Every interval of `times`, a draw's grid, from `x_T` in its precision, with the reference's
    stand-in denoiser read through the Karras schedule's own sigma."""
    process, _ = karras_process()
    times = jnp.asarray(times, x_T.dtype)
    denoise = StandIn(process)

    x, state = x_T, flaxdiff_start(solver, x_T)
    latents = []
    for i in range(times.shape[0] - 1):
        t, t_next = jnp.full((x.shape[0],), times[i]), jnp.full((x.shape[0],), times[i + 1])
        denoised, eps = denoise(x, t)
        x, state = solver.step(x, t, t_next, denoised, eps, state, jax.random.PRNGKey(i), process, denoise)
        latents.append(x)
    return jnp.stack(latents)


def flaxdiff_walked(solver):
    """Dew's arm of a FlaxDiff walk under `solver`: a draw's latent after every interval of its grid, and
    the last one's pullback of its cotangent (tools/flaxdiff_solver_reference.py pairs its sizing with
    it)."""
    def walked(inputs):
        x_T = jnp.asarray(inputs["x_T"])
        times = inputs["times"]
        latents = flaxdiff_walk(solver, x_T, times)
        cotangent = jnp.asarray(inputs["cotangent"])
        (gradient,) = jax.vjp(lambda x: flaxdiff_walk(solver, x, times)[-1], x_T)[1](cotangent)
        return {**{f"after {index}": latent for index, latent in enumerate(latents)}, "gradient": gradient}

    return walked


def flaxdiff_outputs(closed):
    """A closing walk's leaves: its output as it is, and through the clip to [-1, 1] of FlaxDiff's
    `post_process`."""
    return {"closed": closed, "clipped": jnp.clip(closed, -1, 1)}


def flaxdiff_closed(solver):
    """Dew's arm of a FlaxDiff closing walk under `solver`: `sample` over a draw's grid with its default
    closing denoise (tools/flaxdiff_solver_reference.py pairs its sizing with it)."""
    process, _ = karras_process()

    def closing(inputs):
        x_T = jnp.asarray(inputs["x_T"])
        return flaxdiff_outputs(sample(StandIn(process), x_T, solver=solver, key=jax.random.key(0),
                                       times=jnp.asarray(inputs["times"], x_T.dtype),
                                       initial=flaxdiff_start(solver, x_T)))

    return closing


def assert_on_par_with_flaxdiff(site: str, dew, truth_fn=None) -> None:
    """`dew(inputs)`, Dew's leaves on a draw, on par with `site`'s recording of FlaxDiff's own float32
    run over its declared seeds (check 1). The truth is `truth_fn(inputs)`, `dew` unless given, run
    widened, held to the recording's float64 sketch of FlaxDiff's float64 twin (`indexed_recording`)."""
    seeds = declared_seeds(FLAXDIFF)[site]
    draw, recorded, truth = indexed_recording(recording(FLAXDIFF), site, seeds,
                                              inputs_of=writer("flaxdiff_solver_reference").draw,
                                              truth_fn=dew if truth_fn is None else truth_fn)
    compiled = jax.jit(dew)
    assert_as_exact(lambda index, inputs: compiled(inputs), recorded, draw, site, seeds=seeds,
                    truth_fn=truth)


@pytest.mark.parametrize("name,solver", [("rk4", RK4()), ("multistep", MultiStepDPM())],
                         ids=["rk4", "multistep"])
def test_the_closing_denoise_is_flaxdiffs_generate_samples(name, solver):
    """`sample` with its default `final_denoise` against FlaxDiff's own
    `generate_samples` (AshishKumar4/FlaxDiff@15c55b0, run as published by
    tools/flaxdiff_solver_reference.py) from the same x_T over the same
    twelve-point grid, each draw's its own (the writer's JITTER): eleven
    solver intervals, then the clean prediction at the grid's last point,
    over the recorded seeds (check 1). The output
    is held as it is and through the clip to [-1, 1] that FlaxDiff's
    `post_process` applies as the pipeline's output step: the stand-in's
    clean predictions reach |x| = 3, so the clip moves most entries and the
    unclipped comparison is the one that reads the walk. The truth is the
    same `sample` in float64, MultiStepDPM's history included (ledger 2063)."""
    closing = flaxdiff_closed(solver)
    assert_on_par_with_flaxdiff(f"{name} closed", closing)
    assert float(jnp.abs(closing(writer("flaxdiff_solver_reference").draw(0))["closed"]).max()) > 2


@pytest.mark.parametrize("name,solver,barriered", [("rk4", RK4(), False),
                                                    ("multistep", MultiStepDPM(), False),
                                                    ("multistep", MultiStepDPM(), True)],
                         ids=["rk4", "multistep", "multistep-barriered"])
def test_rk4_and_the_multistep_integrator_are_flaxdiffs(name, solver, barriered):
    """`RK4` and `MultiStepDPM` are FlaxDiff's `RK4Sampler` and
    `MultiStepDPM` (AshishKumar4/FlaxDiff@15c55b0, run as published by
    tools/flaxdiff_solver_reference.py): from the same x_T over FlaxDiff's
    twelve-point grid on a rho-7 Karras schedule, each draw's moved within a
    hundredth of a spacing (the writer's JITTER), with a denoiser nonlinear
    in x, the latent after every interval, so every RK4 stage and each of the
    multistep's first, second and third order updates, and the gradient of
    the last one through the walk, on par with FlaxDiff's float32 run over
    the recorded seeds (check 1). FlaxDiff's grid is Dew's own `times(12)`. The multistep's error-free
    transforms also on their barrier path (`dew._cache.BARRIERED`), which a jaxlib marking their arithmetic
    to round alone otherwise leaves (row 8378)."""
    from dew import _cache

    process, _ = karras_process()
    np.testing.assert_array_equal(process.times(12), recording(FLAXDIFF)["times"])
    with _cache.BARRIERED(new_value=barriered):
        assert_on_par_with_flaxdiff(f"{name} walk", flaxdiff_walked(solver))


@pytest.mark.parametrize("solver", [DDIM(), Euler()], ids=lambda s: type(s).__name__)
def test_video_samples_converge(solver):
    """The frame axis is one more sample axis: the rates broadcast over it and
    the statistics come out the same as for images."""
    assert_walks_its_law(Walk(*karras_process(), solver, 50, (3, 8, 8, 3)), count=64)


@pytest.mark.parametrize("solver, times, walks", [
    (DPMSolverMultistep(order=2), [0.9, 0.9, 0.1], True),
    (DEIS(order=2), [0.9, 0.9, 0.1], True),
    (DPMSolverSinglestep(order=2), [0.9, 0.5, 0.5, 0.1], True),
    (UniPC(order=1), [0.9, 0.9, 0.5, 0.1], True),
    (DPMSolverMultistep(order=2), [0.9, 0.5, 0.5, 0.1], True),
    (DPMSolverMultistep(order=2, lower_order_final=False), [0.9, 0.9, 0.1], False),
    (DPMSolverMultistep(order=2, solver_type="heun"), [0.9, 0.5, 0.5, 0.1], False),
    (UniPC(order=2), [0.9, 0.9, 0.5, 0.1], False),
], ids=["dpm_multi", "deis", "dpm_single", "unipc.order1", "dpm_multi.midpoint", "dpm_multi.second_order",
        "dpm_multi.heun", "unipc.order2"])
def test_only_an_update_that_divides_by_an_empty_interval_refuses_it(solver, times, walks):
    """A grid with two points at one level walks wherever no update divides by the gap between
    them. A first-order step over it stays where it is: the multistep solvers' first step, which
    has no history, the short walk's tapered last step, a singlestep group's second step, whose
    anchor and target are apart, and a first-order UniPC's predictor and corrector, all walk to
    finite latents, as does DPM-Solver's second-order midpoint step, whose coefficient is 0 over
    it. An update that divides by the interval, a second-order step whose history spans it, a
    Heun step over it, refuses the grid before the walk runs."""
    process, model = flow_process()
    x_T = jax.random.normal(jax.random.PRNGKey(0), (2, 4))
    if walks:
        assert np.isfinite(np.asarray(walk(solver, process, model, x_T, times))).all()
    else:
        with pytest.raises(ValueError):
            walk(solver, process, model, x_T, times)


def test_a_key_reproduces_a_trajectory():
    """Nothing lives on a solver between calls: a multistep solver's history
    travels in its state, so the same key gives the same samples twice."""
    process, model = karras_process()
    first = generate(process, model, MultiStepDPM())
    second = generate(process, model, MultiStepDPM())
    assert np.array_equal(np.asarray(first), np.asarray(second))


############################################################################################################
# The Diffusers 0.34.0 schedulers, from the fixtures tools/diffusers_reference.py records
############################################################################################################

DIFFUSERS_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "diffusers"
REFERENCE = json.loads((DIFFUSERS_FIXTURES / "schedulers.json").read_text())
SCHEDULER_SEEDS = DIFFUSERS_FIXTURES / "scheduler_seeds"
ARRAYS = np.load(DIFFUSERS_FIXTURES / "schedulers.npz")
BETAS = np.load(DIFFUSERS_FIXTURES.parent / "schedules" / "betas.npz")["improved_diffusion_linear_1000"]
"""improved-diffusion's linear table, the VP and VE cases' (tools/diffusers_reference.py's BETAS)."""
"""Each scheduler family's seeded walks over check 1's seeds (tools/diffusers_reference.py seeds)."""

# Each fixture case's Dew solver. The scheduler, its config and the model
# convention a case was recorded under are in schedulers.json.
DIFFUSERS_CASES = {
    "dpm_multistep.pp_2m": DPMSolverMultistep(2, "dpmsolver++", "midpoint", lower_order_final=False),
    "dpm_multistep.pp_2m_short_no_taper": DPMSolverMultistep(lower_order_final=False),
    "dpm_multistep.pp_2h": DPMSolverMultistep(2, "dpmsolver++", "heun"),
    "dpm_multistep.pp_3": DPMSolverMultistep(3, "dpmsolver++"),
    "dpm_multistep.dpm_2m": DPMSolverMultistep(2, "dpmsolver", "midpoint"),
    "dpm_multistep.dpm_2h": DPMSolverMultistep(2, "dpmsolver", "heun"),
    "dpm_multistep.dpm_3": DPMSolverMultistep(3, "dpmsolver"),
    "dpm_multistep.sde_pp_2m": DPMSolverMultistep(2, "sde-dpmsolver++", "midpoint"),
    "dpm_multistep.sde_pp_2h": DPMSolverMultistep(2, "sde-dpmsolver++", "heun"),
    "dpm_multistep.sde_pp_3": DPMSolverMultistep(3, "sde-dpmsolver++"),
    "dpm_multistep.sde_2m": DPMSolverMultistep(2, "sde-dpmsolver", "midpoint"),
    "dpm_multistep.sde_2h": DPMSolverMultistep(2, "sde-dpmsolver", "heun"),
    "dpm_multistep.pp_3_short": DPMSolverMultistep(3, "dpmsolver++"),
    "dpm_multistep.pp_2_euler_final": DPMSolverMultistep(2, "dpmsolver++", euler_at_final=True),
    "dpm_singlestep.pp_2": DPMSolverSinglestep(2, "dpmsolver++"),
    "dpm_singlestep.pp_2_uneven": DPMSolverSinglestep(2),
    "dpm_singlestep.pp_3_uneven": DPMSolverSinglestep(3, solver_type="heun"),
    "dpm_singlestep.pp_3h_final": DPMSolverSinglestep(3, "dpmsolver++", "heun", lower_order_final=True),
    "dpm_singlestep.pp_3m": DPMSolverSinglestep(3, "dpmsolver++", "midpoint"),
    "dpm_singlestep.dpm_3h_final": DPMSolverSinglestep(3, "dpmsolver", "heun", lower_order_final=True),
    "dpm_singlestep.sde_pp_2": DPMSolverSinglestep(2, "sde-dpmsolver++"),
    "dpm_singlestep.sde_pp_3h_final": DPMSolverSinglestep(3, "sde-dpmsolver++", "heun",
                                                          lower_order_final=True),
    "deis.2": DEIS(2),
    "deis.3": DEIS(3),
    "deis.3_short": DEIS(3),
    "unipc.bh2_2": UniPC(2, "bh2"),
    "unipc.bh1_3": UniPC(3, "bh1"),
    "unipc.eps_bh2_2": UniPC(2, "bh2", predict_x0=False),
    "unipc.bh2_3_short_nocorr": UniPC(3, "bh2", disable_corrector=(2, 5)),
    "pndm.plms": PNDM(skip_prk_steps=True),
    "pndm.prk": PNDM(),
    "lcm.4": Consistency(),
    "tcd.eta_0": TCD(0.0),
    "tcd.eta_03": TCD(0.3),
    "tcd.eta_1": TCD(1.0),
    "kdpm2.plain": KDPM2(),
    "kdpm2.ancestral": KDPM2(ancestral=True),
    "lms.4": LMS(4),
    "lms.2": LMS(2),
    "edm_dpm.pp_2m": DPMSolverMultistep(2, "dpmsolver++", "midpoint"),
    "edm_dpm.sde_pp_2m": DPMSolverMultistep(2, "sde-dpmsolver++", "midpoint"),
}


class VEOracle(nn.Module):
    """The epsilon oracle on a variance-exploding latent x = x_0 + sigma eps
    (`ve_epsilon`), read at c_noise = log(sigma) / 4, the model under the
    k-diffusion schedulers, exactly from those (`handed_exactly`)."""

    @nn.compact
    def __call__(self, x, temb):
        return handed_exactly(lambda value, t: ve_epsilon(value, np.exp(4.0 * t)), x, expand(temb, x))


def reference_process(name: str) -> tuple[Process, nn.Module]:
    """The Dew process and oracle of a fixture case's model convention:
    the linear VP table with epsilon (under the consistency boundary for
    LCM), the Karras grid between that table's sigma extremes in
    variance-exploding form, or EDM preconditioning on Karras' own grid."""
    convention = REFERENCE["cases"][name]["convention"]
    if convention == "vp":
        schedule = LinearNoiseScheduler(REFERENCE["train_steps"])
        prediction = EpsilonPredictionTransform()
        if name.startswith("lcm"):
            prediction = ConsistencyBoundary(prediction)
        return Process(schedule, prediction), VPOracle(schedule=schedule, exact=True)
    if convention == "ve":
        karras = REFERENCE["karras"]
        return Process(KarrasVENoiseScheduler(karras["sigma_min"], karras["sigma_max"], karras["rho"]),
                       EpsilonPredictionTransform()), VEOracle()
    edm = REFERENCE["edm"]
    process = Process(EDMNoiseScheduler(sigma_data=edm["sigma_data"]),
                      KarrasPredictionTransform(edm["sigma_data"]),
                      sampling=KarrasVENoiseScheduler(edm["sigma_min"], edm["sigma_max"], edm["rho"],
                                                      edm["sigma_data"]))
    return process, KarrasOracle(sigma_data=edm["sigma_data"], exact=True)


def diffusers_walked(name: str, grid):
    """Dew's arm of a Diffusers 0.34.0 case's seeded walk over `grid` (tools/diffusers_reference.py
    seeds), a function of a draw's x_T, cotangent and schedule jitter: the latent after each interval of
    the seed's grid (`seeded_schedule`; `after <i>`) and the VJP of the last against the cotangent
    (`grad`), on the case's process and oracle and the per-step draws `sample` folds from key 0. A seed's
    grid is its own, so the solver's state is built on it on the host and the walk, compiled once, takes
    the grid and that state as values (`sample`'s `initial`)."""
    from dew.nn.inputs import request_key

    solver = DIFFUSERS_CASES[name]
    process, model = reference_process(name)
    case = REFERENCE["cases"][name]

    @jax.jit
    def walked_over(x_T, cotangent, times, initial):
        latents, pullback = jax.vjp(lambda value: walk(solver, process, model, value, times, initial=initial),
                                    x_T)
        (gradient,) = pullback(jnp.zeros_like(latents).at[-1].set(cotangent.astype(latents.dtype)))
        return {**{f"after {index}": latent for index, latent in enumerate(latents)}, "grad": gradient}

    @dew_programs
    def walked(inputs):
        times = seeded_schedule(case["scheduler"], case["convention"], grid, np.asarray(inputs["jitter"]),
                                betas=BETAS, karras=REFERENCE["karras"], edm=REFERENCE["edm"]).times
        x_T = jnp.asarray(inputs["x_T"])
        with on_host():
            initial = solver.init(x_T, jnp.asarray(times), process, key=request_key(0))
        return walked_over(x_T, jnp.asarray(inputs["cotangent"]), jnp.asarray(times), initial)

    return walked


OPEN_CASES = {"kdpm2.plain": 13657, "kdpm2.ancestral": 13657}
"""The cases whose seeds no recording of Diffusers' public setup sizes, by their open ledger row: KDPM2's
Karras levels read the table's ends alone, which no public input moves level by level, and over a range's
draws its reference's error is heavy-tailed past check 1's 512 seeds. Each is held on the one draw main
held it on (`test_open_solver_matches_diffusers_on_one_draw`) until its row closes."""


@pytest.mark.parametrize("name", sorted(set(DIFFUSERS_CASES) - set(OPEN_CASES)))
def test_solver_matches_diffusers_latents_and_gradient(name):
    """Every latent of the walk and the vector-Jacobian product of the final
    latent through the whole trajectory, on par with Diffusers 0.34.0's own
    float32 walk on the same grid, oracle and per-step noise over the seeds
    its recording declares (check 1): each seed an independent x_T at the
    walk's top marginal deviation, cotangent of 96 entries and schedule
    (`seeded_schedule`), the oracle exact from what it is handed on both
    sides (`handed_exactly`), the truth the scheduler's float64 twin, every
    table it builds widened (tools/diffusers_reference.py seeds)."""
    path = SCHEDULER_SEEDS / f"{name.split('.')[0]}.npz"
    stored = recording(path)
    seeds = declared_seeds(path)[name]
    walked = diffusers_walked(name, stored[f"{name}.grid"])
    draw, recorded, truth = indexed_recording(
        stored, name, seeds, inputs_of=functools.partial(scheduler_draw, scale=stored[f"{name}.scale"]))
    assert_as_exact(dew_programs(lambda index, inputs: walked(inputs)), recorded, draw, name, seeds=seeds,
                    truth_fn=truth)


@pytest.mark.parametrize("name", sorted(OPEN_CASES))
def test_open_solver_matches_diffusers_on_one_draw(name):
    """An open case's walk (`OPEN_CASES`) against Diffusers 0.34.0's on one draw, on the same grid, oracle
    and per-step noise: every latent within 1e-4 of that latent's own scale, and the vector-Jacobian
    product of the final latent against the fixture's cotangent within 1e-4 of its scale."""
    solver = DIFFUSERS_CASES[name]
    process, model = reference_process(name)
    x_T = jnp.asarray(ARRAYS[f"{name}.x_T"])
    grid = ARRAYS[f"{name}.grid"]
    latents = walk(solver, process, model, x_T, grid)
    expected = ARRAYS[f"{name}.latents"]
    assert latents.shape == expected.shape
    assert relative_gap(latents, expected) < 1e-4
    _, vjp = jax.vjp(lambda x: walk(solver, process, model, x, grid)[-1], x_T)
    (grad,) = vjp(jnp.asarray(ARRAYS[f"{name}.cotangent"]))
    assert relative_gap(grad[None], ARRAYS[f"{name}.grad"][None]) < 1e-4


LIMIT_CASES = {
    "source.multi_pp3": DPMSolverMultistep(3, lower_order_final=False),
    "source.multi_eps3": DPMSolverMultistep(3, "dpmsolver", lower_order_final=False),
    "source.multi_sdepp3": DPMSolverMultistep(3, "sde-dpmsolver++", lower_order_final=False),
    "source.single_pp2m": DPMSolverSinglestep(2),
    "source.single_pp2h": DPMSolverSinglestep(2, solver_type="heun"),
    "source.single_pp3m": DPMSolverSinglestep(3),
    "source.single_pp3h": DPMSolverSinglestep(3, solver_type="heun"),
    "source.single_sdepp2h": DPMSolverSinglestep(2, "sde-dpmsolver++", "heun"),
    "source.single_sdepp3m": DPMSolverSinglestep(3, "sde-dpmsolver++"),
    "source.single_sdepp3h_final_zero": DPMSolverSinglestep(3, "sde-dpmsolver++", "heun"),
    "source.deis2": DEIS(2, lower_order_final=False),
    "source.deis3": DEIS(3, lower_order_final=False),
    "source.unipc_x0_bh2": UniPC(3, lower_order_final=False),
    "source.unipc_x0_bh1_disabled": UniPC(3, "bh1", lower_order_final=False, disable_corrector=(0,)),
    "source.unipc_eps_bh2_disabled": UniPC(
        3, predict_x0=False, lower_order_final=False, disable_corrector=(0,)
    ),
    "source.unipc_eps_bh1_disabled": UniPC(
        3, "bh1", predict_x0=False, lower_order_final=False, disable_corrector=(0,)
    ),
    "target.deis2": DEIS(2, lower_order_final=False),
    "target.deis3": DEIS(3, lower_order_final=False),
    "target.unipc_eps3": UniPC(3, predict_x0=False),
    "target.unipc_x03": UniPC(3),
    "target.sde_eps1": DPMSolverMultistep(1, "sde-dpmsolver"),
    "target.sde_eps2_lowered": DPMSolverMultistep(2, "sde-dpmsolver"),
    "target.kdpm2_false": KDPM2(),
    "target.kdpm2_true": KDPM2(ancestral=True),
}


class NonlinearVelocity(nn.Module):
    @nn.compact
    def __call__(self, x, temb):
        return 0.7 * jnp.tanh(x) + 0.15 * expand(temb / 1000, x)


class NonlinearEpsilon(nn.Module):
    @nn.compact
    def __call__(self, x, temb):
        return 0.2 * jnp.tanh(x)


@pytest.mark.parametrize("name", LIMIT_CASES)
def test_solver_endpoint_latents_and_vjp_match_reference_limits(name):
    """Nonlinear endpoint trajectories, including corrected UniPC epsilon
    and DEIS history terms at sigma=0. tools/diffusers_limits_reference.py
    records actual zero-endpoint calls where defined, otherwise converged
    reference-equation limits rather than assuming the output is clean.
    """
    with np.load(DIFFUSERS_FIXTURES / "limits.npz") as fixture:
        x = jnp.asarray(fixture[f"{name}.x_T"])
        times = fixture[f"{name}.grid"]
        expected, cotangent, expected_grad = (
            fixture[f"{name}.{field}"] for field in ("latents", "cotangent", "grad")
        )
    if name.startswith("target.kdpm2"):
        config = json.loads((DIFFUSERS_FIXTURES / "limits.json").read_text())["cases"][name]
        process = Process(KarrasVENoiseScheduler(sigma_min=0, sigma_max=config["sigma"], rho=1),
                          EpsilonPredictionTransform())
        model = NonlinearEpsilon()
    else:
        process = Process(FlowMatchingScheduler(), FlowMatchPredictionTransform())
        model = NonlinearVelocity()
    run = jax.jit(lambda initial: walk(LIMIT_CASES[name], process, model, initial, times))
    result = run(x)
    _, vjp = jax.vjp(lambda initial: run(initial)[-1], x)
    gradient, = vjp(jnp.asarray(cotangent))
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(gradient, expected_grad, rtol=3e-6, atol=3e-6)


############################################################################################################
# Interval-limited classifier-free guidance (Kynkaanniemi et al. 2024)
############################################################################################################

class ConditionalVPOracle(nn.Module):
    """VPOracle offset by the label, so the guided output reads back the scale
    that was actually applied."""
    schedule: CosineNoiseScheduler

    @nn.compact
    def __call__(self, x, temb, label):
        alpha, sigma = broadcast_rates(self.schedule, temb, x)
        eps = x * sigma / (alpha**2 * DATA_STD**2 + sigma**2)
        return eps + expand(label, x)


def guided_denoiser(count=4):
    schedule = CosineNoiseScheduler(1000)
    process = Process(schedule, EpsilonPredictionTransform())
    model = ConditionalVPOracle(schedule=schedule)
    params = model.init(
        jax.random.PRNGKey(1), jnp.ones((1, 8, 8, 3)), jnp.ones((1,)), jnp.ones((1, 1)))
    labels = jnp.full((count, 1), 0.7)
    return process, process.denoiser(model, params, {"label": labels},
                                     unconditional={"label": jnp.zeros((1, 1))})


def test_empty_guidance_interval_generates_the_unguided_samples():
    process, denoise = guided_denoiser(count=16)
    x_T = process.noise(jax.random.PRNGKey(2), (16, 8, 8, 3))

    def run(guidance):
        return sample(denoise, x_T, 25, solver=DDIM(), guidance=guidance,
                      key=jax.random.PRNGKey(4))

    assert jnp.allclose(run(CFG(3.0, interval=(0.9, 0.1))), run(None), atol=1e-5)


############################################################################################################
# EDM's own stochastic sampler
############################################################################################################

EDM = Path(__file__).resolve().parent / "fixtures" / "edm" / "heun.npz"




class EDMOracle(nn.Module):
    """The closed-form D(x; sigma) `tools/edm_reference.py` runs NVlabs'
    `edm_sampler` over; the model time on the test grid is sigma itself."""

    @nn.compact
    def __call__(self, x, sigma):
        sigma = expand(sigma, x)
        return jnp.tanh(x / jnp.sqrt(1 + sigma ** 2)) * 0.5 + 0.1 * jnp.sin(sigma)


def edm_grid(steps: int) -> Process:
    """NVlabs' rho-7 grid from 80 to 0.002 with its appended zero, as a
    paired table whose model time is sigma."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    ramp = np.arange(steps, dtype=np.float64) / (steps - 1)
    sigmas = np.append((80.0 ** (1 / 7) + ramp * (0.002 ** (1 / 7) - 80.0 ** (1 / 7))) ** 7, 0.0)
    return Process(SigmaGrid(sigmas, sigmas, 80.0), DirectPredictionTransform())


def assert_walks_as_edm(name: str, *, final_denoise: bool) -> None:
    """Heun with the recorded case's S_churn, S_tmin, S_tmax and S_noise from each seed's latent under
    its key, on par with the published sampler's own float32 walk of its rho-7 grid and the same
    per-step draws over the case's declared seeds (check 1). With `final_denoise`, the walk stops at the
    last sigma and closes with the model's clean prediction there; without, it steps onto the zero NVlabs
    appends."""
    stored = recording(EDM)
    arguments = json.loads(str(stored[f"{name}.arguments"]))
    steps = arguments["num_steps"]
    solver = Heun(s_churn=arguments.get("S_churn", 0.0), s_tmin=arguments.get("S_min", 0.0),
                  s_tmax=arguments.get("S_max", float("inf")), s_noise=arguments.get("S_noise", 1.0))
    denoiser = edm_grid(steps).denoiser(EDMOracle(), {}, {})
    times = np.arange(steps, 0 if final_denoise else -1, -1, dtype=np.float32)

    # The closing walk takes `sample`'s default, which is the closing denoise.
    closing = {} if final_denoise else {"final_denoise": False}

    @jax.jit
    def walked(index, inputs):
        x_T = jnp.asarray(inputs["latents"]) * np.float32(80.0)
        return {"result": sample(denoiser, x_T, solver=solver, key=inputs["key"], times=times, **closing)}

    seeds = declared_seeds(EDM)[name]
    draw, recorded, truth = indexed_recording(stored, name, seeds, inputs_of=writer("edm_reference").draw)
    assert_as_exact(walked, recorded, draw, name, seeds=seeds, truth_fn=truth)


@pytest.mark.parametrize("name", ["deterministic", "churn", "churn_to_the_end"])
def test_heun_walks_edms_algorithm_2_with_its_churn(name):
    """Heun with S_churn, S_tmin, S_tmax and S_noise against the published
    sampler on its own rho-7 grid and the same per-step draws, as exact as
    the published sampler's own float32 walk over the recorded seeds."""
    assert_walks_as_edm(name, final_denoise=False)


@pytest.mark.parametrize("name", ["deterministic", "churn"])
def test_the_closing_denoise_is_edms_last_euler_step_onto_sigma_zero(name):
    """NVlabs' sampler ends with an Euler step from its last sigma onto the
    zero it appends, which lands on the model's clean prediction at that
    sigma. `sample` stopped at the last sigma closes with that prediction
    (`final_denoise`, its default) and matches the published sampler as
    exactly as its own float32 walk; the churn case's last sigma, 0.002, is
    below its S_min, so nothing is churned there."""
    assert_walks_as_edm(name, final_denoise=True)


class UnitEpsilon(nn.Module):
    """An epsilon prediction of one everywhere, so a transfer's eps term is its whole coefficient."""

    @nn.compact
    def __call__(self, x, temb):
        return jnp.ones_like(x)


def test_a_pndm_transfer_at_a_small_signal_stays_finite():
    """PNDM's transfer between two levels of a schedule whose signal is small, alpha^2 of 2^-100 and
    2^-80, here a beta table of halves, is DDIM's in float64 to float32's rounding: the root its
    denominator takes of three variances is a product of roots, whose product of the three would
    round to zero and blow the step up by six orders."""
    from dew.diffusion.schedules import DiscreteNoiseScheduler

    process = Process(DiscreteNoiseScheduler(np.full(100, 0.5)), EpsilonPredictionTransform())
    x_T = jnp.ones((1, 3), jnp.float32)
    stepped = np.asarray(walk(PNDM(skip_prk_steps=True), process, UnitEpsilon(), x_T, [99, 79]))[-1]
    alpha2_t, alpha2_s = 0.5 ** 100, 0.5 ** 80
    sigma2_t, sigma2_s = 1 - alpha2_t, 1 - alpha2_s
    denominator = alpha2_t * np.sqrt(sigma2_s) + np.sqrt(alpha2_t * sigma2_t * alpha2_s)
    expected = np.sqrt(alpha2_s / alpha2_t) - (alpha2_s - alpha2_t) / denominator
    np.testing.assert_allclose(stepped, np.full((1, 3), expected), rtol=1e-5)


def test_an_euler_step_near_pure_noise_on_a_variance_preserving_schedule_rounds_as_ddim():
    """An Euler step from pure noise (alpha 0) to a level whose signal is 2^-11.5 and whose noise is
    an ulp below one is DDIM's step, alpha_s x_0 + sigma_s (x - alpha_t x_0) / sigma_t, to float32's
    rounding: the secant coefficient the source's x + derivative dt reads there is near 5800,
    whose products lose the low bits of x that the step keeps."""
    from dew.sampling.solvers.sigma import _euler_step

    x, denoised = jnp.full((1, 1), np.float32(1.0001)), jnp.ones((1, 1), jnp.float32)
    alpha_s, sigma_s = np.float32(np.sqrt(2.0 ** -23)), np.float32(1 - 2.0 ** -24)
    stepped = np.asarray(_euler_step(x, denoised, (jnp.float32(0), jnp.float32(1)),
                                     (jnp.asarray(alpha_s), jnp.asarray(sigma_s)))[0])
    exact = float(alpha_s) + float(sigma_s) * float(np.float32(1.0001))
    assert abs(float(stepped[0, 0]) - exact) <= np.spacing(np.float32(exact))


EULER_SEEDS = 8
"""The zero-SNR Euler step site's declared draws (check 1)."""


def test_a_variance_exploding_euler_step_from_a_zero_snr_sigma_rounds_as_ddim():
    """An Euler step from a zero-SNR schedule's first sigma, 4096, down to 14.6 is as exact as DDIM's step,
    x_0 + sigma_s (x - x_0) / sigma_t, against its float64 value (check 1): the source's x + derivative dt
    cancels two terms of x's size there (x is 4e4) and keeps dt's rounding times the derivative, about 270
    times farther (ledger 3475). The source's increment is the step between near sigmas alone, where
    neither cancels (2 sigma_s >= sigma_t, the high-sigma walk of ledger 2541)."""
    from dew.sampling.solvers.sigma import _euler_step

    sigma_t, sigma_s = 4096.0, 14.6

    def draw(seed):
        rng = np.random.default_rng([3475, seed])
        denoised = rng.standard_normal((4096, 1)).astype(np.float32)
        return (denoised + np.float32(sigma_t) * rng.standard_normal((4096, 1))).astype(np.float32), denoised

    def stepped(x, denoised):
        one = jnp.ones((), x.dtype)
        return _euler_step(x, denoised, (one, jnp.asarray(sigma_t, x.dtype)),
                           (one, jnp.asarray(sigma_s, x.dtype)))[0]

    def ddim(x, denoised):
        return denoised + jnp.asarray(sigma_s, x.dtype) * (x - denoised) / jnp.asarray(sigma_t, x.dtype)

    assert_as_exact(jax.jit(stepped), jax.jit(ddim), draw, "a variance-exploding Euler step from a zero-SNR "
                    "sigma", seeds=EULER_SEEDS, truth_fn=ddim)


POSTERIOR_SEEDS = 8
"""The DDIM posterior site's declared draws (check 1), sized by `seeds_for` paired with Dew's step on
armada: the most any process took."""


@pytest.mark.parametrize("case", FAMILIES)
def test_ddim_at_eta_one_steps_from_the_ddpm_posterior_on_every_gaussian_process(case):
    """DDIM at eta 1 draws its step from the forward posterior q(x_s | x_t, x_0) of the process it
    walks, variance preserving, exploding or a rectified flow: its mean alpha_s x_0 +
    alpha_t sigma_s^2 / (alpha_s sigma_t) eps and its standard deviation sigma_s sigma_{t|s} /
    sigma_t, with sigma_{t|s}^2 = sigma_t^2 - (alpha_t / alpha_s)^2 sigma_s^2. DDIM's own form,
    alpha_s x_0 + sqrt(sigma_s^2 - std^2) eps + std z, is that posterior in float64. Each row steps
    over its own interval of the process's grid, as the walk passes a row's times, so the
    coefficients' roundings are many: Dew's step is on par with DDIM's form written plainly in float32
    over the draws (check 1), truth the posterior in float64 on the same denoiser outputs and noise. The
    variance-preserving special case of the deviation drew no noise on a variance-exploding process and
    the wrong amount on a flow."""
    build, shape, _ = PROCESS_CASES[case]
    process, model = build()
    grid = np.asarray(process.times(65))
    params = model.init(jax.random.PRNGKey(1), jnp.ones((1, *shape)), jnp.ones((1,)))
    denoise = process.denoiser(model, params, {})
    solver = DDIM(eta=1.0)
    schedule = process.sampler_schedule

    def draw(seed):
        rows = np.random.default_rng([6, seed]).integers(0, len(grid) - 2, 512)
        t, t_next = jnp.asarray(grid[rows]), jnp.asarray(grid[rows + 1])
        x_T = jax.random.normal(jax.random.fold_in(jax.random.key(4), seed), (len(rows), *shape),
                                jnp.float32) * 2
        denoised, eps = denoise(x_T, t)
        noise = jax.random.normal(jax.random.fold_in(jax.random.key(5), seed), x_T.shape, jnp.float32)
        return x_T, t, t_next, denoised, eps, noise, np.int32(seed)

    def coefficients(t, t_next):
        """alpha_t, sigma_t, alpha_s, sigma_s and DDIM's standard deviation, each shaped to a row."""
        shaped = (-1,) + (1,) * len(shape)
        target = t - schedule.step_interval(t, t_next)
        # A tabulated schedule's rates are float32 at any time: widened with the time, so the truth's
        # coefficients are float64's.
        a_t, s_t, a_s, s_s = (jnp.reshape(rate, shaped).astype(t.dtype) for time in (t, target)
                              for rate in schedule.rates(time))
        return a_t, s_t, a_s, s_s, s_s / s_t * jnp.sqrt(s_t ** 2 - (a_t / a_s) ** 2 * s_s ** 2)

    def stepped(x_T, t, t_next, denoised, eps, noise, seed):
        key = jax.random.fold_in(jax.random.key(5), seed)
        return solver.step(x_T, t, t_next, denoised, eps, (), key, process, denoise)[0]

    def ddim(x_T, t, t_next, denoised, eps, noise, seed):
        _, _, a_s, s_s, std = coefficients(t, t_next)
        return a_s * denoised + jnp.sqrt(s_s ** 2 - std ** 2) * eps + std * noise

    def posterior(x_T, t, t_next, denoised, eps, noise, seed):
        a_t, s_t, a_s, s_s, std = coefficients(t, t_next)
        return a_s * denoised + a_t * s_s ** 2 / (a_s * s_t) * eps + std * noise

    # The two forms are one in float64, to its rounding of each term, on the first draw's float32 rates.
    _, t, t_next, denoised, eps, noise, _ = draw(0)
    a_t, s_t, a_s, s_s = (np.asarray(rate, np.float64) for rate in coefficients(t, t_next)[:4])
    std = s_s / s_t * np.sqrt(s_t ** 2 - (a_t / a_s) ** 2 * s_s ** 2)
    assert np.all(std > 0)
    denoised, eps, noise = (np.asarray(value, np.float64) for value in (denoised, eps, noise))
    exact = a_s * denoised + a_t * s_s ** 2 / (a_s * s_t) * eps + std * noise
    np.testing.assert_allclose(a_s * denoised + np.sqrt(s_s ** 2 - std ** 2) * eps + std * noise, exact,
                               rtol=1e-12, atol=1e-12 * float(np.abs(exact).max()))
    assert_as_exact(jax.jit(stepped), jax.jit(ddim), draw, f"DDIM at eta 1 on the {case} process",
                    seeds=POSTERIOR_SEEDS, truth_fn=posterior)


@pytest.mark.parametrize("solver", [DDIM(eta=1.0), DDPM("small"), DDPM("large")],
                         ids=["ddim", "ddpm-small", "ddpm-large"])
def test_a_step_between_equal_levels_draws_no_noise(solver):
    """A step between two equal levels of a variance-exploding process, as a grid's plateau holds,
    has a transition of no variance: its draw is multiplied by exactly zero, so two draws give one
    result, compiled as a walk compiles it."""
    process, model = karras_process()
    params = model.init(jax.random.PRNGKey(1), jnp.ones((1, 4)), jnp.ones((1,)))
    denoise = process.denoiser(model, params, {})
    x = jax.random.normal(jax.random.key(2), (8, 4), jnp.float32)
    level = jnp.full((8,), 0.4, jnp.float32)

    # The two levels are separate inputs, equal only in their values, as two positions of a walk's
    # grid are, so the compiled step computes each from its own rates.
    @jax.jit
    def stepped(t, t_next, key):
        denoised, eps = denoise(x, t)
        state = solver.init(x, jnp.stack([t[0], t_next[0]]), process, key=key)
        return solver.step(x, t, t_next, denoised, eps, state, key, process, denoise)[0]

    first, second = (np.asarray(stepped(level, jnp.array(level), jax.random.key(seed))) for seed in (3, 4))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("solver", [DPMSolverMultistep(2, "dpmsolver++"), DPMSolverMultistep(2, "dpmsolver"),
                                    DEIS(2), UniPC(2, "bh2")], ids=["dpm-pp", "dpm", "deis", "unipc"])
def test_a_solved_step_between_equal_levels_keeps_x(solver):
    """A step of a solver whose weights are solved before the walk, between two equal levels of a
    variance-exploding process, moves x by nothing and keeps it bit for bit: its weights leave x
    unshifted (`common._shifted`), where x less its scaled clean prediction and back would round x away
    (a clean prediction 2^26 times x's)."""
    process, _ = karras_process()
    x = jnp.ones((2, 4), jnp.float32)
    level = jnp.full((2,), 0.4, jnp.float32)
    state = solver.init(x, jnp.stack([level[0], level[0]]), process, key=jax.random.key(0))
    huge = jnp.full_like(x, 2.0 ** 26)
    stepped = solver.step(x, level, level, huge, -huge, state, jax.random.key(1), process, None)[0]
    np.testing.assert_array_equal(np.asarray(stepped), np.asarray(x))


class ConstantOutput(nn.Module):
    """A model whose output is `value` everywhere."""

    value: float

    @nn.compact
    def __call__(self, x, temb):
        return jnp.full_like(x, self.value)


@pytest.mark.parametrize(("solver", "transform", "end", "x", "output", "expected"), [
    (DPMSolverMultistep(1, "dpmsolver++"), DirectPredictionTransform(), 0.5, 2.0 ** 127, -(2.0 ** 127), 0.0),
    (DPMSolverSinglestep(1, "dpmsolver++"), DirectPredictionTransform(), 0.5, 2.0 ** 127, -(2.0 ** 127), 0.0),
    (UniPC(1), DirectPredictionTransform(), 0.5, 2.0 ** 127, -(2.0 ** 127), 0.0),
    (DPMSolverMultistep(1, "dpmsolver++"), DirectPredictionTransform(), 0.75, 1.5 * 2.0 ** 127,
     -1.5 * 2.0 ** 127, 0.75 * 2.0 ** 127),
    (DPMSolverMultistep(1, "dpmsolver"), EpsilonPredictionTransform(), 0.5, 2.0 ** 127, -(2.0 ** 127),
     1.5 * 2.0 ** 127),
    (DEIS(1), EpsilonPredictionTransform(), 0.5, 2.0 ** 127, -(2.0 ** 127), 1.5 * 2.0 ** 127),
    (DPMSolverMultistep(1, "dpmsolver++"), DirectPredictionTransform(), 0.5, 2.0 ** -125, 2.5 * 2.0 ** -126,
     2.25 * 2.0 ** -126),
    (DPMSolverMultistep(1, "dpmsolver++"), DirectPredictionTransform(), 1 - 2.0 ** -23, -1.5 * 2.0 ** 104,
     -float(np.finfo(np.float32).max), -(3.5 - 2.0 ** -22) * 2.0 ** 104),
], ids=["dpm-pp", "dpm-pp-singlestep", "unipc", "dpm-pp-wide", "dpm-eps", "deis", "least-normal",
        "largest-difference"])
def test_a_solved_step_whose_sample_and_prediction_are_the_floats_extremes_steps_as_unshifted(
        solver, transform, end, x, output, expected):
    """A first-order step of a solver whose weights are solved before the walk, from sigma 1 to `end` of a
    variance-exploding process, from a sample `x` at an extreme of float32 whose model output (its clean
    prediction, or its noise) is `output`, is the step its weights take unshifted, a x + b m, in float32:
    the sample less its rate times the output (`common._moved`) is past float32's range there, though the
    step is not (2^127 less -2^127; train 1362's P-F2), and so is its half-scale form at its weight doubled
    (1.5 2^127 from 1 to 0.75); each value exact in float32, whichever order its products round in. At
    float32's least normal the same: from 2 2^-126 at a clean 2.5 2^-126, 2.25 2^-126, where the shifted
    difference, -2^-127, is a subnormal a device flushes (train 1423's P0). And from 1 to 1 - 2^-23, from
    -1.5 2^104 at a clean of float32's most negative, the correctly rounded -(3.5 - 2^-22) 2^104, where the
    shifted difference lands at the float's largest and TwoSum's rounding of it overflowed, dropped
    (train 1430's P0)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    sigmas = np.asarray([1.0, end])
    denoiser = Process(SigmaGrid(sigmas, sigmas, 1.0), transform).denoiser(ConstantOutput(output), {}, {})
    x_T = jnp.full((2, 4), x, jnp.float32)
    times = np.asarray([1, 0], np.float32)
    stepped = sample(denoiser, x_T, solver=solver, key=jax.random.key(0), times=times, final_denoise=False)
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), expected, np.float32))


@pytest.mark.parametrize(("x", "noise", "expected"), [(2, 1.25, 2.75), (4, 1.5, 6.5)],
                         ids=["shift", "partner"])
def test_a_solved_step_whose_weighed_product_flushes_steps_as_unshifted(x, noise, expected):
    """A first-order noise-prediction DPM-Solver step of a rectified flow from 0.75 to 0.5 (x and its noise
    in units of 2^-126) is its unshifted step, 2 x - eps, exactly: from 2 whose noise is 1.25, 2.75, its
    shift's product, 0.75 times the noise, a subnormal a device flushes, which the shifted step read as zero
    (train 1430's P0); from 4 whose noise is 1.5, 6.5, its shift's product and difference normal but the
    noise's shifted weight, a half, weighing it to a subnormal, the shifted step's 5.75 (train 1452's P0)."""
    least = 2.0 ** -126
    denoiser = Process(FlowMatchingScheduler(), EpsilonPredictionTransform()).denoiser(
        ConstantOutput(noise * least), {}, {})
    stepped = sample(denoiser, jnp.full((2, 4), x * least, jnp.float32),
                     solver=DPMSolverMultistep(1, "dpmsolver"), key=jax.random.key(0),
                     times=np.asarray([0.75, 0.5], np.float32), final_denoise=False)
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), expected * least, np.float32))


def _midpoint_walk(sigmas: tuple[float, float, float]):
    """A second-order midpoint noise-prediction DPM-Solver walk over the variance-exploding grid `sigmas`
    (its coordinates 2, 1 and 0) from x = 0, as a function of the noise each of its two steps reads."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    levels = np.asarray(sigmas)
    process = Process(SigmaGrid(levels, levels, 1.0), EpsilonPredictionTransform())
    solver = DPMSolverMultistep(2, "dpmsolver", lower_order_final=False)
    times = jnp.asarray([2.0, 1.0, 0.0])
    start = jnp.zeros((2, 4))
    with on_host():
        state = solver.init(start, times, process, key=jax.random.key(0))

    def walk(first, second):
        x, held = start, state
        for index, eps in enumerate((first, second)):
            x, held = solver.step(x, times[index], times[index + 1], x - levels[index] * eps, eps, held,
                                  jax.random.key(0), process, None)
        return x

    return walk


def test_a_second_order_step_whose_weighed_history_difference_flushes_weighs_it_apart():
    """A second-order midpoint DPM-Solver walk over a variance-exploding grid of sigmas 4, 2 and 1 from
    x = 0, its noise predictions 2.5 and then 4 (in units of 2^-126), steps first to -2 2.5 = -5 and then by
    -(2 - 1) 4 and its history difference's -1/2 of 4 - 2.5: -9.75 exactly, the difference weighed apart,
    -2 + 1.25, where weighing it whole is -0.75, a subnormal a device flushes, -9 (train 1452's review)."""
    least = 2.0 ** -126
    stepped = _midpoint_walk((4.0, 2.0, 1.0))(*(jnp.full((2, 4), noise * least, jnp.float32)
                                                 for noise in (2.5, 4.0)))
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), -9.75 * least, np.float32))


def test_a_tapered_step_reads_no_flushed_difference_of_a_history_it_does_not_weigh():
    """A third-order noise-prediction DPM-Solver walk of a rectified flow over times 0.625, 0.5625, 0.5 and
    0.125 from 1.125 2^127, its noise 2 2^-126, 2.5 2^-126 and then 2^127, takes its last step at first order
    (its taper) to 1.875 2^127, finite as its shifted step forms it: the second history difference it weighs
    by zero, a half 2^-126 a device flushes, is none of the step's, where reading it took the step apart,
    1.75 times 1.5 2^127, past the float's range (train 1452's review)."""
    least, most = 2.0 ** -126, 2.0 ** 127
    process = Process(FlowMatchingScheduler(), EpsilonPredictionTransform())
    solver = DPMSolverMultistep(3, "dpmsolver")
    times = jnp.asarray([0.625, 0.5625, 0.5, 0.125])
    x = jnp.full((2, 4), 1.125 * most, jnp.float32)
    with on_host():
        held = solver.init(x, times, process, key=jax.random.key(0))
    for index, noise in enumerate((2 * least, 2.5 * least, most)):
        eps = jnp.full((2, 4), noise, jnp.float32)
        # A noise prediction's step reads its noise alone (`DPMSolverMultistep.step`).
        x, held = solver.step(x, times[index], times[index + 1], x, eps, held, jax.random.key(0), process,
                              None)
    np.testing.assert_array_equal(np.asarray(x), np.full((2, 4), 1.875 * most, np.float32))


def test_a_second_order_step_keeps_a_history_weight_below_the_normals():
    """A second-order midpoint noise-prediction DPM-Solver walk over a variance-exploding grid of sigmas 64,
    16 and 12 times 2^-126, from x = 0, its noise predictions 0 and then 2^100, weighs its history's
    difference by its weight below float32's normals, about -0.415 2^-126: the walk is float64's own walk
    rounded once, its history term kept, where a weight stored as a subnormal a device flushes drops it
    (train 1461's P0)."""
    least = 2.0 ** -126

    def walk():
        from dew.diffusion.schedules.source_grids import SigmaGrid

        levels = np.asarray([64 * least, 16 * least, 12 * least])
        process = Process(SigmaGrid(levels, levels, 1.0), EpsilonPredictionTransform())
        solver = DPMSolverMultistep(2, "dpmsolver", lower_order_final=False)
        times = jnp.asarray([2.0, 1.0, 0.0])
        x = jnp.zeros((2, 4))
        with on_host():
            held = solver.init(x, times, process, key=jax.random.key(0))
        for index, noise in enumerate((0.0, 2.0 ** 100)):
            eps = jnp.full((2, 4), noise, x.dtype)
            x, held = solver.step(x, times[index], times[index + 1], x - levels[index] * eps, eps, held,
                                  jax.random.key(0), process, None)
        return np.asarray(x)

    found = walk()
    with jax.enable_x64(new_val=True):
        truth = walk()
    np.testing.assert_array_equal(found, truth.astype(np.float32))


class Modelled(nn.Module):
    """A raw-F model whose arithmetic lies in a scope of its own, "modelled", where a lowering names it."""

    @nn.compact
    def __call__(self, x_scaled, temb):
        with jax.named_scope("modelled"):
            return x_scaled * 0.5 + expand(temb, x_scaled) * 0.25


def test_a_cpu_walks_step_marks_its_own_arithmetic_and_not_the_model_it_calls():
    """A CPU walk's solver step rounds its own adds and multiplies alone (`dew.sampling.walks`, the pinned
    jaxlib's no-contract mark), and the model it calls inside its step (KDPM2's midpoint) traces unmarked,
    as the walk's own call of it does: lowered for a CPU, the step's float arithmetic is marked and no
    float add or multiply of the model's scope is (review of train 1492's fold: the step's marks reached
    the model's midpoint call). A stock jaxlib states no mark (`pyproject.toml`'s platforms off Linux's
    x86-64 and aarch64), so its walk marks nothing (train 1509's review)."""
    from jax.extend.backend import no_contract_attribute
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import frontend_attributes, read_operations

    name = no_contract_attribute()
    process, _ = karras_process()
    denoise = process.denoiser(Modelled(), {}, {})
    cpu = jax.devices("cpu")[0]
    x_T = jax.device_put(jnp.ones((2, 4, 4, 3), jnp.float32), cpu)
    walk = jax.jit(lambda x: sample(denoise, x, 3, solver=KDPM2(), key=jax.random.key(1)))
    with jax.default_device(cpu):
        lowered = walk.trace(x_T).lower(lowering_platforms=("cpu",))

    def read(operation):
        if operation.name not in ("stablehlo.add", "stablehlo.subtract", "stablehlo.multiply") or (
                not isinstance(ir.RankedTensorType(operation.results[0].type).element_type, ir.FloatType)):
            return None
        marked = name is not None and frontend_attributes(operation).get(name) == "true"
        return "modelled" in str(operation.location), marked

    marks = read_operations(lowered, read)
    assert any(modelled for modelled, _ in marks)
    assert any(marked for _, marked in marks) == (name is not None)
    assert not any(marked for modelled, marked in marks if modelled)


def test_a_weight_in_the_floats_top_binade_weighs_a_term_to_the_floats_largest():
    """A weight in float32's top binade, (1 + 2^-24 + 2^-46) 2^127, times 2 - 2^-22 is just under 2^128 and
    rounds to the float's largest: a step's sum, a history's difference weighed apart (w a - w b) and weighed
    as one operand (`_formed`), and their pullbacks, each form it so, each product exact and their sum
    rounded once, where the pair's high part times the term was infinite (review of train 1490's P-F1)."""
    from dew.sampling.solvers.common import _formed, _split, _sum

    unit = 2.0 ** -23
    weight = (1 + unit / 2 + unit * unit) * 2.0 ** 127
    row = jnp.asarray(_split(np.asarray([weight]), np.float32))
    term = jnp.full((4,), 2 - 2 * unit, jnp.float32)
    largest = np.full(4, np.finfo(np.float32).max, np.float32)
    np.testing.assert_array_equal(np.asarray(_sum(row, [term])), largest)
    apart = jnp.asarray(_split(np.asarray([weight, -weight]), np.float32))
    for label, weighed in {"apart": lambda a, b: _sum(apart, [a, b]),
                           "one operand": lambda a, b: _formed(row, [(a, b)])}.items():
        applied, pullback = jax.vjp(weighed, term, jnp.zeros_like(term))
        np.testing.assert_array_equal(np.asarray(applied), largest, err_msg=label)
        pulled_a, pulled_b = pullback(term)
        np.testing.assert_array_equal(np.asarray(pulled_a), largest, err_msg=label)
        np.testing.assert_array_equal(np.asarray(pulled_b), -largest, err_msg=label)


def test_a_sum_beside_a_weight_in_the_floats_top_binade_keeps_its_other_terms_own_scale():
    """A step's sum whose weights pass float32's top binade beside others weighs those others at their own
    scale and restores the large ones' power once they have cancelled, its derivatives likewise: two
    products of 2^127 that cancel leave 2^-126 of a third whole, not formed at half that and flushed; 2^127
    times 2 beside 2^126 times -3 is 2^126, not infinite before the second cancels it, as is its tangent at
    those tangents; and a term weighed by one beside one weighed by 2^127 pulls a cotangent of 2^127 back
    as 2^127, not doubled past the range first (reviews of train 1490's P-F1); two products of 2^127 under
    weights of one beside -2^128 times one, which cancel them, sum to zero, each formed under the large
    weight's power before any is summed, not past the range at their own scale first (train 1505's F5); and
    three of 2^127 under weights of 1, 1 and -1 sum to 2^127 (train 1519's P-F6: the first two summed past
    the range)."""
    from dew.sampling.solvers.common import _split, _sum

    def row(*weights: float) -> jax.Array:
        return jnp.asarray(_split(np.asarray(weights), np.float32))

    def full(value: float) -> jax.Array:
        return jnp.full((4,), value, jnp.float32)

    ones = full(1.0)
    np.testing.assert_array_equal(np.asarray(_sum(row(2.0 ** 127, -(2.0 ** 127), 2.0 ** -126),
                                                  [ones, ones, ones])), full(2.0 ** -126))
    crossing = row(2.0 ** 127, 2.0 ** 126)
    np.testing.assert_array_equal(np.asarray(_sum(crossing, [full(2.0), full(-3.0)])), full(2.0 ** 126))
    _, tangent = jax.jvp(lambda a, b: _sum(crossing, [a, b]), (ones, full(-1.0)), (full(2.0), full(-3.0)))
    np.testing.assert_array_equal(np.asarray(tangent), full(2.0 ** 126))
    _, pullback = jax.vjp(lambda b: _sum(row(2.0 ** 127, 1.0), [ones, b]), full(0.0))
    (pulled,) = pullback(full(2.0 ** 127))
    np.testing.assert_array_equal(np.asarray(pulled), full(2.0 ** 127))
    np.testing.assert_array_equal(np.asarray(_sum(row(1.0, 1.0, -(2.0 ** 128)),
                                                  [full(2.0 ** 127), full(2.0 ** 127), ones])), full(0.0))
    np.testing.assert_array_equal(np.asarray(_sum(row(1.0, 1.0, -1.0), [full(2.0 ** 127)] * 3)),
                                  full(2.0 ** 127))


TABLED_ORDERS = {
    "multistep-3": DPMSolverMultistep(order=3, lower_order_final=False),
    "multistep-heun-eps": DPMSolverMultistep(order=2, algorithm="dpmsolver", solver_type="heun",
                                             lower_order_final=False),
    "multistep-sde": DPMSolverMultistep(order=2, algorithm="sde-dpmsolver++", lower_order_final=False),
    "singlestep-3-heun": DPMSolverSinglestep(order=3, solver_type="heun"),
    "singlestep-3-midpoint": DPMSolverSinglestep(order=3),
    "deis-3": DEIS(order=3, lower_order_final=False)}
"""Solvers whose weights a walk solves before it (`dew.sampling.solvers.common._tabled`), each taking its
higher orders over a five-step walk: their weights read the history's times too."""


class Halved(nn.Module):
    """A clean prediction of half the sample, whatever its time."""

    def __call__(self, x, time):
        return 0.5 * x


class Clean(nn.Module):
    """A clean prediction of the sample itself, whatever its time."""

    def __call__(self, x, time):
        return x


def _dpm_solver_pp(times: jax.Array, x: jax.Array, order: int) -> jax.Array:
    """Diffusers 0.34.0's DPMSolverMultistepScheduler (dpmsolver++, midpoint, no lower-order final) over a
    rectified flow (alpha 1 - t, sigma t) from `x` along `times`, its clean prediction half the sample
    (`Halved`), written from its first-, second- and third-order updates in plain float arithmetic: each
    step's order the history's up to `order`."""
    alpha, sigma = 1 - times, times
    level = jnp.log(alpha) - jnp.log(sigma)
    outputs = []
    for i in range(times.shape[0] - 1):
        outputs.append(0.5 * x)
        h = level[i + 1] - level[i]
        phi = jnp.expm1(-h)
        stepped = sigma[i + 1] / sigma[i] * x - alpha[i + 1] * phi * outputs[-1]
        if min(i + 1, order) == 2:
            first = (outputs[-1] - outputs[-2]) / ((level[i] - level[i - 1]) / h)
            stepped = stepped - 0.5 * alpha[i + 1] * phi * first
        elif min(i + 1, order) == 3:
            r0, r1 = (level[i] - level[i - 1]) / h, (level[i - 1] - level[i - 2]) / h
            near, far = (outputs[-1] - outputs[-2]) / r0, (outputs[-2] - outputs[-3]) / r1
            first, second = near + r0 / (r0 + r1) * (near - far), (near - far) / (r0 + r1)
            stepped = (stepped + alpha[i + 1] * (phi / h + 1) * first
                       - alpha[i + 1] * ((phi + h) / h ** 2 - 0.5) * second)
        x = stepped
    return x


@pytest.mark.parametrize("order", [2, 3])
def test_a_tabled_walk_differentiates_in_every_time_of_its_grid_as_its_updates_do(order):
    """DPM-Solver++ of `order` over a traced grid of six times (`sample`'s `initial=`, the state its concrete
    grid builds), its second and third orders reading its history's times, differentiates in every time as
    Diffusers' updates written plainly in float64 do (`_dpm_solver_pp`), within float64's rounding: its JVP
    along a move of every time and its VJP of a cotangent (train 1505's F1: the table read no time, its
    derivative zero; its review: held at the private row alone, the rates its history pushed never read)."""
    solver = DPMSolverMultistep(order=order, lower_order_final=False)
    grid = np.asarray([0.9, 0.75, 0.6, 0.45, 0.3, 0.15])
    with jax.enable_x64(new_val=True):
        move = jnp.asarray([0.4, 0.3, -0.2, 0.5, 0.1, 1.0], jnp.float64)
        process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
        denoise = process.denoiser(Halved(), {}, {})
        x = jnp.linspace(-1.0, 1.0, 8, dtype=jnp.float64).reshape(2, 4)
        initial = solver.init(x, grid, process, key=jax.random.key(0))

        def walked(times):
            return sample(denoise, x, solver=solver, key=jax.random.key(0), times=times, initial=initial,
                          final_denoise=False)

        def updated(times):
            return _dpm_solver_pp(times, x, order)

        times = jnp.asarray(grid)
        cotangent = jnp.cos(jnp.arange(8, dtype=jnp.float64)).reshape(2, 4)
        moved, truth = (jax.jvp(walk, (times,), (move,))[1] for walk in (walked, updated))
        pulled, pulled_truth = (jax.vjp(walk, times)[1](cotangent)[0] for walk in (walked, updated))
    assert_computes_the_oracle(np.asarray(moved), np.asarray(truth), f"order {order} jvp", roundings=128)
    assert_computes_the_oracle(np.asarray(pulled), np.asarray(pulled_truth), f"order {order} vjp",
                               roundings=128)


def test_a_tabled_steps_weight_tangents_that_cancel_cancel_in_range():
    """A float32 DPM-Solver++ step of no length from 1/2 on a rectified flow, x and its clean prediction both
    2^127: the sample holds still as its target moves, the weights' tangents +2 (x's) and -2 (the
    prediction's) cancelling, so its derivative is zero (its review: their products formed whole, 2^128
    and -2^128, read NaN)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    x = jnp.full((1, 2), 2.0 ** 127, jnp.float32)
    denoise = process.denoiser(Clean(), {}, {})
    solver = DPMSolverMultistep(order=1)
    initial = solver.init(x, np.asarray([0.5, 0.5], np.float32), process, key=jax.random.key(0))
    _, moved = jax.jvp(lambda target: sample(denoise, x, solver=solver, key=jax.random.key(0),
                                             times=jnp.stack([jnp.asarray(0.5), target]), initial=initial,
                                             final_denoise=False),
                       (jnp.asarray(0.5),), (jnp.asarray(1.0),))
    np.testing.assert_array_equal(np.asarray(moved), np.zeros((1, 2), np.float32))


@pytest.mark.parametrize("solver", [DPMSolverMultistep(order=1), DPMSolverSinglestep(order=1), DEIS(order=1)],
                         ids=["multistep", "singlestep", "deis"])
def test_a_tabled_steps_derivative_in_its_sample_moves_with_its_target(solver):
    """A first-order tabled step on a rectified flow from 1/2 to t = 3/8, its clean prediction zero, takes x
    to 2t x, in float64 as the equation does: its derivative in x, 2t, moves with its target time by 2, and
    its derivative in the time, 2x, moves with x by 2, each taken forward (train 1519's P-F3: the sample's
    derivative weighed by the table's fixed weights and the time's with the terms held, each read 0) and as
    the derivative of a gradient: the sum's gradient in x moves with the time by 2, and its gradient in the
    time, 2 a sample, moves with x along ones by 2 each, 4 (train 1529's P-F1: the gradient in x pulled back
    by the table's weights alone, read 0)."""
    with jax.enable_x64(new_val=True):
        process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
        denoise = process.denoiser(ZeroEndpoint(), {}, {})
        x = jnp.ones((1, 2), jnp.float64)
        initial = solver.init(x, np.asarray([0.5, 0.375]), process, key=jax.random.key(0))
        target = jnp.asarray(0.375, jnp.float64)

        def walked(start, end):
            return sample(denoise, start, solver=solver, key=jax.random.key(0),
                          times=jnp.stack([jnp.asarray(0.5, jnp.float64), end]), initial=initial,
                          final_denoise=False)

        def in_x(end):
            return jax.jvp(lambda start: walked(start, end), (x,), (jnp.ones_like(x),))[1]

        def in_time(start):
            return jax.jvp(lambda end: walked(start, end), (target,), (jnp.ones_like(target),))[1]

        def summed(start, end):
            return jnp.sum(walked(start, end))

        crossed = {"time of x": jax.jvp(in_x, (target,), (jnp.ones_like(target),))[1],
                   "x of time": jax.jvp(in_time, (x,), (jnp.ones_like(x),))[1],
                   "time of x's gradient": jax.jvp(lambda end: jax.grad(summed)(x, end), (target,),
                                                   (jnp.ones_like(target),))[1],
                   "x of time's gradient": jax.jvp(lambda start: jax.grad(summed, argnums=1)(start, target),
                                                   (x,), (jnp.ones_like(x),))[1]}
    expected = {"x of time's gradient": np.full((), 2.0 * x.size)}
    for label, moved in crossed.items():
        assert_computes_the_oracle(np.asarray(moved), expected.get(label, np.full((1, 2), 2.0)), label,
                                   roundings=64)


def test_a_tabled_steps_tangent_reads_no_direction_its_row_weighs_by_nothing():
    """A float32 first-order DPM-Solver++ step on a rectified flow from 1/2 to 3/8, its clean prediction
    zero, along a direction of 2^127 in x: its tangent is 0.75 2^127, finite, though its noise prediction's
    direction, x's over sigma 1/2, is 2^128, past the range, which the step weighs by nothing (train 1519's
    P-F3 review: a factor of no value beside it read NaN)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    denoise = process.denoiser(ZeroEndpoint(), {}, {})
    x = jnp.ones((1, 2), jnp.float32)
    solver = DPMSolverMultistep(order=1)
    times = np.asarray([0.5, 0.375], np.float32)
    initial = solver.init(x, times, process, key=jax.random.key(0))
    _, moved = jax.jvp(lambda start: sample(denoise, start, solver=solver, key=jax.random.key(0),
                                            times=jnp.asarray(times), initial=initial, final_denoise=False),
                       (x,), (jnp.full((1, 2), 2.0 ** 127, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(moved), np.full((1, 2), 0.75 * 2.0 ** 127, np.float32))


def test_a_noise_sde_steps_noise_weight_moves_in_range_with_its_target():
    """A float32 first-order SDE DPM-Solver (noise prediction) step of a variance-exploding walk from sigma
    2^70 to 1 (rho 1), x 0 and its clean prediction 0: the sample is the drawn noise times sqrt(2^140 - 1),
    in range, and so is its derivative in its target time (its review: e^140 formed before its square root
    read infinite, its derivative NaN)."""
    schedule = KarrasVENoiseScheduler(sigma_min=1.0, sigma_max=2.0 ** 70, rho=1)
    process = Process(schedule, DirectPredictionTransform())
    x = jnp.zeros((1, 2), jnp.float32)
    denoise = process.denoiser(ZeroEndpoint(), {}, {})
    solver = DPMSolverMultistep(order=1, algorithm="sde-dpmsolver")
    initial = solver.init(x, np.asarray([1.0, 0.0], np.float32), process, key=jax.random.key(0))
    walked, moved = jax.jvp(lambda target: sample(denoise, x, solver=solver, key=jax.random.key(0),
                                                  times=jnp.stack([jnp.asarray(1.0), target]),
                                                  initial=initial, final_denoise=False),
                            (jnp.asarray(0.0),), (jnp.asarray(2.0 ** -40),))
    assert np.isfinite(np.asarray(walked)).all() and np.isfinite(np.asarray(moved)).all(), (walked, moved)


def test_a_tabled_step_beside_a_weight_below_the_normals_moves_by_its_weights_tangent():
    """A float32 DPM-Solver++ step of a variance-exploding walk from sigma 2^100 to 1.5 2^-50 (rho 1), x 1 and
    its clean prediction 0: x sigma_t / sigma_s, its weight 1.5 2^-150 held by the table below the normals
    at a power of 2^-150, moves with its target time as the schedule's ratio does, 2^-22 along a move of
    2^-21, finite (its review's F3: the weight's tangent formed over the table's binade first, 2^128,
    past float32's range)."""
    schedule = KarrasVENoiseScheduler(sigma_min=1.5 * 2.0 ** -50, sigma_max=2.0 ** 100, rho=1)
    process = Process(schedule, DirectPredictionTransform())
    x = jnp.ones((1, 2), jnp.float32)
    denoise = process.denoiser(ZeroEndpoint(), {}, {})
    solver = DPMSolverMultistep(order=1)
    initial = solver.init(x, np.asarray([1.0, 0.0], np.float32), process, key=jax.random.key(0))
    _, moved = jax.jvp(lambda target: sample(denoise, x, solver=solver, key=jax.random.key(0),
                                             times=jnp.stack([jnp.asarray(1.0), target]), initial=initial,
                                             final_denoise=False),
                       (jnp.asarray(0.0),), (jnp.asarray(2.0 ** -21),))
    sigma_s = schedule.rates(jnp.asarray(1.0))[1]
    _, ratio = jax.jvp(lambda target: schedule.rates(target)[1] / sigma_s, (jnp.asarray(0.0),),
                       (jnp.asarray(2.0 ** -21),))
    # Exact in binary: the ratio's tangent is one product of powers of two, the step's x times it.
    np.testing.assert_array_equal(np.asarray(moved), np.full((1, 2), float(ratio), np.float32))


@pytest.mark.parametrize("name", sorted(TABLED_ORDERS))
def test_a_tabled_walk_of_no_step_or_no_row_walks_as_any_walk_does(name):
    """A tabled solver's walk over a grid of one point, its state built ahead for a traced grid, takes no
    step and returns its sample; one over a batch of no row returns none (its review: no row stacked for no
    step was refused, and the grid's time read from the batch's first row of none)."""
    solver = TABLED_ORDERS[name]
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    denoise = process.denoiser(Modelled(), {}, {})
    x = jnp.ones((1, 2), jnp.float32)
    initial = solver.init(x, np.asarray([0.5], np.float32), process, key=jax.random.key(0))
    alone = jax.jit(lambda times: sample(denoise, x, solver=solver, key=jax.random.key(0), times=times,
                                         initial=initial, final_denoise=False))(jnp.asarray([0.5]))
    np.testing.assert_array_equal(np.asarray(alone), np.asarray(x))
    empty = jnp.zeros((0, 2), jnp.float32)
    none = sample(denoise, empty, solver=solver, key=jax.random.key(0),
                  times=jnp.asarray([0.9, 0.75, 0.6, 0.45]), final_denoise=False)
    assert none.shape == (0, 2)


def test_a_tabled_step_pulls_a_broadcast_prediction_back_to_its_own_shape():
    """A tabled step (`_weighted`) over a sample of two pixels beside a clean prediction of one, which its
    sum broadcasts, pulls each cotangent back to its operand's own shape and dtype (`sharding.summed_like`):
    DPM-Solver's first order onto a clean target weighs the prediction by the target's alpha, one, its
    cotangent the two pixels' summed (train 1505's F2: handed a cotangent of the sample's shape, the
    prediction's pullback was refused). The cotangent's derivative in the target time pulls back to the
    prediction summed too, in range wherever it is: the clean weight 1 - t moving by -2 along 2, the two
    pixels' cotangents of 2^127 and -2^127 cancel to 0 (its review: weighed first, each passed the range,
    inf - inf), and moving by -1/2 along 1/2, two of 2^127 each move it by -2^127 and 2^127 and -2^127 by 0
    (round 2: summed first, 2^128 was out of range before its weight halved it), and two of 2^-126 by
    -2^-126, the least normal (train 1534's F2: weighed first, each -2^-127 flushed); and moving by -3/2
    along 3/2, cotangents of 1 + 2^-23 and -1 move it by -3 2^-24 exactly (train 1538's F1: each weighed
    first, 3/2 (1 + 2^-23) rounded before the pixels cancelled, read -2^-22)."""
    step, x, t_next = broadcast_step()
    _, pullback = jax.vjp(step, x, jnp.full((1, 1), 2.0, jnp.float32))
    pulled_x, pulled_clean = pullback(jnp.ones((1, 2), jnp.float32))
    np.testing.assert_array_equal(np.asarray(pulled_clean), np.full((1, 1), 2.0, np.float32))
    np.testing.assert_array_equal(np.asarray(pulled_x), np.zeros((1, 2), np.float32))
    top, least = 2.0 ** 127, 2.0 ** -126
    cases = ((2.0, (top, -top), 0.0), (0.5, (top, top), -top), (0.5, (top, -top), 0.0),
             (0.5, (least, least), -least), (1.5, (1 + 2.0 ** -23, -1.0), -3 * 2.0 ** -24))
    for along, pixels, expected in cases:
        _, moved = jax.jvp(functools.partial(broadcast_pulled, step, x, pixels=pixels), (t_next,),
                           (jnp.full((1,), along, jnp.float32),))
        np.testing.assert_array_equal(np.asarray(moved), np.full((1, 1), expected, np.float32),
                                      err_msg=f"{pixels} along {along}")


def test_a_tabled_steps_broadcast_pullback_reverses_over_reverse():
    """The broadcast prediction's pullback (`broadcast_step`) has a gradient in the target time, reverse
    over reverse: the clean weight's tangent on the two pixels' cotangents summed, -2 (train 1534's F1: its
    weighing chose a branch by the weight's tangent, which reverse mode could not transpose)."""
    step, x, t_next = broadcast_step()
    reversed_twice = jax.grad(lambda end: jnp.sum(broadcast_pulled(step, x, end, (1.0, 1.0))))(t_next)
    np.testing.assert_array_equal(np.asarray(reversed_twice), np.full((1,), -2.0, np.float32))


def broadcast_step() -> tuple[Callable, jax.Array, jax.Array]:
    """DPM-Solver's first order onto a clean target over a sample of two pixels beside a clean prediction of
    one, which its sum broadcasts: the step of the sample, the prediction, its target time and its noise
    prediction (the flow's own where none), with its sample and its target time."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    solver = DPMSolverMultistep(order=1, algorithm="dpmsolver")
    x = jnp.ones((1, 2), jnp.float32)
    state = solver.init(x, np.asarray([0.75, 0.0], np.float32), process, key=jax.random.key(0))
    t, t_next = jnp.full((1,), 0.75, jnp.float32), jnp.zeros((1,), jnp.float32)

    def step(x, clean, end=t_next, eps=None):
        eps = (x - 0.25 * clean) / 0.75 if eps is None else eps
        return solver.step(x, t, end, clean, eps, state, jax.random.key(0), process, None)[0]

    return step, x, t_next


def broadcast_pulled(step: Callable, x: jax.Array, end: jax.Array, pixels) -> jax.Array:
    """`broadcast_step`'s pullback to its prediction of 2 at target time `end`, its noise prediction zero,
    from the two pixels' cotangents `pixels`."""
    clean = jnp.full((1, 1), 2.0, jnp.float32)
    _, back = jax.vjp(lambda clean: step(x, clean, end, jnp.zeros_like(x)), clean)
    return back(jnp.asarray([pixels], jnp.float32))[0]


def test_a_tcd_step_on_a_continuous_schedule_lands_at_its_float64_target():
    """TCD's deterministic step at eta 0 on a continuous schedule (a variance-exploding Karras grid), in
    float64, lands at the interior target it is handed, 1 - 2^-26 of the way: only a tabulated schedule
    forms its index at the reference's float32, which would read that time as 1 (review of train 1490's
    P-F4)."""
    with jax.enable_x64(new_val=True):
        schedule = KarrasVENoiseScheduler(sigma_min=0.002, sigma_max=80.0, rho=7.0)
        process = Process(schedule, EpsilonPredictionTransform())
        target = jnp.full((2,), (1.0 - 2.0 ** -26) * schedule.T, jnp.float64)
        assert float(jnp.asarray(target, jnp.float32)[0]) == schedule.T
        x, denoised, eps = (jnp.full((2, 4), value, jnp.float64) for value in (1.0, 0.25, 0.5))
        landed, _ = TCD(eta=0.0).step(x, target, target, denoised, eps, (), jax.random.key(0), process, None)
        alpha, sigma = process.rates(target, like=x)
        np.testing.assert_array_equal(np.asarray(landed), np.asarray(alpha * denoised + sigma * eps))
        assert landed.dtype == jnp.float64


def test_a_tcd_step_to_a_signed_integer_grids_end_reads_its_clean_end():
    """TCD's step at eta 0.3 on a tabulated schedule whose clean end lies past its table (`TabulatedVP`,
    final_alpha_cumprod 1), over a signed integer grid ending at -1: its middle, -0.7, is past the table's
    clean end as any negative time is, so the step lands on its clean prediction, its noise weighed by
    nothing (train 1519's P-F4: cast back to the grid's integers, the middle was 0, the table's first
    row)."""
    from dew.diffusion.schedules.source_grids import TabulatedVP

    schedule = TabulatedVP(np.linspace(1e-4, 0.02, 1000), final_alpha_cumprod=1.0, stride=None)
    process = Process(schedule, EpsilonPredictionTransform())
    t, target = jnp.full((2,), 10, jnp.int32), jnp.full((2,), -1, jnp.int32)
    x, denoised, eps = (jnp.full((2, 4), value, jnp.float32) for value in (1.0, 0.25, 0.5))
    landed, _ = TCD(eta=0.3).step(x, t, target, denoised, eps, (), jax.random.key(0), process, None)
    np.testing.assert_array_equal(np.asarray(landed), np.asarray(denoised))


@pytest.mark.parametrize("algorithm", ["dpmsolver", "dpmsolver++"])
def test_a_second_order_step_weighs_a_history_by_a_weight_past_the_floats_range(algorithm):
    """A second-order multistep DPM-Solver walk over a variance-exploding Karras grid from 2^97 to 2^126
    (rho 1), at times 1, 1 - 2^-12 and 0, from x = 1 under zero noise predictions, leaves x at 1: its
    history's weight, about -2^141 for the noise prediction, is carried as its significand and binade, its
    zero difference weighed to zero, where cast whole it was -inf and times zero NaN (train 1490's P-F1)."""
    schedule = KarrasVENoiseScheduler(sigma_min=2.0 ** 97, sigma_max=2.0 ** 126, rho=1.0)
    process = Process(schedule, EpsilonPredictionTransform())
    solver = DPMSolverMultistep(2, algorithm, lower_order_final=False)
    times = jnp.asarray([1.0, 1.0 - 2.0 ** -12, 0.0]) * schedule.T
    x = jnp.ones((2, 4))
    with on_host():
        held = solver.init(x, times, process, key=jax.random.key(0))
    for index in range(2):
        x, held = solver.step(x, times[index], times[index + 1], x, jnp.zeros_like(x), held,
                              jax.random.key(0), process, None)
    np.testing.assert_array_equal(np.asarray(x), np.ones((2, 4), np.float32))


def test_a_first_order_step_weighs_a_term_of_the_normals_size_by_a_weight_below_them():
    """A first-order noise-prediction DPM-Solver step of a variance-exploding grid from 3 to 1.5 times
    2^-126, from x = 0 whose noise is 0.75, is -1.125 2^-126 exactly: its weight of 1.5 2^-126 split with
    the term, 0.75 taking none of its power where 0.75 2^-126 alone flushes (train 1461's review)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    least = 2.0 ** -126
    levels = np.asarray([3 * least, 1.5 * least])
    process = Process(SigmaGrid(levels, levels, 1.0), EpsilonPredictionTransform())
    solver, times = DPMSolverMultistep(1, "dpmsolver"), jnp.asarray([1.0, 0.0])
    x, eps = jnp.zeros((2, 4)), jnp.full((2, 4), 0.75, jnp.float32)
    with on_host():
        state = solver.init(x, times, process, key=jax.random.key(0))
    stepped, _ = solver.step(x, times[0], times[1], x - levels[0] * eps, eps, state, jax.random.key(0),
                             process, None)
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), -1.125 * least, np.float32))


def test_a_heun_step_of_no_length_leaves_x_as_it_is():
    """A Heun walk of a rectified flow between equal times, 0.5 and 0.5, from x = 0 under a clean
    prediction of 2^127 leaves x at 0: a step of no length takes no corrector, whose derivative, -2^128,
    times the zero interval was NaN (train 1474's P0)."""
    denoiser = Process(FlowMatchingScheduler(), DirectPredictionTransform()).denoiser(
        ConstantOutput(2.0 ** 127), {}, {})
    stepped = sample(denoiser, jnp.zeros((2, 4), jnp.float32), solver=Heun(), key=jax.random.key(0),
                     times=np.asarray([0.5, 0.5], np.float32), final_denoise=False)
    np.testing.assert_array_equal(np.asarray(stepped), np.zeros((2, 4), np.float32))


def test_a_heun_step_masks_its_corrector_by_row_and_keeps_a_repeated_levels_slope():
    """A Heun step of a rectified flow whose first row's interval has no length (0.5 to 0.5, x 0 under a
    clean prediction of 2^127) and whose second's has (0.5 to 0.375, x 1 under 0, then 0.375 at the
    corrector) leaves the first at 0 and corrects the second to 0.8125, its slopes 2 and 1 (its Euler step
    0.75); and a repeated level's step differentiates in its target as its slope, 2 at x 1, 2^127 at slopes
    of 2^127, 2^-126 at slopes of the least normal (review of train 1474's P0)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    x = jnp.stack([jnp.zeros(4), jnp.ones(4)])
    clean = jnp.stack([jnp.full(4, 2.0 ** 127), jnp.zeros(4)])

    def step(x, clean, after, t_next):
        return Heun().step(x, jnp.asarray([0.5, 0.5]), t_next, clean, None, (), jax.random.key(0), process,
                           lambda value, time: (after, None))[0]

    after = jnp.stack([jnp.full(4, 2.0 ** 127), jnp.full(4, 0.375)])
    stepped = step(x, clean, after, jnp.asarray([0.5, 0.375]))
    np.testing.assert_array_equal(np.asarray(stepped), np.stack([np.zeros(4), np.full(4, 0.8125)]))
    nothing = jnp.zeros((2, 4))
    _, moved = jax.jvp(lambda level: step(jnp.ones((2, 4)), nothing, nothing, level), (jnp.full((2,), 0.5),),
                       (jnp.ones((2,)),))
    np.testing.assert_array_equal(np.asarray(moved), np.full((2, 4), 2.0, np.float32))

    def unit(x, clean, level):
        return Heun().step(x, jnp.ones(2), level, clean, None, (), jax.random.key(0), process,
                           lambda value, time: (clean, None))[0]

    # From sigma 1 to itself: at x 2^127 under clean predictions of 0, slopes of 2^127 whose mean is in the
    # range though their sum is not, each slope's own derivative (-2^127) in it too; at x 0 under -2^-126,
    # slopes of the least normal, whose halves a device flushes.
    for x, clean, slope in ((2.0 ** 127, 0.0, 2.0 ** 127), (0.0, -(2.0 ** -126), 2.0 ** -126)):
        _, moved = jax.jvp(lambda level, x=x, clean=clean: unit(jnp.full((2, 4), x), jnp.full((2, 4), clean),
                                                                level),
                           (jnp.ones(2),), (jnp.ones(2),))
        np.testing.assert_array_equal(np.asarray(moved), np.full((2, 4), slope, np.float32))


def test_a_solved_steps_tangent_is_its_unshifted_updates():
    """The tangent of a first-order DPM-Solver++ step of a variance-exploding process from sigma 1 to 0.5,
    half x and half its clean prediction, from x = 1 whose clean prediction 2 - x follows it, is its
    unshifted update's: a tangent of 2^127 steps to 0, where the shifted difference's, 2^127 less -2^127,
    passes the float's range before it is weighed (train 1430's P0)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    sigmas = np.asarray([1.0, 0.5])
    process = Process(SigmaGrid(sigmas, sigmas, 1.0), DirectPredictionTransform())
    solver, times = DPMSolverMultistep(1, "dpmsolver++"), jnp.asarray([1, 0], jnp.float32)
    start = jnp.ones((2, 4), jnp.float32)
    with on_host():
        state = solver.init(start, times, process, key=jax.random.key(0))

    def step(value):
        clean = 2 - value
        return solver.step(value, times[0], times[1], clean, value - clean, state, jax.random.key(0), process,
                           None)[0]

    _, moved = jax.jvp(step, (start,), (jnp.full((2, 4), 2.0 ** 127, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(moved), np.zeros((2, 4), np.float32))


def test_a_second_order_steps_tangent_cancels_equal_history_tangents():
    """The tangent of a second-order midpoint DPM-Solver walk in its noise predictions over a
    variance-exploding grid of sigmas 0.5 + 2^-8, 0.5 and 0.25 (its coordinates 2, 1 and 0), from x = 0,
    both predictions moved alike by 2^127, is 2^127 times its unit tangent, a power of two scaling every term
    exactly: its history's difference moves by nothing, where taking each prediction apart under its
    history weight, about 11, passes the range (train 1430's review)."""
    walk = _midpoint_walk((0.5 + 2.0 ** -8, 0.5, 0.25))

    def tangent(size):
        moved = jnp.full((2, 4), size, jnp.float32)
        return np.asarray(jax.jvp(lambda eps: walk(eps, eps), (jnp.zeros((2, 4)),), (moved,))[1])

    unit = tangent(1.0)
    assert np.all(unit != 0), unit
    np.testing.assert_array_equal(tangent(2.0 ** 127), unit * np.float32(2.0 ** 127))


def test_a_second_order_steps_tangent_weighs_its_history_difference_formed_whole():
    """The tangent of a second-order midpoint DPM-Solver walk over a variance-exploding grid of sigmas 8, 4
    and 2, from x = 0, in its second noise prediction alone, moved by 1.5 2^-126: its first-order part,
    -(4 - 2) of it, and its history difference's, -(4 - 2) / 2 of the difference 1.5 2^-126 less 0, both
    normal, -4.5 2^-126; halving the difference's operands first flushes each and drops the second (train
    1452's P0)."""
    least = 2.0 ** -126
    zeros = jnp.zeros((2, 4))
    _, moved = jax.jvp(_midpoint_walk((8.0, 4.0, 2.0)), (zeros, zeros),
                       (zeros, jnp.full((2, 4), 1.5 * least, jnp.float32)))
    np.testing.assert_array_equal(np.asarray(moved), np.full((2, 4), -4.5 * least, np.float32))


def test_a_flowed_steps_tangent_in_its_level_forms_no_fraction():
    """A rectified flow's Euler step from sigma 2^-16 to 3 2^-18 at x = 2^-16 and a clean prediction of
    zero, its target level moved by 2^115, moves x by 2^115 (the interval's tangent times x over sigma),
    where forming the fraction's tangent first, 2^115 / 2^-16, passes the range (train 1461's P0)."""
    clean = jnp.zeros((2, 4), jnp.float32)
    source = jnp.full((2,), 2.0 ** -16, jnp.float32)
    x = jnp.full((2, 4), 2.0 ** -16, jnp.float32)
    _, moved = jax.jvp(lambda level: _flowed_step(x, clean, source, level),
                       (jnp.full((2,), 3 * 2.0 ** -18, jnp.float32),),
                       (jnp.full((2,), 2.0 ** 115, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(moved), np.full((2, 4), 2.0 ** 115, np.float32))


def test_a_flowed_steps_pullback_takes_its_interval_before_its_level():
    """A rectified flow's Euler step from sigma 1/2 to 3/8 pulls a cotangent of 2^127 back to x as 0.75 2^127
    and to its clean prediction as 0.25 2^127, the interval -1/8 taken before the level divides (train
    1461's review: over the level first, 2^128 passed the range)."""
    source = jnp.full((2,), 0.5, jnp.float32)

    def step(x, clean):
        return _flowed_step(x, clean, source, jnp.full((2,), 0.375, jnp.float32))

    _, pullback = jax.vjp(step, jnp.ones((2, 4), jnp.float32), jnp.zeros((2, 4), jnp.float32))
    x, clean = pullback(jnp.full((2, 4), 2.0 ** 127, jnp.float32))
    np.testing.assert_array_equal(np.asarray(x), np.full((2, 4), 0.75 * 2.0 ** 127, np.float32))
    np.testing.assert_array_equal(np.asarray(clean), np.full((2, 4), 0.25 * 2.0 ** 127, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_flowed_step_pulls_a_replicated_prediction_back_across_its_split_rows():
    """Under a checked `jax.shard_map` splitting x's rows over two devices beside a replicated clean
    prediction, a near Euler update from sigma 1 to 1/2 (`sigma._flowed`, x + (x - x_0) dt / sigma) pulls
    its global sum back to the prediction as each device's partial summed: its weight 1/2 a row, both rows'
    1 (train 1461's P0: unsummed, the replicated prediction's cotangent varied and the transpose refused
    it)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.sampling.solvers.sigma import _flowed

    mesh = jax.make_mesh((2,), ("rows",), devices=jax.devices()[:2])

    def summed(x, clean):
        def local(x, clean):
            one, half = jnp.ones_like(x), jnp.full_like(x, -0.5)
            return jax.lax.psum(jnp.sum(_flowed(x, one, clean, half, one)), "rows")

        return jax.shard_map(local, mesh=mesh, in_specs=(PartitionSpec("rows"), PartitionSpec()),
                             out_specs=PartitionSpec())(x, clean)

    x = jax.device_put(jnp.ones((2, 4), jnp.float32), NamedSharding(mesh, PartitionSpec("rows")))
    pulled = jax.jit(jax.grad(summed, argnums=1))(x, jnp.ones((1, 4), jnp.float32))
    np.testing.assert_array_equal(np.asarray(pulled), np.full((1, 4), 1.0, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_tabled_steps_weights_tangents_spread_each_devices_cotangent_before_pooling_it():
    """Under a checked `jax.shard_map` over two devices, a tabled step's weights' tangents (`_pulled_by`),
    which vary over the map's axis as its cotangent does, spread back onto an operand replicated over it:
    each device's cotangent summed to the operand's shape, weighed by its own weight, then the devices
    pooled, 2 (1 + 1) + 3 (3 + 3) = 22 (review of row 14281: the devices pooled before weighing, 40)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.sampling.solvers.common import _pulled_by, _typed

    mesh = jax.make_mesh((2,), ("rows",), devices=jax.devices()[:2])
    specs = (PartitionSpec("rows"), PartitionSpec(None, "rows"), PartitionSpec())

    def local(weights, cotangent, operand):
        return _pulled_by(weights, cotangent, ((_typed(operand),),))[0][0]

    spread = jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=PartitionSpec())
    values = (jnp.asarray([2.0, 3.0]), jnp.asarray([[1.0, 1.0, 3.0, 3.0]]), jnp.zeros((1, 1)))
    placed = [jax.device_put(value, NamedSharding(mesh, spec))
              for value, spec in zip(values, specs, strict=True)]
    pooled = jax.jit(spread)(*placed)
    np.testing.assert_array_equal(np.asarray(pooled), np.full((1, 1), 22.0, np.float32))


def test_an_euler_steps_tangent_in_its_clean_prediction_forms_its_difference_whole():
    """A variance-exploding Euler step from sigma 1 to 1/2 at x = 1 and a clean prediction of 1, its
    prediction moved by 2^-125, moves x by (1/2) 2^-125 = 2^-126: halving the difference's operands
    first, each half's product with the fraction a subnormal, flushes both (train 1452's P0)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    least = 2.0 ** -126
    sigmas = np.asarray([1.0, 0.5])
    process = Process(SigmaGrid(sigmas, sigmas, 1.0), DirectPredictionTransform())
    ones = jnp.ones((2, 4), jnp.float32)

    def step(clean):
        return Euler().step(ones, jnp.full((2,), 1.0), jnp.full((2,), 0.0), clean, None, (),
                            jax.random.key(0), process, None)[0]

    _, moved = jax.jvp(step, (ones,), (jnp.full((2, 4), 2 * least, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(moved), np.full((2, 4), least, np.float32))


def _flowed_step(x, clean, source, target):
    """A rectified flow's Euler step from level `source` to `target` (rows of two), its clean prediction
    `clean`."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    return Euler().step(x, source, target, clean, None, (), jax.random.key(0), process, None)[0]


def test_an_euler_steps_derivative_in_its_level_of_its_derivative_in_x_is_the_updates():
    """The derivative in its target level of an Euler step's derivative in x, a rectified flow's interior
    step from sigma 0.5 at a clean prediction of zero, x (1 + (sigma_next - 0.5) / 0.5), is 1 / 0.5 exactly:
    its fraction live in its tangent, not stopped (train 1430's review)."""
    clean = jnp.zeros((2, 4), jnp.float32)
    source = jnp.full((2,), 0.5, jnp.float32)

    def slope(level):
        return jax.jvp(lambda x: _flowed_step(x, clean, source, level), (jnp.ones((2, 4), jnp.float32),),
                       (jnp.ones((2, 4), jnp.float32),))[1]

    _, mixed = jax.jvp(slope, (jnp.full((2,), 0.375, jnp.float32),), (jnp.ones((2,), jnp.float32),))
    np.testing.assert_array_equal(np.asarray(mixed), np.full((2, 4), 2.0, np.float32))


@pytest.mark.parametrize(("x", "along", "expected"), [(1.0, 2.0 ** 126, 2.0 ** 127),
                                                       (3 * 2.0 ** -126, 0.25, 1.5 * 2.0 ** -126)],
                         ids=["near-the-largest", "near-the-least-normal"])
def test_an_euler_steps_tangent_in_its_level_weighs_its_difference_by_its_fractions(x, along, expected):
    """An Euler step's tangent in its target level, a rectified flow's interior step from sigma 0.5 to
    0.375 at a clean prediction of zero, is its fraction's tangent (along / 0.5) times the difference
    x - x_0 = x: 2^127 at x = 1 moved by 2^126, finite where the fraction doubled before weighing passes the
    range; 1.5 2^-126 at x = 3 2^-126 moved by 1/4, normal where weighing each half of x flushes (train
    1430's review)."""
    clean = jnp.zeros((2, 4), jnp.float32)
    source = jnp.full((2,), 0.5, jnp.float32)
    _, moved = jax.jvp(lambda level: _flowed_step(jnp.full((2, 4), x, jnp.float32), clean, source, level),
                       (jnp.full((2,), 0.375, jnp.float32),), (jnp.full((2,), along, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(moved), np.full((2, 4), expected, np.float32))


def test_an_euler_steps_tangent_in_its_levels_is_its_formed_differences():
    """The tangent in its target level of an Euler step of a linear variance-exploding grid from sigma 1
    to 0.75, from x = 2^127 at the same clean prediction, is the difference the step formed, zero, times
    the fraction's: no product of the fraction's tangent with x and with its clean prediction apart (2
    2^127 less 2 2^127; train 1430's P0)."""
    schedule = KarrasVENoiseScheduler(sigma_min=0.75, sigma_max=1.0, rho=1.0)
    process = Process(schedule, DirectPredictionTransform())
    x = jnp.full((2, 4), 2.0 ** 127, jnp.float32)
    top, bottom = jnp.full((2,), schedule.T, jnp.float32), jnp.zeros((2,), jnp.float32)

    def step(level):
        return Euler().step(x, top, level, x, None, (), jax.random.key(0), process, None)[0]

    _, moved = jax.jvp(step, (bottom,), (jnp.full((2,), 8 * schedule.T, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(moved), np.zeros((2, 4), np.float32))


def test_a_solved_step_whose_sum_lands_near_the_largest_float_steps_finite():
    """A first-order noise-prediction step over a variance-exploding process from sigma 2 to 1, from x =
    -3 2^103 whose noise is float32's most negative: its shifted difference passes float32's range, so the
    step is taken unshifted, x + FLT_MAX, which rounds to FLT_MAX - 2^104, finite, though the rounding a
    compensated sum carries there passes the range (train 1407's P0)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    most = float(np.finfo(np.float32).max)
    sigmas = np.asarray([2.0, 1.0])
    denoiser = Process(SigmaGrid(sigmas, sigmas, 1.0), EpsilonPredictionTransform()).denoiser(
        ConstantOutput(-most), {}, {})
    x_T = jnp.full((2, 4), -3 * 2.0 ** 103, jnp.float32)
    stepped = sample(denoiser, x_T, solver=DPMSolverMultistep(1, "dpmsolver"), key=jax.random.key(0),
                     times=np.asarray([1, 0], np.float32), final_denoise=False)
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), most - 2.0 ** 104, np.float32))


def test_a_solved_step_whose_weighted_difference_overflows_steps_as_unshifted():
    """A first-order noise-prediction step over a rectified flow from t 0.75 to 0.5, from x = 0 whose noise
    is 1.5 2^127: its shifted difference, -1.125 2^127, is finite, its product with its weight 2 is not, and
    the step is the one its weights take unshifted, -1.5 2^127 (train 1373's F1)."""
    process = Process(FlowMatchingScheduler(), EpsilonPredictionTransform())
    denoiser = process.denoiser(ConstantOutput(1.5 * 2.0 ** 127), {}, {})
    x_T = jnp.zeros((2, 4), jnp.float32)
    stepped = sample(denoiser, x_T, solver=DPMSolverMultistep(1, "dpmsolver"), key=jax.random.key(0),
                     times=np.asarray([0.75, 0.5], np.float32), final_denoise=False)
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), -1.5 * 2.0 ** 127, np.float32))


def test_an_endpoint_step_at_the_floats_extremes_keeps_every_term_it_weighs():
    """A first-order clean-prediction step from a variance-preserving table's pure-noise end, from x at 1.5
    2^127 whose clean prediction is the same: its row shifts nothing and weighs the clean prediction and the
    noise as they are, so its overflowing sum is the walk's own, no term of it dropped for a shift it never
    took (train 1373's F1 review)."""
    from dew.diffusion.schedules.discrete import DiscreteNoiseScheduler

    process = Process(DiscreteNoiseScheduler(np.asarray([0.5, 1.0])), DirectPredictionTransform())
    denoiser = process.denoiser(ConstantOutput(1.5 * 2.0 ** 127), {}, {})
    x_T = jnp.full((2, 4), 1.5 * 2.0 ** 127, jnp.float32)
    stepped = sample(denoiser, x_T, solver=DPMSolverMultistep(1, "dpmsolver++"), key=jax.random.key(0),
                     times=np.asarray([1, 0], np.float32), final_denoise=False)
    assert np.all(np.isposinf(np.asarray(stepped)))


class Flipping(nn.Module):
    """A model whose output is -2^127 above model time `at` and +2^127 below it."""

    at: float

    @nn.compact
    def __call__(self, x, temb):
        later = jnp.reshape(temb, (-1,) + (1,) * (x.ndim - 1)) > self.at
        return jnp.where(later, -(2.0 ** 127), 2.0 ** 127) * jnp.ones_like(x)


@pytest.mark.parametrize(("solver", "expected"), [
    (DEIS(order=2, lower_order_final=False), None),
    (DPMSolverMultistep(2, "dpmsolver", lower_order_final=False), -0.5 * 2.0 ** 127),
    (UniPC(order=2, predict_x0=False, lower_order_final=False), None)], ids=["deis", "dpm", "unipc"])
def test_a_second_order_step_whose_history_spans_the_floats_extremes_stays_finite(solver, expected):
    """Two noise-prediction steps over a variance-exploding grid of sigmas 1, 0.5 and 0.25 from x at
    -2^126, its noise -2^127 then +2^127: the first lands at zero, and the second order step's history
    difference, 2^128, is past float32's range though its weighted outputs are not, so the step weighs them
    apart: finite, DPM-Solver's midpoint step -0.25 2^127 less half its weight on 2^128, -0.5 2^127 exactly
    (train 1379's P-F1). The grid's times count its levels from its last (`SigmaGrid`: 2, 1, 0)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    sigmas = np.asarray([1.0, 0.5, 0.25])
    process = Process(SigmaGrid(sigmas, sigmas, 1.0), EpsilonPredictionTransform())
    denoiser = process.denoiser(Flipping(0.75), {}, {})
    x_T = jnp.full((2, 4), -(2.0 ** 126), jnp.float32)
    stepped = np.asarray(sample(denoiser, x_T, solver=solver, key=jax.random.key(0),
                                times=np.asarray([2.0, 1.0, 0.0], np.float32), final_denoise=False))
    assert np.all(np.isfinite(stepped)), stepped
    if expected is not None:
        np.testing.assert_array_equal(stepped, np.full((2, 4), expected, np.float32))


def test_a_tapered_final_step_reads_no_history_it_does_not_weigh():
    """An order-2 noise-prediction walk whose last step tapers to first order (`lower_order_final`) over a
    rectified flow's times 0.875, 0.75 and 0.25 from zero, its noise -2^127 then +2^127: the history it no
    longer weighs, 2^128 apart, decides nothing, and the last step is its first-order one, 2^127."""
    # The flow's model reads its time in thousandths (`FlowMatchingScheduler.model_time`).
    process = Process(FlowMatchingScheduler(), EpsilonPredictionTransform())
    denoiser = process.denoiser(Flipping(800.0), {}, {})
    x_T = jnp.zeros((2, 4), jnp.float32)
    stepped = sample(denoiser, x_T, solver=DPMSolverMultistep(2, "dpmsolver"), key=jax.random.key(0),
                     times=np.asarray([0.875, 0.75, 0.25], np.float32), final_denoise=False)
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), 2.0 ** 127, np.float32))


@pytest.mark.parametrize(("x", "clean", "levels", "expected"), [
    (1.0, -1 + 2.0 ** -24, (1.0, 0.5), 2.0 ** -25),
    (1.0, -1.0, (47 / 64, 47 / 128), 0.0),
    (2.0 ** -126, -(2.0 ** -126), (1.0, 0.5), 0.0),
    (2.0 ** -125, 2.5 * 2.0 ** -126, (1.0, 0.5), 2.25 * 2.0 ** -126),
], ids=["residual", "fraction", "least-normal", "subnormal-difference"])
def test_a_flow_step_between_near_levels_steps_as_ddim_exactly(x, clean, levels, expected):
    """One Euler step of a rectified flow between near levels, from `x` whose clean prediction is `clean`,
    lands where DDIM's exact step does: from sigma 1 to 0.5 at 1 and -1 + 2^-24, its difference, 2 -
    2^-24, rounds to 2, and the step keeps what rounding took, 2^-25 exactly, not 0 (train 1389's P0); from
    47/64 to 47/128 at 1 and -1, half the way to its clean prediction, 0 exactly, not the 2^-24 that
    dividing by the level and multiplying by the interval round to (train 1407's P0); at float32's least
    normal and its negative, 0, its values not halved into subnormals a device flushes (train 1419's P0);
    and from 2 2^-126 at 2.5 2^-126, 2.25 2^-126, the half-step its difference makes, a subnormal, not
    flushed (train 1419's review)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    denoiser = process.denoiser(ConstantOutput(clean), {}, {})
    stepped = sample(denoiser, jnp.full((2, 4), x, jnp.float32), solver=Euler(), key=jax.random.key(0),
                     times=np.asarray(levels, np.float32), final_denoise=False)
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), expected, np.float32))


@pytest.mark.parametrize(("x", "follows", "tangent", "expected"), [
    (2.0 ** -126, False, 2.0 ** 120, 2.0 ** 119),
    (2.0 ** 127, True, 2.0 ** 127, 0.0),
], ids=["least-normal", "largest"])
def test_a_flow_steps_tangent_is_its_weighed_updates(x, follows, tangent, expected):
    """The tangent of one Euler step of a rectified flow from sigma 1 to 0.5, half x and half its clean
    prediction, is that update's: at float32's least normal, x = 2^-126 whose clean prediction is its
    negative, held, an input tangent of 2^120 steps to 2^119, where the primal's own scale at these values
    (2^24) would carry it past the range (train 1423's P0); at 2^127 whose clean prediction is its negative,
    following x, a tangent of 2^127 steps to 0, where the difference of the operands' tangents before they
    are weighed, 2^128, is past it (its review)."""
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    held = jnp.full((2, 4), -x, jnp.float32)
    times = jnp.full((2,), 1.0, jnp.float32), jnp.full((2,), 0.5, jnp.float32)

    def step(value):
        clean = -value if follows else held
        return Euler().step(value, *times, clean, None, (), jax.random.key(0), process, None)[0]

    start = jnp.full((2, 4), x, jnp.float32)
    _, moved = jax.jvp(step, (start,), (jnp.full((2, 4), tangent, jnp.float32),))
    np.testing.assert_array_equal(np.asarray(moved), np.full((2, 4), expected, np.float32))


@pytest.mark.parametrize(("x", "expected"), [(2.0 ** -26, 9 * 2.0 ** -26), (3 * 2.0 ** -26, 11 * 2.0 ** -26)],
                         ids=["whole", "part"])
def test_a_short_step_from_a_small_sample_keeps_the_sample_its_shift_rounds_away(x, expected):
    """A first-order DPM-Solver++ step of a variance-exploding grid from sigma 1 to 1 - 2^-23, from a small
    x whose clean prediction is 1: the shifted difference x - 1 rounds x away, whole or in part, and the step
    keeps what it rounded away, the unshifted step's exactly: 9 2^-26 from 2^-26, not 8, and 11 2^-26 from
    3 2^-26, not 12 (train 1389's P0)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    sigmas = np.asarray([1.0, 1.0 - 2.0 ** -23])
    process = Process(SigmaGrid(sigmas, sigmas, 1.0), DirectPredictionTransform())
    denoiser = process.denoiser(ConstantOutput(1.0), {}, {})
    stepped = sample(denoiser, jnp.full((2, 4), x, jnp.float32), solver=DPMSolverMultistep(1, "dpmsolver++"),
                     key=jax.random.key(0), times=np.asarray([1.0, 0.0], np.float32), final_denoise=False)
    np.testing.assert_array_equal(np.asarray(stepped), np.full((2, 4), expected, np.float32))


def test_a_third_order_step_whose_shift_overflows_keeps_its_finite_history_whole():
    """Three noise-prediction DEIS steps of a variance-exploding grid of sigmas 1, 0.5, 0.25 and 0.125 from
    x = -2^126, its noise 1.5 2^127 throughout: the third step's shifted difference passes float32's range,
    and its history's differences, zero, are weighed whole, not apart (whose products, inf less inf, are no
    number), so the walk lands finite (train 1389's P0)."""
    from dew.diffusion.schedules.source_grids import SigmaGrid

    sigmas = np.asarray([1.0, 0.5, 0.25, 0.125])
    process = Process(SigmaGrid(sigmas, sigmas, 1.0), EpsilonPredictionTransform())
    denoiser = process.denoiser(ConstantOutput(1.5 * 2.0 ** 127), {}, {})
    stepped = sample(denoiser, jnp.full((2, 4), -(2.0 ** 126), jnp.float32),
                     solver=DEIS(order=3, lower_order_final=False), key=jax.random.key(0),
                     times=np.asarray([3.0, 2.0, 1.0, 0.0], np.float32), final_denoise=False)
    assert np.all(np.isfinite(np.asarray(stepped))), stepped


WALK_SEEDS = 8
"""The DDIM-against-Diffusers walk's declared draws (check 1), sized by `seeds_for` paired with Dew's walk on
armada."""


def test_ddim_at_eta_one_walks_as_diffusers_ddim_scheduler_on_the_same_draws():
    """DDIM at eta 1 over a variance-preserving source grid walks as Diffusers 0.34.0's
    `DDIMScheduler(eta=1)` given the same draws (`variance_noise`): every walked latent on par with the
    source's float32 walk over the draws (check 1), truth DDIM's independent float64 oracle
    (tools/float64_schedulers.py) on the same draws."""
    import torch
    from diffusers.schedulers import scheduling_ddim
    from tool_support import scheduler_oracles

    from dew.diffusion.schedules.source import SourceSchedule
    from dew.nn.inputs import request_key

    config = {"_class_name": "DDIMScheduler", "num_train_timesteps": 1000, "beta_start": 0.00085,
              "beta_end": 0.012, "beta_schedule": "scaled_linear", "clip_sample": False,
              "set_alpha_to_one": False, "timestep_spacing": "trailing"}
    steps = 6
    schedule = SourceSchedule.from_config(config)
    process, times = schedule.sampling(steps)
    denoise = process.denoiser(SourceOracle(), {}, {})
    oracles = scheduler_oracles()

    def draw(seed):
        return np.random.default_rng([9, seed]).normal(size=(2, 3, 64)).astype(np.float32), np.int32(seed)

    def walked(initial, seed):
        _, latents = sample(denoise, jnp.asarray(initial), solver=DDIM(eta=1.0), key=int(seed), times=times,
                            final_denoise=False, record=lambda x, state, denoised: x)
        return tuple(latents)

    def source(dtype):
        def run(initial, seed):
            draws = [np.asarray(jax.random.normal(jax.random.fold_in(request_key(int(seed)), index),
                                                  initial.shape, jnp.float32)) for index in range(steps)]
            library = scheduling_ddim.DDIMScheduler.from_config(config)
            scheduler = oracles.oracle_of(library) if dtype == torch.float64 else library
            scheduler.set_timesteps(steps)
            x = torch.tensor(np.asarray(initial), dtype=dtype)
            latents = []
            for time, noise in zip(scheduler.timesteps, draws, strict=True):
                prediction = torch.sin(scheduler.scale_model_input(x, time)) * 0.07 + time * 0.001
                x = scheduler.step(prediction, time, x, eta=1.0,
                                   variance_noise=torch.tensor(noise, dtype=dtype)).prev_sample
                latents.append(x.numpy().copy())
            return tuple(latents)
        return run

    assert_as_exact(as_given(walked), as_given(source(torch.float32)), draw,
                    "DDIM at eta 1 against Diffusers", seeds=WALK_SEEDS,
                    truth_fn=as_given(source(torch.float64)))


def test_rk4s_update_divides_by_six_as_ieee_division_does():
    """RK4's update, x + (k1 + 2 k2 + 2 k3 + k4) dt / 6, divides by six as IEEE does
    (`dew.nn.precision.divided`), bit for bit: with every stage's eps the same sixteenths, so
    the stages' sum is exact, the update is the product with dt rounded once, its correctly rounded
    sixth and the sum with x, where XLA:CPU's division by a constant multiplies by the rounded
    reciprocal and parts with IEEE's quotient on about a third of values."""
    process, _ = karras_process()
    rng = np.random.default_rng(6)
    x = rng.standard_normal((4096, 1)).astype(np.float32)
    eps = (rng.integers(-1024, 1024, (4096, 1)) / 16).astype(np.float32)
    times = process.times(12)
    t, t_next = jnp.full((4096,), times[0]), jnp.full((4096,), times[1])

    def denoise(at, time):
        return at, jnp.asarray(eps)

    stepped, _ = jax.jit(lambda x: RK4().step(x, t, t_next, x, jnp.asarray(eps), (), jax.random.key(0),
                                              process, denoise))(jnp.asarray(x))
    _, sigma_t = process.rates(t, like=x)
    _, sigma_s = process.rates(t_next, like=x)
    dt = np.asarray(sigma_s, np.float32) - np.asarray(sigma_t, np.float32)
    expected = x + (6 * eps * dt) / np.float32(6)
    np.testing.assert_array_equal(np.asarray(stepped).view(np.uint32), expected.view(np.uint32))


def test_pndms_runge_kutta_weighs_a_low_precision_stage_in_fp32_as_diffusers_step_prk_does():
    """PNDM's Runge-Kutta warmup weighs each stage as Diffusers' step_prk does, the product with 1/6 or
    1/3 in fp32 and rounded once to the stage's dtype, as torch's `bf16_tensor * python_float` does
    (`dew.nn.precision.scaled`): a bf16 stage of 7 weighs to 1.1640625, where rounding the sixth to
    bf16 first gives 1.171875. With the later stages zero and the state zero, the step is the
    transfer of the first stage's weight alone, `_get_prev_sample`'s, bit for bit."""
    import ml_dtypes

    process, _ = vp_process()
    rng = np.random.default_rng(7)
    eps = rng.standard_normal((4096, 1)).astype(ml_dtypes.bfloat16)
    eps[0, 0] = 7
    x = jnp.zeros((4096, 1), jnp.float32)
    times = process.times(12)
    t, t_next = jnp.full((4096,), times[0]), jnp.full((4096,), times[1])

    def denoise(at, time):
        return at, jnp.zeros((4096, 1), jnp.bfloat16)

    solver = PNDM()
    state = solver.init(x, times, process, key=jax.random.key(0))
    stepped, _ = jax.jit(lambda x, eps: solver.step(x, t, t_next, x, eps, state, jax.random.key(0), process,
                                                    denoise))(x, jnp.asarray(eps))
    weighed = (eps.astype(np.float32) * np.float32(1 / 6)).astype(ml_dtypes.bfloat16)
    assert weighed[0, 0] == 1.1640625

    @jax.jit
    def transfer(x, weighed):
        alpha2_t, sigma2_t = process.variances(t, like=x)
        alpha2_s, sigma2_s = process.variances(t_next, like=x)
        denominator = alpha2_t * sigma2_s ** 0.5 + (alpha2_t * sigma2_t) ** 0.5 * alpha2_s ** 0.5
        return (alpha2_s / alpha2_t) ** 0.5 * x - (alpha2_s - alpha2_t) * weighed / denominator

    expected = np.asarray(transfer(x, jnp.asarray(weighed)))
    np.testing.assert_array_equal(np.asarray(stepped).view(np.uint32), expected.view(np.uint32))


def test_lms_walks_a_variance_exploding_grid_near_float32s_largest():
    """LMS(order=2) on VE sigmas 2**70, 2**69, 2**68 toward a zero clean estimate: dx/dsigma = x /
    sigma, so x walks 1 -> 0.5 -> 0.25, its Lagrange basis integrated on the step's own scale where
    the absolute sigma powers would overflow on its second step (ledger 1874)."""
    process = Process(KarrasVENoiseScheduler(sigma_min=0, sigma_max=2.0 ** 70, rho=1),
                      DirectPredictionTransform())
    latents = np.asarray(walk(LMS(2), process, ZeroEndpoint(), jnp.ones((1, 3), jnp.float32),
                              [1.0, 0.5, 0.25]))
    # Every step's arithmetic is exact in binary on this grid: the walk is the exact one.
    np.testing.assert_array_equal(latents, [np.full((1, 3), 0.5), np.full((1, 3), 0.25)])


def test_a_tiny_lms_step_beside_a_distant_node_keeps_its_coefficient():
    """Nodes 2**-100 and 2**-99 beside 1, a step from 2**-100 to 0: the basis of the latest node
    integrates to -1.5 * 2**-100 (on s in [0, 1], (1 + s)(1 + 2**-100 s) times the step -2**-100), its
    coefficient kept where a scale set by the distant node would round it to zero; and beside nodes 1
    and 2, where a power of the nodes would overflow, to the step's width (ledger 1874)."""
    from dew.sampling.solvers.sigma import _lagrange_integral

    tiny = jnp.float32(2.0 ** -100)
    coefficient = float(_lagrange_integral([tiny, 2 * tiny, jnp.float32(1.0)], 0, tiny, jnp.float32(0.0)))
    # 1.5 plus terms of 2**-100 rounds to 1.5, and the step's width is a power of two: exact in float32.
    assert coefficient == -1.5 * 2.0 ** -100
    # A step to zero from 2**-100 beside nodes 1 and 2, the end of a VE walk at order 3: its factors
    # are 1 plus terms of 2**-100, so the latest node's basis integrates to the step's width.
    nodes = [tiny, jnp.float32(1.0), jnp.float32(2.0)]
    coefficient = float(_lagrange_integral(nodes, 0, tiny, jnp.float32(0.0)))
    assert coefficient == -(2.0 ** -100)


def test_an_empty_lms_step_integrates_to_zero_with_the_basis_as_its_derivative():
    """Over an empty step (a = b) the Lagrange basis integrates to zero, and its derivative in the
    step's end is the basis at that end: 1 for the node it is 1 at, 0 for the other (ledger 1874)."""
    from dew.sampling.solvers.sigma import _lagrange_integral

    for j, at in ((0, 1.0), (1, 0.0)):
        def integral(b, j=j):
            return _lagrange_integral([1.0, 2.0], j, jnp.float32(1.0), b)

        value, slope = jax.value_and_grad(integral)(jnp.float32(1.0))
        assert float(value) == 0.0 and float(slope) == at


def test_the_prior_is_drawn_in_float32_whatever_the_default_dtype():
    """`Process.noise` draws its prior's numbers in float32, as the samplers draw their innovations, so a
    float64 walk from a key starts from the float32 walk's numbers (row 2416): under x64 the prior is that
    float32 draw, exactly, times the schedule's float64 scale."""
    process, _ = karras_process()
    key, shape = jax.random.key(2416), (4, 8)
    drawn = np.asarray(jax.random.normal(key, shape, jnp.float32), np.float64)
    with jax.enable_x64(new_val=True):
        wide = np.asarray(process.noise(key, shape))
        scale = np.asarray(process.sampler_schedule.prior_scale(), np.float64)
    assert wide.dtype == np.float64
    np.testing.assert_array_equal(wide, drawn * scale)

