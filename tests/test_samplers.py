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
    ZeroEndpoint,
    karras_raw,
    scheduler_draw,
    seeded_schedule,
    ve_epsilon,
    vp_epsilon,
    walk,
)
from flax import linen as nn
from reference_error import (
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
    DEIS,
    KDPM2,
    LMS,
    PNDM,
    RK4,
    TCD,
    Consistency,
    DPMSolverMultistep,
    DPMSolverSinglestep,
    MultiStepDPM,
    UniPC,
    sample,
)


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


############################################################################################################
# The Diffusers 0.34.0 schedulers, from the fixtures tools/diffusers_reference.py records
############################################################################################################

DIFFUSERS_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "diffusers"
REFERENCE = json.loads((DIFFUSERS_FIXTURES / "schedulers.json").read_text())
SCHEDULER_SEEDS = DIFFUSERS_FIXTURES / "scheduler_seeds"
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
draws its reference's error is heavy-tailed past check 1's 512 seeds."""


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


############################################################################################################
# Interval-limited classifier-free guidance (Kynkaanniemi et al. 2024)
############################################################################################################


############################################################################################################
# EDM's own stochastic sampler
############################################################################################################

EDM = Path(__file__).resolve().parent / "fixtures" / "edm" / "heun.npz"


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


FLOATING = ("vp", "linear", "endpoint", "karras", "ve_endpoint", "flow")
"""The cases whose state is continuous, a float array a run holds in its precision."""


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
