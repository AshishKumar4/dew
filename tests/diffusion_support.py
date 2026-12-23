"""What the diffusion suites share: a sampler's step-by-step walk, a published source's one train step
and its batch, a student stepped once and saved as a run, and a trainer's update held to its
objective's gradient by check 1 (`moved_weights`, `applied`, `objective_gradient`)."""

import dataclasses
import functools
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import moved
from recorded_inputs import normals

from dew.artifacts import Representations
from dew.diffusion.schedules import expand
from dew.inputs import unit_range
from dew.nn.backbones.dit import SimpleDiT
from dew.objectives.base import Aux, EMASpec, Objective
from dew.sampling.walks import sample


class SourceOracle(nn.Module):
    """The model `tools/diffusers_source_reference.py` runs on both sides: a
    bounded nonlinear function of the scaled input and the model time, so a
    trajectory and its Jacobian depend on every scheduler decision the config
    carries and on nothing else."""

    @nn.compact
    def __call__(self, x, temb):
        return jnp.sin(x) * 0.07 + expand(temb, x) * 0.001


class ZeroEndpoint(nn.Module):
    """A model whose clean estimate is zero everywhere, whatever it is handed: x walks along its noise level
    alone, a stochastic walk's steps its noise's alone."""

    @nn.compact
    def __call__(self, x, temb):
        return jnp.zeros_like(x)


class ConditionalSourceOracle(nn.Module):
    """`SourceOracle` offset by its condition, so a guided walk reads back the combination that was
    applied."""

    @nn.compact
    def __call__(self, x, temb, label):
        return SourceOracle()(x, temb) + expand(label, x)


FLAXDIFF_TIMES = 8192
"""The times of one seed's draw at FlaxDiff's tangent grids (`flaxdiff_times`)."""


def flaxdiff_times(seed: int) -> dict[str, np.ndarray]:
    """A seed's times at which FlaxDiff's tangent grids are recorded over check 1's seeds
    (tools/flaxdiff_schedules_reference.py seeds) and drawn again here: the 33 from 0 to 1 its
    comparison read, both ends among them, and FLAXDIFF_TIMES uniform on [0, 1). A grid's rounding
    grows with its sigma toward t = 1, where the tangent steepens, so a draw holds enough times for
    each seed to reach that end."""
    drawn = np.random.default_rng(seed).uniform(0, 1, FLAXDIFF_TIMES)
    return {"t": np.concatenate([np.linspace(0, 1, 33), drawn]).astype(np.float32)}


def source_final(schedule, process, times, rescale, label, scale):
    """The last latent of a published scheduler's walk as `tools/diffusers_source_reference.py`
    walks it, as Dew's function of the initial one: `schedule`'s own solver over `process`'s grid
    `times` on `SourceOracle`, or, where the case guides (`rescale`, CFG's rescale, not None),
    classifier-free guidance at `scale` on `ConditionalSourceOracle` at `label`."""
    from dew.sampling import CFG

    if rescale is None:
        model = SourceOracle()
        return lambda value: walk(schedule.solver, process, model, value, times)[-1]
    model = ConditionalSourceOracle()

    def final(value):
        rows = value.shape[0]
        denoise = process.denoiser(model, {}, {"label": jnp.full((rows,), label)},
                                   {"label": jnp.zeros((rows,))})
        return sample(denoise, value, solver=schedule.solver, guidance=CFG(scale, rescale=rescale),
                      key=jax.random.PRNGKey(0), times=times, final_denoise=False)

    return final


def source_walked(schedule, process, times, rescale, label, scale, *, gradient: bool = True):
    """Dew's arm of a published scheduler's seeded walk (`tools/diffusers_source_reference.py seeds`), a
    function of a draw's `x_T` and `cotangent`: the latent at each grid interval's end (`after <i>`), or a
    guided walk's last alone (`final`, `source_final`), and with `gradient` the VJP of the last latent
    against the cotangent (`grad`)."""
    if rescale is None:
        trajectory = functools.partial(walk, schedule.solver, process, SourceOracle(), times=times)
        if gradient:
            return lambda inputs: trajectory_vjp(trajectory, inputs["x_T"], inputs["cotangent"], "grad")
        return lambda inputs: {f"after {i}": x for i, x in enumerate(trajectory(inputs["x_T"]))}
    final = source_final(schedule, process, times, rescale, label, scale)
    if not gradient:
        return lambda inputs: {"final": final(inputs["x_T"])}

    def walked(inputs):
        latent, pullback = jax.vjp(final, inputs["x_T"])
        return {"final": latent, "grad": pullback(inputs["cotangent"])[0]}
    return walked


def trajectory_vjp(walk, start, cotangent, name):
    """Record every visited latent but differentiate only the endpoint that has a cotangent."""
    def endpoint(x):
        latents = walk(x)
        return latents[-1], latents

    _, pullback, latents = jax.vjp(endpoint, start, has_aux=True)
    return {**{f"after {i}": latent for i, latent in enumerate(latents)},
            name: pullback(jnp.asarray(cotangent, latents.dtype))[0]}


def walk(solver, process, model, x_T, times, key=0, initial=None):
    """Each solver interval's new state, without the closing denoise, through `sample`'s own walk with
    its folded per-step keys (`sample(record=...)`); over traced `times`, from the solver's state `initial`
    its caller built on the concrete grid (`sample`'s `initial`)."""
    denoise = process.denoiser(model, {}, {})
    with jax.ensure_compile_time_eval():
        times = jnp.asarray(times, jnp.float32)
    _, latents = sample(denoise, x_T, solver=solver, key=key, times=times, final_denoise=False,
                        record=lambda x, state, denoised: x, initial=initial)
    return latents


SCHEDULER_SHAPE = (2, 3, 16)
"""A Diffusers solver walk's seeded latent (`scheduler_draw`): 96 entries, its recording keeping every
latent of each seed's walk and its float64 truth."""


DATA_STD = 0.3
"""The data's deviation the solver walks' oracles are optimal for: x0 ~ N(0, DATA_STD^2)."""


def vp_epsilon(x, alpha, sigma):
    """E[eps | x_t] for x0 ~ N(0, DATA_STD^2) at the rates `(alpha, sigma)`, in whatever library its
    arrays are (both arms of tests/test_samplers.py's Diffusers walks read these)."""
    return x * sigma / (alpha**2 * DATA_STD**2 + sigma**2)


def ve_epsilon(x, sigma):
    """The same on the variance-exploding latent x = x_0 + sigma eps."""
    return x * sigma / (DATA_STD**2 + sigma**2)


def karras_raw(x_scaled, sigma, sigma_data):
    """The raw F whose Karras preconditioning c_skip x + c_out F is E[x0 | x] = s^2/(s^2 + sigma^2) x,
    from the input scaled by c_in."""
    root = (sigma**2 + sigma_data**2) ** 0.5
    x = x_scaled * root
    c_skip = sigma_data**2 / (sigma_data**2 + sigma**2)
    c_out = sigma * sigma_data / root
    return (DATA_STD**2 / (DATA_STD**2 + sigma**2) * x - c_skip * x) / c_out


SCHEDULE_JITTER = 64
"""The uniform draws in [-1, 1] a Diffusers solver walk's seed moves its schedule by (`seeded_schedule`), at
least one a grid point."""


def scheduler_draw(seed: int, scale) -> dict[str, np.ndarray]:
    """A Diffusers solver walk's seeded inputs (tools/diffusers_reference.py seeds): x_T, standard normals
    of SCHEDULER_SHAPE times `scale`, the walk's top marginal deviation, rounded to float32 as both walks
    read it, the cotangent its last latent is pulled back by, and the draws its schedule moves by
    (`seeded_schedule`); the normals the portable recorded-input generator's (`recorded_inputs.normals`,
    testing.md), each of its own stream, the uniforms NumPy's, whose bits every host shares (row 13745)."""
    return {"x_T": normals([0xD1F, seed, 0], SCHEDULER_SHAPE) * np.float32(scale),
            "cotangent": normals([0xD1F, seed, 1], SCHEDULER_SHAPE),
            "jitter": np.random.default_rng([0xD1F, seed, 2]).uniform(-1.0, 1.0, SCHEDULE_JITTER)}


INDEX_JITTER = 2
"""How far a seed moves each timestep of a tabled grid, in the table's indices (a grid's spacing is about
fifty)."""
RANGE_JITTER = 0.01
"""How far a seed narrows a Karras grid's range, as a share of its ends."""
INDEXED = ("DPMSolverMultistepScheduler", "DPMSolverSinglestepScheduler")
"""The tabled schedulers whose walk a seed moves: the ones whose timesteps a walk sets through their public
`set_timesteps(timesteps=...)`. DEIS's and UniPC's walks take their published spacing, which no public
input moves (testing.md: a generator uses its reference's public interface)."""


class SeededSchedule(NamedTuple):
    """One seed's schedule of a Diffusers solver walk (`seeded_schedule`): the times Dew's walk takes; the
    timesteps the scheduler is set to, where a seed moves them; its trained beta table, where a seed moves
    it; and its config's moved settings (EDM's ends, PNDM's `steps_offset`), all inputs its public setup
    takes."""

    times: np.ndarray
    timesteps: np.ndarray | None
    betas: np.ndarray | None
    config: dict


def _karras(top: float, bottom: float, rho: float, points: int) -> np.ndarray:
    """The rho-spaced Karras grid of `points` from `top` to `bottom`, in float64: the float64 oracle's
    (tools/float64_oracle.py's `karras`, Diffusers' `_convert_to_karras`), the one grid the seeded schedules
    and the oracles lay (train 1490's P-F8)."""
    return _oracle().karras(bottom, top, points, rho)


@functools.cache
def _oracle():
    """tools/float64_oracle.py, loaded once."""
    from tool_support import load

    return load("float64_oracle")


def _karras_times(levels: np.ndarray, low: float, high: float, rho: float) -> np.ndarray:
    """The times of Dew's Karras schedule between `low` and `high` (`KarrasVENoiseScheduler`, t = 1 at the
    top) at which it reaches `levels`, in float64, rounded to float32 as its walk is handed them."""
    ramp = (levels ** (1 / rho) - high ** (1 / rho)) / (low ** (1 / rho) - high ** (1 / rho))
    return np.clip(1.0 - ramp, 0.0, 1.0).astype(np.float32)


def seeded_schedule(scheduler: str, convention: str, grid: np.ndarray, jitter: np.ndarray, *,
                    betas: np.ndarray, karras: Mapping, edm: Mapping) -> SeededSchedule:
    """The schedule a Diffusers solver walk's seed takes (`scheduler_draw`'s `jitter`), each seed's its
    own: a walk whose oracle is linear in x_T rounds the same scalars, its schedule's, for every x_T, so
    one schedule over any count of seeds is one coin flip of their roundings, which check 1 cannot pool
    (rows 13653, 13662; tools/flaxdiff_solver_reference.py's JITTER, the same remedy). A tabled grid's
    timesteps each move by up to INDEX_JITTER, its top down and its terminal kept, where its scheduler takes
    timesteps (`INDEXED`); PNDM's fixed stride takes a `steps_offset` within it, the whole grid moved; a
    Karras grid's range narrows by up to RANGE_JITTER at its top, by the beta table's tail where the
    scheduler reads its ends from it (`convention` "ve") and by its config at each end otherwise ("edm");
    Dew's walk takes the times its own schedule reaches those levels at. Every move is an input the
    scheduler's public setup takes (testing.md). The other grids (DEIS's, UniPC's, the distilled
    schedulers') are kept."""
    grid = np.asarray(grid)
    if convention == "vp":
        if scheduler == "PNDMScheduler":
            stride = int(grid[0] - grid[1])
            offset = min(int((jitter[0] + 1) / 2 * stride), stride - 1)
            return SeededSchedule((grid + offset).astype(np.float32), None, None, {"steps_offset": offset})
        if scheduler not in INDEXED:
            return SeededSchedule(grid.astype(np.float32), None, None, {})
        steps = np.rint(jitter[:grid.shape[0] - 1] * INDEX_JITTER).astype(np.int64)
        steps[0] = -abs(steps[0])
        timesteps = grid[:-1].astype(np.int64) + steps
        return SeededSchedule(np.append(timesteps, grid[-1]).astype(np.float32), timesteps, None, {})
    points = grid.shape[0]
    narrowed = 1 - RANGE_JITTER * abs(jitter[0])
    if convention == "ve":
        moved = np.asarray(betas, np.float64).copy()
        moved[1:] *= narrowed
        cumulative = np.cumprod(1 - moved)
        top = float(np.sqrt((1 - cumulative[-1]) / cumulative[-1]))
        levels = _karras(top, karras["sigma_min"], karras["rho"], points)
        return SeededSchedule(_karras_times(levels, karras["sigma_min"], karras["sigma_max"], karras["rho"]),
                              None, moved, {})
    top, bottom = edm["sigma_max"] * narrowed, edm["sigma_min"] * (1 + RANGE_JITTER * abs(jitter[1]))
    levels = _karras(top, bottom, edm["rho"], points)
    return SeededSchedule(_karras_times(levels, edm["sigma_min"], edm["sigma_max"], edm["rho"]), None, None,
                          {"sigma_max": top, "sigma_min": bottom})


def images_of(url: str, size: int, batch: int = 32):
    """A run's data of `size` squares from the images `url` names (`dew.data.presets.images`), in batches
    of `batch`: what a diffusion or JEPA run's config trains on, which most tests only build from."""
    from dew.data import presets
    from dew.data.sources import source

    return source(url).pipe(presets.images, size, batch=batch)


class TanhLayer(nn.Module):
    """A reference stand-in network's layer: tanh of the tokens through one square kernel, zero at init."""

    @nn.compact
    def __call__(self, tokens):
        return jnp.tanh(tokens @ self.param("kernel", nn.initializers.zeros, (tokens.shape[-1],) * 2))


def image_batch(owner, prompts, size: int | None = None) -> dict:
    """One image a device, its pixels a ramp over `owner`'s (a loaded source's or an objective's) sample
    shape, `size` square where given, with `prompts` in turn, so a device count that is odd, one GPU
    included, still gets a prompt for every image."""
    height, width, channels = owner.inputs.sample.shape[-3:]
    if size is not None:
        height = width = size
    rows = jax.device_count()
    pixels = np.tile(np.arange(height * width * channels, dtype=np.uint8).reshape(1, height, width, channels),
                     (rows, 1, 1, 1))
    return {"image": pixels, **owner.inputs.tokenize([prompts[row % len(prompts)] for row in range(rows)])}


def source_objective(source):
    """A published pipeline source (`source`/pipeline) loaded in float32, and the objective that trains
    its transformer through the whole source: its autoencoder and text towers as state, no
    unconditional drop, no EMA, two steps."""
    from dew.interop.pretrained import Pretrained
    from dew.objectives.diffusion import DiffusionObjective

    loaded = Pretrained.load(str(source / "pipeline"), dtype="float32")
    return loaded, DiffusionObjective(loaded.model, loaded.process, loaded.inputs,
                                      autoencoder=loaded.autoencoder, variables=loaded.variables,
                                      unconditional_prob=0.0, ema_decay=None, steps=2)


def precision():
    """The default model record at float32 on the XLA kernel."""
    from dew.config.diffusion import DiffusionRunConfig

    return DiffusionRunConfig().model.with_fields(dtype="float32")


def pipeline_run(directory: Path, size: int):
    """A run that fine-tunes the pipeline published at `directory` on squares of `size`: its own transformer
    under its own text conditioning, two steps, nothing dropped or averaged."""
    from dew.config import ObjectiveConfig
    from dew.config.diffusion import DiffusionRunConfig
    from dew.objectives.diffusion import DiffusionObjective
    from dew.sampling import Euler

    return DiffusionRunConfig(
        pretrained=str(directory), preset=None, model=precision(), val_metrics=(),
        data=images_of("tfds://oxford_flowers102", size),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective, solver=Euler(), guidance=None,
                                                    steps=2, unconditional_prob=0.0, ema_decay=None)))


def value(objective, params, batch) -> float:
    """The objective's loss on `batch` at a fixed key, one compiled program as a run's step compiles it:
    run op by op, a pipeline's loss compiled each of its thousand operations apart (row 3984). Two
    objectives that trace one program score alike, bit for bit."""
    from dew.objectives import Step

    def scored(tree, rows):
        loss, _ = objective.loss(tree, rows, Step(jnp.asarray(0), jax.random.PRNGKey(5), None))
        return loss.total / loss.mass
    return float(objective.program("source verification loss", scored)(params, batch))


def assert_rebuilds_without_weights(run, size: int, variables, batch, scored: float, directory: Path) -> None:
    """`run` (`pipeline_run`) rebuilds over `variables` from its pipeline's metadata alone, a copy with every
    weight file deleted: the rebuilt objective scores `batch` at `scored`, exactly; and the pipeline bound to
    them over that copy, which has no weight headers to export through, refuses its save, nothing written."""
    from dew.interop.pretrained import PretrainedPipeline, load_diffusion_source

    metadata, refused = directory / "metadata", directory / "refused"
    shutil.copytree(run.pretrained, metadata, ignore=shutil.ignore_patterns("*.safetensors"))
    rebuilt = dataclasses.replace(run, pretrained=str(metadata)).build(variables=variables)
    assert value(rebuilt, variables, batch) == scored
    pipeline = load_diffusion_source(str(metadata), dtype="float32", size=(size, size), variables=variables)
    assert isinstance(pipeline, PretrainedPipeline)
    with pytest.raises(ValueError):
        pipeline.save(refused)
    assert not refused.exists()


def trained_step(objective, batch, checkpoints=None):
    """One SGD step of a published source's `objective` over `batch` through the public trainer, at a
    fixed key: the loss falls, the transformer's output projection moves, and the loaded encoders and
    autoencoder, which are state rather than weights, keep every leaf. With `checkpoints`, the stepped
    state saves and places back bit for bit. Returns the initial state, read to the host before
    the step donated it, and the stepped state."""
    import optax
    from affine_run import raw_leaf

    from dew.objectives import Step
    from dew.training import Trainer

    trainer = Trainer(objective, optax.sgd(1e-2), key=jax.random.PRNGKey(3), checkpoints=checkpoints)
    # Placed as a run places it, its init one program rather than each of its operations apart.
    initial, _, _ = trainer.place()
    fixed = Step(jnp.asarray(0), jax.random.PRNGKey(5), None)

    @jax.jit
    def mean(params):
        loss, _ = objective.loss(params, batch, fixed)
        return loss.total / loss.mass

    def value(params) -> float:
        # One compiled loss read before and after the step, as the trainer's own step compiles it.
        return float(mean(params))

    before = value(initial.variables)
    # The step donates the state it is given, the loaded source's own arrays among its leaves, so
    # what it is compared with is read first.
    started = jax.device_get(initial)
    state, _, _, _, accepted, _ = trainer.compile(initial, batch)(initial, batch)
    assert bool(accepted)
    assert value(state.variables) < before
    assert not np.array_equal(state.variables["params"]["proj_out"]["kernel"],
                              started.variables["params"]["proj_out"]["kernel"])
    for held in ("encoders", "autoencoder"):
        for got, want in zip(jax.tree.leaves(state.variables[held]), jax.tree.leaves(started.variables[held]),
                             strict=True):
            np.testing.assert_array_equal(got, want)
    if checkpoints is not None:
        checkpoints.save(1, state, None, {})
        checkpoints.wait()
        restored, _, _ = trainer.place()
        for got, want in zip(jax.tree.leaves(restored), jax.tree.leaves(state), strict=True):
            np.testing.assert_array_equal(raw_leaf(got), raw_leaf(want))
    return started, state


def saved_after_one_step(config, batch, directory, rate: float, key: int = 3):
    """`config`'s task stepped once by Adam at `rate` from the state `key` initializes, over `batch`
    (or the batch `batch(task)` makes), and saved as a run in `directory`, with the record its
    inference reads. Returns the task, its stepped state and the batch."""
    import optax

    from dew.training import Trainer

    task = config.build()
    batch = batch(task) if callable(batch) else batch
    trainer = Trainer(task, optax.adam(rate), key=jax.random.PRNGKey(key))
    # Placed as a run places it, its init one program rather than each of its operations apart.
    state, _, _ = trainer.place()
    state, *_ = trainer.compile(state, batch)(state, batch)
    _saved_run(config, task, state, 1, directory)
    return task, state, batch


def _saved_run(config, task, state, step: int, directory) -> None:
    """`state` saved as `config`'s run in `directory` at `step`, with the record its inference reads."""
    from dew.training import Checkpoints

    checkpoints = Checkpoints(str(directory))
    checkpoints.save(step, state, None, artifact=task.inference_record())
    checkpoints.wait()
    config.save(str(directory))


def moved_weights(variables):
    """Check 1's `draw(seed)` over a trainer's `variables`: each trained leaf moved by the seed's draw,
    so zero-initialized layers take a gradient too. A draw's weights stay where `variables` are, so the
    arms read them in place, not each from the host."""
    def draw(seed):
        return ({**variables, "params": moved(variables["params"], jax.random.key(seed), 0.02)},)

    return draw


def applied(before, after):
    """sgd(1)'s update applied, in float64: the gradient with the update's float32 rounding."""
    return np.asarray(before, np.float64) - np.asarray(after, np.float64)


def objective_gradient(objective, variables, batch, step):
    """`objective`'s gradient of its trained params over `batch` at `step`'s draws."""
    def loss(params):
        return objective.scalar_loss({**variables, "params": params}, batch, step)[0]

    return jax.grad(loss)(variables["params"])


def float64_gradient(twin, step):
    """Check 1's truth of an sgd(1) update at `step`'s draws, `truth(variables, batch)`: `twin`'s
    gradient, the objective over its model in float64, of the variables and the batch widened,
    compiled once as each arm is."""
    from reference_error import widened

    wide = jax.jit(lambda variables, batch: objective_gradient(twin, variables, batch, step))

    def truth(variables, batch):
        with jax.enable_x64(new_val=True):
            return jax.tree.map(np.asarray, wide(widened(variables), widened(batch)))

    return truth


class DeterministicObjective(Objective):
    """Squared error against the input, straight through the real DiT.

    No noise level, no dropout, no unconditional mask: the loss depends only
    on the parameters and the batch. That is what makes two accumulation
    regimes comparable, and two topologies: every micro-gradient in a window
    is identical, which is exactly the "one big batch" an accumulated update
    stands in for, so a k-accumulated run and a plain run must trace the same
    parameters, and a partitioned run the same losses as a single-device one.
    """

    def __init__(self, decay=None, emb_features=32):
        self.model = SimpleDiT(patch_size=4, emb_features=emb_features, num_layers=1,
                               num_heads=2, mlp_ratio=1)
        self.ema = EMASpec(decay=optax.constant_schedule(0.999) if decay is None else decay)

    def fresh_variables(self, key, held):
        return nn.unbox(self.model.init(key, jnp.ones((1, 8, 8, 3)), jnp.zeros((1,))))

    def loss(self, variables, batch, step):
        data = unit_range(batch["image"])
        preds = self.model.apply(variables, data, jnp.zeros((data.shape[0],), jnp.float32))
        return jnp.mean((preds - data) ** 2), Aux({})

    def evaluate(self, params, batch, step):
        """The EMA copy's reconstruction, pooled per example: reads the
        sharded EMA parameters, which the training step alone never does."""
        data = unit_range(batch["image"])
        preds = self.model.apply(step.ema, data, jnp.zeros((data.shape[0],), jnp.float32))
        return Representations(features=jnp.mean(preds, axis=(1, 2)),
                               labels=jnp.zeros((data.shape[0],), jnp.int32))


EXPORT_SEEDS = 8
"""Check 1's declared seeds for a trained denoiser against Diffusers' reading of its export."""


def assert_export_recomputes(forward, reader, draw, label: str) -> None:
    """Diffusers' own reading of an export recomputes the trained `forward(*inputs)` over the inputs the
    seeds draw (`draw(seed)`), on par from float64 (check 1): Dew's trained forward against Diffusers'
    float32 run, its float64 run the truth. `reader(wide)` is Diffusers' denoiser read from the export in
    float32 or (`wide`) float64, a host function of a draw's inputs (`diffusers_consumer.denoiser`, or
    `unet_predictor` for a UNet, which may be declared in Flax)."""
    from reference_error import as_given, assert_as_exact

    assert_as_exact(as_given(lambda *inputs: np.asarray(forward(*inputs))), as_given(reader(wide=False)),
                    draw, label, seeds=EXPORT_SEEDS, truth_fn=as_given(reader(wide=True)))


def assert_trained_exports(loaded, objective, batch, directory, *, forward, call, draw, label: str):
    """A published source `loaded` trains a step through its `objective` over `batch` and resumes
    (`trained_step`); its export (under `directory`) reloads to the trained model, every leaf of it and its
    sample's geometry; and Diffusers' own classes read the export, every component cleanly, the pipeline
    whole, and its denoiser (`call(model, tensor, *inputs)`, as `diffusers_consumer.denoiser` takes it)
    recomputing the trained `forward(variables, *inputs)` over what the seeds `draw`. Returns the state the
    step began at and the one it left."""
    from dew.checkpoints import Checkpoints
    from dew.interop.pretrained import Pretrained, PretrainedPipeline

    initial, state = trained_step(objective, batch, Checkpoints(str(directory / "run")))
    export = directory / "export"
    loaded.save(export, variables=state.variables)
    again = Pretrained.load(str(export), dtype="float32")
    assert isinstance(again, PretrainedPipeline)
    assert again.model == loaded.model and again.inputs.sample.shape == loaded.inputs.sample.shape
    jax.tree.map(np.testing.assert_array_equal, again.variables, state.variables)
    # Read last: it restores the transformers names Diffusers' pipeline modules read.
    from tools import diffusers_consumer as consumer

    consumer.assert_components_load(export)
    assert_export_recomputes(jax.jit(functools.partial(forward, state.variables)),
                             lambda wide: consumer.denoiser(export, call, wide=wide), draw, label)
    return initial, state


class RowsRead:
    """A metric over a deterministic objective's representations (`DeterministicObjective.evaluate`'s): the
    rows an evaluation read, which it scores by reading its split."""

    name = "rows_read"

    def __init__(self):
        self.reads = Representations

    def __call__(self, artifact, batch) -> int:
        return len(np.asarray(batch["image"]))

    def merge(self, accumulated, contribution):
        return accumulated + contribution

    def finalize(self, accumulated):
        return accumulated
