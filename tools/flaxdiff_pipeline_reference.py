#!/usr/bin/env python3
"""Write tests/fixtures/flaxdiff_pipeline/reference.npz: FlaxDiff's own
preview sampling of a tiny text-to-image run, for `TextToImage.from_flaxdiff`.

The reference is AshishKumar4/FlaxDiff at 3e3497e924fe58ade3fbb4e3e67c5a33d5f6623a,
the commit the importer was written for, its source archive checked against
its SHA-256 and imported as written. The run is a `SimpleUDiT` of the
fixture size tools/flaxdiff_reference.py uses, every weight redrawn from
N(0, 0.05^2), over the tiny SD pipeline of tests/fixtures/tiny_diffusers.tar.xz:
its CLIP text tower and its VAE, which Diffusers 0.34.0's FlaxAutoencoderKL
reads under FlaxDiff's `StableDiffusionVAE`. The run config is the record
FlaxDiff's training.py logs, its input config FlaxDiff's own `serialize()`.

The sampling is `GeneralDiffusionTrainer`'s preview, as written:
`EulerAncestralSampler` over `KarrasVENoiseScheduler(1, sigma_max=80, rho=7,
sigma_data=0.5)` with `KarrasPredictionTransform`, guidance 3, the prompts
encoded by FlaxDiff's `CLIPTextEncoder` and its unconditional "", and
`generate_samples(..., diffusion_steps=200, start_step=1000, end_step=0)`,
decoding through the VAE and clipping. Every weight of the run is a draw
from N(0, 0.05^2) rounded to a bfloat16-representable value. transformers 5 has no
FlaxCLIPTextModel, so the encoder's model is transformers' PyTorch
CLIPTextModel over the same weights, at the precision FlaxDiff ran its
Flax one (bfloat16).

The random draws are Dew's: the initial unit noise and each ancestral
step's noise, captured from `TextToImage.from_flaxdiff`'s own call on the
same run and handed to FlaxDiff's sampler in its order. Three runs land:
as FlaxDiff ran (towers in bfloat16), with the towers in float32, and the
truth, everything in float64.

    PYTHONPATH=src python tools/flaxdiff_pipeline_reference.py

writes the run's weights and Dew's initial state at KEY, which the test reads; with `--seeds`, the
preview sampling over check 1's seeds, each the key of Dew's own call (`seeded`), to
tests/fixtures/flaxdiff_pipeline/seeds.npz.

    PYTHONPATH=src:tests python tools/flaxdiff_pipeline_reference.py --seeds
"""

from __future__ import annotations

import copy
import json
import sys
import tarfile
import tempfile
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Importing Dew sets its numerical policy before the JAX backend opens, as in a test.
from dew.diffusion.presets import EDM

COHORTS = ["flaxdiff-source", "diffusers-0.34"]
"""The reference releases this tool runs against (tools/reference_releases.py), and the environment
tools/check_tool_types.py checks it in."""

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "flaxdiff_pipeline" / "reference.npz"
ARCHIVE_SHA256 = "93535e536346b5112751cd581fc6d94ba041fcf46365a81abbeaf572ff3682fd"
PROMPTS = ("a red cat", "two blue birds")
IMAGE, STEPS, KEY, SEED = 32, 200, 3, 0


def fetch() -> Path:
    """The pinned source, fetched once and checked against its SHA-256."""
    from tools.flaxdiff_reference import COMMIT
    from tools.reference_source import CACHE, verified

    unpacked = CACHE / "AshishKumar4" / "FlaxDiff" / COMMIT
    if (unpacked / "flaxdiff" / "__init__.py").is_file():
        return unpacked
    archive = verified(f"https://github.com/AshishKumar4/FlaxDiff/archive/{COMMIT}.tar.gz",
                       unpacked.parent / f"{COMMIT}.tar.gz", ARCHIVE_SHA256)
    with tarfile.open(archive) as source:
        members = [member for member in source.getmembers() if "/" in member.name]
        for member in members:
            member.name = member.name.split("/", 1)[1]
        source.extractall(unpacked, members=members, filter="data")
    return unpacked


def towers(root: Path) -> tuple[Path, Path]:
    """The tiny SD pipeline's CLIP (its text encoder and tokenizer in one
    directory, as a CLIP checkpoint holds them) and VAE, under `root`."""
    with tarfile.open(ROOT / "tests" / "fixtures" / "tiny_diffusers.tar.xz") as archive:
        parts = (["sd", "text_encoder"], ["sd", "tokenizer"], ["sd", "vae"])
        members = [member for member in archive.getmembers() if member.name.split("/")[:2] in parts]
        archive.extractall(root, members=members, filter="data")
    clip = root / "clip"
    clip.mkdir()
    for part in ("text_encoder", "tokenizer"):
        for file in (root / "sd" / part).iterdir():
            file.rename(clip / file.name)
    return clip, root / "sd" / "vae"


def run_config(input_config: dict, clip: Path, vae: Path) -> dict:
    """The record FlaxDiff's training.py logs for the run, the CLIP and VAE
    named by their local directories."""
    from tools.flaxdiff_reference import MODEL
    conditions = copy.deepcopy(input_config["conditions"])
    for condition in conditions:
        condition["encoder"]["modelname"] = str(clip)
    return {"model": MODEL, "architecture": "simple_udit",
            "input_config": {**input_config, "conditions": conditions},
            "arguments": {"noise_schedule": "edm", "architecture": "simple_udit"},
            "autoencoder": "stable_diffusion", "autoencoder_opts": json.dumps({"modelname": str(vae)})}


def checkpoint(step: Path, weights) -> None:
    """The weights as FlaxDiff's trainer saves a step, the averaged ones
    under `ema_params` and the live ones moved off them."""
    import orbax.checkpoint as ocp

    live = jax.tree.map(lambda leaf: leaf + 0.01, weights)
    state = {"params": {"params": live}, "ema_params": {"params": weights}, "step": np.asarray(1)}
    tree = {"state": state, "best_state": state, "best_loss": np.asarray(0.5)}
    ocp.PyTreeCheckpointer().save((step / "default").resolve(), tree)


class TorchCLIP:
    """transformers' PyTorch CLIPTextModel where FlaxDiff's encoder calls a
    FlaxCLIPTextModel: the same call, its last hidden state as a jax array."""

    def __init__(self, directory: Path, dtype: str):
        import torch
        from transformers import CLIPTextModel

        self.dtype = dtype
        self.model = CLIPTextModel.from_pretrained(directory, dtype=getattr(torch, dtype)).eval()

    def __call__(self, input_ids, attention_mask):
        import torch

        with torch.no_grad():
            ids, mask = (torch.from_numpy(np.asarray(array)).long() for array in (input_ids, attention_mask))
            hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        values = hidden.float().numpy() if self.dtype == "bfloat16" else hidden.numpy()
        return types.SimpleNamespace(last_hidden_state=jnp.asarray(values, getattr(jnp, self.dtype)))


def draws(step: Path, config: dict, key: int = KEY) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Dew's own call on the run: its initial state, each ancestral step's
    unit noise in order, and its images. The call runs the task's own solver,
    `EulerAncestral`, through one that records, step by step, the noise it
    draws from the key the walk hands it (`_unit_noise`)."""
    from flax import struct

    from dew.inference import TextToImage
    from dew.sampling.solvers import Solver
    from dew.sampling.solvers.common import _unit_noise

    task = TextToImage.from_flaxdiff(step, config, jax_version=jax.__version__)
    noise: list[np.ndarray] = []

    @struct.dataclass
    class Recording:
        solver: Solver

        def init(self, x, times, process, *, key):
            return self.solver.init(x, times, process, key=key)

        def step(self, x, t, t_next, denoised, eps, state, key, process, denoise):
            drawn = _unit_noise(key, x)
            jax.debug.callback(lambda value: noise.append(np.asarray(value)), drawn, ordered=True)
            return self.solver.step(x, t, t_next, denoised, eps, state, key, process, denoise)

    images = np.asarray(task(list(PROMPTS), key=key, solver=Recording(task.solver)).images)
    start = np.asarray(task.prepare(list(PROMPTS), key=key).noise)
    return start, noise, images


def condition(encoder):
    """The text condition as FlaxDiff's training.py configures it."""
    from flaxdiff.inputs import ConditionalInputConfig

    return ConditionalInputConfig(encoder=encoder, conditioning_data_key="text", unconditional_input="",
                                  model_key_override="textcontext")


def flaxdiff_samples(weights, clip: Path, vae: Path, unit, noise, *, towers: str, wide: bool) -> np.ndarray:
    """`generate_samples` as FlaxDiff's trainer previews a run, its draws Dew's."""
    import flaxdiff.samplers.common as common
    import flaxdiff.samplers.euler as euler
    from flaxdiff.inputs import CLIPTextEncoder, DiffusionInputConfig
    from flaxdiff.models.autoencoder.diffusers import StableDiffusionVAE
    from flaxdiff.models.simple_vit import SimpleUDiT
    from flaxdiff.predictors import KarrasPredictionTransform
    from flaxdiff.schedulers import KarrasVENoiseScheduler
    from recorded_draws import JaxDraws, Tape
    from transformers import AutoTokenizer

    from tools.flaxdiff_reference import MODEL

    dtype = jnp.float64 if wide else jnp.float32
    model = SimpleUDiT(**{key: value for key, value in MODEL.items()
                          if key not in ("activation", "dtype", "precision")}, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(clip)
    # TorchCLIP stands in for the Flax CLIP model the encoder's signature names, called the same way.
    encoder = CLIPTextEncoder(**dict[str, Any](model=TorchCLIP(clip, "float64" if wide else towers)),
                              tokenizer=tokenizer, modelname=str(clip), backend="jax")
    input_config = DiffusionInputConfig(sample_data_key="image", sample_data_shape=(IMAGE, IMAGE, 3),
                                        conditions=[condition(encoder)])
    autoencoder = StableDiffusionVAE(modelname=str(vae), dtype=jnp.float64 if wide else getattr(jnp, towers))
    sampler = euler.EulerAncestralSampler(
        model=model, noise_schedule=KarrasVENoiseScheduler(1, sigma_max=80, rho=7, sigma_data=0.5),
        model_output_transform=KarrasPredictionTransform(sigma_data=0.5), input_config=input_config,
        autoencoder=autoencoder, guidance_scale=3.0)

    # The initial noise and each ancestral step's, Dew's draws in their order (`recorded_draws`): the
    # sampler's module reads the first, the walk's the rest.
    tapes = Tape([unit]), Tape(noise)
    common.jax, euler.jax = (types.SimpleNamespace(**{**vars(jax), "random": JaxDraws(tape, dtype)})
                             for tape in tapes)
    try:
        params = {"params": jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype), weights)}
        samples = sampler.generate_samples(
            params=params, num_samples=len(PROMPTS), resolution=IMAGE, diffusion_steps=STEPS,
            start_step=1000, end_step=0, priors=None, model_conditioning_inputs=(encoder(list(PROMPTS)),))
    finally:
        common.jax, euler.jax = jax, jax
    for tape in tapes:
        tape.spent()
    return np.asarray(samples, np.float64 if wide else np.float32)


def imported() -> None:
    """FlaxDiff's pinned source importable (`fetch`)."""
    sys.path[:0] = [str(ROOT)]
    sys.path.insert(0, str(fetch()))
    # FlaxDiff's `StableDiffusionVAE` imports Diffusers' Flax SD pipeline and
    # never uses it; that module imports FlaxCLIPTextModel, which
    # transformers 5 dropped, so an empty module stands in for it.
    pipeline = types.ModuleType("diffusers.pipelines.stable_diffusion.pipeline_flax_stable_diffusion")
    vars(pipeline)["FlaxStableDiffusionPipeline"] = None
    sys.modules.setdefault(pipeline.__name__, pipeline)


def sampled(weights, clip: Path, vae: Path, start: np.ndarray, noise: list[np.ndarray]) -> tuple[dict, dict]:
    """FlaxDiff's images from Dew's draws `start` and `noise`: as the run sampled (towers in bfloat16) and
    with its towers in float32, and their truth, everything in float64."""
    scale = float(EDM(regime="latent")().sampler_schedule.prior_scale())
    unit = (start / np.float32(scale)).astype(np.float32)
    images = {name: flaxdiff_samples(weights, clip, vae, unit, noise, towers=precision, wide=False)
              for name, precision in (("as_run", "bfloat16"), ("fp32_towers", "float32"))}
    with jax.enable_x64(new_val=True):
        exact = flaxdiff_samples(weights, clip, vae, unit.astype(np.float64),
                                 [draw.astype(np.float64) for draw in noise], towers="float64", wide=True)
    return images, dict.fromkeys(images, exact)


def draw(seed: int) -> dict[str, np.ndarray]:
    """A seed's inputs: the key of Dew's own call, whose initial state and ancestral noise both runs read."""
    return {"key": np.asarray(seed, np.int32)}


def seeded() -> None:
    """The preview sampling over the seeds check 1 draws (`draw`, `record_case`), the run's weights those
    reference.npz holds: each seed's images as run and with float32 towers, and their float64 truth, whole,
    in seeds.npz."""
    from recorded_references import provenance, record_case, save
    from test_flaxdiff import flaxdiff_tasks, sampled_pair

    imported()
    from tools.flaxdiff_reference import COMMIT

    meta, weights, _ = recorded()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        clip, vae = towers(root)
        step = root / "1"
        checkpoint(step, weights)
        config = run_config(meta["input_config"], clip, vae)
        tasks = flaxdiff_tasks(root / "dew")

        def evaluate(inputs):
            start, noise, _ = draws(step, config, int(inputs["key"]))
            return sampled(weights, clip, vae, start, noise)

        arrays = record_case("flaxdiff", draw, evaluate, store_inputs=False,
                             dew=lambda inputs: sampled_pair(tasks, int(inputs["key"])))
    written = save(FIXTURE.with_name("seeds.npz"), {**arrays, "provenance": provenance(
        "AshishKumar4/FlaxDiff", COMMIT, "cpu", "python tools/flaxdiff_pipeline_reference.py --seeds",
        jax=jax.__version__)}, reference=f"AshishKumar4/FlaxDiff {COMMIT}",
        license="the author's own code")
    print(f"{written}: {sorted(arrays)}")


def recorded() -> tuple[dict, dict, np.ndarray]:
    """reference.npz as `main` left it: its meta, the run's weights as a tree, and Dew's initial state at
    KEY."""
    from flax.traverse_util import unflatten_dict

    with np.load(FIXTURE) as stored:
        weights = unflatten_dict({name.removeprefix("params/"): stored[name] for name in stored.files
                                  if name.startswith("params/")}, sep="/")
        return json.loads(stored["meta"].tobytes()), weights, stored["start"]


def main() -> None:
    imported()
    from flaxdiff.inputs import CLIPTextEncoder, DiffusionInputConfig
    from flaxdiff.models.simple_vit import SimpleUDiT
    from transformers import AutoTokenizer, CLIPTextConfig

    from tools.flaxdiff_reference import COMMIT, MODEL

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        clip, vae = towers(root)
        text = CLIPTextConfig.from_pretrained(clip)
        tokens = AutoTokenizer.from_pretrained(clip).model_max_length
        model = SimpleUDiT(**{key: value for key, value in MODEL.items()
                              if key not in ("activation", "dtype", "precision")}, dtype=jnp.float32)
        rng = np.random.default_rng(SEED)
        latent = IMAGE // 4
        shapes = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((1, latent, latent, 4)),
                                jnp.zeros((1,)), jnp.zeros((1, tokens, text.hidden_size)))
        # bfloat16-representable float32 values, so the fixture compresses.
        weights = jax.tree.map(lambda leaf: np.asarray(
            jnp.asarray(0.05 * rng.standard_normal(leaf.shape), jnp.bfloat16), np.float32), shapes["params"])

        tokenizer = AutoTokenizer.from_pretrained(clip)
        # TorchCLIP stands in for the Flax CLIP model the encoder's signature names, called the same way.
        encoder = CLIPTextEncoder(**dict[str, Any](model=TorchCLIP(clip, "float32")), tokenizer=tokenizer,
                                  modelname=str(clip), backend="jax")
        serialized = DiffusionInputConfig(sample_data_key="image", sample_data_shape=(IMAGE, IMAGE, 3),
                                          conditions=[condition(encoder)]).serialize()
        step = root / "1"
        checkpoint(step, weights)
        start, noise, ours = draws(step, run_config(serialized, clip, vae))
        images, exact = sampled(weights, clip, vae, start, noise)
        arrays = {"start": start}

    serialized["conditions"][0]["encoder"]["modelname"] = None
    meta = {"input_config": serialized, "jax_version": jax.__version__, "flaxdiff": COMMIT}
    arrays.update({f"params/{'/'.join(path)}": leaf for path, leaf in
                   ((tuple(str(key.key) for key in path), np.asarray(leaf))
                    for path, leaf in jax.tree_util.tree_flatten_with_path(weights)[0])})
    from tools.reference_source import saved_fixture

    saved_fixture(FIXTURE, arrays, meta)
    runs = (("FlaxDiff as run", images["as_run"]), ("FlaxDiff, float32 towers", images["fp32_towers"]),
            ("Dew as run", ours))
    for name, found in runs:
        gap = float(np.sqrt(np.mean((np.clip(found, -1, 1) - exact["as_run"]) ** 2)))
        print(f"{name}: {gap:.3g} rms from float64")


if __name__ == "__main__":
    seeded() if sys.argv[1:] == ["--seeds"] else main()
