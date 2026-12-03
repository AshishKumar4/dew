"""Native Qwen-Image 2.1 against the actual Diffusers objects it reconstructs.

`tools/diffusers_qwen_image_reference.py` builds tiny
`QwenImage21Transformer2DModel` instances at Diffusers 6256aa76, saves each
with its real config and safetensors, and runs each the way
`QwenImage21Pipeline` runs it for text-to-image, over check 1's seeds of drawn
latents, prompt states and cotangents (tests/qwen_image_draws.py): the
prediction at the image's tokens and the gradients of the latent, the prompt
states and every parameter, in float32 and in float64, recorded as check 1
reads them (`qwen_image_seeds.npz`). A row padded behind a longer prompt is
recorded as the source's call for its own prompt alone. It also saves one tiny
pipeline - Qwen3-VL text encoder, 2.1 VAE, transformer, published scheduler
config, processor - and records, over drawn prompts and latents, each prompt's
states and the pipeline's walk of each. Dew's own float64 path is each check's
truth, held to the recording's sketch of the source's float64 run.

The pipeline packs its latent as a plain row-major flatten of the grid, so
these tests reshape between that and NHWC with numpy's own reshape.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import extract_fixture
from model_support import attending
from qwen_image_draws import pipeline_draw, prompts_of
from reference_error import as_given, assert_as_exact, declared_seeds, indexed_recording, recording

from dew.interop.diffusion import component_tensors, qwen_image_fields, qwen_image_path, read_transformer
from dew.nn.backbones.qwen_image import QwenImageTransformer
from dew.nn.inputs import DenoisingCondition

ROOT = Path(__file__).resolve().parents[1]
CASES = ("square", "rect", "odd", "padded", "acausal", "eps")
SEEDED = ROOT / "tests/fixtures/qwen_image_seeds.npz"
"""Each site's recording over check 1's seeds (tools/diffusers_qwen_image_reference.py's `record_seeds`)."""


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/qwen_image_source.tar.xz",
                           tmp_path_factory.mktemp("qwen-image-source"))


@pytest.fixture(scope="module")
def record(source):
    return json.loads((source / "qwen_image.json").read_text())


def nhwc[Array: (np.ndarray, jax.Array)](packed: Array, rows: int, columns: int) -> Array:
    """`QwenImage21Pipeline._pack_latents` inverted: one token per position, row-major."""
    return packed.reshape(packed.shape[0], rows, columns, packed.shape[-1])


def packed_of(value: jax.Array) -> jax.Array:
    """`nhwc` inverted: the pipeline's packed rows."""
    return value.reshape(value.shape[0], -1, value.shape[-1])


def transformer_case(source, name: str):
    directory = source / name
    config = json.loads((directory / "transformer" / "config.json").read_text())
    model = QwenImageTransformer(**qwen_image_fields(config))
    params, layouts = read_transformer(component_tensors(directory, "transformer"), qwen_image_path)
    return model, params, layouts


def judged(site: str, draw, dew, truth=None, leaves=None):
    """Check 1 of `dew` against the source's recording of `site` (`SEEDED`) over its declared seeds: a
    case's walk from `truth`, Dew's own float64 path held to the recording's sketch, and the pipeline's
    sites from the source's float64 truth recorded whole (`indexed_recording`); with `leaves`, those
    leaves alone, which `dew` and `truth` then give."""
    seeds = declared_seeds(SEEDED)[site]
    drawn, reference, held = indexed_recording(recording(SEEDED), site, seeds, inputs_of=draw,
                                               truth_fn=truth, leaves=leaves)
    assert_as_exact(as_given(lambda index, inputs: dew(inputs)), reference, drawn, site, seeds=seeds,
                    truth_fn=held)


CUDNN_SEEDS = 16
"""Check 1's declared seeds for the cuDNN cell, sized paired by `seeds_for` on a GPU (`cudnn_case`): 16 on
an A100 and on a GH200 (M-ET-80c)."""


def cudnn_case():
    """The cuDNN cell's site: two blocks of QwenImageTransformer in bf16 with a head width of 64, which
    cuDNN takes, its pullback over a padded prompt `(dew, reference, truth, draw)`: cuDNN's, xla's, and
    the float64 twin's on xla, over latents, contexts and probes drawn by seed. Its parameters are drawn
    with them, one program on whichever device draws, so a GPU tier part's prepare compiles each arm for
    them as for any input (rows 8028, 13229: initialized apart, on the host or on a compile-only GPU,
    they were a constant the prepare's arms and the run's did not share)."""
    model = QwenImageTransformer(in_channels=4, out_channels=4, num_layers=2, heads=2, head_dim=64,
                                 context_in_dim=16, axes_dims_rope=(16, 24, 24), dtype=jnp.bfloat16)
    # Host values, constants of each program: nothing runs on a device before the site.
    mask = np.arange(25)[None] < np.asarray([[25], [13]])
    times = np.asarray([731.0, 42.0], np.float32)

    # XLA's attention initializes: cuDNN's is the pullback's under test.
    @jax.jit
    @attending("xla")
    def draw(seed):
        keys = jax.random.split(jax.random.PRNGKey(seed), 3)
        latent = jax.random.normal(keys[0], (2, 4, 6, 4))
        params = model.init(jax.random.PRNGKey(0), jnp.zeros_like(latent), times,
                            DenoisingCondition(jnp.zeros((2, 25, 16)), mask=mask))["params"]
        return (params, latent, jax.random.normal(keys[1], (2, 25, 16)),
                jax.random.normal(keys[2], (2, 4, 6, 4)))

    def pullback(net, dtype):
        def run(params, latent, context, probe):
            def forward(params, latent, context):
                return net.apply({"params": params}, latent, times, DenoisingCondition(context, mask=mask))
            held = jax.tree.map(lambda leaf: leaf.astype(dtype) if dtype == jnp.float64 else leaf, params)
            output, vjp = jax.vjp(forward, held, latent.astype(dtype), context.astype(dtype))
            return [output, *jax.tree.leaves(vjp(probe.astype(output.dtype)))]
        return run

    twin = model.clone(dtype=jnp.float64)
    return (attending("cudnn")(pullback(model, jnp.float32)), attending("xla")(pullback(model, jnp.float32)),
            attending("xla")(pullback(twin, jnp.float64)), draw)


def cudnn_attends_a_padded_batch_as_xla_does():
    """The fused kernel runs both attention calls of each of two blocks over a padded prompt, forward and
    backward, and computes what xla computes: check 1 from the float64 twin, over drawn latents, contexts
    and probes (`cudnn_case`). bf16 and a head width of 64 are what cuDNN takes; the fixture cases' width
    of 12 sends 'auto' to xla. The text is odd-length, so both calls also take the kernel's own odd-length
    padding. cuDNN once refused the key-padding mask this model passed (a [B, 1, 1, K] bool), which only a
    run through the kernel shows. Two blocks, two identical cuDNN backward calls in one executable, which
    XLA's deterministic ops once crashed (openxla/xla#46500, fixed in Dew's JAX build post74)."""
    dew, reference, truth, draw = cudnn_case()
    assert_as_exact(dew, reference, draw, "cuDNN padded batch", seeds=CUDNN_SEEDS, truth_fn=truth)


@pytest.fixture(scope="module")
@attending("xla")
def loaded(source):
    from dew.interop.pretrained import Pretrained

    return Pretrained.load(str(source / "pipeline"), dtype="float32")


def encoded(pipeline):
    """`pipeline`'s prompt states for a draw's prompts (`prompts_of`), each row's real tokens, by row."""
    encoder = pipeline.inputs.conditions["conditioning"].encoder
    params = pipeline.variables["encoders"]["conditioning"]

    def encode(inputs):
        condition = encoder.encode(params, encoder.tokenize(prompts_of(inputs)))
        lengths = np.asarray(condition.mask).sum(axis=1)
        return {f"context.{row}": condition.context[row, :length] for row, length in enumerate(lengths)}
    return encode


def pipeline_walked(pipeline, record, *, alone: bool = False):
    """`Pretrained.load().text_to_image()`'s walk of a draw's prompts from its latents
    (`pipeline_draw`): the latents each row ends on, packed, and the images it decodes, as the source's
    `[0, 1]`; the rows in one batch, the shorter prompt padded, or with `alone` each its own call."""
    task = pipeline.text_to_image()
    rows, columns = record["pipeline"]["height"] // 16, record["pipeline"]["width"] // 16

    def walk(inputs):
        prompts, initial = prompts_of(inputs), nhwc(np.asarray(inputs["x_T"]), rows, columns)
        calls = [[row] for row in range(len(prompts))] if alone else [list(range(len(prompts)))]
        found = {}
        for call in calls:
            walked = task(task.prepare([prompts[row] for row in call], initial=initial[call], key=0),
                          key=jax.random.PRNGKey(0)).host()
            images = np.clip(np.asarray(walked.images) / 2 + 0.5, 0.0, 1.0)
            for index, row in enumerate(call):
                found[f"latents.{row}"] = packed_of(jnp.asarray(walked.latents))[index]
                found[f"images.{row}"] = images[index]
        return found
    return walk


@attending("xla")
def test_published_qwen_image_pipeline_walk_matches_the_source(loaded, record):
    """`Pretrained.load().text_to_image()` reproduces the source's own call:
    its 40 default steps, no guidance, the sigmas its call lays out shifted
    by the mu of this latent's token count, and the RGBA decode. Both rows
    walk in one batch, the shorter prompt padded, and each lands on par with
    the source's call for its prompt alone from float64 over drawn prompts
    and latents (check 1, ledger 3991)."""
    pipeline = record["pipeline"]
    task = loaded.text_to_image()
    assert task.steps == pipeline["default_steps"] == 40
    assert task.guidance is None and pipeline["true_cfg"] == 1.0
    judged("pipeline walk", pipeline_draw(record), pipeline_walked(loaded, record))


@attending("xla")
def test_a_published_qwen_image_prompt_walked_alone_matches_the_source(loaded, record):
    """Each prompt walks alone, the call one image makes, which XLA compiles differently from the batch
    (see the one-row grid walk in test_samplers.py), on par with the source's call for it from float64
    over drawn prompts and latents (check 1): apart from the batch's walk, the two took 86 s in one test on
    armada."""
    judged("pipeline walk", pipeline_draw(record), pipeline_walked(loaded, record, alone=True))


EXPORT_DIGESTS = ROOT / "tests/fixtures/qwen_image_export.json"
"""The SHA-256 of every file of the export Diffusers' reading of was recorded (`perturbed_export`)."""
EXPORT_RECORDING = ROOT / "tests/fixtures/qwen_image_export.npz"
EXPORT_SEEDS = 8
"""The export site's declared seeds, sized by `seeds_for` paired as its recording confirmed them."""


def export_arms(loaded, variables, export):
    """The export site's recording, draw, Dew run and leaf: drawn packed latents, prompt states and times
    to the export's transformer, Dew's forward on the perturbed weights at a run's dtype."""
    from tools.qwen_image_export_reference import GRID, PROMPT

    config = json.loads((export / "transformer" / "config.json").read_text())

    def draw(seed):
        rng = np.random.default_rng([89, seed])
        rows, columns = GRID
        return {"packed": rng.standard_normal((1, rows * columns, config["in_channels"])).astype(np.float32),
                "context": rng.standard_normal((1, PROMPT, config["context_in_dim"])).astype(np.float32),
                "times": rng.uniform(0, 1000, 1).astype(np.float32)}

    def dew(dtype, inputs):
        model = loaded.model.clone(dtype=dtype)
        params = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype), variables["params"])
        context = jnp.asarray(inputs["context"], dtype)
        condition = DenoisingCondition(context, mask=jnp.ones(context.shape[:2], bool))
        output = model.apply({"params": params}, nhwc(jnp.asarray(inputs["packed"], dtype), *GRID),
                             jnp.asarray(inputs["times"], dtype), condition)
        return {"output": packed_of(output)}
    return EXPORT_RECORDING, draw, dew, ("output",)


def pipeline_arms(_):
    """tools/venv_reference.py's `qwen-image-export` site, its export written where its worker reads it
    (`EXPORT`) and held to the recorded digests."""
    import shutil
    import tempfile

    from tools.qwen_image_export_reference import EXPORT, digests, perturbed_export

    shutil.rmtree(EXPORT, ignore_errors=True)
    with tempfile.TemporaryDirectory() as scratch:
        loaded, variables = perturbed_export(EXPORT, Path(scratch))
    assert digests(EXPORT) == json.loads(EXPORT_DIGESTS.read_text())
    return export_arms(loaded, variables, EXPORT)


