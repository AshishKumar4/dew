"""Native Flux against the actual Diffusers 0.34.0 objects it reconstructs.

`tools/diffusers_flux_reference.py` builds tiny `FluxTransformer2DModel`
instances, saves each with its real config and safetensors, and runs each the
way its pipeline runs it - packed latents, the ids the pipeline lays out, the
timestep it has divided by the training count and the distilled guidance a
guidance-embedded checkpoint takes - recording the forward, the
vector-Jacobian products of the latent, the text tokens and the pooled
vector, and the gradient of every parameter, in float32 and in float64. Each
native tensor is held to the source's own float32 distance from float64
(tests/reference_error.py).

The native model owns its pipeline's 2x2 packing, so it works in latents.
These tests convert between the two layouts with the source's own permutation
written out here, rather than with the functions under test.
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import extract_fixture, packed, torch_arms, unpacked
from model_support import attending
from reference_error import (
    GateFailure,
    as_given,
    assert_as_exact,
    assert_moves,
    torch_with_gradients,
    with_gradients,
)

from dew.interop.diffusion import component_tensors, flux_fields, flux_path, read_transformer
from dew.nn.backbones.flux import FluxTransformer
from dew.nn.inputs import DenoisingCondition

ROOT = Path(__file__).resolve().parents[1]
CASES = ("schnell", "dev", "rect", "deep", "mixed")
CASE_SEEDS = {"schnell": 256, "dev": 256, "rect": 256, "deep": 128, "mixed": 256}
"""Each transformer's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` (2026-10-21,
on armada)."""


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/flux_source.tar.xz", tmp_path_factory.mktemp("flux-source"))


def flux_walk(source, name: str, grid: tuple[int, int]):
    """A compiled native forward on a draw, with the fixture's weights, and the gradients of the packed
    latent, the context, the pooled embedding and every parameter under the draw's `probe`, its
    cotangent (`with_gradients`)."""
    config = json.loads((source / name / "transformer" / "config.json").read_text())
    model = FluxTransformer(**flux_fields(config))
    params, layouts = read_transformer(component_tensors(source / name, "transformer"), flux_path)

    @jax.jit
    def walk(inputs):
        guidance = inputs["guidance"] if config["guidance_embeds"] else None

        def forward(latent, context, pooled, params):
            return packed(model.apply({"params": params}, unpacked(latent, *grid), inputs["times"],
                                      DenoisingCondition(context, pooled, guidance=guidance)))

        return with_gradients(forward)(inputs["packed"], inputs["context"], inputs["pooled"], params,
                                       inputs["probe"])

    return walk, {entry.name: entry for entry in layouts}


@attending("xla")
@pytest.mark.parametrize("name", CASES)
def test_native_flux_matches_the_source_forward_and_every_gradient(name, source):
    """The forward, the three input gradients and every parameter's, each
    as near float64 as the unmodified source's float32 walk.

    The variants are the ones whose wiring differs - the schnell-style model
    with no guidance embedder, the distilled one with it, a rectangular packed
    grid whose row and column rotations differ, a different split between
    double and single blocks, and one walked at a different distilled
    guidance per row.
    """
    import torch
    from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel

    from _dew_torch.precision import float64

    record = json.loads((source / "flux_transformer.json").read_text())
    case = record["cases"][name]
    grid = tuple(case["grid"])
    checkpoint = source / name / "transformer"
    config = json.loads((checkpoint / "config.json").read_text())
    walk, layout = flux_walk(source, name, grid)
    with np.load(source / "flux_transformer.npz") as arrays:
        original = {key: np.array(arrays[f"{name}.{key}"])
                    for key in ("packed", "context", "pooled", "times", "guidance", "probe")}
        prefix = f"{name}.grad_param."
        tensors = [key[len(prefix):] for key in arrays.files if key.startswith(prefix)]
    assert tensors

    batch, tokens = case["batch"], record["tokens"]
    rows, columns = grid
    shape = (batch, rows * columns, config["in_channels"])

    def draw(seed):
        """The fixture's inputs at seed 0, else the generator's normal draws at `seed`, with
        each embedded guidance value perturbed by a unit-normal draw."""
        if seed == 0:
            return ({key: np.asarray(value, np.float32) for key, value in original.items()},)
        generator = torch.Generator().manual_seed(24 + seed)
        guidance = (torch.tensor(case["guidance"][:batch], dtype=torch.float32)
                    if config["guidance_embeds"] else torch.zeros(0))
        inputs = {
            "packed": torch.randn(shape, generator=generator),
            "context": torch.randn((batch, tokens, config["joint_attention_dim"]), generator=generator),
            "pooled": torch.randn((batch, config["pooled_projection_dim"]), generator=generator),
            "times": torch.from_numpy(original["times"]),
            "probe": torch.randn(shape, generator=generator),
        }
        if guidance.numel():
            guidance = guidance + torch.randn(guidance.shape, generator=generator)
        return ({**{key: value.numpy() for key, value in inputs.items()}, "guidance": guidance.numpy()},)

    narrow_model = FluxTransformer2DModel.from_pretrained(
        checkpoint, torch_dtype=torch.float32, local_files_only=True).eval()
    with float64():
        wide_model = FluxTransformer2DModel.from_pretrained(
            checkpoint, torch_dtype=torch.float64, local_files_only=True).eval()
    positions = np.zeros((rows * columns, 3))
    positions[:, 1] = np.repeat(np.arange(rows), columns)
    positions[:, 2] = np.tile(np.arange(columns), rows)

    weights = {model: {key: value.detach().numpy() for key, value in model.named_parameters()}
               for model in (narrow_model, wide_model)}

    def reference_walk(model, drawn):
        """The source's forward in the draw's dtype, and the same gradients under the same cotangent
        as `flux_walk`'s (`torch_with_gradients`)."""
        dtype = torch.from_numpy(np.asarray(drawn["packed"])).dtype
        times, guidance = (torch.tensor(drawn[key], dtype=dtype) for key in ("times", "guidance"))

        def forward(latent, context, pooled, params):
            return torch.func.functional_call(model, params, (), {
                "hidden_states": latent, "encoder_hidden_states": context, "pooled_projections": pooled,
                "timestep": times / 1000, "guidance": guidance if guidance.numel() else None,
                "txt_ids": torch.zeros(tokens, 3, dtype=dtype),
                "img_ids": torch.tensor(positions, dtype=dtype), "return_dict": False})[0]

        return torch_with_gradients(forward)(drawn["packed"], drawn["context"], drawn["pooled"],
                                             weights[model], drawn["probe"])

    @as_given
    def truth(inputs):
        with float64():
            return reference_walk(wide_model, inputs)

    @as_given
    def native(inputs):
        *values, gradients = walk(inputs)
        return (*values, {tensor: layout["transformer/" + tensor].export({"params": gradients})
                          for tensor in tensors})

    assert_as_exact(native, as_given(lambda inputs: reference_walk(narrow_model, inputs)), draw,
                    f"Flux {name}", seeds=CASE_SEEDS[name], truth_fn=truth)


@pytest.fixture(scope="module")
def pipeline_record(source):
    return json.loads((source / "flux_transformer.json").read_text())["pipeline"]


WORDS = ("a", "red", "green", "blue", "cat", "bird", "dog", "tiny", "photo", "of", "tall", "tree")
"""The words a drawn prompt is made of, every one in the pipeline's tokenizers."""
PIPELINE_SEEDS = 8
"""The pipeline sites' declared seeds, sized by `seeds_for` paired as each check confirmed them."""


def prompts(indices: np.ndarray) -> list[dict[str, str]]:
    """A draw's prompts: each row's words in `WORDS` for its CLIP slot (`text`) and its T5 slot
    (`second`)."""
    def words(slot):
        return " ".join(WORDS[index] for index in slot)
    return [{"text": words(row[0]), "second": words(row[1])} for row in np.asarray(indices)]


def prompt_draw(seed: int) -> tuple[np.ndarray]:
    """Two rows' prompts as word indices, three words in each slot, the slots apart."""
    return (np.random.default_rng([185, seed]).integers(0, len(WORDS), (2, 2, 3)).astype(np.int32),)


@pytest.fixture(scope="module")
def pipelines(source):
    """The saved pipeline Diffusers loads in float32, and in float64 inside `float64`."""
    import torch
    from diffusers import FluxPipeline

    from _dew_torch.precision import float64

    def read(dtype):
        return FluxPipeline.from_pretrained(source / "pipeline", torch_dtype=dtype, local_files_only=True)

    narrow = read(torch.float32)
    with float64():
        wide = read(torch.float64)
    for pipe in (narrow, wide):
        pipe.set_progress_bar_config(disable=True)
    return narrow, wide


@attending("xla")
def test_published_flux_prompt_encoding_matches_the_source_pipeline(source, pipeline_record, pipelines):
    """The conditioner composes what `encode_prompt` composes, on par with it over drawn prompts (check 1),
    its float64 run the truth.

    Flux reads its T5 tower's states as the sequence and its CLIP tower's pooled row unprojected, and its
    pipeline routes `prompt` to CLIP and `prompt_2` to T5. The two slots carry different words, so a native
    encoder that crossed them fails the same check.
    """
    import torch

    from dew.interop.pretrained import Pretrained

    loaded = Pretrained.load(str(source / "pipeline"), dtype="float32")
    encoder = loaded.inputs.conditions["conditioning"].encoder
    params = loaded.variables["encoders"]["conditioning"]

    def encoded(rows):
        condition = encoder.encode(params, encoder.tokenize(rows))
        return {"context": condition.context, "pooled": condition.pooled}

    def encode_prompt(pipe, indices):
        rows = prompts(indices)
        embeds, pooled, _ = pipe.encode_prompt(
            prompt=[row["text"] for row in rows], prompt_2=[row["second"] for row in rows],
            device=torch.device("cpu"), num_images_per_prompt=1, max_sequence_length=512)
        return {"context": embeds, "pooled": pooled}

    narrow, wide = pipelines
    reference, truth = torch_arms(lambda *inputs: encode_prompt(narrow, *inputs),
                                  lambda *inputs: encode_prompt(wide, *inputs))
    assert_as_exact(as_given(lambda indices: encoded(prompts(indices))), reference, prompt_draw,
                    "Flux prompt encoding", seeds=PIPELINE_SEEDS, truth_fn=truth)
    # The distilled guidance rides in as a model input, at the value the pipeline defaults to, and guidance
    # is not two branches here.
    condition = encoder.encode(params, encoder.tokenize(prompts(prompt_draw(0)[0])))
    np.testing.assert_array_equal(np.asarray(condition.guidance),
                                  np.full(2, pipeline_record["default_guidance"]))
    crossed = as_given(lambda indices: encoded([{"text": row["second"], "second": row["text"]}
                                                for row in prompts(indices)]))
    with pytest.raises(GateFailure):
        assert_as_exact(crossed, reference, prompt_draw, "crossed Flux prompt encoding",
                        seeds=PIPELINE_SEEDS, truth_fn=truth)


@attending("xla")
def test_a_trained_flux_step_exports_and_reloads(source, pipeline_record, tmp_path):
    """A real coupled-loss step over the published Flux source, then a resume
    and an export.

    The objective runs the whole source: the VAE encodes the pixels, the CLIP
    tower pools and the T5 tower encodes the prompt, and the transformer takes
    the gradient with the distilled guidance its checkpoint embeds. The
    released towers and the autoencoder are state, so every one of their
    leaves survives the step, and the export reloads to the same forward.
    """
    from diffusion_support import image_batch, source_objective, trained_step

    from dew.checkpoints import Checkpoints
    from dew.interop.pretrained import Pretrained

    loaded, objective = source_objective(source)
    batch = image_batch(loaded, pipeline_record["prompts"])
    _, state = trained_step(objective, batch, Checkpoints(str(tmp_path / "run")))

    export = tmp_path / "export"
    loaded.save(export, variables=state.variables)
    again = Pretrained.load(str(export), dtype="float32")
    with np.load(source / "flux_transformer.npz") as arrays:
        grid = pipeline_record["size"] // 4
        latent = jnp.asarray(unpacked(np.asarray(arrays["pipeline.x_T"]), grid, grid))
        condition = DenoisingCondition(
            jnp.asarray(arrays["pipeline.context"]), jnp.asarray(arrays["pipeline.pooled"]),
            guidance=jnp.full((2,), pipeline_record["default_guidance"], jnp.float32))
    times = jnp.asarray([500.0, 100.0])

    def compiled(model, params):
        """`model`'s forward under `params` at the pipeline's times and condition, compiled whole."""
        return jax.jit(lambda drawn: model.apply({"params": params}, drawn, times, condition))

    forward = compiled(loaded.model, state.variables["params"])
    np.testing.assert_array_equal(compiled(again.model, again.variables["params"])(latent), forward(latent))

    # Diffusers' own classes read the export: every component cleanly, the
    # pipeline whole, and its transformer recomputes the trained forward on
    # the packed latent with FluxPipeline's own position ids.
    from diffusion_support import assert_export_recomputes

    from tools import diffusers_consumer as consumer

    consumer.assert_components_load(export)

    def draw(seed):
        """A latent of the pipeline's shape, its values drawn."""
        return (np.random.default_rng([4441, seed]).standard_normal(latent.shape).astype(np.float32),)

    def call(model, tensor, drawn):
        # Imported after the consumer, which restores the transformers names
        # Diffusers' pipeline modules read.
        from diffusers import FluxPipeline

        positions = FluxPipeline._prepare_latent_image_ids(1, grid, grid, "cpu", model.dtype)
        output = model(hidden_states=tensor(packed(np.asarray(drawn))),
                       encoder_hidden_states=tensor(condition.context),
                       pooled_projections=tensor(condition.pooled), timestep=tensor(times) / 1000,
                       guidance=tensor(condition.guidance), img_ids=positions,
                       txt_ids=tensor(np.zeros((condition.context.shape[1], 3)))).sample
        return unpacked(output.numpy(), grid, grid)

    assert_export_recomputes(forward, lambda wide: consumer.denoiser(export, call, wide=wide), draw,
                             "trained Flux")


GUIDANCE_SEEDS = 8
"""The guidance sites' declared seeds, sized by `seeds_for` paired."""


def guidance_arms(bundle, rows):
    """`bundle`'s guided call over `rows` and its unconditional branch at each row's own guidance, the plain
    call that branch must be, and the plain call at the default guidance, each a function of a latent and
    its rows' times on the training process's clock (a source grid's process reads its times in float32,
    which no float64 truth widens); a float64 bundle's conditions encoded and held in float64
    (`float64_held`: the guidance a row's tokens carry in float32 among them), as its truth runs."""
    from arm_arithmetic import float64_held

    encoder = bundle.inputs.conditions["conditioning"].encoder
    params = bundle.variables["encoders"]["conditioning"]
    variables = {"params": bundle.variables["params"]}
    empty = {"text": "", "negative": True}
    wide = jax.tree.leaves(variables)[0].dtype == np.float64

    def encoded(records):
        condition = encoder.encode(params, encoder.tokenize(records))
        return float64_held(condition) if wide else condition

    with jax.enable_x64(new_val=wide):
        conditional, unconditional, per_row, default = map(encoded, (
            rows, [empty], [dict(empty, guidance=row["guidance"]) for row in rows], [empty] * len(rows)))
        process = bundle.process
        denoise = process.denoiser(bundle.model, variables, {"conditioning": conditional},
                                   {"conditioning": unconditional})

    def branch(x, t):
        return denoise.convert(x, t, denoise.raw_both(x, t)[1])[0]

    def plain(condition):
        return lambda x, t: process.denoiser(bundle.model, variables, {"conditioning": condition})(x, t)[0]

    return branch, plain(per_row), plain(default)


def latent_draw(shape):
    """A check-1 draw: a latent of `shape` and a time for each of its rows, each seed's own."""
    def draw(seed):
        rng = np.random.default_rng([4442, seed])
        return (rng.standard_normal(shape).astype(np.float32),
                rng.uniform(0., 1., shape[:1]).astype(np.float32))
    return draw


@attending("xla")
def test_each_records_guidance_reaches_the_model_and_survives_the_shared_seams(
        source, pipeline_record):
    """A row's own distilled guidance, through the ordinary seams.

    The value belongs to the row rather than to its caption: it reaches the
    model per row, a row's output does not depend on another row's value, and
    both caption dropout and the unconditional branch keep it, since dropping
    a caption changes what the model reads about the text and not the scale
    the checkpoint was distilled to walk at.
    """
    from dew.interop.pretrained import Pretrained
    from dew.objectives import Step
    from dew.objectives.diffusion import DiffusionObjective

    loaded = Pretrained.load(str(source / "pipeline"), dtype="float32")
    encoder = loaded.inputs.conditions["conditioning"].encoder
    params = loaded.variables["encoders"]["conditioning"]
    rows = [dict(pipeline_record["prompts"][0], guidance=2.0),
            dict(pipeline_record["prompts"][1], guidance=6.0)]
    same = [dict(rows[0]), dict(rows[1], guidance=2.0)]
    tokens = encoder.tokenize(rows)
    np.testing.assert_array_equal(tokens["guidance"], [2.0, 6.0])
    given = encoder.encode(params, tokens)
    np.testing.assert_array_equal(np.asarray(given.guidance), [2.0, 6.0])
    # A value that is not a finite number is refused rather than embedded.
    with pytest.raises(ValueError):
        encoder.tokenize([{"text": "a red cat", "guidance": float("inf")}])

    grid = pipeline_record["size"] // 4
    with np.load(source / "flux_transformer.npz") as arrays:
        latent = jnp.asarray(unpacked(arrays["pipeline.x_T"], grid, grid))
    times = jnp.asarray([500.0, 500.0])
    variables = {"params": loaded.variables["params"]}
    # Each call compiled, as a walk and a training step run it: the pipeline's model run eagerly, op by op,
    # took this test past its group's 120 s (row 13566).
    apply = jax.jit(loaded.model.apply)
    mixed = apply(variables, latent, times, given)
    lowered = apply(variables, latent, times, encoder.encode(params, encoder.tokenize(same)))
    # The first row shares its value with the second run and matches exactly;
    # the second row's own value moves only its own output, which the same
    # program would otherwise repeat to the bit.
    np.testing.assert_array_equal(mixed[0], lowered[0])
    assert not np.array_equal(mixed[1], lowered[1])

    # The unconditional branch of a guided call carries each row's scalar, so it is the plain call with the
    # empty caption at that row's own guidance: on par with it over drawn latents and times (check 1), that
    # call in float64 the truth. The guided call runs one model call over the doubled batch, so its
    # reductions are not the two-row call's bit for bit. Reading the default instead of the row's own moves
    # the plain call beyond rounding (`assert_moves`), so a branch that read it would fail check 1.
    with jax.enable_x64(new_val=True):
        wide = Pretrained.load(str(source / "pipeline"), dtype="float64", param_dtype="float64")
    branch, direct, other = guidance_arms(loaded, rows)
    _, truth, _ = guidance_arms(wide, rows)
    draw = latent_draw(latent.shape)
    assert_as_exact(branch, direct, draw, "a guided call's unconditional branch", seeds=GUIDANCE_SEEDS,
                    truth_fn=truth)
    assert_moves(direct, other, draw, "the default guidance in place of each row's", seeds=GUIDANCE_SEEDS,
                 truth_fn=truth)

    # Dropping every caption leaves the guidance in place, so the loss still
    # depends on it.
    objective = DiffusionObjective(loaded.model, loaded.process, loaded.inputs,
                                   autoencoder=loaded.autoencoder, variables=loaded.variables,
                                   unconditional_prob=1.0, ema_decay=None, steps=2)
    height, width = loaded.inputs.sample.shape[:2]
    pixels = np.tile(np.arange(height * width * 3, dtype=np.uint8).reshape(1, height, width, 3),
                     (2, 1, 1, 1))
    step = Step(jnp.asarray(0), jax.random.PRNGKey(11), None)

    @jax.jit
    def compiled_loss(batch):
        value, _ = objective.loss(loaded.variables, batch, step)
        return value.total / value.mass

    def loss(records) -> float:
        return float(compiled_loss({"image": pixels, **loaded.inputs.tokenize(records)}))

    assert loss(rows) != loss(same)


