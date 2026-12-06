"""REPA-E: the autoencoder's regularizer and latent batch norm against the
official code (`tools/repae_reference.py`), one end-to-end step against
`train_repae.py`'s, and the gradient split of a step: the diffusion loss
trains the model and not the autoencoder, and the autoencoder's own loss
trains it and not the model."""

import functools
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffusion_stubs import label_table
from flax import linen as nn
from interop_support import extract_fixture
from model_support import attending
from reference_error import (
    as_given,
    assert_as_exact,
    assert_computes_the_oracle,
    chain_roundings,
    declared_seeds,
    indexed_recording,
    recording,
)
from test_lpips import drawn_weights
from test_mean_flow import CLASSES
from tool_support import run_from

from dew.diffusion import presets
from dew.eval.lpips import variables_from_torch
from dew.inference import TextToImage
from dew.inputs import Condition, Field, InputSpec, unit_range
from dew.interop.autoencoders.pretrained import load_kl_vae
from dew.nn.autoencoders.kl import AutoencoderKL
from dew.nn.autoencoders.sd_vae import StableDiffusionVAE
from dew.nn.backbones import SimpleDiT
from dew.nn.backbones.unet import Unet
from dew.objectives.base import Step
from dew.objectives.diffusion import Alignment, DiffusionObjective
from dew.objectives.diffusion.alignment import ALIGNMENT, REPRESENTATION
from dew.objectives.diffusion.end_to_end import (
    AUTOENCODER,
    LATENT_STATS,
    PERCEPTUAL,
    TUNED_WEIGHTS,
    EndToEnd,
    PatchDiscriminator,
    TunedAutoEncoder,
)
from dew.objectives.diffusion.objective import DISCRIMINATOR
from dew.sampling import Euler

FIXTURES = Path(__file__).resolve().parent / "fixtures"
STEPPED = np.load(FIXTURES / "repae" / "step.npz")
SEEDS = FIXTURES / "repae" / "seeds.npz"


L1_KL = {"perceptual_weight": 0.0, "discriminator_weight": 0.0}
"""The regularizer without its perceptual and adversarial terms, whose
networks an 8-pixel image is too small for."""


class Patches(nn.Module):
    @nn.compact
    def __call__(self, pixels):
        return nn.Conv(5, (4, 4), strides=(4, 4))(pixels)


def objective(end_to_end: EndToEnd) -> DiffusionObjective:
    module = AutoencoderKL(channels=(8, 16), latent_channels=4, blocks_per_level=1, norm_groups=4)
    autoencoder = StableDiffusionVAE(
        model=module, params=module.init(jax.random.PRNGKey(5), jnp.zeros((1, 8, 8, 3)))["params"],
        dtype=jnp.float32, latent_shift=0.1, latent_scale=0.8)
    encoder = Patches()
    weights = encoder.init(jax.random.PRNGKey(9), jnp.zeros((1, 8, 8, 3)))
    alignment = Alignment("dit_block_0", encoder=encoder, width=8, resolution=None)
    model = SimpleDiT(patch_size=2, emb_features=16, num_layers=2, num_heads=2, mlp_ratio=1,
                             output_channels=4)
    return DiffusionObjective(model, presets.Flow()(), InputSpec(Field("image", (8, 8, 3))), guidance=None,
                              solver=Euler(), steps=2, autoencoder=autoencoder, alignment=alignment,
                              end_to_end=end_to_end, ema_decay=None, variables={REPRESENTATION: weights})


# Eight rows, which the test mesh's eight devices divide.
BATCH = {"image": np.asarray(jax.random.randint(jax.random.PRNGKey(1), (8, 8, 8, 3), 0, 256), np.uint8)}
STEP = Step(step=jnp.asarray(0), key=jax.random.PRNGKey(2), ema=None)



def gradients(end_to_end: EndToEnd):
    task = objective(end_to_end)
    params = task.init(jax.random.PRNGKey(0))
    return params, jax.grad(lambda tree: task.scalar_loss({**params, "params": tree}, BATCH, STEP)[0])(
        params["params"])


def total(tree) -> float:
    return float(sum(jnp.abs(leaf).sum() for leaf in jax.tree.leaves(tree)))


PATCHGAN = {"perceptual_weight": 0.0, "discriminator_width": 4, "discriminator_layers": 1}
"""The regularizer with a one-layer PatchGAN, which an 8-pixel image fits."""


def test_each_loss_trains_its_own_side():
    """With the autoencoder's own loss weighted to zero, nothing reaches it:
    the denoising and alignment losses read a detached latent. With it on,
    the model's and projector's gradients are unchanged: the autoencoder's
    alignment reads them frozen. The discriminator trains on its hinge loss
    alone, whatever the autoencoder's weights, and its generator term
    reaches the autoencoder and not the discriminator."""
    params, joint = gradients(EndToEnd(**PATCHGAN))
    _, model_only = gradients(EndToEnd(**PATCHGAN, align_weight=0.0, reconstruction_weight=0.0, kl_weight=0.0,
                                       discriminator_start=1))
    assert total(model_only[AUTOENCODER]) == 0 and total(model_only[DISCRIMINATOR]) == 0
    assert total(joint[AUTOENCODER]) > 0 and total(joint[DISCRIMINATOR]) > 0
    for name in joint:
        if name not in (AUTOENCODER, DISCRIMINATOR):
            for got, want in zip(
                jax.tree.leaves(joint[name]), jax.tree.leaves(model_only[name]), strict=True
            ):
                np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    _, aligned_only = gradients(EndToEnd(**L1_KL, reconstruction_weight=0.0, kl_weight=0.0))
    assert total(aligned_only[AUTOENCODER]) > 0
    _, adversarial_only = gradients(EndToEnd(**PATCHGAN, align_weight=0.0, reconstruction_weight=0.0,
                                             kl_weight=0.0))
    for got, want in zip(jax.tree.leaves(adversarial_only[DISCRIMINATOR]),
                         jax.tree.leaves(joint[DISCRIMINATOR]), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert total(adversarial_only[AUTOENCODER]) > 0
    assert set(params) >= {LATENT_STATS} and "autoencoder" not in params



SIDE, LATENT, PATCH, WIDTH, FEATURES, PROJECTOR, DROPOUT, DISCRIMINATOR_WIDTH = 32, 4, 2, 12, 6, 10, 0.1, 8


class Block(nn.Module):
    """The tool's `Block`, tokens plus tanh of their and the condition's
    linear maps, or without `residual` its `Final`, the maps' sum."""

    out: int = WIDTH
    residual: bool = True

    @nn.compact
    def __call__(self, x, c):
        mixed = nn.Dense(self.out, name="x")(x) + nn.Dense(self.out, name="c")(c)[:, None]
        return x + jnp.tanh(mixed) if self.residual else mixed


class StandIn(nn.Module):
    """The tool's SiT around its stand-ins: `Patches`, the position table,
    `Times` on the flow time (Dew passes it times 1000) plus the class's
    `LabelEmbedder` row, two blocks, `Final` and SiT's `unpatchify`. The
    class is the condition's second token, whose table entry is the class,
    the blank prompt's padding reading the null class."""

    @nn.compact
    def __call__(self, x, time, textcontext, train=False):
        tokens = nn.Conv(WIDTH, (PATCH, PATCH), strides=(PATCH, PATCH), padding="VALID", name="x_embedder")(x)
        n, rows, columns, _ = tokens.shape
        tokens = tokens.reshape(n, rows * columns, WIDTH) + STEPPED["weights/model.pos_embed"]
        label = textcontext.hidden[:, 1, 0].astype(jnp.int32)
        c = (nn.Dense(WIDTH, name="t_embedder")(time[:, None] / 1000)
             + nn.Embed(CLASSES + 1, WIDTH, name="y_embedder")(label))
        for index in range(2):
            tokens = Block(name=f"block_{index}")(tokens, c)
        patches = Block(PATCH * PATCH * LATENT, residual=False, name="final_layer")(tokens, c)
        patches = patches.reshape(n, rows, columns, PATCH, PATCH, LATENT).transpose(0, 1, 3, 2, 4, 5)
        return patches.reshape(n, rows * PATCH, columns * PATCH, LATENT)


class Representation(nn.Module):
    """The tool's representation encoder: 8-pixel patches."""

    @nn.compact
    def __call__(self, pixels):
        return nn.Conv(FEATURES, (8, 8), strides=(8, 8), padding="VALID")(pixels)


LAYOUT = (("model.x_embedder.proj", ("x_embedder",)), ("model.t_embedder.linear", ("t_embedder",)),
          ("model.y_embedder.embedding_table", ("y_embedder",)),
          *((f"model.blocks.{index}.{side}", (f"block_{index}", side)) for index in (0, 1) for side in "xc"),
          *((f"model.final_layer.{side}", ("final_layer", side)) for side in "xc"),
          *((f"model.projectors.0.{2 * index}", (ALIGNMENT, f"Dense_{index}")) for index in range(3)))
"""Each of the reference's modules and where Dew's tree holds it."""


def linen(weight: np.ndarray) -> np.ndarray:
    """A torch weight in linen's layout: a convolution's [out, in, kh, kw]
    as [kh, kw, in, out], a linear layer's [out, in] as [in, out], an
    embedding table as it is."""
    return weight.transpose(2, 3, 1, 0) if weight.ndim == 4 else weight.T


def torch_layout(kernel: np.ndarray) -> np.ndarray:
    return kernel.transpose(3, 2, 0, 1) if kernel.ndim == 4 else kernel.T


def module(name: str) -> dict:
    """The reference module `name`'s weights in linen's names and layout."""
    if name.endswith("embedding_table"):
        return {"embedding": STEPPED[f"weights/{name}.weight"]}
    return {"kernel": linen(STEPPED[f"weights/{name}.weight"]), "bias": STEPPED[f"weights/{name}.bias"]}


def nested(entries) -> dict:
    """A tree of `(path, value)` pairs."""
    tree: dict = {}
    for path, value in entries:
        node = tree
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return tree



@pytest.fixture(scope="module")
def repae_step(tmp_path_factory) -> SimpleNamespace:
    """One DiffusionObjective step under `EndToEnd` against
    `train_repae.py`'s loop body run as published on DiffusionObjective's
    own draws (`tools/repae_reference.py`): its two passes, the VAE's
    update through the frozen SiT in evaluation mode (the batch norm on its
    running statistics, no label dropped) and then the SiT's on the
    detached latent in training mode (the batch norm on the batch, the
    running statistics moved, a label dropped), on the same posterior
    sample, times and noise, with the tiny SD VAE and a stand-in SiT.

    The loss is the published l1_lpips_kl_gan.yaml: LPIPS at 1 through
    REPA-E's own `PerceptualLoss` (on VGG16 and heads both sides draw), and
    the PatchGAN at 0.1 from step 0, REPA-E's `NLayerDiscriminator` at an
    eighth of its width, whose own update on the hinge loss runs in the
    same step, starting from weights the fixture carries (a pretrained
    discriminator, given to `init` under `discriminator`).

    The autoencoder's gradient is the VAE update's and the discriminator's
    the discriminator update's, held in float64 (`repae_step_f64`), and the
    model's and the projector's are half the SiT update's, as Dew's L2 halves
    the denoising error and REPA's term with it, held to the reference by the
    float64 rule, the running statistics too, and the loss and its terms
    within 1e-6 of the reference's float64 run. The tuned
    autoencoder a run then decodes with takes the latent scale and bias of
    REPA-E's `extract_latents_stats`, by the float64 rule too."""
    return _repae_step(tmp_path_factory.mktemp("repae"), jnp.float32)


@pytest.fixture(scope="module")
def repae_step_f64(tmp_path_factory) -> SimpleNamespace:
    """The same step in float64 end to end, under `jax.enable_x64`: every
    weight, the batch and the running statistics the reference's float64
    run read, and the step's own draws, which are float32 at any precision
    as the reference replays them. It runs on the CPU, as the lane's float64
    references do: the reference replays draws made there, and a GPU's
    float32 normal draws differ from a CPU's in their last bits (one in 21
    on an H100, by up to 2.4e-7), which the float64 rule would see."""
    with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
        return _repae_step(tmp_path_factory.mktemp("repae_f64"), jnp.float64)


def _repae_step(tmp_path: Path, dtype) -> SimpleNamespace:
    """`repae_step` at `dtype` on the fixture's own draw, with the traced gradient's `chain_roundings`."""
    built = _repae_task(tmp_path, dtype)
    drawn = {"pixels": STEPPED["pixels"], "classes": STEPPED["classes"],
             "posterior": STEPPED["draw/posterior"], "times": STEPPED["draw/times"],
             "noise": STEPPED["draw/noise"], "dropped": STEPPED["dropped"]}
    value, aux, gradients, tuned = _repae_run(built, drawn)
    batch, tape = _repae_batch(built, drawn)
    step = _repae_step_of(tape)

    def loss(tree):
        return built.task.scalar_loss({**built.variables, "params": tree}, batch, step)[0]

    roundings = chain_roundings(jax.make_jaxpr(jax.grad(loss))(built.params))
    return SimpleNamespace(task=built.task, variables=built.variables, params=built.params, batch=batch,
                           step=step, value=value, aux=aux, gradients=gradients, roundings=roundings,
                           tuned=tuned)


def _repae_task(tmp_path: Path, dtype) -> SimpleNamespace:
    """The step's task under `EndToEnd` at `dtype`, its variables and its parameters, the reference's weights
    as the fixture carries them (`weights/`), and the running statistics REPA-E's `init_bn` starts from."""

    def cast(tree):
        def leaf_at(leaf):
            return jnp.asarray(leaf, dtype) if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating) else leaf

        return jax.tree.map(leaf_at, tree)

    tail = "_f64" if dtype == jnp.float64 else ""
    extract_fixture(FIXTURES / "tiny_diffusers.tar.xz", tmp_path)
    representation = cast({"params": {"Conv_0": module("representation")}})
    alignment = Alignment("block_0", encoder=Representation(), width=PROJECTOR, resolution=None)
    table = label_table(range(CLASSES), null=CLASSES)
    inputs = InputSpec(Field("image", (SIDE, SIDE, 3)), {"textcontext": Condition(table)})
    task = DiffusionObjective(
        StandIn(), presets.Flow(density="uniform")(), inputs, guidance=None, solver=Euler(), steps=2,
        autoencoder=load_kl_vae(str(tmp_path / "sd" / "vae"), dtype, revision="bf16", subfolder=None)[0],
        alignment=alignment, end_to_end=EndToEnd(discriminator_width=DISCRIMINATOR_WIDTH), ema_decay=None,
        unconditional_prob=DROPOUT, variables={REPRESENTATION: representation})
    assert task.autoencoder is not None
    discriminator = cast(PatchDiscriminator(DISCRIMINATOR_WIDTH).variables_from_torch(
        {key.removeprefix("weights/discriminator."): STEPPED[key] for key in STEPPED.files
         if key.startswith("weights/discriminator.")}))
    variables = task.init(jax.random.PRNGKey(0), cast({
        "encoders": task.encoder_params(), "autoencoder": task.autoencoder.params,
        REPRESENTATION: representation, PERCEPTUAL: variables_from_torch(*drawn_weights()),
        DISCRIMINATOR: discriminator}))
    params = cast({**nested((path, module(name)) for name, path in LAYOUT),
                   AUTOENCODER: variables["params"][AUTOENCODER], DISCRIMINATOR: discriminator["params"]})
    assert jax.tree.structure(params) == jax.tree.structure(variables["params"])
    variables = {**variables, LATENT_STATS: cast({"mean": STEPPED[f"bn/running_mean_before{tail}"],
                                                  "var": STEPPED[f"bn/running_var_before{tail}"]})}

    def stepped(tree, batch, tape):
        step = _repae_step_of(tape)

        def loss(tree):
            return task.scalar_loss({**variables, "params": tree}, batch, step)

        (value, aux), gradients = jax.value_and_grad(loss, has_aux=True)(tree)
        tuned = task._end_to_end_latents({**variables, "params": tree}, unit_range(batch["image"]),
                                         jax.random.split(step.key, 5)[0], step, batch)
        return value, aux, gradients, tuned

    return SimpleNamespace(task=task, variables=variables, params=params, inputs=inputs,
                           labels=inputs.tokenize([str(label) for label in range(CLASSES)]),
                           compiled=jax.jit(stepped))


def _repae_batch(built: SimpleNamespace, drawn: dict) -> tuple[dict, dict]:
    """A draw's batch and tape: its pixels and labels, and train_repae's own posterior draw, times, noise
    and dropped labels, which the step reads by name (`Step.tape`), the floats tools/repae_reference.py
    replayed, as it recorded them: a float drawn again here may round otherwise (testing.md: floats through a
    rounding chain are not bit-identical across programs), and the float64 rule would see one ulp of a
    draw."""
    dtype = jax.tree.leaves(built.params)[0].dtype
    # Each label's condition read from the table of every class's, so the step traces whole (a summarized
    # recording counts its truth's roundings on its trace).
    classes = jnp.asarray(drawn["classes"])
    batch = {"image": jnp.asarray(drawn["pixels"], dtype),
             **jax.tree.map(lambda table: jnp.asarray(table)[classes], built.labels)}
    assert np.shape(drawn["posterior"]) == (len(drawn["classes"]), *built.task.latent_shape)
    tape = {"posterior": jnp.asarray(drawn["posterior"], jnp.float32),
            "times": jnp.asarray(drawn["times"], jnp.float32),
            "noise": jnp.asarray(drawn["noise"], jnp.float32),
            "condition dropout": jnp.asarray(drawn["dropped"])}
    return batch, tape


def _repae_step_of(tape: dict) -> Step:
    return Step(step=jnp.asarray(0), key=jax.random.key(int(STEPPED["key"])), ema=None, tape=tape)


def _repae_run(built: SimpleNamespace, drawn: dict):
    """One step of `built` on a draw (`_repae_batch`): its loss, aux, gradients and the posterior sample and
    running statistics it reads, in one program compiled once for `built` (`_repae_task`), as a run's step
    is: run op by op, the step compiled each of its 2,900 operations apart, most of the fixture's two minutes
    (row 3817)."""
    return built.compiled(built.params, *_repae_batch(built, drawn))


def repae_judged(built: SimpleNamespace, drawn: dict) -> dict:
    """What check 1 judges of a step on a draw (tools/repae_reference.py's `judged`): the model's and the
    projector's gradients, twice Dew's (Dew's L2 halves the denoising error and REPA's term with it), each
    module's in torch's layout and name, and the posterior's sample its batch norm reads."""
    _, _, gradients, tuned = _repae_run(built, drawn)
    parts = {}
    for name, path in LAYOUT:
        held = gradients
        for key in path:
            held = held[key]
        for leaf, gradient in held.items():
            part = "bias" if leaf == "bias" else "weight"
            parts[f"{name}.{part}"] = 2 * (torch_layout(gradient) if leaf == "kernel" else gradient)
    return {**repae_reference().judged_parts(parts, jnp.concatenate), "sample": tuned.raw}


@functools.cache
def repae_reference():
    """tools/repae_reference.py, whose seeded draw the recorded inputs are drawn again by, loaded as a
    script from its directory."""
    with run_from("repae_reference", "tools") as module:
        return module



def test_a_repae_step_moves_the_model_as_train_repae_does(tmp_path):
    """The model's and the projector's gradients are half the SiT update's,
    as Dew's L2 halves the denoising error and REPA's term with it, and the
    posterior's sample the batch norm reads, as exact as train_repae's
    float32 run against its float64 run over drawn pixels, labels and the
    step's draws (check 1, tools/repae_reference.py's recording): their
    path, the stand-in SiT's tanh blocks, the latent's batch norm and REPA's
    cosine, has no kink."""
    seeds = declared_seeds(SEEDS)["repae"]
    built = _repae_task(tmp_path / "f32", jnp.float32)

    @functools.cache
    def wide():
        return _repae_task(tmp_path / "f64", jnp.float64)

    def truth(inputs):
        # On the CPU, as the reference's draws are replayed (`repae_step_f64`).
        with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
            return repae_judged(wide(), inputs)

    drawn, reference, truth = indexed_recording(recording(SEEDS), "repae", seeds,
                                                inputs_of=repae_reference().draw, truth_fn=truth)
    assert_as_exact(as_given(lambda index, inputs: repae_judged(built, inputs)), reference, drawn,
                    "one REPA-E step", seeds=seeds, truth_fn=truth)



def test_a_repae_step_s_loss_and_terms_are_train_repae_s(repae_step, repae_step_f64):
    """The loss is half the SiT's plus the VAE's and the discriminator's,
    within 1e-6 of the reference's float64 run: the reference computes the
    three apart and never their sum in float32, so no float32 reference
    measures the sum. Each term is one number, too few for the float32
    rule's RMS to settle: the hinges are means of logits of both signs, and
    the discriminator's ratio, under 2 here, was 3.47 on CI's eastus runner.
    So each term is held in float64, Dew's float64 run within the float64
    rounding of the step's computation of the reference's."""
    np.testing.assert_allclose(
        float(repae_step.value),
        0.5 * STEPPED["loss/sit_f64"] + STEPPED["loss/vae_f64"] + STEPPED["loss/discriminator_f64"],
        rtol=1e-6)
    for term in ("alignment", "autoencoder_alignment", "reconstruction", "kl", "perceptual", "generator",
                 "discriminator"):
        assert_computes_the_oracle(np.asarray(repae_step_f64.aux.metrics[term]), STEPPED[f"loss/{term}_f64"],
                                   term, roundings=repae_step_f64.roundings)



@attending("xla")
def test_a_run_config_tunes_its_autoencoder_and_from_run_decodes_with_the_tuned_one(tmp_path):
    """REPA-E through `DiffusionRunConfig` on the committed tiny DINOv2 and
    SD VAE: a saved run's task restores the tuned autoencoder and its
    running statistics, and samples exactly as the trained objective's own
    task does."""
    from diffusion_stubs import batch_for
    from diffusion_support import images_of, saved_after_one_step

    from dew.config import ObjectiveConfig, SourceOptions, TrainerConfig
    from dew.config.diffusion import DEFAULT_MODEL_CONFIG, DiffusionRunConfig
    from dew.inputs import TextCondition
    from dew.interop.autoencoders.pretrained import PretrainedAutoencoder
    from dew.registry import ModelConfig

    for name in ("tiny_diffusers", "rae"):
        extract_fixture(FIXTURES / f"{name}.tar.xz", tmp_path / name)
    config = DiffusionRunConfig(
        model=ModelConfig(functools.partial(SimpleDiT, patch_size=1, emb_features=16,
                                            num_layers=2, num_heads=2, mlp_ratio=1, dtype="float32")),
        data=images_of("tfds://oxford_flowers102", 32), preset=presets.Flow(), val_metrics=(),
        trainer=TrainerConfig(checkpoint_dir=str(tmp_path)),
        text=TextCondition(encoder="char_table", checkpoint="char_table"),
        autoencoder=PretrainedAutoencoder(modelname=str(tmp_path / "tiny_diffusers/sd/vae"), dtype="float32"),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective,
                                                    alignment=Alignment(
                                                        "dit_block_0",
                                                        source=str(tmp_path / "rae/dinov2_plain"), width=8,
                                   resolution=112), end_to_end=EndToEnd(
                                       perceptual_weight=0.0, discriminator_width=8), solver=Euler(),
                                       guidance=None, steps=2, ema_decay=None)))
    run = tmp_path / "run"
    task, state, _ = saved_after_one_step(config, lambda task: batch_for(task, 32), run, 1e-2)

    # The saved tree carries the encoder's weights, so restoring reads its
    # checkpoint's config and nothing else.
    for weights in (tmp_path / "rae/dinov2_plain").glob("*.safetensors"):
        weights.unlink()
    restored = TextToImage.from_run(str(run))
    assert DISCRIMINATOR not in restored.variables["params"]
    restored_tuned = restored.variables["autoencoder"]
    for got, want in zip(jax.tree.leaves(restored_tuned[TUNED_WEIGHTS]),
                         jax.tree.leaves(state.variables["params"][AUTOENCODER]), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    for got, want in zip(jax.tree.leaves(restored_tuned[LATENT_STATS]),
                         jax.tree.leaves(state.variables[LATENT_STATS]), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    expected = task.pipeline(state, ema=False)(["a red bird"], key=9).host().images
    np.testing.assert_array_equal(restored(["a red bird"], key=9).host().images, expected)

    # A run that starts from the tuned run (`--pretrained <run>`) records its tuned autoencoder and holds
    # its weights and running statistics (ledger 2791): its own saved task decodes with them, the weights
    # stored as a storage override asks, the statistics as the run kept them.
    started = replace(config, pretrained=str(run), source=SourceOptions(step="latest"), text=None,
                      model=ModelConfig(functools.partial(Unet,
                                                          **dict(DEFAULT_MODEL_CONFIG))), autoencoder=None,
                      objective=ObjectiveConfig(
                          functools.partial(DiffusionObjective, solver=Euler(), guidance=None,
                                            steps=2, ema_decay=None)))
    saved_after_one_step(started, lambda task: batch_for(task, 32), tmp_path / "started", 1e-2)
    again = TextToImage.from_run(str(tmp_path / "started"))
    assert isinstance(again.autoencoder, TunedAutoEncoder)
    for got, want in zip(jax.tree.leaves(again.variables["autoencoder"]), jax.tree.leaves(restored_tuned),
                         strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    stored = TextToImage.from_run(str(tmp_path / "started"), param_dtype="bfloat16").variables["autoencoder"]
    assert {leaf.dtype for leaf in jax.tree.leaves(stored[TUNED_WEIGHTS])} == {jnp.dtype(jnp.bfloat16)}
    assert {leaf.dtype for leaf in jax.tree.leaves(stored[LATENT_STATS])} == {jnp.dtype(jnp.float32)}


"""Every built-in autoencoder, one per registration (the sources `pretrained.REGISTRATIONS` loads)."""



