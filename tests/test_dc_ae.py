"""Native DC-AE against the actual `AutoencoderDC`.

`tools/diffusers_dc_ae_reference.py` builds three tiny instances - `conv` with
SANA 1.1's controls (strided convolutions, interpolation, multiscale attention),
`shuffle` with the `in-1.0` family's (pixel shuffles, resampling input and
output blocks, batch norms, ReLU), and `plain`, `conv` without its channel
shortcuts and with a SiLU before the decoder's last convolution -
saves them with `save_pretrained`, and records in float32 the latent of a
rectangular batch, the decode of a fixed latent, their vector-Jacobian
products against fixed probes for the input and every parameter, and the
encode and decode of a batch small enough for the quadratic attention path.

Arrays are recorded channel-first; the tests move channels last. Parameter
gradients are written back into the source layout through the same
`WeightLayout`s an export uses. Each walk's float64 run and its gradients are
held to the source's recorded float64 truths over drawn operands and probes
(`dc_ae_<variant>_seeds.npz`, the tool's `seeds`), with no float32 parity
claimed: no count of draws resolves the walks' float32 errors (row 705).
"""

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from autoencoder_walks import dc_ae_call, trained
from interop_support import assert_walk_truths_as_recorded, channels_last, extract_fixture, fixture_arrays
from model_support import attending

from dew.interop.autoencoders.dc_ae import load_dc_ae
from dew.nn.backbones.dit import SimpleDiT
from dew.objectives.diffusion.objective import DiffusionObjective

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("conv", "shuffle", "plain")


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/dc_ae.tar.xz", tmp_path_factory.mktemp("dc-ae"))


@pytest.fixture(scope="module", params=VARIANTS)
def variant(request, source):
    directory = source / request.param
    return directory, load_dc_ae(directory), fixture_arrays(directory / "reference.npz")


@attending("reference")
@pytest.mark.parametrize("walk", ["encode", "decode", "small encode", "small decode"])
def test_every_walk_and_gradient_computes_the_sources_function(variant, walk):
    """Each variant's encode of an image and decode of a latent, and against drawn probes the gradients of
    their probed sum in the operand and in every parameter (its batch norms' running statistics, buffers
    in the source, take none), each written back into its source tensor's layout as an export writes it:
    Dew's float64 walk `AutoencoderDC`'s float64 truth per leaf on each recorded draw (the truths
    recording of tools/diffusers_dc_ae_reference.py `seeds`): a rectangular batch's, and at 8x16 pixels a
    small one's, whose deepest level holds 2x4 = attention_head_dim positions, where the source switches to
    quadratic attention. No count of draws resolves the walks' float32 errors (their ReLU attention's tiny
    normalizers, row 705), so each holds its function."""
    directory, (autoencoder, params, layouts, _), _ = variant
    name, model = directory.name, autoencoder.model
    assert_walk_truths_as_recorded(ROOT / f"tests/fixtures/dc_ae_{name}_seeds.npz", f"{name} {walk}",
                                   dc_ae_call(model.clone(dtype=jnp.float64), walk), params, trained(layouts))


def test_the_autoencoder_scales_as_the_pipeline_does(variant):
    """SANA's pipeline trains on `z * scaling_factor` and decodes
    `z / scaling_factor`, each one float32 operation on the latent the walk returns, so the normalized
    latent is the raw one times the factor and the decoded image the walk's over the restored latent, bit
    for bit; a video is encoded frame by frame."""
    _, (autoencoder, params, _, config), reference = variant
    scale = np.float32(config["scaling_factor"])
    assert autoencoder.downscale_factor == 4 and autoencoder.latent_channels == 8
    image = channels_last(reference["image"])
    raw = np.asarray(autoencoder.encode_batch(params, image))
    normalized = np.asarray(autoencoder.encode(params, image))
    np.testing.assert_array_equal(normalized, raw * scale)
    # The encoder is deterministic: a key draws nothing.
    np.testing.assert_array_equal(np.asarray(autoencoder.encode(params, image, key=jax.random.key(0))),
                                  normalized)
    video = np.asarray(autoencoder.encode(params, image[None]))
    np.testing.assert_array_equal(video[0], normalized)
    decoded = np.asarray(autoencoder.decode(params, normalized))
    restored = normalized / scale
    np.testing.assert_array_equal(decoded, np.asarray(autoencoder.decode_batch(params, restored)))


@attending("reference")
def test_a_latent_run_trains_behind_the_dc_ae_and_leaves_it_frozen(source):
    """A diffusion run places the DC-AE's variables beside the model's and
    trains the model alone. Placement reads a leaf's axes from its module's
    name, and a DC-AE module named like another's declaration of fewer axes
    (a bare `proj_out`) left the run unable to place its variables."""
    import optax
    from diffusion_stubs import STUB_TEXT
    from diffusion_support import images_of

    from dew.config import ObjectiveConfig, TrainerConfig
    from dew.config.diffusion import DiffusionRunConfig
    from dew.data.dataset import Loader
    from dew.inputs import TextCondition
    from dew.interop.autoencoders.pretrained import PretrainedAutoencoder
    from dew.registry import ModelConfig
    from dew.sampling import Euler
    from dew.training import Trainer

    config = DiffusionRunConfig(
        model=ModelConfig(functools.partial(SimpleDiT, patch_size=1, emb_features=16,
                                            num_layers=1, num_heads=2, mlp_ratio=1, dtype="float32")),
        data=images_of("tfds://oxford_flowers102", 16, batch=8),
        trainer=TrainerConfig(steps=2),
        text=TextCondition(encoder=STUB_TEXT, checkpoint="stub-clip"),
        autoencoder=PretrainedAutoencoder(modelname=str(source / "conv"), dtype="float32"),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective, solver=Euler(),
                                                    steps=2)),
    )
    objective = config.build()
    images = (np.random.default_rng(0).random((8, 16, 16, 3)) * 255).astype(np.uint8)
    batch = {
        "image": images,
        "text": objective.inputs.conditions["textcontext"].encoder.tokenize(list("abcdefgh")),
    }
    trainer = Trainer(objective, optax.adam(1e-2), key=jax.random.PRNGKey(0))
    initial = trainer.initial_state()
    state = trainer.fit(
        Loader(train=lambda partition: iter(lambda: batch, None), val=None, records=None, batch=8),
        steps=2,
        log_every=100,
    )

    for before, after in zip(jax.tree.leaves(initial.variables["autoencoder"]),
                             jax.tree.leaves(state.variables["autoencoder"]), strict=True):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
    moved = [
        not np.array_equal(np.asarray(before), np.asarray(after))
        for before, after in zip(
            jax.tree.leaves(initial.variables["params"]),
            jax.tree.leaves(state.variables["params"]), strict=True
        )
    ]
    assert any(moved)
