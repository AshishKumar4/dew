"""Audio conditioning: a transformers audio model, lowered by torchax, as the
context a diffusion model reads.

The towers are random, tiny and written here with `save_pretrained`, beside
their feature extractors, so nothing downloads: a wav2vec2 that reads
`input_values` and a Whisper that reads `input_features`. The clips the run
trains on are muxed here by the ffmpeg the `av` extra bundles.
"""

import functools
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch
from learning_gate import assert_learns
from model_support import attending

from dew.config import ObjectiveConfig
from dew.config.diffusion import DiffusionRunConfig
from dew.data import Loading, presets
from dew.data.compile import fitted
from dew.data.dataset import DataPartition
from dew.data.images import CAPTIONS
from dew.data.sources.files import Files
from dew.inputs import AudioCondition, HFAudio
from dew.nn.backbones.video_dit import VideoDiT
from dew.objectives.base import Step
from dew.objectives.diffusion.objective import DiffusionObjective
from dew.registry import ModelConfig
from dew.sampling import CFG
from dew.training import Trainer

# CI runs this file in tasks of its own: torchax renames torch's privateuse1 backend process-wide.
pytestmark = pytest.mark.torchax


RATE = 16000


@pytest.fixture(scope="module")
def towers(tmp_path_factory):
    """Directories of a tiny wav2vec2 and a tiny Whisper, with extractors."""
    from transformers import (
        Wav2Vec2Config,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2Model,
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperModel,
    )

    root = tmp_path_factory.mktemp("audio_towers")
    torch.manual_seed(0)
    wav2vec2 = Wav2Vec2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                              intermediate_size=32, conv_dim=(8, 8), conv_stride=(5, 4),
                              conv_kernel=(10, 4), num_conv_pos_embeddings=8,
                              num_conv_pos_embedding_groups=2)
    Wav2Vec2Model(wav2vec2).save_pretrained(root / "wav2vec2")
    Wav2Vec2FeatureExtractor(sampling_rate=RATE).save_pretrained(root / "wav2vec2")
    whisper = WhisperConfig(d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                            decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
                            num_mel_bins=8, vocab_size=64, max_target_positions=16,
                            pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
    WhisperModel(whisper).save_pretrained(root / "whisper")
    WhisperFeatureExtractor(feature_size=8).save_pretrained(root / "whisper")
    return root


def _tone(hertz, seconds):
    return (0.5 * np.sin(2 * np.pi * hertz * np.arange(int(seconds * RATE)) / RATE)).astype(np.float32)


@pytest.mark.parametrize("held", ["preprocessor_config.json", "processor_config.json"])
def test_an_audio_towers_identity_holds_the_extractor_files_it_reads(towers, tmp_path, held):
    """The tower's identity (`dependencies`, which keys the audio a run's data plan encodes) holds the
    hashes of the configuration and feature-extractor files it read, the extractor's settings in their
    own file or nested in a processor's, which transformers reads first: a checkpoint whose extractor no
    longer normalizes encodes the same clip to other features, and its identity moves with them (row
    1871)."""
    import json
    import shutil

    directory = tmp_path / "wav2vec2"
    shutil.copytree(towers / "wav2vec2", directory)
    settings = json.loads((directory / "preprocessor_config.json").read_text())
    assert settings["do_normalize"]

    def holding(stated):
        (directory / held).write_text(json.dumps(stated if held == "preprocessor_config.json"
                                                 else {"feature_extractor": stated}))

    def loaded():
        from dew._records import scoped
        from dew.config.trainer import SOURCE_SHAPES

        encoder = HFAudio.from_pretrained(str(directory), seconds=0.25)
        with scoped(SOURCE_SHAPES, value=True), jax.transfer_guard_host_to_device("disallow_explicit"):
            planned = HFAudio.from_pretrained(str(directory), seconds=0.25)
        assert planned.params == jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), encoder.params)
        return encoder.tokenize([_tone(330, 0.25)])["input_values"], encoder.dependencies()

    holding(settings)
    features, recorded = loaded()
    holding({**settings, "do_normalize": False})
    moved_features, moved = loaded()
    assert not np.array_equal(features, moved_features)
    assert moved != recorded


def test_an_audio_towers_identity_holds_the_versioned_configuration_its_configuration_names(towers, tmp_path):
    """A checkpoint whose configuration names versioned files (`configuration_files`), of which
    transformers reads the newest it supports, holds that file's hash in the tower's identity: a setting
    moved there, the configuration the tower reads moves, and its identity with it (row 1871)."""
    import json
    import shutil

    from transformers import AutoConfig

    directory = tmp_path / "wav2vec2"
    shutil.copytree(towers / "wav2vec2", directory)
    stated = json.loads((directory / "config.json").read_text())
    named = {**stated, "configuration_files": ["config.4.0.0.json"]}
    (directory / "config.json").write_text(json.dumps(named))

    def versioned(epsilon):
        (directory / "config.4.0.0.json").write_text(json.dumps({**stated, "layer_norm_eps": epsilon}))
        return HFAudio.from_pretrained(str(directory), seconds=0.25).dependencies()

    recorded = versioned(1e-5)
    moved = versioned(1e-3)
    assert AutoConfig.from_pretrained(directory).layer_norm_eps == 1e-3
    assert moved != recorded


def _clip(path, hertz, frames=20, side=16):
    """A lossless clip of flat frames whose brightness and audio pitch follow
    `hertz`. AVI, where ffmpeg's seek into the PCM track is sample-exact; in
    Matroska a window can start a packet late and come back short."""
    from moviepy.config import FFMPEG_BINARY

    pixels = np.full((frames, side, side, 3), hertz // 4 % 256, np.uint8)
    path.with_suffix(".rgb").write_bytes(pixels.tobytes())
    path.with_suffix(".pcm").write_bytes((_tone(hertz, frames / 25) * 32767).astype(np.int16).tobytes())
    subprocess.run([FFMPEG_BINARY, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{side}x{side}", "-r", "25",
                    "-i", str(path.with_suffix(".rgb")),
                    "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-i", str(path.with_suffix(".pcm")),
                    "-c:v", "ffv1", "-c:a", "pcm_s16le", str(path)], check=True)


@attending("reference")
def test_an_audio_conditioned_video_run_learns_and_samples_from_audio(towers, tmp_path):
    """A run config selects the audio condition over a video dataset's clips:
    the clips' audio reaches the model through the dataset's own `audio`
    field, training on it lowers the loss, and sampling follows the audio
    it is handed.

    The loss is the denoising loss over drawn noise levels and noise, so it
    is scored before and after training on the same 64 draws, and the drop
    is held to a test rather than a share: training lowered the expected
    loss when the paired drops over the 64 draws, a unit each, clear the
    learning gate's threshold (Student's t with 63 degrees of freedom at one
    in a billion, 7.0). A run that learns nothing scores near 0; this one
    scored 15.9, on the pixel regime's sigmas a pixel run draws."""
    for hertz in range(220, 1100, 110):
        _clip(tmp_path / f"{hertz}.avi", hertz)
    # Two frames at 25 fps, their sound a frame wider on each side, at the rate wav2vec2 reads.
    data = Files(str(tmp_path), format="files").pipe(
        presets.video, 2 / 25, frames=2, fps=25, size=8, batch=8, extensions=(".avi",), sample_rate=16_000,
        context=1 / 25).read("memory").loading(Loading(workers=0))
    seconds = data.facts()["audio_seconds"]
    config = DiffusionRunConfig(
        model=ModelConfig(functools.partial(VideoDiT, patch_size=4, emb_features=32,
                                            num_layers=1, num_heads=2, dtype="float32")),
        data=data, text=None, audio=AudioCondition(checkpoint=str(towers / "wav2vec2")), val_metrics=(),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective, steps=4,
                                                    guidance=CFG(2.0), ema_decay=None)))
    objective = config.build()
    assert objective.inputs.conditions["textcontext"].encoder.seconds == seconds
    assert DiffusionRunConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()
    dataset, _ = fitted(data, None, objective=objective.data())
    batch = next(dataset.train(DataPartition()))
    # The clips' captions ride beside as host text, which no compiled step takes (`EncodeCaptions(keep=...)`).
    assert set(batch) == {"video", "audio", "audio_valid", CAPTIONS}
    assert set(batch["audio"]) == {"input_values"}

    keys = jax.random.split(jax.random.PRNGKey(7), 64)
    scored = jax.jit(lambda variables, key: objective.loss(
        variables, batch, Step(jnp.asarray(0), key, None))[0].total)

    def losses(variables):
        return np.asarray([float(scored(variables, key)) for key in keys])

    before = losses(objective.init(jax.random.PRNGKey(0)))
    state = Trainer(objective, optax.adam(3e-3), key=jax.random.PRNGKey(0)).fit(
        dataset, steps=40, log_every=100)
    drop = before - losses(state.variables)
    assert_learns(lambda draws: {"training lowers the loss": drop[draws]}, "audio-conditioned loss",
                  units=drop.size)

    pipe = objective.pipeline(state, ema=False)
    low, high = (pipe([{"audio": _tone(hertz, seconds)}], key=0).host().images
                 for hertz in (220, 880))
    assert low.shape == (1, 2, 8, 8, 3)
    assert np.abs(low - high).max() > 1e-3


