"""MiMo's audio tokenizer and encoder as a release stores them: their tensors' names and their config's
fields (`dew.interop.towers.common`), for the model `dew.nn.mimo_audio` computes."""

import re
from collections.abc import Mapping

import numpy as np

from dew import _records
from dew.data.processors import LogMel
from dew.interop.decoder_parts import folder_name
from dew.interop.layouts import (
    NORMS,
    SCALE,
    WEIGHT,
    Route,
    Table,
    block_routes,
    config_fields,
    modules,
    same,
    unplaced,
)
from dew.interop.unread import Stored, held
from dew.interop.weights import Tree, checkpoint_dtype, insert, placed
from dew.nn.mimo_audio import MiMoAudio, MiMoAudioTokenizer
from dew.registry import Record

from .common import TowerLayout, attention_maps


def translate_mimo_audio_config(audio_config: Mapping[str, object],
                                tokenizer_config: Mapping[str, object]) -> Record:
    """A MiMo-V2 audio_config and its audio tokenizer's config into a MiMoAudio value's fields."""
    if str(tokenizer_config.get("ln_type", "LayerNorm")) != "LayerNorm":
        raise ValueError(f"ln_type {tokenizer_config.get('ln_type')!r} is not the tokenizer's layer norm")
    if str(tokenizer_config.get("activation_function", "gelu")) != "gelu":
        raise ValueError("the tokenizer's feed-forward is GELU")
    if _records.number(audio_config.get("partial_rotary_factor", 1.0), "partial_rotary_factor") != 1.0:
        raise ValueError("the audio encoder rotates every head dimension")
    encoder = _ENCODER_CONFIG.fields(MiMoAudio, audio_config)
    # The release writes the vocabularies as text: one size for every channel, or each one's, dashed.
    sizes = tuple(int(size) for size in str(audio_config.get("speech_vocab_size", 1280)).split("-"))
    encoder["speech_vocab_size"] = sizes if len(sizes) > 1 else sizes * encoder.value.audio_channels
    tokenizer = _TOKENIZER_CONFIG.fields(MiMoAudioTokenizer, tokenizer_config)
    stages = _records.integer(tokenizer_config.get("num_quantizers", 20), "num_quantizers")
    books = tokenizer_config.get("codebook_size", 1024)
    books = _records.integers(books if isinstance(books, (list, tuple)) else (books,), "codebook_size")
    tokenizer["codebook_size"] = (*books, *(books[-1],) * (stages - len(books)))[:stages]
    encoder["tokenizer"] = tokenizer
    return {"class": "mimo_audio", "fields": encoder}


_TOKENIZER_CONFIG = config_fields(
    MiMoAudioTokenizer, "n_mels", "sampling_rate", "nfft", "hop_length", "window_size", "d_model",
    "kernel_size", "stride_size", "avg_pooler", "encoder_layers", "encoder_attention_heads",
    "encoder_ffn_dim", fmin=0.0, fmax=None, encoder_causal=False, encoder_attn_window_size=(-1, -1),
    encoder_skip_layer_id=None, hybrid_attention=False, swa_per_block=2, rope_theta=10000.0)
"""The audio tokenizer's config's fields, but its codebooks', a size each."""

_ENCODER_CONFIG = config_fields(
    MiMoAudio, "audio_channels", "group_size", "input_local_dim", "input_local_layers",
    "input_local_attn_heads", "input_local_intermediate_size", "out_hidden_size", input_full_attention=True,
    rope_theta=640000.0, add_post_norm=True, projection_layers=2, audio_segment_size=6000)
"""A MiMo-V2 audio_config's fields, but its vocabularies', written as text."""


AUDIO_TOKENIZER = "audio_tokenizer"
"""The folder a MiMo-V2.6 release keeps its audio tokenizer in, its own config and weights, which the
release's code loads beside the model (`MiMoV2ForCausalLM.load_audio_tokenizer`); a bundle's names hold
its tensors under it (`dew.interop.decoder_parts.folder_name`)."""


_TOKENIZER_ENCODER = folder_name(AUDIO_TOKENIZER, "encoder.")
"""The tokenizer's encoder in a bundle's names: the half its MiMoAudioTokenizer holds."""


_LOCAL = "audio_encoder.input_local_transformer."


_ROUTES = Table(
    # The quantizer's running statistics beside its codebooks, which no code it gives reads.
    unplaced(re.escape(_TOKENIZER_ENCODER) + r"quantizer\..+\.(?:inited|cluster_size|embed_avg)"),
    Route(_TOKENIZER_ENCODER + "quantizer.vq.layers.{index}._codebook.embed",
          "params/quantizer/codebook_{index}"),
    modules({**same("conv1", "conv2"), "down_sample_layer.0": "down_sample_layer"}, _TOKENIZER_ENCODER,
            "tokenizer/"),
    modules(same("layer_norm", "down_sample_norm"), _TOKENIZER_ENCODER, "tokenizer/", tensors=NORMS),
    block_routes({**attention_maps(), "fc1": "mlp/up_proj", "fc2": "mlp/down_proj"},
                 {"self_attn_layer_norm": "input_layernorm", "final_layer_norm": "post_attention_layernorm"},
                 prefix=_TOKENIZER_ENCODER + "layers", block="tokenizer/layers"),
    Route("speech_embeddings.{index}.weight", "params/encoder/speech_embeddings_{index}/embedding"),
    modules({"projection": "projection", "projection.mlp.0": "projection_fc1",
             "projection.mlp.2": "projection_fc2"}, "audio_encoder.", "encoder/", tensors=WEIGHT),
    modules(same("norm"), _LOCAL, "encoder/", tensors=SCALE),
    block_routes({**attention_maps(output="o_proj"), **same("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")},
                 same("input_layernorm", "post_attention_layernorm"), prefix=_LOCAL + "layers",
                 block="encoder/layers", norm=SCALE))
"""A MiMo-V2.6 bundle's audio tower's tensor names, both ways: its encoder's (`audio_encoder.`,
`speech_embeddings.`) and the tokenizer folder's encoder's."""


def _read_mimo_audio(tensors: Mapping[str, Stored], path_of, param_dtype: str
                     ) -> tuple[Tree[Stored], tuple]:
    """The tower's variables and the layouts that write its tensors back (`placed`), each of the
    tokenizer's key maps, which carry no bias, beside a zero one."""
    variables, layouts = placed(tensors, path_of, param_dtype)
    for name, tensor in tensors.items():
        bias = name.removesuffix("weight") + "bias"
        path = path_of(name) if name.endswith("k_proj.weight") and bias not in tensors else None
        if path is not None:
            insert(variables, (*path[:-1], "bias"),
                   held(np.zeros(tensor.shape[0], checkpoint_dtype(held(tensor).dtype, param_dtype))), bias)
    return variables, layouts


MIMO_AUDIO = TowerLayout("", _ROUTES, read=_read_mimo_audio,
                        roots=("audio_encoder.", "speech_embeddings.", _TOKENIZER_ENCODER))


def tokenizer_mel(tokenizer: MiMoAudioTokenizer) -> LogMel:
    """The log mel frames `tokenizer`'s encoder reads, as the release computes them: torchaudio's
    MelSpectrogram at the tokenizer's rate, window and hop with magnitudes, floored at 1e-7
    (MiMo-Audio-Tokenizer's `mel_spectrogram`)."""
    return LogMel(tokenizer.sampling_rate, tokenizer.nfft, tokenizer.hop_length, tokenizer.window_size,
                  tokenizer.n_mels, tokenizer.fmin, tokenizer.fmax)


TOWERS = {MiMoAudio: MIMO_AUDIO}
"""Where each of these tower kinds' tensors sit in a media checkpoint (`dew.interop.towers.tower_layout`)."""
