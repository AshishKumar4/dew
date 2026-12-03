"""Each family's one layout (`dew.interop.layouts`): its tensor names and its config read and written by the
same declaration, and a model its family's layout holds written from its own fields and read back as
itself (`source_layout`)."""

import json
from pathlib import Path

import pytest

from dew.interop import PretrainedDecoder, hf_decoders
from dew.interop.codecs import SIDECARS
from dew.interop.decoder_parts import ExportRefused
from dew.interop.layouts import source_layout
from dew.interop.safetensors_io import header_specs

FIXTURES = Path(__file__).parent / "fixtures" / "hf"


def releases() -> list[str]:
    """The decoder releases among the fixtures, a registered family's config at their top and weights."""
    found = []
    for directory in sorted(FIXTURES.iterdir()):
        config = directory / "config.json"
        if not config.is_file() or not any(directory.glob("*.safetensors")):
            continue
        record = json.loads(config.read_text())
        if record.get("model_type") in hf_decoders.families() and "text_config" not in record:
            found.append(directory.name)
    return found


@pytest.mark.parametrize("name", releases())
def test_every_tensor_a_family_reads_it_writes_back_under_a_name_it_reads_into_the_same_leaf(name):
    """Each tensor of a release (each part of a packed one, `Packed`) its family reads into a leaf is written
    from that leaf under a name its routes read back into it: a release's own spelling, or the one its
    family writes where it reads two (DeepSeek V4's beside transformers', a bare model's beside its LM's)."""
    config = json.loads((FIXTURES / name / "config.json").read_text())
    names = [tensor for weights in sorted((FIXTURES / name).glob("*.safetensors"))
             for tensor in header_specs(weights)]
    assert names
    if config["model_type"] in ("diffusion_gemma", "diffusion_gemma_text"):
        # DiffusionGemma's denoiser holds its text decoder under its encoder and decoder, read by the text
        # family's names as its loader takes them (`hf_decoders._denoiser_sources`).
        from dew.interop.diffusion_gemma import text_config
        from dew.interop.sources import load_shards

        whole = config["model_type"] == "diffusion_gemma"
        config = text_config(config) if whole else config
        names = list(hf_decoders._denoiser_sources(names, load_shards(FIXTURES / name).__getitem__,
                                                   text_only=not whole)[0])
    family = hf_decoders.families()[config["model_type"]]
    record = hf_decoders.translate_config(config)
    for named in names:
        # A codec's sidecar (a weight's scales, its packed codes) is its weight's (`codecs.SIDECARS`).
        sidecar = next((suffix for suffix in SIDECARS if named.endswith(suffix)), None)
        stored = named if sidecar is None else named[:-len(sidecar)] + ".weight"
        packing = family.packing(stored)
        for part in ([stored] if packing is None
                     else [stored.removesuffix(packing.name) + piece for piece in packing.parts]):
            found = family.routes.read(part, record)
            assert found is not None, part
            if found.path is None:
                continue
            written = family.routes.write(found.path, record)
            assert written is not None, (part, found.path)
            again = family.routes.read(written, record)
            assert again is not None and again.path == found.path, (part, written)


def test_a_model_its_layout_cannot_hold_is_unwritable_with_its_reason():
    """A model no family's layout holds is `Unwritable`, falsy and naming why, before any file is written:
    a decoder with cross-attention, one whose family's config cannot state its computation (GPT-J's
    layout under a gated MLP, `hf_ungated`), and a model of no decoder class. A bundle of it is refused
    at once (`PretrainedDecoder.from_model` writes the layout `source_layout` answers), never built to be
    refused at its save."""
    from flax import linen as nn

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.cross_attention import CrossAttention

    decoder = CausalTransformer(vocab_size=32, emb_features=16, num_layers=2, num_heads=2, num_kv_heads=2,
                                head_dim=8, mlp_features=32, max_seq_len=16)
    assert source_layout(decoder)
    gated_gptj = decoder.clone(parallel_residual=True, shared_parallel_norm=True, head_bias=True,
                               attention_bias=False, mlp="swiglu")
    for model in (decoder.clone(cross_attention=CrossAttention((1,), 4)), gated_gptj, nn.Dense(4)):
        layout = source_layout(model)
        assert not layout and layout.reason
        with pytest.raises(ExportRefused):
            PretrainedDecoder.from_model(model, {})
