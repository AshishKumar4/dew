"""Each family's one layout (`dew.interop.layouts`): its tensor names and its config read and written by the
same declaration, and a model its family's layout holds written from its own fields and read back as
itself (`source_layout`)."""


import pytest
from model_support import Doubled, Shifted

from dew.interop import PretrainedDecoder
from dew.interop.decoder_parts import ExportRefused
from dew.interop.layouts import source_layout


def test_a_model_its_layout_cannot_hold_is_unwritable_with_its_reason():
    """A model no family's layout holds is `Unwritable`, falsy and naming why, before any file is written:
    a decoder with cross-attention, one whose family's config cannot state its computation (GPT-J's
    layout under a gated MLP, `hf_ungated`), a Qwen hybrid whose delta net takes several Householder
    updates a token, and a model of no decoder class. A bundle of it is refused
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
    import dataclasses
    import json
    from pathlib import Path

    from dew.interop.hf_decoders import translate_config
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
    from dew.registry import from_record

    config = json.loads((Path(__file__).parent / "fixtures/hf/qwen3-next-tiny/config.json").read_text())
    hybrid = from_record(CausalTransformer, translate_config(config))
    assert source_layout(hybrid)
    product = hybrid.clone(kinds={
        name: dataclasses.replace(kind, mixer=dataclasses.replace(kind.mixer, num_householder=2))
        if isinstance(kind.mixer, GatedDeltaNetMixer) else kind for name, kind in hybrid.kinds.items()})
    for model in (decoder.clone(cross_attention=CrossAttention((1,), 4)), gated_gptj, nn.Dense(4), product):
        layout = source_layout(model)
        assert not layout and layout.reason
        with pytest.raises(ExportRefused):
            PretrainedDecoder.from_model(model, {})


def test_a_decoder_subclass_is_unwritable_whether_or_not_it_declares_fields_of_its_own():
    """A subclass of the decoder computes as its own code does, which no family's config states: one that
    declares a field of its own (`Shifted`) and one that declares none (`Doubled`) are each `Unwritable`
    with its reason (`source_layout`), as a decision release's format reads its backbone
    (`format_unstated`, `Decide.unstated`'s), and a bundle of either is refused, never an error reading the
    subclass's fields off the class its config builds (row 15940); the decoder they extend writes."""
    from dew.decision.formats import format_unstated
    from dew.interop.layouts import Unwritable
    from dew.nn.backbones.causal_transformer import CausalTransformer

    fields = {"vocab_size": 32, "emb_features": 16, "num_layers": 2, "num_heads": 2, "num_kv_heads": 2,
              "head_dim": 8, "mlp_features": 32, "max_seq_len": 16}
    assert source_layout(CausalTransformer(**fields))
    for model in (Shifted(**fields, shift=1.0), Doubled(**fields)):
        layout = source_layout(model)
        assert not layout and layout.reason
        assert isinstance(format_unstated("joint", model), Unwritable)
        with pytest.raises(ExportRefused):
            PretrainedDecoder.from_model(model, {})


def test_a_config_a_component_writes_reads_back_as_the_component():
    """Each published transformer denoiser and each media tower whose config Dew declares writes one its own
    declaration reads back as the same value, and one that omits a size its class requires is refused, never
    read at some release's."""
    from dew.interop.diffusion import TRANSFORMERS
    from dew.interop.towers import TOWER_LAYOUTS
    from dew.nn.vision.qwen35 import Qwen35Vision

    declared = [(entry.model, entry.config) for entry in TRANSFORMERS.values()]
    declared += [(tower, layout.config) for tower, layout in TOWER_LAYOUTS.items()
                 if layout.config is not None]
    assert len(declared) > len(TRANSFORMERS)
    for owner, config in declared:
        assert config.fields(owner, config.write(owner())).value == owner()
    config = TOWER_LAYOUTS[Qwen35Vision].config
    assert config is not None
    unsized = {key: value for key, value in config.write(Qwen35Vision()).items() if key != "depth"}
    with pytest.raises(ValueError):
        config.fields(Qwen35Vision, unsized)
