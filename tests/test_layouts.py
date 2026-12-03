"""Each family's one layout (`dew.interop.layouts`): its tensor names and its config read and written by the
same declaration, and a model its family's layout holds written from its own fields and read back as
itself (`source_layout`)."""


import pytest

from dew.interop import PretrainedDecoder
from dew.interop.decoder_parts import ExportRefused
from dew.interop.layouts import source_layout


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
