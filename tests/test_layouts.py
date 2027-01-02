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


def test_a_config_that_omits_a_field_reads_as_its_class_completes_it():
    """A config with any one field left out reads as its transformers config class fills that field, and one
    stated under another name of its class's as that field, or is refused, never as another model: every
    family transformers has a class of, at the class's own sizes, at twice its width, and at twice its width
    and heads, where a default read as a share of them shows."""
    import json

    from huggingface_hub.errors import StrictDataclassError
    from transformers import CONFIG_MAPPING

    from dew.interop.decoder_parts import translate_family_config
    from dew.interop.hf_decoders import families

    def read(config, family):
        """The record `config` reads as, or why it is refused."""
        try:
            return dict(translate_family_config(config, family)[0])
        except (ValueError, KeyError, TypeError) as error:
            return repr(error)

    def completed(model_type, config):
        """`config` as its class completes it, or why it takes no such config."""
        fields = {key: value for key, value in config.items() if key != "model_type"}
        try:
            return json.loads(json.dumps(CONFIG_MAPPING[model_type](**fields).to_dict()))
        except (StrictDataclassError, ValueError) as error:
            return repr(error)

    unstated = {"deepseek_v2": {"num_experts_per_tok": 6}}
    compared, apart = set(), {}
    for model_type, family in families().items():
        if model_type not in CONFIG_MAPPING:
            continue
        default = CONFIG_MAPPING[model_type]()
        # A bundle (Kimi K2.5) states its decoder's sizes in its text config, a Mamba no heads.
        wide, heads = ({name: 2 * getattr(default, name)} if hasattr(default, name) else {}
                       for name in ("hidden_size", "num_attention_heads"))
        for sizes in ({}, wide, {**wide, **heads}):
            # DeepSeek-V2's class leaves the experts a token picks unstated, which its reader asks.
            whole = completed(model_type, {**sizes, **unstated.get(model_type, {})})
            if isinstance(whole, str) or isinstance(read(whole, family), str):
                continue
            compared.add(model_type)
            for omitted in {*whole} - {"model_type"}:
                rest = {key: value for key, value in whole.items() if key != omitted}
                filled, held = completed(model_type, rest), read(rest, family)
                if isinstance(held, str) or isinstance(filled, str):
                    continue
                if held == (meant := read(filled, family)):
                    continue
                apart[model_type, omitted] = meant if isinstance(meant, str) else {
                    key: (meant.get(key), held.get(key)) for key in {*meant, *held}
                    if meant.get(key) != held.get(key)}
            # A field stated under another of its class's names alone (`attribute_map`), at another value.
            for alias, name in CONFIG_MAPPING[model_type].attribute_map.items():
                if type(value := whole.get(name)) not in (int, float) or alias in whole:
                    continue
                rest = {key: held for key, held in whole.items() if key != name}
                meant, held = (read({**rest, key: 2 * value}, family) for key in (name, alias))
                if not isinstance(held, str) and held != meant:
                    apart[model_type, alias] = (name, meant if isinstance(meant, str) else {
                        key: (meant.get(key), held.get(key)) for key in {*meant, *held}
                        if meant.get(key) != held.get(key)})
    assert {"gemma", "gptj", "deepseek_v2", "deepseek_v3", "qwen3"} <= compared and not apart, "\n".join(
        f"{key}: {value!r:.300}" for key, value in apart.items())
