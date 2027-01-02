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


def test_a_towers_written_config_reads_back_as_the_tower_and_one_without_its_size_is_refused():
    """Each media tower whose config Dew declares writes one its declaration reads back as the same tower, an
    unset width as the width it stands for; a config that omits a size its class requires is refused, never
    read at some release's."""
    from dew.interop.towers import TOWER_LAYOUTS
    from dew.nn.vision.qwen35 import Qwen35Vision

    for owner, layout in TOWER_LAYOUTS.items():
        if layout.config is not None:
            tower = layout.config.fields(owner, layout.config.write(owner())).value
            assert layout.config.write(tower) == layout.config.write(owner())
            assert layout.config.fields(owner, layout.config.write(tower)).value == tower
    config = TOWER_LAYOUTS[Qwen35Vision].config
    assert config is not None
    unsized = {key: value for key, value in config.write(Qwen35Vision()).items() if key != "depth"}
    with pytest.raises(ValueError):
        config.fields(Qwen35Vision, unsized)


def test_a_tower_reads_a_size_under_whichever_of_its_names_a_config_states():
    """MiMo's image channels from `in_chans` where `in_channels` is null (row 19453), its sinks off where
    `use_sink` is, and Llama 4's adapter width from either of its two keys (row 19454), two that disagree or
    none refused."""
    from dew.interop.towers import TOWER_LAYOUTS
    from dew.interop.towers.llama4 import translate_llama4_vision_config
    from dew.interop.towers.mimo import translate_mimo_vision_config
    from dew.nn.vision.llama4 import Llama4Vision
    from dew.nn.vision.mimo import MiMoVision

    def written(tower) -> dict:
        config = TOWER_LAYOUTS[type(tower)].config
        assert config is not None
        return dict(config.write(tower))

    mimo = written(MiMoVision(in_channels=5))
    for stated, read in (({"in_channels": None, "in_chans": 4}, 4), ({"in_channels": None}, 3), ({}, 5)):
        assert translate_mimo_vision_config({**mimo, **stated})["fields"]["in_channels"] == read
    assert translate_mimo_vision_config({**mimo, "use_sink": None})["fields"]["use_sink"] is False
    for wrong in ({"in_channels": False, "in_chans": 4}, {"use_sink": 1}):
        with pytest.raises(ValueError):
            translate_mimo_vision_config({**mimo, **wrong})

    llama4 = written(Llama4Vision(projector_output_dim=48))
    keys = ("projector_output_dim", "vision_output_dim")
    assert [llama4[key] for key in keys] == [48, 48]
    for left_out in keys:
        alone = {key: value for key, value in llama4.items() if key != left_out}
        assert translate_llama4_vision_config(alone)["fields"]["projector_output_dim"] == 48
    for refused in ({**llama4, "vision_output_dim": 64}, {k: v for k, v in llama4.items() if k not in keys}):
        with pytest.raises(ValueError):
            translate_llama4_vision_config(refused)


def test_a_towers_declared_config_reads_every_release_as_its_translation_does():
    """A wrapper's vision_config read by its tower's declared layout alone gives the fields its translation
    gives, whatever key or null a release states a field by (row 19456: MiMo's `in_chans`)."""
    import json
    from pathlib import Path

    from dew.interop.hf_decoders import translate_wrapper_config
    from dew.interop.towers import TOWER_LAYOUTS
    from dew.registry import towers

    read = set()
    for path in sorted((Path(__file__).parent / "fixtures/hf").glob("*/config.json")):
        stated = json.loads(path.read_text())
        # MiMo's tower alone, beside a text_config that states no decoder.
        if not isinstance(stated.get("vision_config"), dict) or path.parent.name == "mimo-vision-tiny":
            continue
        try:
            tower = translate_wrapper_config(stated)["tower"]
        except ValueError:  # DiffusionGemma, which is no wrapper, or one Dew reads the text of alone.
            continue
        if tower is None or (layout := TOWER_LAYOUTS[towers[tower["class"]]]).config is None:
            continue
        kind = towers[tower["class"]]
        fields = layout.config.fields(kind, stated["vision_config"])
        assert dict(fields) == dict(tower["fields"]), path.parent.name
        read.add(tower["class"])
    assert {"mimo", "llama4", "moonvit", "qwen3_5", "siglip"} <= read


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


def test_a_wrappers_untyped_section_reads_as_the_type_its_config_class_gives_it():
    """A wrapper's text or vision config that names no type reads as the type its config class gives it, and
    one of a wrapper transformers has no class of (LFM3-VL's) as its family's."""
    from dew.interop.hf_decoders import families, section_types, typed_part

    for wrapper, text in (("gemma3", "gemma3_text"), ("llama4", "llama4_text"), ("lfm3_vl", "lfm3"),
                          ("qwen3_5", "qwen3_5_text"), ("sensenova_loop", "sensenova_loop_text")):
        assert typed_part({"model_type": wrapper}, {"hidden_size": 8}, "text") == {
            "model_type": text, "hidden_size": 8} and text in families()
    assert typed_part({"model_type": "gemma3"}, {"model_type": "gemma2"}, "text") == {"model_type": "gemma2"}
    assert typed_part({"model_type": "gemma3"}, {}, "vision") == {"model_type": "siglip_vision_model"}
    assert section_types({"model_type": "other", "vision_config": {"model_type": "other_vision"}}, "gemma3"
                         ) == {"vision_config": "siglip_vision_model"}
