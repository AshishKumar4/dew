"""What a Hub source resolves to before any family reads it.

Each case is a published repo's own files, committed as fixtures at a pinned
revision: its config.json, its index and, where the file selection is the
claim, its Hub listing (`source.json`). No weights are committed; the
recording stand-in for the Hub below serves the metadata the fixture holds
and an empty placeholder for any other file, and records every weight
transfer, which is what the selection tests hold onto.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import safetensors.numpy as safetensors_numpy
from interop_support import tiny_config

# Tier 3's admission traces its forward through torchax (`torchax_fallback.admitted`).
pytestmark = pytest.mark.torchax

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"

def fixture_config(name):
    return json.loads((FIXTURES / name / "config.json").read_text())


"""The commit of SFconvertbot's refs/pr/1 on state-spaces/mamba2-130m."""


def tier_two_config():
    """A tiny config of a model_type no registered family is named for that a registered family's
    convention computes (CWM, Llama's): the verifier checks it against transformers' own class."""
    return tiny_config("cwm", sliding_window=4).to_dict()


TIER_THREE = {
    # BERT configured as a decoder (`is_decoder`), each position reading the tokens before it.
    "bert-decoder": (lambda: tiny_config("bert", is_decoder=True).to_dict(), "admitted"),
    # A rotary whose tables transformers recomputes from each call's positions (dynamic NTK), its tables
    # computed in the trace (`functional_rotaries`).
    "cohere-dynamic-ntk": (lambda: tiny_config("cohere", rope_parameters={
        "rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0}).to_dict(), "admitted"),
    # Longcat Flash routes its top 12 of routed and identity experts; the probe shrinks all three under
    # the config's own keys (`moe_topk`), so its shrunken router routes within its experts.
    "longcat-flash": (lambda: tiny_config(
        "longcat_flash", n_routed_experts=16, zero_expert_num=8, moe_topk=12, num_key_value_heads=4,
        q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, head_dim=8, v_head_dim=8,
        expert_ffn_hidden_size=32, num_layers=1, num_hidden_layers=2).to_dict(), "admitted"),
    # Configured as an encoder, BERT reads the later tokens too.
    "bert-encoder": (lambda: tiny_config("bert", is_decoder=False).to_dict(), "refused"),
    # BioGPT's training forward draws its layer drop on the host, which a traced step would fix.
    "biogpt": (lambda: tiny_config("biogpt").to_dict(), "refused"),
    # Tier 3 reads float weights.
    "cohere-gptq": (lambda: {**tiny_config("cohere").to_dict(), "quantization_config": {
        "quant_method": "gptq", "bits": 4, "group_size": 64, "desc_act": False, "sym": True}}, "refused"),
    # A speculative drafter is no model on its own, whatever its type.
    "cohere-drafter": (lambda: {**tiny_config("cohere").to_dict(), "num_target_layers": 4}, "drafter"),
    # Of 8 positions the shrunken model does not run at the probe's length, and qualifies on its full
    # config (`torchax_fallback.qualified`, ledger 1595): a BERT decoder runs, causal by its program, and a
    # BERT encoder is refused, its attention reading later keys, not for a probe that could not run.
    "bert-decoder-8": (lambda: tiny_config("bert", is_decoder=True, max_position_embeddings=8).to_dict(),
                       "admitted"),
    "bert-encoder-8": (lambda: tiny_config("bert", is_decoder=False, max_position_embeddings=8).to_dict(),
                       "refused by its program"),
}
"""Tier 3's cases: each config, and whether its route is tier 3's (`TorchRoute`), refused, refused as a
drafter (`DrafterRefused`) or refused by its admission, not for a probe that could not run."""


@pytest.mark.parametrize("case", list(TIER_THREE))
def test_tier_three_admits_a_causal_lm_it_can_train_and_refuses_the_rest(case):
    """Tier 3 runs an unregistered type's forward only where it is a causal LM tier 3 can train, each
    refusal its own (`TIER_THREE`): BERT configured as a decoder (`is_decoder`) is one, each position
    reading the tokens before it, and configured as an encoder it reads the later tokens too and is
    refused; a speculative drafter is no model on its own (`DrafterRefused`), whatever its type; a rotary
    whose tables transformers recomputes from each call's positions (dynamic NTK) is admitted, its tables
    computed in the trace (`functional_rotaries`); BioGPT's training forward draws its layer drop on the
    host, which a traced step would fix; a quantized source is refused, tier 3 reading float weights; and
    one whose shrunken model does not run at the probe's length qualifies on its full config instead
    (`torchax_fallback.qualified`, ledger 1595): a BERT decoder of 8 positions runs, causal by its
    program, and a BERT encoder of 8 is refused, its attention reading later keys."""
    from dew.interop import decoder_parts, verify
    from dew.interop.routes import TorchRoute, source_route

    config, expected = TIER_THREE[case]
    if expected == "admitted":
        assert isinstance(source_route(config()), TorchRoute)
    elif expected == "drafter":
        with pytest.raises(decoder_parts.DrafterRefused):
            source_route(config())
    else:
        with pytest.raises(ValueError) as refused:
            source_route(config())
        if expected == "refused by its program":
            assert not isinstance(refused.value, verify.ProbeUnavailable)


def test_the_hub_census_routes_a_config_as_the_loader_does(tmp_path):
    """tools/hf_coverage.py classifies a census of configs by the loader's own route (`source_route`),
    with the real verifier: a storage format the codecs refuse is refused before transformers is
    asked about the type, as is one a codec's own reader refuses (GPTQ at three bits); a type
    transformers has no class for, asked only after those, is remote code; a registered family's
    config is tier 1; a type a registered convention computes, verified, is tier 2; an unregistered
    causal LM none computes is tier 3; and each configuration of a type is its own verdict, in either
    order (BERT as a decoder is tier 3, as an encoder refused; Cohere asking for an attention backend
    transformers has none of is refused), every route counted in the summary. One census holds every
    config in each order, so a verdict a configuration of a type left behind would reach the other's
    later row in one order or the other."""
    from tool_support import load

    census = load("hf_coverage")
    llama = fixture_config("llama-tiny")
    configs = {
        "storage": {"model_type": "a_custom_decoder", "quantization": {"bits": 4, "group_size": 64}},
        "gptq": {"model_type": "a_custom_decoder",
                 "quantization_config": {"quant_method": "gptq", "bits": 3}},
        "custom": {**llama, "model_type": "a_custom_decoder"},
        "llama": llama,
        "cwm": tier_two_config(),
        "cohere": tiny_config("cohere").to_dict(),
        "bert decoder": tiny_config("bert", is_decoder=True).to_dict(),
        "bert encoder": tiny_config("bert", is_decoder=False).to_dict(),
        "cohere, no backend": {**tiny_config("cohere").to_dict(), "attn_implementation": "no_such_backend"},
    }
    expected = {"storage": "refused", "gptq": "refused", "custom": "remote code", "llama": "tier 1",
                "cwm": "tier 2", "cohere": "tier 3", "bert decoder": "tier 3", "bert encoder": "refused",
                "cohere, no backend": "refused"}
    ordered = [*((name, "") for name in configs), *((name, " reversed") for name in reversed(configs))]
    rows = [{"id": name + order, "model_type": configs[name]["model_type"], "downloads": len(ordered) - index,
             "config": configs[name]} for index, (name, order) in enumerate(ordered)]
    (tmp_path / "census.json").write_text(json.dumps(rows))
    census.classify(tmp_path)
    coverage = json.loads((tmp_path / "coverage.json").read_text())
    assert {model["id"]: model["route"] for model in coverage["models"]} == {
        name + order: expected[name] for name, order in ordered}
    shares = coverage["summary"]["all types"]
    assert sum(entry["models"] for entry in shares.values()) == len(ordered)
    assert shares["tier 3"]["models"] == 4


HY_V3 = {"num_experts": 8, "num_experts_per_tok": 2, "num_shared_experts": 1, "moe_intermediate_size": 32}
"""A small HY-3's routing, its first layer dense and the rest routed."""


def test_a_gpt2_release_holding_its_legacy_buffers_loads_without_its_weights(tmp_path):
    """The original GPT-2 release stores each block's causal mask and mask sentinel, which a load checks
    and drops: without its weights the load holds their shapes alone, so it checks those, not values
    it was not given (a mask of fabricated zeros is no causal mask), and builds what a load with them
    builds (ledger 1918)."""
    import shutil

    import jax

    from dew.interop import Pretrained

    directory = tmp_path / "gpt2"
    shutil.copytree(Path(__file__).resolve().parent / "fixtures" / "hf" / "gpt2-tiny", directory)
    stored = safetensors_numpy.load_file(directory / "model.safetensors")
    positions = json.loads((directory / "config.json").read_text())["n_positions"]
    for block in range(2):
        stored[f"transformer.h.{block}.attn.bias"] = np.tril(np.ones((positions, positions), np.float32))[
            None, None]
        stored[f"transformer.h.{block}.attn.masked_bias"] = np.asarray(-1e4, np.float32)
    safetensors_numpy.save_file(stored, directory / "model.safetensors", metadata={"format": "pt"})
    shapes = Pretrained.load(directory, dtype="float32", weights=False)
    loaded = Pretrained.load(directory, dtype="float32")
    assert repr(shapes.model) == repr(loaded.model)
    assert jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), shapes.variables) == jax.tree.map(
        lambda leaf: (leaf.shape, leaf.dtype), loaded.variables)


def test_a_load_refuses_an_option_its_source_cannot_serve_before_it_reads_a_weight(tmp_path):
    """An option a source cannot serve, or another kind of source than the one asked for, is refused off the
    metadata (row 19457: a pipeline's weights were downloaded and placed first): each source here holds its
    metadata alone, so a load that goes on to its weights finds none, as one with nothing to refuse does."""
    import shutil

    from dew.interop import Pretrained, PretrainedDecoder, pretrained
    from dew.nn.dex import DifferentialExtension

    pipeline = tmp_path / "pipeline"
    pipeline.mkdir()
    (pipeline / "model_index.json").write_text(json.dumps({"_class_name": "FluxPipeline"}))
    decoder, wrapper, denoiser = (tmp_path / name for name in ("decoder", "wrapper", "denoiser"))
    for directory, fixture in ((decoder, "gpt2-tiny"), (wrapper, "gemma3-tiny-mm"),
                               (denoiser, "diffusion-gemma-workflow")):
        directory.mkdir()
        shutil.copy(Path(__file__).resolve().parent / "fixtures/hf" / fixture / "config.json", directory)
    for source in (pipeline, decoder, wrapper, denoiser):
        with pytest.raises(FileNotFoundError):
            Pretrained.load(source)
    dex, past, headless = (DifferentialExtension(((layer, (head,)),))
                           for layer, head in ((0, 0), (2, 0), (0, 64)))
    for source in (decoder, wrapper):
        with pytest.raises(FileNotFoundError):
            Pretrained.load(source, dex=dex)
    for kind, source, options, refusal in (
            (Pretrained, pipeline, {"packed_weights": True}, ValueError),
            (Pretrained, pipeline, {"modeling_overrides": {"attention": {"full_attention": "causal"}}},
             ValueError),
            (Pretrained, pipeline, {"dex": dex}, TypeError),
            (Pretrained, pipeline, {"max_seq_len": 32}, ValueError),
            (PretrainedDecoder, pipeline, {}, TypeError),
            (Pretrained, decoder, {"packed_weights": True}, ValueError),
            (Pretrained, decoder, {"dex": past}, ValueError),
            (Pretrained, wrapper, {"dex": past}, ValueError),
            (Pretrained, decoder, {"dex": headless}, ValueError),
            (Pretrained, wrapper, {"dex": headless}, ValueError),
            (Pretrained, decoder, {"text_only": True, "fallback": "torchax"}, ValueError),
            (pretrained.PretrainedPipeline, decoder, {}, TypeError),
            (pretrained.PretrainedMaskedDecoder, decoder, {}, TypeError),
            (Pretrained, denoiser, {"dex": dex}, TypeError),
            (PretrainedDecoder, denoiser, {}, TypeError)):
        with pytest.raises(refusal):
            kind.load(source, **options)


def test_a_probe_whose_source_builds_no_model_is_unavailable():
    """A type whose shrunken config builds no causal LM (CWM asking for an attention backend this host
    does not install) is `ProbeUnavailable`, wherever the probe first builds it, its depth's cut
    (`verify.shallow`) included."""
    from dew.interop import verify

    config = {**tiny_config("cwm", sliding_window=4).to_dict(), "attn_implementation": "flash_attention_2"}
    with pytest.raises(verify.ProbeUnavailable):
        verify.verify_mapping(config)


@pytest.mark.parametrize(("model_type", "fields", "depth"), [
    ("hy_v3", {**HY_V3, "num_hidden_layers": 80}, 2),
    ("smollm3", {"num_hidden_layers": 36}, 4),
    ("smollm3", {"num_hidden_layers": 36, "no_rope_layers": [1, 1, 1, 0] * 9}, 4),
    ("smollm3", {"num_hidden_layers": 12, "no_rope_layers": [1] * 11 + [0]}, 12),
    ("falcon_h1", {"num_hidden_layers": 32}, 2),
])
def test_the_probe_runs_the_first_layers_that_hold_every_kind_its_depth_builds(model_type, fields, depth):
    """The probe runs a stated depth's fewest first layers that hold every kind of layer it builds
    (`verify.shallow`), each stated per-layer list cut alike, and the stated depth where the last layer is
    a kind of its own: HY-3's 80 layers as its dense first and a routed second, SmolLM3's 36 as its
    first four, the fourth without positions, whether its config states the per-layer list or its class
    derives it; Falcon-H1's 32 like layers as two, the two entries of a list of its that is no layer's
    (`mlp_multipliers`) no layer's kind at two layers either (ledger 3776)."""
    from dew.interop import verify

    source = verify.ModelSource(model_type)
    config = tiny_config(model_type, **fields).to_dict()
    shrunk = verify.shrink(config, source)
    cut = verify.shallow(source, shrunk)
    assert cut["num_hidden_layers"] == depth
    stated = fields.get("no_rope_layers")
    assert stated is None or cut["no_rope_layers"] == stated[:depth]
    built = source.configured(cut)
    assert built.num_hidden_layers == depth
    if model_type == "smollm3":
        assert built.no_rope_layers[depth - 1] == 0 and all(built.no_rope_layers[:depth - 1])
    elif model_type == "hy_v3":
        assert built.mlp_layer_types == ["dense", "sparse"]


@pytest.mark.parametrize(("model_type", "fields"), [
    # GraniteMoeHybrid's Mamba heads tile its expanded width, which its config validates (ledger 3066).
    ("granitemoehybrid", {"mamba_n_heads": 128, "mamba_d_head": 32, "mamba_expand": 2, "mamba_n_groups": 1,
                          "mamba_d_state": 256, "hidden_size": 2048, "num_attention_heads": 16,
                          "num_key_value_heads": 4, "head_dim": None,
                          "layer_types": ["mamba", "attention"], "num_hidden_layers": 2}),
    # Falcon-H1 states its Mamba width apart from its hidden size (mamba_d_ssm), shrunk with it.
    ("falcon_h1", {"mamba_d_ssm": 1024, "mamba_n_heads": 128, "mamba_d_head": 8, "mamba_expand": 2,
                   "mamba_n_groups": 1, "mamba_d_state": 16, "hidden_size": 512, "num_attention_heads": 8,
                   "num_key_value_heads": 2, "head_dim": None, "num_hidden_layers": 2}),
    # A Phi-3 LongRoPE record states its partial rotary share itself, its factors one per rotated pair.
    ("phi3", {"hidden_size": 3072, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": None,
              "max_position_embeddings": 131072, "original_max_position_embeddings": 4096,
              "rope_parameters": {"rope_type": "longrope", "partial_rotary_factor": 0.75,
                                  "rope_theta": 10000.0, "short_factor": [1.0] * 48,
                                  "long_factor": [1.0 + index / 48 for index in range(48)],
                                  "original_max_position_embeddings": 4096}}),
    # PhiMoE's LongRoPE states one factor per rotated pair of its 128-wide heads (ledger 3067).
    ("phimoe", {"hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": None,
                "num_local_experts": 4, "num_experts_per_tok": 2, "max_position_embeddings": 131072,
                "original_max_position_embeddings": 4096,
                "rope_scaling": {"type": "longrope", "long_factor": [1.0 + index / 64 for index in range(64)],
                                 "short_factor": [1.0] * 64, "long_mscale": 1.243, "short_mscale": 1.243,
                                 "original_max_position_embeddings": 4096}}),
    # CodeGen splits its fused qkv by four groups of heads (transformers' mp_num, ledger 3068).
    ("codegen", {"n_embd": 1024, "n_head": 16, "n_layer": 2, "rotary_dim": 32, "hidden_size": None,
                 "num_attention_heads": None, "num_hidden_layers": None, "num_key_value_heads": None,
                 "head_dim": None}),
])
def test_the_probe_shrinks_the_sizes_a_type_couples(model_type, fields):
    """A released config whose sizes its class couples shrinks to a model transformers builds and runs,
    so the type is probed, its verdict a mapping or a model none computes, not `ProbeUnavailable`:
    GraniteMoeHybrid's Mamba heads and their width with its hidden size, PhiMoE's per-pair LongRoPE
    factors with its heads' width, CodeGen's heads in its four qkv groups."""
    from dew.interop import verify

    verdict = verify.verify_mapping(tiny_config(model_type, **fields).to_dict())
    assert isinstance(verdict, verify.VerifiedMapping | verify.Unmapped)
