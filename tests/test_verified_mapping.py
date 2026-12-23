"""Tier 2 of loading: an unregistered model_type through a registered family's verified convention.

The offline cases write a tiny random checkpoint of a transformers class Dew
registers no family for and load it with `Pretrained.load`. CWM is the
Llama block with per-layer sliding windows and a llama3 rope ramp, so it
loads, and its logits match transformers at the tier-1 fixtures' 1e-4
(tests/test_hf_decoders.py).
Granite scales its embeddings, residuals, attention and logits by config
fields the convention does not read. SmolLM3 drops the rotary on every fourth
layer, which a probe shrunk to two layers would never reach.

The network cases load real repos pinned to a commit. No unregistered type in
the top-200 census computes the Llama convention, so each census repo below
is refused, for its own reason, before its weights download. The one real
repo that loads is a random-weight CWM (Meta's Code World Model is the Llama
block with per-layer sliding windows); its released 32B checkpoint passes the
same probe from its config, at 65 GB beyond what this suite downloads. Over
every registered family, `tools/hf_coverage.py` on the 400 most downloaded
text-generation repos (2026-10-05) finds one more type that loads:
GLM-4.7-Flash, as kimi_k2, which the offline GLM_FLASH case checks. Its
classes registered as a type of their own, their rotary called through code
tier 2 does not assemble from parts, verify as DeepSeek V3's convention too,
and the probe refuses each of two changes its eval logits over the first
positions would not show: a table that pads no row, and a rotary that takes
no ramp. Assembled from parts, which read the pad row off the table itself,
the table that pads no row verifies as it is.
Measured on CPU against transformers 5.16.1 in fp32, over two rows of 64
random ids:

                             max |Δlogits|   bound (twice the measured)
  Dew fp32                   2.09e-07        4.2e-07
  Dew bfloat16 compute and
  storage                    4.02e-03        8.1e-03

on logits of magnitude 0.59.
"""


import json

import pytest
from interop_support import tiny_config
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.glm4_moe_lite.configuration_glm4_moe_lite import Glm4MoeLiteConfig
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import (
    Glm4MoeLiteForCausalLM,
    Glm4MoeLiteRotaryEmbedding,
)

# CI runs this file in tasks of its own: torchax renames torch's privateuse1 backend process-wide.
pytestmark = pytest.mark.torchax


SEED_OSS = {"architectures": ["SeedOssForCausalLM"], "attention_bias": True, "attention_dropout": 0.1,
            "attention_out_bias": False, "bos_token_id": 0, "pad_token_id": 1, "eos_token_id": 2,
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 5120, "initializer_range": 0.02,
            "intermediate_size": 27648, "max_position_embeddings": 524288, "mlp_bias": False,
            "model_type": "seed_oss", "num_attention_heads": 80, "num_hidden_layers": 64,
            "num_key_value_heads": 8, "residual_dropout": 0.1, "rms_norm_eps": 1e-06,
            "rope_scaling": {"rope_type": "default"}, "rope_theta": 10000000.0,
            "tie_word_embeddings": False, "torch_dtype": "bfloat16", "transformers_version": "4.55.0",
            "use_cache": True, "vocab_size": 155136}
"""ByteDance-Seed/Seed-OSS-36B-Instruct's config.json."""


def test_a_deep_release_verifies_at_its_probes_cut_depth_as_at_its_own(tmp_path):
    """Seed-OSS-36B's release, 64 identical layers, probes as its first two (`verify.shallow`) at its
    probe's widths, and verifies as Qwen2's convention there as at full depth: the probe holds the
    candidate's float64 logits to the source's float64 twin's within the source's own float32 rounding
    (`verify.logits_mapped`), which a computation of the same function meets at any depth and width,
    where a fixed rounding per layer measured on narrow fixtures refused it at two layers. The load's
    route reads it so (`source_route`), before any weight downloads, and so refuses an extension over a
    layer or a head the release lacks: this directory holds no weights for a load to go on to."""
    from dew.interop import Pretrained
    from dew.interop.routes import VerifiedRoute, source_route
    from dew.nn.dex import DifferentialExtension

    route = source_route(SEED_OSS)
    assert isinstance(route, VerifiedRoute) and route.verified.family == "qwen2"
    (tmp_path / "config.json").write_text(json.dumps(SEED_OSS))
    for layer, head, refusal in ((63, 79, FileNotFoundError), (64, 0, ValueError), (0, 80, ValueError)):
        with pytest.raises(refusal):
            Pretrained.load(tmp_path, dex=DifferentialExtension(((layer, (head,)),)))


def _registered(kind: str, **fields) -> dict:
    """The `kind` of `FLASH_TYPES` registered as transformers registers a new model type (its config and
    causal LM through the auto classes, and GLM-4.7-Flash's checkpoint conversion, one tensor per expert,
    which transformers keys by model type), and its config at GLM_FLASH's sizes and `fields`."""
    from transformers.conversion_mapping import (
        get_checkpoint_conversion_mapping,
        register_checkpoint_conversion_mapping,
    )

    config_class, model_class = FLASH_TYPES[kind]
    AutoConfig.register(config_class.model_type, config_class, exist_ok=True)
    AutoModelForCausalLM.register(config_class, model_class, exist_ok=True)
    register_checkpoint_conversion_mapping(config_class.model_type,
                                           get_checkpoint_conversion_mapping("glm4_moe_lite"), overwrite=True)
    return tiny_config(config_class.model_type, **GLM_FLASH, **fields).to_dict()


def test_a_probe_keeps_the_depth_of_code_not_transformers_own():
    """GLM-4.7-Flash's classes subclassed under a type of their own keep their stated depth in the probe
    (`verify.shallow`), whose cut reads each layer's kind: code other than transformers' own may compute
    by its depth what no kind shows, as a rotary built by it or a hook on its later layers would."""
    from dew.interop import verify

    source = verify.ModelSource("registered_flash")
    shrunk = verify.shrink(_registered("flash", num_hidden_layers=6), source)
    assert verify.shallow(source, shrunk) == shrunk


class _ConventionRotary(Glm4MoeLiteRotaryEmbedding):
    """GLM-4.7-Flash's rotary, its forward a call of the known one's: the same rotation by code no known
    part's is, so tier 2 assembles no model holding it from parts and the probe's candidates are the
    conventions alone."""

    def forward(self, x, position_ids):
        cos, sin = super().forward(x, position_ids)
        return cos, sin


def _by_conventions(model: Glm4MoeLiteForCausalLM, config: Glm4MoeLiteConfig | None = None) -> None:
    """`model` turning its rotary (of `config`, its own by default) through `_ConventionRotary`."""
    model.model.rotary_emb = _ConventionRotary(model.config if config is None else config)


class _FlashConfig(Glm4MoeLiteConfig):
    model_type = "registered_flash"


class _Flash(Glm4MoeLiteForCausalLM):
    """GLM-4.7-Flash's own causal LM, under a type of its own."""
    config_class = _FlashConfig

    def __init__(self, config):
        super().__init__(config)
        _by_conventions(self)


FLASH_TYPES = {"flash": (_FlashConfig, _Flash)}
"""GLM-4.7-Flash's classes as a type Dew registers no family for, unchanged."""


GLM_FLASH = {"num_key_value_heads": 4, "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1,
             "moe_intermediate_size": 64, "kv_lora_rank": 16, "q_lora_rank": 32, "qk_nope_head_dim": 16,
             "qk_rope_head_dim": 8, "v_head_dim": 16, "first_k_dense_replace": 1, "n_group": 1,
             "topk_group": 1, "head_dim": None}
