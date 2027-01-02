"""Tier 2 from parts (ledger 1607): an unregistered decoder whose every module is a registered family's
part by its code loads natively, each part read from the source's own modeling code.

Each source here is a repository of remote code, loaded only under `trust_remote_code=True`: a Llama
whose code renames every class and attribute (`renamed`), and a decoder built of Llama's attention,
Mixtral's routed experts and Gemma's (1 + w) norms (`mixed`). Each loads natively and its logits hold
check 1 against its own code run by transformers, from that code's float64 twin.
"""
import contextlib
import json
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from interop_support import (
    assert_pads_as,
    assert_restores,
    clearing_selections,
    token_draw,
    torch_logits,
    transformers_model,
)
from model_support import attending
from reference_error import as_given, assert_as_exact

from _dew_torch.precision import float64, float64_twin
from dew.interop import Pretrained
from dew.interop.verify import VerifiedMapping, scatter_weights, verify_mapping
from tools.remote_code import renamed_module

# CI runs this file in tasks of its own beside the other tier-2 files: tier 2's probe runs torch.
pytestmark = pytest.mark.torchax

TINY = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "intermediate_size": 96, "vocab_size": 256, "max_position_embeddings": 64,
        "tie_word_embeddings": False, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2}
"""Each source's sizes, which the probe shrinks no further."""

RENAMES = {"q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo", "gate_proj": "w1",
           "up_proj": "w3", "down_proj": "w2", "self_attn": "attention", "input_layernorm": "attention_norm",
           "post_attention_layernorm": "ffn_norm", "mlp": "feed_forward", "embed_tokens": "tok_embeddings"}
"""The renamed Llama's attribute names, by Llama's."""

MIXED = '''
from torch import nn
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaForCausalLM, LlamaModel
from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock

from .configuration_mixed import MixedConfig


class MixedDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.mlp = MixtralSparseMoeBlock(config)
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class MixedModel(LlamaModel):
    config_class = MixedConfig

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(MixedDecoderLayer(config, index)
                                    for index in range(config.num_hidden_layers))
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_init()


class MixedForCausalLM(LlamaForCausalLM):
    config_class = MixedConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = MixedModel(config)
        self.post_init()
'''
"""A decoder of Llama's attention, Mixtral's routed experts and Gemma's norms, as remote code."""

MIXED_CONFIG = '''
from transformers.models.llama.configuration_llama import LlamaConfig


class MixedConfig(LlamaConfig):
    model_type = "mixed_parts"
    num_local_experts: int = 4
    num_experts_per_tok: int = 2
    router_jitter_noise: float = 0.0
'''

LATENT = '''
from torch import nn
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Attention
from transformers.models.olmo2.modeling_olmo2 import Olmo2DecoderLayer, Olmo2ForCausalLM, Olmo2Model

from .configuration_latent import LatentConfig


class LatentDecoderLayer(Olmo2DecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.self_attn = DeepseekV3Attention(config, layer_idx)


class LatentModel(Olmo2Model):
    config_class = LatentConfig

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(LatentDecoderLayer(config, index)
                                    for index in range(config.num_hidden_layers))
        self.post_init()


class LatentForCausalLM(Olmo2ForCausalLM):
    config_class = LatentConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = LatentModel(config)
        self.post_init()
'''
"""A decoder of DeepSeek V3's latent attention, its latents normed by Llama's RMSNorm, inside OLMo 2's
output-normed layers of scale-first norms (ledger 3114), as remote code."""

LATENT_CONFIG = '''
from transformers.models.olmo2.configuration_olmo2 import Olmo2Config


class LatentConfig(Olmo2Config):
    model_type = "latent_olmo"
    q_lora_rank: int | None = 24
    kv_lora_rank: int = 16
    qk_nope_head_dim: int = 16
    qk_rope_head_dim: int = 8
    v_head_dim: int = 16
    rope_interleave: bool = True
'''

RENAMED_CONFIG = '''
from transformers.models.llama.configuration_llama import LlamaConfig


class RenamedConfig(LlamaConfig):
    model_type = "renamed_llama"
'''


def _renamed_llama() -> str:
    """transformers' Llama modeling as a repository's own module: every class and attribute renamed
    (`RENAMES`, the classes' `Llama` prefix to `Renamed`), its imports absolute, its code the same, and
    the table's attribute, which the base class finds by name, declared."""
    from transformers.models.llama import modeling_llama

    source = renamed_module(modeling_llama, ("Llama", "Renamed"), RENAMES,
                            ("from .configuration_llama import LlamaConfig",
                             "from .configuration_renamed import RenamedConfig"))
    return source.replace("class RenamedPreTrainedModel(PreTrainedModel):",
                          "class RenamedPreTrainedModel(PreTrainedModel):\n"
                          "    _input_embed_layer = \"tok_embeddings\"", 1)


MOE_RENAMES = {"experts": "moe_experts", "gate": "router", "embed_tokens": "tok_embeddings"}
"""The renamed Mixtral's attribute names, by Mixtral's: its experts module, whose fused tensors are
stored under it, its router and its table, which its head is tied to (`FIELDS`). The experts' own
tensors keep their names, which transformers' experts implementations read."""

RENAMED_MOE_CONFIG = '''
from transformers.models.mixtral.configuration_mixtral import MixtralConfig


class RenamedMoeConfig(MixtralConfig):
    model_type = "renamed_moe"
    num_local_experts: int = 4
'''


def _renamed_mixtral() -> str:
    """transformers' Mixtral modeling as a repository's own module, its classes and the attributes
    `MOE_RENAMES` names renamed, its head and table found by their new names."""
    from transformers.models.mixtral import modeling_mixtral

    source = renamed_module(modeling_mixtral, ("Mixtral", "Renamedmoe"), MOE_RENAMES,
                            ("from .configuration_mixtral import MixtralConfig",
                             "from .configuration_renamedmoe import RenamedMoeConfig as RenamedmoeConfig"))
    return source.replace("class RenamedmoePreTrainedModel(PreTrainedModel):",
                          "class RenamedmoePreTrainedModel(PreTrainedModel):\n"
                          "    _input_embed_layer = \"tok_embeddings\"", 1)


def _hybrid(family: str, prefix: str) -> tuple[str, str]:
    """A decoder of `family`'s (transformers' `qwen3_5` or `qwen3_next`) classes, its causal LM, model,
    layers, delta nets and gated attention, under a model type no family registers, as remote code and its
    configuration: Tier 2 reads its delta net layers beside its attention ones."""
    text = "Text" if family == "qwen3_5" else ""
    modeling = f'''
from transformers.models.{family}.modeling_{family} import {prefix}ForCausalLM

from .configuration_{family}_hybrid import HybridConfig


class HybridForCausalLM({prefix}ForCausalLM):
    config_class = HybridConfig
'''
    configuration = f'''
from transformers.models.{family}.configuration_{family} import {prefix}{text}Config


class HybridConfig({prefix}{text}Config):
    model_type = "{family}_hybrid"
'''
    return modeling, configuration


_DELTA_NETS = {"linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
               "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
               "layer_types": ["linear_attention", "full_attention"],
               "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                                   "partial_rotary_factor": 0.5}}
"""A hybrid Qwen source's delta nets and rotary beside `TINY`: two key heads serving four value heads, and
a rope over half of each attention head."""


SOURCES = {
    "renamed": ("renamed_llama", "renamed", _renamed_llama, RENAMED_CONFIG, "RenamedConfig",
                "RenamedForCausalLM"),
    "mixed": ("mixed_parts", "mixed", lambda: MIXED, MIXED_CONFIG, "MixedConfig", "MixedForCausalLM"),
    "renamed-moe": ("renamed_moe", "renamedmoe", _renamed_mixtral, RENAMED_MOE_CONFIG, "RenamedMoeConfig",
                    "RenamedmoeForCausalLM"),
    "latent": ("latent_olmo", "latent", lambda: LATENT, LATENT_CONFIG, "LatentConfig", "LatentForCausalLM"),
    **{f"{family.replace('_', '-')}-hybrid": (
        f"{family}_hybrid", f"{family}_hybrid",
        lambda family=family, prefix=prefix: _hybrid(family, prefix)[0], _hybrid(family, prefix)[1],
        "HybridConfig", "HybridForCausalLM")
       for family, prefix in (("qwen3_5", "Qwen3_5"), ("qwen3_next", "Qwen3Next"),
                              ("kimi_linear", "KimiLinear"))},
}
"""Each source: its model_type, its modules' stem (`modeling_<stem>.py` and `configuration_<stem>.py`), its
modeling code, its configuration code, and its config and causal LM classes."""

FIELDS = {"renamed-moe": {"tie_word_embeddings": True},
          "qwen3-5-hybrid": _DELTA_NETS,
          # Its delta layer's feed-forward routed (four experts, two a token, beside a sigmoid-gated shared
          # expert), its attention layer's dense (`mlp_only_layers`): both read (row 13143).
          "qwen3-next-hybrid": {**_DELTA_NETS, "mlp_only_layers": [1], "num_experts": 4,
                                "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                                "shared_expert_intermediate_size": 48},
          # A delta attention layer beside a latent one, both feed-forwards dense (`mlp_layer_types`), the
          # latent's keys a head each (its keys expand to every head, as DeepSeek's do).
          "kimi-linear-hybrid": {"linear_num_heads": 2, "linear_head_dim": 16, "linear_conv_kernel_dim": 4,
                                 "layer_types": ["linear_attention", "full_attention"],
                                 "mlp_layer_types": ["dense", "dense"], "q_lora_rank": None,
                                 "kv_lora_rank": 16, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
                                 "v_head_dim": 16, "num_key_value_heads": 4},
          # The rotary turns DeepSeek's rotated slice of each head (`qk_rope_head_dim`).
          "latent": {"head_dim": 8, "num_key_value_heads": 4}}
"""Each source's config fields beside `TINY`."""

SEEDS = {"renamed": 8, "mixed": 8, "renamed-moe": 8, "latent": 8, "qwen3-5-hybrid": 8,
         "qwen3-next-hybrid": 8, "kimi-linear-hybrid": 8}
"""Each source's declared check-1 seeds for its logits, sized by `seeds_for` on armada (DEW_CHECK1_QUALIFY:
the mixed source's at 8 where it declared 32)."""


def write_source(directory, name: str, edit=lambda code: code, source: tuple | None = None) -> None:
    """The source's repository at `directory`: its code (`edit` of its modeling code), its config naming
    its classes by `auto_map`, and its weights at the probe's scatter (`scatter_weights`), saved by its
    own class; `source` in `SOURCES`' form where it is none of theirs."""
    from transformers import AutoConfig, AutoModelForCausalLM

    model_type, stem, modeling, configuration, config_class, model_class = source or SOURCES[name]
    directory.mkdir()
    (directory / f"modeling_{stem}.py").write_text(edit(modeling()))
    (directory / f"configuration_{stem}.py").write_text(configuration)
    (directory / "config.json").write_text(json.dumps({
        **TINY, **FIELDS.get(name, {}), "model_type": model_type,
        "auto_map": {"AutoConfig": f"configuration_{stem}.{config_class}",
                     "AutoModelForCausalLM": f"modeling_{stem}.{model_class}"}}))
    config = AutoConfig.from_pretrained(directory, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, dtype=torch.float32)
    scatter_weights(model)
    model.save_pretrained(directory)
    # save_pretrained writes the module of the class the auto class built over the repository's own,
    # and the auto class builds the class registered for the config's: within one process, that is
    # an earlier repository's of the same folder name and configuration code, whose `edit` may differ.
    (directory / f"modeling_{stem}.py").write_text(edit(modeling()))


@pytest.fixture(scope="module")
@attending("reference")
def sources(tmp_path_factory):
    """Each source's repository written once (`write_source`) and loaded from it as a native decoder,
    shared by the tests reading it, which a group keyed by the source holds together (`shared_setup`)."""
    made = {}

    def source(name: str):
        if name not in made:
            directory = tmp_path_factory.mktemp("sources") / name
            write_source(directory, name)
            made[name] = directory, Pretrained.load(directory, dtype="float32",
                                                    trust_remote_code=True)
        return made[name]
    return source


def test_the_torchax_forward_refuses_a_class_of_another_repository_before_it_runs_any(tmp_path):
    """A source whose config names its model's class in another repository is refused before its own code
    runs, allowed as it is: the load pinned none of the other's. Its config's module ran first."""
    directory, ran = tmp_path / "renamed", tmp_path / "ran"
    write_source(directory, "renamed")
    config = json.loads((directory / "config.json").read_text())
    module, _ = config["auto_map"]["AutoConfig"].split(".")
    with open(directory / f"{module}.py", "a") as code:
        code.write(f"\n\nopen({str(ran)!r}, 'w').close()\n")
    model = "AutoModelForCausalLM"
    named = {**config["auto_map"], model: f"elsewhere/other--{config['auto_map'][model]}"}
    (directory / "config.json").write_text(json.dumps({**config, "auto_map": named}))
    with pytest.raises(ValueError):
        Pretrained.load(directory, dtype="float32", fallback="torchax", trust_remote_code=True)
    assert not ran.exists()


@attending("reference")
def test_the_torchax_forward_runs_a_sources_own_code_only_where_the_load_allows_it(tmp_path):
    """A causal LM whose classes are its repository's own, loaded through transformers' forward on purpose:
    with its code allowed it computes its own model's logits, by its shapes alone too, and without it the
    load is refused."""
    from transformers import AutoModelForCausalLM

    directory = tmp_path / "renamed"
    write_source(directory, "renamed")
    with pytest.raises(ValueError):
        Pretrained.load(directory, dtype="float32", fallback="torchax")
    shapes = Pretrained.load(directory, dtype="float32", fallback="torchax", trust_remote_code=True,
                             weights=False)
    loaded = Pretrained.load(directory, dtype="float32", fallback="torchax", trust_remote_code=True)
    assert jax.tree.map(jnp.shape, shapes.variables) == jax.tree.map(jnp.shape, loaded.variables)

    def built(dtype):
        return AutoModelForCausalLM.from_pretrained(directory, trust_remote_code=True, dtype=dtype,
                                                    attn_implementation="eager").eval()

    reference = built(torch.float32)
    wide = float64_twin(reference, lambda: built(torch.float64)).eval()
    forward = jax.jit(loaded.model.apply)
    assert_as_exact(as_given(lambda ids: np.asarray(forward(loaded.variables, ids), np.float64)),
                    torch_logits(reference), token_draw(0x1608, TINY["vocab_size"], (4, 24)),
                    "a remote source's torchax logits", seeds=SEEDS["renamed"],
                    truth_fn=torch_logits(wide, float64))


@attending("reference")
@pytest.mark.shared_setup("tier2_sources", by=r"[a-z0-9-]+")
@pytest.mark.parametrize("name", sorted(SOURCES))
def test_a_model_of_known_parts_loads_natively_from_its_own_code(sources, tmp_path, name):
    """The source verifies from parts (no registered family's whole convention computes it), loads as a
    native decoder, and its logits over drawn ids hold check 1 against its own code's; it reads its pad row
    off its source's own table, the nn.Embedding the code builds with padding_idx=config.pad_token_id
    (ledger 1593), its lookup's gradient that table's (`assert_pads_as`); and it saves under its source's
    config and tensor names (each tensor at its stored name, the experts fused as stored), which load from
    parts again to the same model and weights."""
    from transformers import AutoModelForCausalLM

    from dew.interop.safetensors_io import header_specs

    directory, loaded = sources(name)
    config = json.loads((directory / "config.json").read_text())
    verified = verify_mapping(config, remote=directory)
    assert isinstance(verified, VerifiedMapping) and verified.family == "parts"
    forward = jax.jit(loaded.model.apply)

    def built(dtype):
        return AutoModelForCausalLM.from_pretrained(directory, trust_remote_code=True, dtype=dtype,
                                                    attn_implementation="eager",
                                                    experts_implementation="eager").eval()

    reference = built(torch.float32)
    wide = float64_twin(reference, lambda: built(torch.float64)).eval()

    # A routed source's draws clear its routers' margin, so every run routes alike.
    draw = clearing_selections(loaded, token_draw(0x1607, TINY["vocab_size"], (4, 24)), name)
    assert_as_exact(as_given(lambda ids: np.asarray(forward(loaded.variables, ids), np.float64)),
                    torch_logits(reference), draw, f"{name} logits", seeds=SEEDS[name],
                    truth_fn=torch_logits(wide, float64))
    # The embedding table is its own whatever attention and experts the forward ran.
    assert reference.get_input_embeddings().padding_idx == TINY["pad_token_id"]
    assert_pads_as(loaded.model, loaded.variables, reference.get_input_embeddings(),
                   wide.get_input_embeddings(), TINY["pad_token_id"], name, seeds=8)
    # Neither reference is live past here, as neither was beside the export's own test.
    del reference, wide

    destination = tmp_path / "export"
    loaded.save(destination)
    assert header_specs(destination / "model.safetensors").keys() == header_specs(
        directory / "model.safetensors").keys()
    assert_restores(loaded.model, loaded.variables,
                    Pretrained.load(destination, dtype="float32", trust_remote_code=True))

    if name == "renamed-moe":
        # Quantizing an attention weight must not route the fused experts
        # as individual matrices before their family splits them.
        from safetensors.numpy import save_file

        from dew.interop.codecs import quantize_fp8_blocks
        from dew.interop.safetensors_io import read_weights

        tensors = read_weights(destination)
        projection = "model.layers.0.self_attn.q_proj.weight"
        codes, scales = quantize_fp8_blocks(tensors[projection], (1, 32), ue8m0=True)
        tensors.update({projection: codes, projection + "_scale_inv": scales})
        save_file(tensors, str(tmp_path / "quantized.safetensors"), metadata={"format": "pt"})
        (tmp_path / "quantized.safetensors").replace(destination / "model.safetensors")
        config["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3",
                                         "weight_block_size": [1, 32], "scale_fmt": "ue8m0"}
        (destination / "config.json").write_text(json.dumps(config))
        packed = Pretrained.load(destination, dtype="bfloat16", trust_remote_code=True, packed_weights=True)
        narrowed = Pretrained.load(destination, dtype="bfloat16", param_dtype="bfloat16",
                                   trust_remote_code=True)
        exported, rounded = packed.export(), narrowed.export()
        fused = [key for key in tensors if ".moe_experts." in key]
        assert fused
        for key in fused:
            np.testing.assert_array_equal(np.asarray(exported[key]), tensors[key], err_msg=key)
            np.testing.assert_array_equal(np.asarray(rounded[key]), tensors[key].astype("bfloat16"),
                                          err_msg=key)


_LOADED = """
import sys
from pathlib import Path
from dew.interop import Pretrained
for source, subfolder in zip(sys.argv[2::2], sys.argv[3::2], strict=True):
    try:
        Pretrained.load(source, subfolder=subfolder or None, dtype="float32", trust_remote_code=True)
    except ValueError:
        outcome = "refused"
    else:
        outcome = "loaded"
    print("load", outcome, len(list(Path(sys.argv[1]).glob("*/mapping.json"))))
"""
"""Loads of the sources `argv[2::2]` name, each at the folder its next argument selects, in turn,
running their own code: each one's outcome printed, `loaded` or `refused` (the verification's refusal, a
ValueError), beside how many verifications the directory `argv[1]` then records; any other failure fails
the process."""


def _offline_loads(root, *loads: tuple[object, str]) -> list[tuple[str, int]]:
    """Loads of each `(source, subfolder)` of `loads` in turn, in one process of their own, offline over the
    Hub cache at `root`/hub with Dew's cache at `root`/cache: each one's outcome, `loaded` or `refused`,
    and the verifications Dew's cache records after it (`_LOADED`)."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "HF_HUB_CACHE": str(root / "hub"), "HF_HUB_OFFLINE": "1",
           "XDG_CACHE_HOME": str(root / "cache"), "JAX_PLATFORMS": "cpu"}
    arguments = [str(each) for load in loads for each in load]
    counted = root / "cache" / "dew" / "verified"
    run = subprocess.run([sys.executable, "-c", _LOADED, str(counted), *arguments], capture_output=True,
                         text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    return [(outcome, int(count)) for kind, outcome, count in
            (line.split() for line in run.stdout.splitlines() if line.startswith("load "))]


def test_a_reused_twin_computes_bit_for_bit_what_a_fresh_one_does_whatever_ran_in_it_before():
    """Tier 2's float64 twin of a type transformers ships runs in the process every such probe shares
    (`dew._isolated.reused`, `verify._twin_reset`): two families' twins, built and run there in turn, the
    first, the second and the first again, give each the logits and every gradient their twin gives in a
    process of its own, bit for bit, so no state one probe leaves (torch's defaults, its generator, the
    twin) reaches the next; and two uses at once, the second's twin built and run while the first's waits
    built, each compute their own, as a use while another holds the process takes one of its own."""
    from interop_support import tiny_config
    from transformers import AutoModelForCausalLM

    from dew._isolated import Isolated, reused
    from dew.interop.verify import (
        _TWIN_READS,
        ModelSource,
        _registered,
        _shipped,
        _twin_built,
        _twin_gradients,
        _twin_logits,
        _twin_reset,
    )

    def built(process, model_type: str) -> np.ndarray:
        # The family's tiny release built as its twin in `process`; the ids its probe reads.
        config = tiny_config(model_type)
        model = AutoModelForCausalLM.from_config(config).float()
        scatter_weights(model)
        weights = {name: tensor.detach().numpy() for name, tensor in model.state_dict().items()}
        source = ModelSource.of(model_type, config.to_dict(), None, None)
        # A shipped type, built by transformers' own mapping, registering nothing (`_shipped`).
        assert _shipped(model_type, _registered(source, config))
        process.call(_twin_built, source, type(config), config.to_dict(), weights, None)
        return np.random.default_rng(0x7E1).integers(0, config.vocab_size, (2, 8)).astype(np.int64)

    def outputs(process, ids: np.ndarray):
        # The twin's logits and every gradient under one drawn cotangent.
        logits = process.call(_twin_logits, ids)
        cotangent = np.random.default_rng(0xC07).standard_normal(logits.shape)
        return logits, process.call(_twin_gradients, ids, cotangent)

    def alike(probed, model_type: str) -> None:
        logits, gradients = probed
        np.testing.assert_array_equal(logits, fresh[model_type][0])
        assert set(gradients) == set(fresh[model_type][1])
        for name, gradient in gradients.items():
            np.testing.assert_array_equal(gradient, fresh[model_type][1][name], err_msg=name)

    fresh = {}
    for model_type in ("llama", "qwen2"):
        with Isolated() as process:
            fresh[model_type] = outputs(process, built(process, model_type))
    for model_type in ("llama", "qwen2", "llama"):
        with reused("tier2-twin", _twin_reset, _TWIN_READS) as process:
            alike(outputs(process, built(process, model_type)), model_type)
    # Two uses at once, the second built while the first's twin waits: each computes its own.
    with reused("tier2-twin", _twin_reset, _TWIN_READS) as first:
        ids = built(first, "llama")
        with reused("tier2-twin", _twin_reset, _TWIN_READS) as second:
            assert second is not first
            alike(outputs(second, built(second, "qwen2")), "qwen2")
        alike(outputs(first, ids), "llama")


def test_a_reused_process_is_held_by_one_use_and_kept_only_for_what_it_was_started_under(monkeypatch, caplog):
    """A process `dew._isolated.reused` keeps is held by one use at a time, one kept idle: a use while
    another holds it takes a process of its own, the one given back first kept, the other ended; a later use
    takes the kept one again. It is kept for what a process starts under: a use under another of a test's
    cache directories, which no twin reads, takes the kept one; one under another thread count
    (`OMP_NUM_THREADS`, one of the variables a twin reads) starts a process of its own and ends the kept one,
    as a use under the first count again ends that one (row 15805: every launch's process was kept idle
    until the interpreter exited). A kept process that died while idle (killed, or crashed) is reaped and
    replaced by the next use, under what it was started under or another, which its closed pipe fails
    none of; each such death is reported once as the next use finds it, naming the use and its exit status,
    where an eviction is not (row 15918)."""
    import logging
    import os
    import signal

    from dew._isolated import reused
    from dew.interop.verify import _TWIN_READS

    caplog.set_level(logging.WARNING, logger="dew._isolated")

    def borrowed(**settings) -> int:
        # The process a use under `settings` holds, by its id.
        for name, value in settings.items():
            monkeypatch.setenv(name, value)
        with reused("tier2-twin-held", os.getpid, _TWIN_READS) as process:
            return process.call(os.getpid)

    def ended(pid: int) -> bool:
        # Whether the process of id `pid` has exited and been reaped (`Isolated.__exit__` waits on it).
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    def died(pid: int) -> None:
        # The kept process of id `pid` killed, and waited for until it has exited, left unreaped.
        os.kill(pid, signal.SIGKILL)
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)

    with (reused("tier2-twin-held", os.getpid, _TWIN_READS) as first,
          reused("tier2-twin-held", os.getpid, _TWIN_READS) as second):
        inner, outer = second.call(os.getpid), first.call(os.getpid)
        assert inner != outer
    assert ended(outer) and not ended(inner)
    assert borrowed() == inner
    assert borrowed(DEW_DATA_CACHE="elsewhere") == inner
    # A thread count other than the one this process holds, then that one again.
    held = os.environ.get("OMP_NUM_THREADS")
    threads = "3" if held == "2" else "2"
    changed = borrowed(OMP_NUM_THREADS=threads)
    assert changed != inner and ended(inner)
    if held is None:
        monkeypatch.delenv("OMP_NUM_THREADS")
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", held)
    again = borrowed()
    assert again not in (inner, changed) and ended(changed)

    def reported() -> list[str]:
        # The deaths reported since the last read.
        found = [record.getMessage() for record in caplog.records if record.name == "dew._isolated"]
        caplog.clear()
        return found

    assert reported() == []
    # The kept process dead, then a use under what it was started under, then one under another count.
    died(again)
    fresh = borrowed()
    assert fresh != again and ended(again)
    killed = f"status {-signal.SIGKILL}"
    assert [("tier2-twin-held" in message, killed in message) for message in reported()] == [(True, True)]
    died(fresh)
    assert borrowed(OMP_NUM_THREADS=threads) != fresh and ended(fresh)
    assert [("tier2-twin-held" in message, killed in message) for message in reported()] == [(True, True)]


def test_a_verification_of_remote_code_is_recorded_under_its_commit(tmp_path):
    """A passed verification of a repository's own code is recorded under the Hub commit the load
    fetched that code at, beside the config, transformers, torch and Dew it ran under, so the same code
    at another commit is verified and recorded again; a local directory's code, which no commit names,
    is verified at each load and recorded under none. The loads run offline over a Hub cache holding the
    repository at two commits, in turn in one process of their own, each verification read from and
    recorded in Dew's cache on disk."""
    from interop_support import hub_cache

    write_source(tmp_path / "repo", "renamed")
    # The same code, under two repositories at two commits.
    repos = [f"dew/renamed-{index}" for index in range(2)]
    for index, repo in enumerate(repos):
        hub_cache(tmp_path / "hub", repo, tmp_path / "repo", commit=f"{index}" * 40)
    loads = [(tmp_path / "repo", ""), *((repo, "") for repo in repos)]
    assert _offline_loads(tmp_path, *loads) == [("loaded", 0), ("loaded", 1), ("loaded", 2)]


def test_each_code_folder_at_one_commit_is_verified_on_its_own(tmp_path):
    """A commit names a whole repository, whose folders (`subfolder`) may each hold code of their own:
    two folders at one commit, each beside the same config, one the renamed Llama and the other the same
    code that trains otherwise than it evaluates (`_hooked`), are verified each, so the second is refused
    after the first's verification is recorded, as it is refused alone. Both loads run in turn in one process
    of their own, each verification read from and recorded in Dew's cache on disk (a process each took
    125 s in a train's CI, row 12640)."""
    from interop_support import hub_cache

    (tmp_path / "repo").mkdir()
    write_source(tmp_path / "repo" / "plain", "renamed")
    write_source(tmp_path / "repo" / "hooked", "renamed", _hooked)
    configs = [json.loads((tmp_path / "repo" / folder / "config.json").read_text())
               for folder in ("plain", "hooked")]
    assert configs[0] == configs[1]
    hub_cache(tmp_path / "hub", "dew/renamed", tmp_path / "repo")
    assert _offline_loads(tmp_path, ("dew/renamed", "plain"), ("dew/renamed", "hooked")) == [
        ("loaded", 1), ("refused", 1)]


def _hooked(code: str) -> str:
    """The renamed Llama whose causal LM, after building its parts, registers a forward hook on each
    query projection that doubles its output in training alone."""
    changed = code.replace(
        "        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n",
        "        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n"
        "        for layer in self.model.layers:\n"
        "            layer.attention.wq.register_forward_hook(\n"
        "                lambda module, inputs, output: 2 * output if module.training else output)\n", 1)
    assert changed != code
    return changed


BUILT_IN = {
    "granite": {"embedding_multiplier": 12.0, "residual_multiplier": 0.22, "attention_multiplier": 0.0078125,
                "logits_scaling": 8.0},
    "smollm3": {},
    "olmo2": {},
    "hy_v3": {"num_experts": 8, "num_experts_per_tok": 2, "num_shared_experts": 1,
              "moe_intermediate_size": 32, "router_scaling_factor": 2.826,
              "num_nextn_predict_layers": 1},
    "glm4_moe_lite": {"head_dim": None, "num_key_value_heads": 4, "n_routed_experts": 8,
                      "num_experts_per_tok": 2, "n_shared_experts": 1, "moe_intermediate_size": 32,
                      "q_lora_rank": 24, "kv_lora_rank": 16, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
                      "v_head_dim": 16, "n_group": 2, "topk_group": 1, "routed_scaling_factor": 1.8,
                      "num_nextn_predict_layers": 1},
    "olmoe": {"num_experts": 8, "num_experts_per_tok": 2},
    "stablelm": {"head_dim": None, "num_key_value_heads": 4, "use_qkv_bias": True,
                 "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                                     "partial_rotary_factor": 0.25}},
    "stablelm-parallel": {"model_type": "stablelm", "head_dim": None, "use_parallel_residual": True,
                          "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                                              "partial_rotary_factor": 0.5}},
    "hunyuan_v1_moe": {"num_experts": 8, "moe_topk": 2,
                       "rope_parameters": {"rope_type": "dynamic", "rope_theta": 10000.0, "alpha": 1000.0,
                                           "factor": 1.0}},
    "ernie4_5_moe": {"head_dim": None, "moe_num_experts": 8, "moe_k": 2, "moe_intermediate_size": 32,
                     "moe_num_shared_experts": 1, "moe_layer_start_index": 1},
    "lfm2": {"head_dim": None, "layer_types": ["conv", "full_attention", "conv", "full_attention"],
             "conv_L_cache": 3, "block_auto_adjust_ff_dim": False},
    "lfm2_moe": {"head_dim": None, "layer_types": ["conv", "full_attention", "conv", "full_attention"],
                 "conv_L_cache": 3, "num_dense_layers": 1, "num_experts": 8, "num_experts_per_tok": 2,
                 "moe_intermediate_size": 32, "routed_scaling_factor": 1.7},
    "glm4": {"head_dim": None, "num_key_value_heads": 2, "attention_bias": True,
             "partial_rotary_factor": 0.5},
    "apertus": {"hidden_act": "xielu"},
    "laguna": {"layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
               "num_attention_heads_per_layer": [4, 8, 8, 4], "sliding_window": 6,
               "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"], "num_experts": 8,
               "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
               "moe_routed_scaling_factor": 2.5, "moe_router_logit_softcapping": 3.0,
               "rope_parameters": {
                   "full_attention": {"rope_type": "yarn", "rope_theta": 500000.0, "factor": 4.0,
                                      "original_max_position_embeddings": 16, "beta_slow": 1.0,
                                      "beta_fast": 64.0, "attention_factor": 1.25,
                                      "partial_rotary_factor": 0.5},
                   "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0,
                                         "partial_rotary_factor": 1.0}}},
    "jamba": {"head_dim": None, "num_hidden_layers": 6, "attn_layer_period": 3, "attn_layer_offset": 1,
              "expert_layer_period": 2, "expert_layer_offset": 1, "num_experts": 8, "num_experts_per_tok": 2,
              "mamba_d_state": 8, "mamba_dt_rank": 8, "mamba_expand": 2, "mamba_d_conv": 4,
              "use_mamba_kernels": False},
    "falcon_h1": {"mamba_d_ssm": 128, "mamba_expand": 2, "mamba_n_heads": 8, "mamba_d_head": 16,
                  "mamba_n_groups": 2, "mamba_d_state": 8, "mamba_chunk_size": 8, "mamba_rms_norm": True,
                  "mamba_norm_before_gate": False, "embedding_multiplier": 2.5, "lm_head_multiplier": 0.25,
                  "attention_in_multiplier": 0.8, "attention_out_multiplier": 0.6, "key_multiplier": 0.5,
                  "ssm_in_multiplier": 1.3, "ssm_out_multiplier": 0.7, "mlp_multipliers": [0.9, 1.1],
                  "ssm_multipliers": [1.1, 0.9, 1.2, 0.8, 1.05]},
    "falcon_h1-norm-first": {"model_type": "falcon_h1", "mamba_d_ssm": 128, "mamba_expand": 2,
                             "mamba_n_heads": 8, "mamba_d_head": 16, "mamba_n_groups": 2, "mamba_d_state": 8,
                             "mamba_chunk_size": 8, "mamba_rms_norm": True, "mamba_norm_before_gate": True,
                             "projectors_bias": True, "ssm_multipliers": [0.7, 1.2, 1.0, 0.9, 1.3]},
    "falcon_h1-no-norm": {"model_type": "falcon_h1", "mamba_d_ssm": 128, "mamba_expand": 2,
                          "mamba_n_heads": 8, "mamba_d_head": 16, "mamba_n_groups": 2, "mamba_d_state": 8,
                          "mamba_chunk_size": 8, "mamba_rms_norm": False, "key_multiplier": 0.25},
    "axk2": {"head_dim": None, "num_key_value_heads": 4, "n_routed_experts": 8, "num_experts_per_tok": 2,
             "n_shared_experts": 1, "moe_intermediate_size": 32, "q_lora_rank": 24, "kv_lora_rank": 16,
             "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16, "n_group": 2, "topk_group": 1,
             "routed_scaling_factor": 1.8, "index_n_heads": 16, "index_head_dim": 16, "index_topk": 6,
             "gated_norm_rank": 4,
             "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 2.0, "beta_fast": 32.0,
                                 "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                                 "original_max_position_embeddings": 16}},
    "axk2-ungrouped": {"model_type": "axk2", "head_dim": None, "num_key_value_heads": 4,
                       "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 1,
                       "moe_intermediate_size": 32, "q_lora_rank": 24, "kv_lora_rank": 16,
                       "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16, "index_n_heads": 16,
                       "index_head_dim": 16, "index_topk": 6, "gated_norm_rank": 4},
    "laguna-per-channel": {"model_type": "laguna", "gating": "per-element",
                           "layer_types": ["sliding_attention", "full_attention"] * 2,
                           "num_attention_heads_per_layer": [8, 4, 8, 4], "sliding_window": 6,
                           "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"], "num_experts": 8,
                           "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                           "shared_expert_intermediate_size": 32},
}
"""transformers' own types that no registered family reads, each made of known parts, by their fields beside
`tiny_config`'s: Granite's multipliers, SmolLM3's layers without positions (its fourth), OLMo 2's
output-normed sublayers, HY-3's routed experts beside a shared one, and GLM-4.7-Flash's latent attention
(DeepSeek V3's, whose `head_dim` names the rotated slice, so it is left to the config) with its grouped
sigmoid router, each of these two's first layer dense and the others routed, and stating one prediction
depth, which their releases store past the trunk (`with_prediction_depth`); OLMoE's every layer routed
under OLMo 2's whole-projection query and key norms; StableLM's layer-normed blocks turning a part of
each head, in sequence or (`stablelm-parallel`) beside each other off one norm; and LFM2's gated short
convolutions between its attention layers, its modules under names of their own (`operator_norm`,
`feed_forward.w1`, `out_proj`), and LFM2-MoE's, its layers past the first routed by sigmoid scores and a
balancing bias, renormalized over a sum with its own epsilon; and ERNIE 4.5's routed layers past its
first, a softmax router selecting with a `[1, experts]` correction bias beside a shared expert, its
rotary turning adjacent pairs; and Hunyuan's every layer routed beside a shared MLP, each head's queries
and keys normed after their rotation, at its dynamic-alpha base; and GLM-4's sandwich-normed layers, its
gate and up projections one fused Linear and its rotary turning adjacent pairs of half of each head
(ledger 3077); and Apertus's ungated MLP, its activation xIELU with learned parameters and stored buffers,
beside Qwen3's per-head query and key norms (ledger 3076); and Laguna's layers of two types, each its own
query heads, window and rotary (a YaRN ramp over half of each full layer's head, its sliding layers' whole
heads at their own base), its attention gated per head (or, `laguna-per-channel`, per channel) by a
softplus, its routed layers past its first chosen by capped sigmoid scores and a correction bias beside a
shared expert, their sum scaled (ledger 3070); and Jamba's Mamba layers, their raw step, B and C normed,
between attention layers without positions, every second layer routed by a softmax over every expert
whose chosen scores stay unrenormalized (ledger 3080); and Falcon-H1's Mamba-2 beside its attention in
every layer, under its muP multipliers (its embedding's, its head's, each branch's input and output, its
keys', its MLP's and its in projection's sections), its Mamba-2 output normed before or after its gate
(`falcon_h1-norm-first`, with its out projection biased apart) or gated alone (`falcon_h1-no-norm`); and
A.X-K2's latent attention, its query latent's normed and raw values projected together to its queries and
an output gate, beside DeepSeek V3.2's indexer selecting six keys a query, its norms before its attention
and before its routed feed-forwards gated by a low-rank map of their own output, its experts chosen within
groups or (`axk2-ungrouped`) not (ledger 3080)."""

BUILT_IN_SEEDS = {"granite": 8, "smollm3": 8, "olmo2": 8, "hy_v3": 8, "glm4_moe_lite": 8, "olmoe": 8,
                  "stablelm": 8, "stablelm-parallel": 8, "lfm2": 8, "lfm2_moe": 8, "ernie4_5_moe": 8,
                  "hunyuan_v1_moe": 8, "glm4": 8, "apertus": 8, "laguna": 8, "laguna-per-channel": 8,
                  "jamba": 8, "falcon_h1": 8, "falcon_h1-norm-first": 8, "falcon_h1-no-norm": 8,
                  "axk2": 8, "axk2-ungrouped": 8}
"""Each built-in type's declared check-1 seeds for its logits, sized by `seeds_for` on armada."""

STORED_EXPERT = {"hy_v3": "model.layers.1.mlp.experts.0.gate_proj.weight",
                 "glm4_moe_lite": "model.layers.1.mlp.experts.0.gate_proj.weight",
                 "olmoe": "model.layers.1.mlp.experts.0.gate_proj.weight",
                 "lfm2_moe": "model.layers.1.feed_forward.experts.0.w1.weight",
                 "ernie4_5_moe": "model.layers.1.mlp.experts.0.gate_proj.weight",
                 "hunyuan_v1_moe": "model.layers.1.mlp.experts.0.gate_proj.weight"}
"""A routed type's first stored expert projection, as `save_pretrained` stores its experts one by one."""


def with_prediction_depth(directory, layers: int, width: int, extra: tuple[str, ...] = (), *,
                          fused: bool = False) -> None:
    """The checkpoint at `directory` with a prediction depth past its `layers` trunk layers, as
    GLM-4.7-Flash's and HY-3's releases store one (`model.layers.{layers}.*`): its normed inputs, their
    projection, its output norm and a block, and GLM-4.7-Flash's copies of the trunk's table and head,
    beside the trunk the source's own save writes; `extra` names more tensors under it. `fused` stores
    the depth's experts as transformers' fused module holds them (`mlp.experts.gate_up_proj`,
    `mlp.experts.down_proj`), not one by one."""
    import re

    from safetensors.torch import load_file, save_file

    path = directory / "model.safetensors"
    tensors = load_file(path)
    last, depth = f"model.layers.{layers - 1}.", f"model.layers.{layers}."
    block = {depth + name.removeprefix(last): tensor.clone() for name, tensor in tensors.items()
             if name.startswith(last)}
    if fused:
        experts = {}
        for name in list(block):
            if (found := re.fullmatch(rf"{re.escape(depth)}mlp\.experts\.(\d+)\.(\w+)\.weight", name)):
                experts.setdefault(found.group(2), {})[int(found.group(1))] = block.pop(name)
        count = len(experts["gate_proj"])
        block[depth + "mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat([experts["gate_proj"][index], experts["up_proj"][index]]) for index in range(count)])
        block[depth + "mlp.experts.down_proj"] = torch.stack([experts["down_proj"][index]
                                                             for index in range(count)])
    tensors.update(block)
    generator = torch.Generator().manual_seed(7)
    tensors.update({depth + "eh_proj.weight": torch.randn(width, 2 * width, generator=generator),
                    depth + "enorm.weight": torch.ones(width), depth + "hnorm.weight": torch.ones(width),
                    depth + "shared_head.norm.weight": torch.ones(width),
                    depth + "embed_tokens.weight": tensors["model.embed_tokens.weight"].clone(),
                    depth + "shared_head.head.weight": tensors["lm_head.weight"].clone(),
                    **{depth + name: torch.ones(width) for name in extra}})
    save_file(tensors, path, metadata={"format": "pt"})


@pytest.fixture(scope="module")
@attending("reference")
def built_ins(tmp_path_factory):
    """Each built-in type's checkpoint written once at the probe's scatter (its prediction depth past the
    trunk too) and loaded from it as a native decoder, shared by the tests reading it, which a group keyed
    by the case holds together (`shared_setup`): its directory and its load."""
    from interop_support import tiny_config
    from transformers import AutoModelForCausalLM

    made = {}

    def built_in(case: str):
        if case not in made:
            fields = dict(BUILT_IN[case])
            model_type = fields.pop("model_type", case)
            directory = tmp_path_factory.mktemp("built-in") / case
            torch.manual_seed(0)
            config = tiny_config(model_type, **fields)
            model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
            scatter_weights(model)
            model.save_pretrained(directory)
            if fields.get("num_nextn_predict_layers"):
                with_prediction_depth(directory, config.num_hidden_layers, config.hidden_size)
            del model
            made[case] = directory, Pretrained.load(directory, dtype="float32")
        return made[case]
    return built_in


@attending("reference")
@pytest.mark.shared_setup("tier2_built_in", by=r"[a-z0-9_-]+")
@pytest.mark.parametrize("case", sorted(BUILT_IN))
def test_a_built_in_type_of_known_parts_loads_natively(built_ins, case):
    """A type transformers builds and no registered family reads verifies from parts and loads as a
    native decoder, its logits holding check 1 against transformers' own. A routed type's checkpoint
    holds each expert's projections apart, as transformers saves them, which its load stacks into the
    fused tensors its experts module holds (its conversion mapping): the load reads them as stored. A
    release's prediction depth past the trunk, which the source's own code builds none of and its load
    leaves unread, is left unread too."""
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    model_type = BUILT_IN[case].get("model_type", case)
    directory, loaded = built_ins(case)
    with safe_open(directory / "model.safetensors", "pt") as stored:
        names = set(stored.keys())
    assert model_type not in STORED_EXPERT or STORED_EXPERT[model_type] in names
    verified = verify_mapping(json.loads((directory / "config.json").read_text()))
    assert isinstance(verified, VerifiedMapping) and verified.family == "parts"
    forward = jax.jit(loaded.model.apply)

    def built(dtype):
        return AutoModelForCausalLM.from_pretrained(directory, dtype=dtype, attn_implementation="eager",
                                                    experts_implementation="eager").eval()

    reference = built(torch.float32)
    wide = float64_twin(reference, lambda: built(torch.float64)).eval()
    # The references select by torch's top-k, which breaks no tie as Dew's does: a draw a tie decides is
    # none that clears.
    draw = clearing_selections(loaded, token_draw(0x3070, reference.config.vocab_size, (4, 24)), case,
                               stable=False)
    assert_as_exact(as_given(lambda ids: np.asarray(forward(loaded.variables, ids), np.float64)),
                    torch_logits(reference), draw, f"{case} logits", seeds=BUILT_IN_SEEDS[case],
                    truth_fn=torch_logits(wide, float64))


LAGUNA_XS = {
    "architectures": ["LagunaForCausalLM"], "model_type": "laguna", "vocab_size": 100352, "hidden_size": 2048,
    "intermediate_size": 8192, "num_hidden_layers": 40, "num_attention_heads": 48, "num_key_value_heads": 8,
    "head_dim": 128, "max_position_embeddings": 262144, "attention_bias": False, "rms_norm_eps": 1e-06,
    "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512, "router_aux_loss_coef": 0.0, "bos_token_id": 2,
    "eos_token_id": [2, 24], "pad_token_id": 9, "tie_word_embeddings": False, "gating": True,
    "sliding_window": 512, "partial_rotary_factor": 0.5, "moe_routed_scaling_factor": 2.5,
    "moe_apply_router_weight_on_input": False,
    "rope_parameters": {
        "full_attention": {"rope_theta": 500000.0, "rope_type": "yarn", "factor": 64.0,
                           "original_max_position_embeddings": 4096, "beta_slow": 1.0, "beta_fast": 64.0,
                           "attention_factor": 1.4158883083359672, "partial_rotary_factor": 0.5},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0}},
    "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention"] * 10,
    "num_attention_heads_per_layer": [48, 64, 64, 64] * 10,
    "mlp_layer_types": ["dense"] + ["sparse"] * 39}
"""poolside/Laguna-XS.2's released config, its own-code `auto_map` aside (transformers builds the type)."""


JAMBA_REASONING = {
    "architectures": ["JambaForCausalLM"], "model_type": "jamba", "attention_dropout": 0.0,
    "attn_layer_offset": 7, "attn_layer_period": 14, "bos_token_id": 1, "eos_token_id": [2, 519],
    "expert_layer_offset": 1, "expert_layer_period": 2, "hidden_act": "silu", "hidden_size": 2560,
    "intermediate_size": 8192, "mamba_conv_bias": True, "mamba_d_conv": 4, "mamba_d_state": 16,
    "mamba_dt_rank": 160, "mamba_expand": 2, "mamba_proj_bias": False, "max_position_embeddings": 262144,
    "num_attention_heads": 20, "num_experts": 1, "num_experts_per_tok": 1, "num_hidden_layers": 28,
    "num_key_value_heads": 1, "num_logits_to_keep": 1, "output_router_logits": False, "pad_token_id": 0,
    "rms_norm_eps": 1e-06, "router_aux_loss_coef": 0.001, "sliding_window": None, "tie_word_embeddings": True,
    "use_cache": True, "use_mamba_kernels": True, "vocab_size": 65536}
"""ai21labs/AI21-Jamba-Reasoning-3B's released config."""

FALCON_H1_3B = {
    "architectures": ["FalconH1ForCausalLM"], "model_type": "falcon_h1", "attention_bias": False,
    "attention_dropout": 0.0, "attention_in_multiplier": 1.0, "attention_out_multiplier": 0.15,
    "attn_layer_indices": None, "bos_token_id": 1, "embedding_multiplier": 5.656854249492381,
    "eos_token_id": 11, "head_dim": 128, "hidden_act": "silu", "hidden_size": 2560, "initializer_range": 0.02,
    "intermediate_size": 6144, "key_multiplier": 0.044194173824159216, "lm_head_multiplier": 0.015625,
    "mamba_chunk_size": 128, "mamba_conv_bias": True, "mamba_d_conv": 4, "mamba_d_head": 128,
    "mamba_d_ssm": 4096, "mamba_d_state": 256, "mamba_expand": 2, "mamba_n_groups": 1, "mamba_n_heads": 32,
    "mamba_norm_before_gate": False, "mamba_proj_bias": False, "mamba_rms_norm": True, "mamba_use_mlp": True,
    "max_position_embeddings": 131072, "mlp_bias": False, "mlp_expansion_factor": 8,
    "mlp_multipliers": [0.3535533905932738, 0.078125], "num_attention_heads": 10, "num_hidden_layers": 32,
    "num_key_value_heads": 2, "num_logits_to_keep": 1, "pad_token_id": 0, "projectors_bias": False,
    "rms_norm_eps": 1e-05, "rope_scaling": None, "rope_theta": 100000000000.0, "ssm_in_multiplier": 0.5,
    "ssm_multipliers": [0.3535533905932738, 0.25, 0.1767766952966369, 0.5, 0.3535533905932738],
    "ssm_out_multiplier": 0.08838834764831845, "tie_word_embeddings": False, "use_cache": True,
    "vocab_size": 65537}
"""tiiuae/Falcon-H1-3B-Instruct's released config."""

AXK2_RELEASE = {
    "architectures": ["AXK2ForCausalLM"], "model_type": "axk2", "attention_bias": False,
    "attention_dropout": 0.0, "attention_output_gate": True, "attn_gate_fused": True, "bos_token_id": 163691,
    "dtype": "bfloat16", "eos_token_id": 163704, "first_k_dense_replace": 1, "gated_norm": True,
    "gated_norm_rank": 16, "hidden_act": "silu", "hidden_size": 7168, "index_head_dim": 128,
    "index_n_heads": 64, "index_topk": 2048, "initializer_range": 0.02, "intermediate_size": 18432,
    "kv_lora_rank": 512, "max_position_embeddings": 262144, "moe_intermediate_size": 2048,
    "moe_layer_freq": 1, "n_group": 8, "n_routed_experts": 256, "n_shared_experts": 1, "norm_topk_prob": True,
    "num_attention_heads": 64, "num_experts_per_tok": 8, "num_hidden_layers": 61, "num_key_value_heads": 64,
    "num_nextn_predict_layers": 0, "pad_token_id": 163692, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
                            "weight_block_size": [128, 128],
                            "modules_to_not_convert": ["lm_head", "W_up", "W_down", "weights_proj"]},
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000, "factor": 2.0, "beta_fast": 32.0,
                        "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                        "original_max_position_embeddings": 131072},
    "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "tie_word_embeddings": False, "topk_group": 4,
    "topk_method": "noaux_tc", "use_cache": True, "v_head_dim": 128, "vocab_size": 163840}
"""skt/A.X-K2's released config."""


@pytest.mark.parametrize("released", [LAGUNA_XS, JAMBA_REASONING, FALCON_H1_3B, AXK2_RELEASE],
                         ids=["laguna", "jamba", "falcon_h1", "axk2"])
def test_a_released_config_of_a_new_hybrid_verifies_from_parts(released):
    """A release's config verifies from parts at the probe's sizes: Laguna-XS.2's 40 layers cut to the
    five that hold each kind (`verify.shallow`), each layer's query heads shrunk with its key heads, so
    its full and sliding layers keep their own counts; Jamba-Reasoning-3B's 28 cut to the eight that hold
    its Mamba layers and its first attention layer; Falcon-H1-3B's, every layer Mamba-2 beside attention;
    A.X-K2's 61 cut to its dense first and a routed one, its fp8 codec aside (ledgers 3070, 3080)."""
    verdict = verify_mapping(released)
    assert isinstance(verdict, VerifiedMapping) and verdict.family == "parts"


BIASED_CONV_SEEDS = 8
"""The biased convolution's declared check-1 seeds, sized by `seeds_for` on armada."""


@attending("reference")
def test_a_biased_short_convolution_reads_its_padded_slots_as_its_source_does(tmp_path):
    """LFM2's biased convolution zeroes its padded slots' input before its projections, so their bias
    product reaches the real tokens' history after them (ledger 3165): tier 2 assembles it, and a
    left-padded prompt prefilled through the cache and a token decoded after it give logits on par with
    the source's forward over the same rows and mask, from its float64 twin (check 1); a paused slot of a
    decode step, padding of no prompt, advances no convolution's history, and a continuation's masked
    slot before its real token is no prompt's padding either: the real token reads as it would alone."""
    from interop_support import tiny_config
    from transformers import AutoModelForCausalLM

    def built(dtype):
        return AutoModelForCausalLM.from_config(
            tiny_config("lfm2", head_dim=None, conv_bias=True, layer_types=["conv", "full_attention"] * 2),
            dtype=dtype)

    torch.manual_seed(0)
    model = built(torch.float32)
    scatter_weights(model)
    model.save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32", max_seq_len=32)
    assert isinstance(verify_mapping(model.config.to_dict()), VerifiedMapping)
    mask = np.ones((2, 12), bool)
    mask[1, :5] = False
    vocab = model.config.vocab_size

    def draw(seed):
        rng = np.random.default_rng([0x3165, seed])
        return (rng.integers(0, vocab, (2, 12)).astype(np.int32),
                rng.integers(0, vocab, (2, 1)).astype(np.int32))

    @jax.jit
    def decoded(ids, token):
        """The prompt's logits, the token's after it, and the cache between the two."""
        _, cache = loaded.model.apply(loaded.variables, ids, attention_mask=mask, decode=True,
                                      mutable=["cache"])
        prompt, cache = loaded.model.apply({**loaded.variables, **cache}, ids, attention_mask=mask,
                                           decode=True, mutable=["cache"])
        step, _ = loaded.model.apply({**loaded.variables, **cache}, token, decode=True, mutable=["cache"])
        return prompt, step, cache

    def ours(ids, token):
        prompt, step, _ = decoded(ids, token)
        return {"prompt": np.asarray(prompt, np.float64)[mask], "step": np.asarray(step, np.float64)[:, -1]}

    def theirs(source, precision=None):
        def run(ids, token):
            joined = torch.from_numpy(np.concatenate([ids, token], 1)).long()
            held = torch.from_numpy(np.concatenate([mask, np.ones((2, 1), bool)], 1)).long()
            with (precision or contextlib.nullcontext)(), torch.no_grad():
                logits = source(joined, attention_mask=held, use_cache=False).logits.double().numpy()
            return {"prompt": logits[:, :-1][mask], "step": logits[:, -1]}
        return as_given(run)

    wide = float64_twin(model, lambda: built(torch.float64)).eval()
    assert_as_exact(as_given(ours), theirs(model.eval()), draw, "a biased short convolution's padded rows",
                    seeds=BIASED_CONV_SEEDS, truth_fn=theirs(wide, float64))

    ids, token = draw(0)
    cache = decoded(ids, token)[2]
    paused = np.array([[True], [False]])
    _, stepped = jax.jit(lambda held: loaded.model.apply(held, token, attention_mask=paused, decode=True,
                                                         mutable=["cache"]))({**loaded.variables, **cache})
    histories = [[np.asarray(leaf) for path, leaf in jax.tree_util.tree_leaves_with_path(tree)
                  if "conv_state" in jax.tree_util.keystr(path)] for tree in (cache, stepped)]
    assert histories[0]
    for before, after in zip(*histories, strict=True):
        # A scanned run stacks the layer repeats before the row, tap and channel axes.
        np.testing.assert_array_equal(after[..., 1, :, :], before[..., 1, :, :])
        assert np.all(np.any(after[..., 0, :, :] != before[..., 0, :, :], axis=(-2, -1)))
    held = np.concatenate([token, token], axis=1)
    continued, _ = loaded.model.apply({**loaded.variables, **cache}, held, attention_mask=np.array(
        [[False, True], [False, True]]), decode=True, mutable=["cache"])
    alone, _ = loaded.model.apply({**loaded.variables, **cache}, token, decode=True, mutable=["cache"])
    np.testing.assert_array_equal(np.asarray(continued)[:, -1], np.asarray(alone)[:, -1])


FACTORY_CONFIG = """
from transformers import LlamaConfig


class FactoryConfig(LlamaConfig):
    model_type = "factory"
"""


FACTORY = """
from transformers import LlamaForCausalLM, PreTrainedModel

from .configuration_factory import FactoryConfig


class FactoryForCausalLM(PreTrainedModel):
    config_class = FactoryConfig

    def __new__(cls, config, *args, **kwargs):
        model = LlamaForCausalLM(config)
        for layer in model.model.layers[2:]:
            layer.self_attn.q_proj.weight.register_hook(lambda gradient: 0 * gradient)
        return model
"""
"""A remote causal LM whose constructor returns transformers' own Llama, its later layers' query
projections taking no gradient."""


@pytest.mark.parametrize("layer", [0, -1])
def test_a_backward_its_forward_does_not_show_is_not_assembled(tmp_path, layer):
    """A source whose parts are the known ones by their code but whose one query projection's weight
    takes no gradient (a tensor hook zeroing it, in training and evaluation alike) is refused: that
    one parameter's gradient is far from the truth, however small beside the others'. So it is on the
    last of four layers, which a probe cut to fewer would not reach: the probe cuts no depth of a
    source's own code (`verify.shallow`)."""
    def frozen(code):
        changed = code.replace(
            "        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n",
            "        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n"
            f"        self.model.layers[{layer}].attention.wq.weight.register_hook(\n"
            "            lambda gradient: 0 * gradient)\n", 1)
        assert changed != code
        return changed

    write_source(tmp_path / "frozen", "renamed", frozen)
    config = {**json.loads((tmp_path / "frozen" / "config.json").read_text()), "num_hidden_layers": 4}
    with pytest.raises(ValueError):
        verify_mapping(config, remote=tmp_path / "frozen")


def test_a_remote_constructor_returning_transformers_classes_is_probed_at_its_depth(tmp_path):
    """A remote source whose constructor returns transformers' own Llama, a hook zeroing the gradient of
    each query projection past its second layer, is refused: the probe cuts no depth of a model a
    source's own code built, whatever classes it holds (`verify.shallow`), so its four layers run and
    the hooked ones show."""
    directory = tmp_path / "factory"
    directory.mkdir()
    (directory / "configuration_factory.py").write_text(FACTORY_CONFIG)
    (directory / "modeling_factory.py").write_text(FACTORY)
    config = {**TINY, "num_hidden_layers": 4, "model_type": "factory",
              "auto_map": {"AutoConfig": "configuration_factory.FactoryConfig",
                           "AutoModelForCausalLM": "modeling_factory.FactoryForCausalLM"}}
    (directory / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError):
        verify_mapping(config, remote=directory)


@attending("reference")
def test_a_released_prediction_depth_is_left_unread_and_its_copies_follow_the_trunk(tmp_path):
    """GLM-4.7-Flash's release stores a prediction depth past its trunk, which its own code builds none
    of and its load leaves unread: a load reads the trunk alone, whether it keeps the depth or not
    (`prediction_depths=0`), the same model and weights; the depth's copies of the table and head are
    the trunk's, so a save after the table changes writes the copy that reloads. A tensor under the depth
    that is none of its own and no block's is refused; a depth stored with fused experts loads
    too, its fused tensors kept whole (ledger 3141)."""
    from interop_support import tiny_config
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    config = tiny_config("glm4_moe_lite", **BUILT_IN["glm4_moe_lite"])
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    scatter_weights(model)
    model.save_pretrained(tmp_path / "release")
    with_prediction_depth(tmp_path / "release", config.num_hidden_layers, config.hidden_size)
    kept = Pretrained.load(tmp_path / "release", dtype="float32")
    trunk = Pretrained.load(tmp_path / "release", dtype="float32",
                            prediction_depths=0)
    assert_restores(trunk.model, trunk.variables, kept)
    table = kept.variables["params"]["embed_tokens"]["embedding"]
    kept.save(tmp_path / "saved", variables={**kept.variables, "params": {
        **kept.variables["params"], "embed_tokens": {"embedding": np.asarray(table) * 2}}})
    reloaded = Pretrained.load(tmp_path / "saved", dtype="float32")
    np.testing.assert_array_equal(np.asarray(reloaded.variables["params"]["embed_tokens"]["embedding"]),
                                  np.asarray(table) * 2)
    copy = f"model.layers.{config.num_hidden_layers}.embed_tokens.weight"
    with safe_open(tmp_path / "saved" / "model.safetensors", "np") as stored:
        np.testing.assert_array_equal(stored.get_tensor(copy), np.asarray(table) * 2)
    # A depth stored with fused experts loads as the per-expert one does, its fused tensors kept whole
    # for the save (ledger 3141).
    model.save_pretrained(tmp_path / "fused")
    with_prediction_depth(tmp_path / "fused", config.num_hidden_layers, config.hidden_size, fused=True)
    fused = Pretrained.load(tmp_path / "fused", dtype="float32")
    assert_restores(trunk.model, trunk.variables, fused)
    fused.save(tmp_path / "fused-saved")
    gate_up = f"model.layers.{config.num_hidden_layers}.mlp.experts.gate_up_proj"
    with (safe_open(tmp_path / "fused" / "model.safetensors", "np") as source,
          safe_open(tmp_path / "fused-saved" / "model.safetensors", "np") as saved):
        np.testing.assert_array_equal(saved.get_tensor(gate_up), source.get_tensor(gate_up))
    model.save_pretrained(tmp_path / "unknown")
    with_prediction_depth(tmp_path / "unknown", config.num_hidden_layers, config.hidden_size,
                          ("unknown.weight",))
    with pytest.raises(ValueError):
        Pretrained.load(tmp_path / "unknown", dtype="float32")


@attending("reference")
def test_a_decoder_norming_its_rotated_heads_decodes_through_its_cache_as_transformers_generates(tmp_path):
    """Hunyuan's attention norms each head's queries and keys after their rotation, so a cached key is
    normed as it is written: a cached greedy continuation of a decoder assembled from its parts draws the
    tokens transformers' own generate draws."""
    from interop_support import tiny_config
    from transformers import AutoModelForCausalLM

    from dew.sampling import Sampling, generate

    torch.manual_seed(0)
    config = tiny_config("hunyuan_v1_moe", **BUILT_IN["hunyuan_v1_moe"])
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    scatter_weights(model)
    model.save_pretrained(tmp_path)
    loaded = Pretrained.load(tmp_path, dtype="float32")
    # transformers' own causal LM, typed as its auto class builds it, whose `generate` its stubs bind to no
    # concrete class: read as the object it is.
    source: Any = transformers_model(tmp_path)
    ids = torch.as_tensor(np.random.default_rng(0x3078).integers(3, config.vocab_size, (1, 6)))
    with torch.no_grad():
        drawn = source.generate(ids, max_new_tokens=8, min_new_tokens=8, do_sample=False)
    generated = generate(loaded.model, loaded.variables, np.asarray(ids), 8, key=0,
                         sampling=Sampling(temperature=0))
    np.testing.assert_array_equal(np.asarray(generated.tokens), drawn.numpy())
