"""Hugging Face decoder checkpoints, loaded into CausalTransformer and back out.

The claim these tests defend is parity, not plausibility: the same weights and
the same token ids through the reference implementation and through dew have to
produce the same logits. tools/hf_reference.py writes the fixtures under torch
and transformers (the reference), including two tiny random-weight checkpoints
whose logits are committed, so the comparison runs in CI without a download.

Tolerances and the differences actually observed, fp32 on CPU:

- gemma-tiny  : max |logit difference| 4.77e-06, tolerance 1e-4, logits up to
  7.0; Gemma 1 with hidden_act 'gelu', the erf form.
- gemma2-tiny : max |logit difference| 4.05e-06, tolerance 1e-4, logits up to
  10; alternating sliding and full layers, the sandwich norms without q/k
  norms, and the attention softcap at 5, which moves the logits by 1.45.
- mistral-tiny: max |logit difference| 6.44e-06, tolerance 1e-4.
- qwen2-tiny  : max |logit difference| 8.39e-06, tolerance 1e-4, logits up to
  6.7; biased q/k/v over a bias-free o_proj, with a window from layer 1 on.
- mixtral-tiny: max |logit difference| 2.32e-06, tolerance 1e-4, logits up
  to 4.4 in magnitude; the released per-expert w1/w2/w3 tensors stack.
- qwen3-moe-tiny: max |logit difference| 2.86e-06, tolerance 1e-4, logits up
  to 4.1; one routed layer of three between two dense ones, with
  norm_topk_prob off (renormalising moves the logits by 0.38).
- olmo3-tiny  : max |logit difference| 4.77e-06, tolerance 1e-4, logits up to
  6.2; the post-norm block, q/k norms over the whole projection and three
  sliding layers to one full (per-head norms of the same scale miss by 0.1).
- olmo3-yarn-tiny: max |logit difference| 4.53e-06, tolerance 1e-4, logits
  up to 5.5; allenai/Olmo-3-1025-7B's rope_scaling record (yarn, factor 8
  off 8192 pretraining positions, the explicit attention_factor) on the one
  full-attention layer of its 3:1 pattern, the three sliding layers plain
  at rope_theta. Plain rope everywhere misses by 0.35, the same YaRN on
  every layer by 1.70, and an attention_factor of 1 by 0.35.
- llama31-tiny: max |logit difference| 9.89e-06, tolerance 1e-4, logits up to
  6.4; Llama 3.1's rope_scaling (factor 8 over 64 pretraining positions, so
  the ramp moves 7 of 8 pairs), and plain rope on the same weights misses
  by 4.4.
- qwen3-tiny  : max |logit difference| 8.3e-06, tolerance 1e-4
- gemma3-tiny : max |logit difference| 3.3e-06, tolerance 1e-4
- llama-tiny  : max |logit difference| 6.1e-06, tolerance 1e-4 (untied head,
  biased projections)
- Qwen3-0.6B  : max |top-32 logit difference| 1.4e-04, mean 1.2e-05, tolerance
  5e-3, and the argmax of all 48 positions equal. The larger residue is 28
  layers of a real checkpoint accumulating fp32 rounding, not a different
  computation.
- gemma4-ple  : max |logit difference| 4.9e-07, tolerance 1e-5
- gemma4-kvshare: max |logit difference| 8.6e-07, tolerance 1e-5
- gemma4-e2b  : max |logit difference| 1.4e-06, tolerance 1e-5. An E2B-shaped
  tiny config with every Gemma 4 gap at once: partial rotary, mixed head
  dims, double-wide MLP, KV sharing, per-layer inputs and the values norm.
  The logit cap is absent because the text path never reads it.
- deepseek-v3-tiny : max |logit difference| 4.4e-06, tolerance 1e-4. MLA
  with q and kv LoRA, the released YaRN spelling, a dense layer over a
  routed one with a shared expert, the group limit and the balancing bias.
- deepseek-v32-tiny: max |logit difference| 3.6e-06, tolerance 1e-4. The
  same over the sparse indexer; the dense mixer on the same weights differs
  from the fixture by 3.8, so the fixture is the sparse model.
- qwen35-tiny : check 1's against its source over drawn ids under a YaRN
  record (tests/test_hf_family_sources.py). Three gated delta net layers and
  one gated attention layer with a sliced quarter-head rope.
- qwen3-next-tiny: max |logit difference| 2.3e-05 on the trunk, on logits of
  magnitude 6.6, tolerance 1e-4 scaled by that magnitude; its MTP layer is
  check 1's against the published composition live
  (tests/test_hf_decoder_hybrids.py). The Qwen3.5 hybrid with the delta net's projections fused
  and grouped by key head, and every layer routing softmax top-2 over eight
  experts beside a sigmoid-gated shared expert.
- gpt-oss-tiny: max |logit difference| 2.5e-06, tolerance 1e-4. Sink
  attention on a sliding and a full layer, YaRN over grouped-query heads,
  the biased router and the clamped interleaved experts; the block's own
  numbers are in tests/test_attention_sinks.py and tests/test_gpt_oss.py.
- deepseek-v2-tiny: max |logit difference| 2.3e-06, tolerance 1e-4. MLA
  without a query LoRA, V2's softmax router under group_limited_greedy and
  no renormalisation; the router's numbers are in tests/test_deepseek_v2.py.
- glm4-moe-tiny: max |logit difference| 3.3e-06 on the trunk and 3.2e-06 on
  the MTP depth, tolerance 1e-4. Biased q/k/v, a half rotary, DeepSeek V3
  routing with a shared expert, one MTP depth composed as the engines run it.
- llama4-tiny : max |logit difference| 3.5e-06, tolerance 1e-4. Chunked
  rotated local layers around a global layer with temperature tuning, the
  routed layers scaling their inputs; the mixer's numbers are in
  tests/test_llama4.py.
- gemma4-moe-tiny: max |logit difference| 4.9e-06, tolerance 1e-4. The
  routed branch beside every layer's dense MLP, the global layer reading its
  values off one key/value head of 16, and the per-layer scalars; the
  branch's numbers are in tests/test_gemma4_moe.py.
- gemma3n-tiny: max |logit difference| 4.2e-06, tolerance 1e-4. Three
  copies of the residual stream under AltUp, the LAuReL block, gaussian
  top-k on the first two layers, widths of 48 and 64, per-layer inputs and
  one sharing layer; the blocks' numbers are in tests/test_gemma3n.py.
- deepseek-v4-tiny: max |logit difference| 9.8e-06, tolerance 1e-4. mHC's
  two residual streams over all three attention kinds (sliding, compressed
  sparse with its lightning indexer, heavily compressed), the grouped
  output projection and per-head sinks, three hash-routed layers over
  three top-k ones and the gate clamp at 2.0; rolling the hash table moves
  the logits by more than 1e-2 and dropping the clamp by more than 1.
- nemotron-h-tiny uses the float64 rule. Native CPU RMS distances are
  2.64e-7 for Dew and 2.19e-7 for transformers (ratio 1.20), with max
  fp32 logit difference 1.25e-6 and equal argmax. Grouped gated SSD norms,
  a dt floor, biased SSD projections, positionless GQA and ReLU² MLPs
  live in independent pre-norm residual blocks.
- nemotron-h-moe-tiny and its latent variant use the same float64 rule.
  Native CPU ratios are 0.967 and 1.215, max fp32 logit difference 1.43e-6
  for each, with equal argmax. They carry ungated routed and shared experts,
  nonzero selection bias, grouped sigmoid routing and optional latent projections.
"""

import contextlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tier_wire
from arm_arithmetic import ahead_on_the_host
from flax import linen as nn
from interop_support import (
    assert_decodes_as_it_scores,
    fixture_ids,
    respelled,
    transformers_arms,
    transformers_model,
)
from model_support import attending, flat_tree, llada_draw, llada_fields, prediction_logits
from reference_error import ahead_arm, as_given, assert_as_exact, declared_seeds, recording

from dew.interop import Pretrained, PretrainedDecoder
from dew.interop.hf_decoders import translate_config, translate_weights
from dew.registry import models
from dew.training import TrainerAdvanced

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"
# The committed byte-level BPE an export can name without a download.
TOKENIZER = Path(__file__).resolve().parent / "fixtures" / "tokenizers" / "tiny-tools"
TINY = ("qwen3-tiny", "gemma3-tiny", "llama-tiny", "mistral-tiny", "qwen2-tiny",
        "gemma-tiny", "gemma2-tiny", "olmo3-tiny", "olmo3-yarn-tiny",
        "llama31-tiny", "gpt2-tiny", "opt-tiny", "gpt-neox-tiny",
        "bloom-tiny", "gpt-neo-tiny", "phi-tiny", "falcon-tiny", "falcon-mha-tiny", "gptj-tiny", "phi3-tiny",
        "gpt-bigcode-tiny", "starcoder2-tiny")
# A multi-head GPTBigCode's record is GPT-2's, so a weight translation from
# the record alone reads GPT-2's Conv1D layout; the loader names the source's
# family, which `test_fp32_logits_match_the_reference_implementation` holds to the reference.
CLASSIC = ('bloom-tiny', 'gpt-neo-tiny', 'phi-tiny', 'falcon-tiny', 'falcon-mha-tiny', 'gptj-tiny',
           'phi3-tiny', 'gpt-bigcode-tiny', 'starcoder2-tiny')
DEEPSEEK = ("deepseek-v3-tiny", "deepseek-v32-tiny")
ROUTED = (*DEEPSEEK, "kimi-k2-tiny", "mixtral-tiny", "qwen3-moe-tiny", "mimo-v2-flash-tiny")
HYBRID = ("nemotron-h-tiny", "nemotron-h-moe-tiny", "nemotron-h-moe-latent-tiny")
GEMMA4_MOE = FIXTURES / "gemma4-moe-tiny"
REAL = FIXTURES / "qwen3-0.6b"


def scaled_difference(ours, theirs) -> float:
    return float(np.max(np.abs(ours - theirs)) / np.max(np.abs(theirs)))


def fixture_config(name):
    return json.loads((FIXTURES / name / "config.json").read_text())


def fp32_decoder(directory, **kwargs):
    """The fixture as a model plus variables, in fp32 on the reference kernel."""
    pretrained = Pretrained.load(str(directory), dtype='float32',
                                 **kwargs)
    return pretrained.model, pretrained.variables


def recorded_logit_difference(model, variables, directory) -> float:
    """`model`'s logits over a fixture's ids (`directory`/input_ids.npy) against the logits its
    reference recorded (`directory`/logits.npy): the same argmax everywhere, and their largest
    difference, which each caller holds to its own bound."""
    ids = np.load(directory / "input_ids.npy")
    reference = np.load(directory / "logits.npy")
    logits = np.asarray(model.apply(variables, jnp.asarray(ids, jnp.int32)))
    assert np.array_equal(np.argmax(logits, axis=-1), np.argmax(reference, axis=-1))
    return float(np.max(np.abs(logits - reference)))


BIASED_SEEDS = 8
"""The biased MLPs' declared draws of ids against the reference's logits (check 1), sized by `seeds_for`
paired with Dew's logits on the CPU."""


ACCURATE_SEEDS = 8
"""The accurate-policy site's declared check-1 seeds, sized by `seeds_for` paired on a GPU."""


def a_float32_decoder_under_the_accurate_policy_is_as_exact_as_transformers_on_a_gpu(
        fixture: str = "qwen3-tiny"):
    """A float32 decoder under a run's ACCURATE precision policy (`generation.run_precision`, ledger
    2500) multiplies every product that states no precision in IEEE float32, forward and backward: on a
    GPU its logits and its cross entropy's gradient of every parameter, one program computing both, are as
    exact as transformers' float32 ones, all from transformers' float64 ones, JAX's own default (TF32
    there, as JAX documents) cleared first (row 5275: no GPU check held a whole model's gradients). The
    policy sets the products' precision; the decoder's float32 dtype keeps their operands float32. Each
    gradient is read in the release's layout (`WeightLayout.export`). Check 1 over drawn ids of the
    fixture's shape: Qwen3's and Llama's (`fixture`), whose gradients XLA's GEMM fusion miscompiled
    (row 5275)."""
    import torch
    from interop_support import dew_next_token_loss, token_draw
    from transformers import AutoModelForCausalLM

    from _dew_torch.precision import float64, float64_twin
    from dew.nn.kernels import generation
    from dew.nn.numerics import ACCURATE

    directory = FIXTURES / fixture
    ids = np.load(directory / "input_ids.npy")
    with ahead_on_the_host():
        # Loaded on the host in a GPU tier prepare, which computes nothing on its GPU (rows 7858, 7859), its
        # weights host arrays (`on_host`), the step's inputs (`ahead_arm`).
        loaded = Pretrained.load(str(directory), dtype="float32", on_host=True)
    reference = AutoModelForCausalLM.from_pretrained(directory, attn_implementation="eager").eval()
    wide = float64_twin(reference)
    named = dict(reference.named_parameters())
    layouts = {layout.name: layout for layout in loaded.weight_layouts if layout.name in named}

    # One program of the logits and the gradients, compiled under the policy as a run under it compiles,
    # through the arms' own path (`ahead_arm`): a GPU tier part's prepare holds it, its run launches it
    # (row 11744: compiled here ahead, its executable was no arm's, so the prepare kept none). It reads the
    # model alone, its variables an input, so one statement names it in the prepare and the run (`arm_role`:
    # the load, whose source is a path, and its weights, placed on one device or another, are none).
    model, variables = loaded.model, loaded.variables

    def step(variables, ids):
        return jax.value_and_grad(dew_next_token_loss, argnums=2, has_aux=True)(model, variables,
                                                                               variables["params"], ids)

    label = f"float32 {fixture} logits and gradients, its step"
    stepped = ahead_arm(jax.jit(step), label)
    if tier_wire.preparing():
        from arm_store import armed
        from store_wire import COMPILED

        # A GPU tier part's prepare runs no arm of the site below (a host arm's, `as_given`'s): its program is
        # held at a draw's shape here, which the store holds, and its run launches it.
        with jax.default_matmul_precision(None), generation.run_precision(ACCURATE):
            stepped(variables, np.asarray(ids, np.int32))
        assert COMPILED.get().holds(armed(label))

    @as_given
    def ours(ids):
        with jax.default_matmul_precision(None), generation.run_precision(ACCURATE):
            (_, logits), grads = stepped(variables, np.asarray(ids, np.int32))
        return {"logits": np.asarray(logits, np.float64),
                **{name: np.asarray(layout.export({"params": grads}), np.float64).reshape(named[name].shape)
                   for name, layout in layouts.items()}}

    def transformers(model, precision):
        @as_given
        def run(ids):
            model.zero_grad(set_to_none=True)
            tokens = torch.from_numpy(np.asarray(ids, np.int64))
            with precision():
                out = model(tokens, labels=tokens)
                out.loss.backward()
                held = dict(model.named_parameters())
                return {"logits": out.logits.detach().double().numpy(),
                        **{name: held[name].grad.double().numpy() for name in layouts}}
        return run

    assert_as_exact(ours, transformers(reference, contextlib.nullcontext),
                    token_draw(0x0A3, reference.config.vocab_size, ids.shape),
                    # Its fixture's: both fixtures' cells share one GPU flow's store of sites.
                    f"float32 {fixture} logits and gradients", seeds=ACCURATE_SEEDS,
                    truth_fn=transformers(wide, float64))


def _respelled(name, tmp_path, edit):
    """The fixture's checkpoint under the config `edit` returns from its own."""
    return respelled(FIXTURES / name, tmp_path / name, edit)


def _reference_logits(name, directory):
    """The reference logits the fixture shipped, beside what `directory` loads to."""
    model, variables = fp32_decoder(directory)
    ids = np.load(FIXTURES / name / "input_ids.npy")
    return np.asarray(model.apply(variables, ids)), np.load(FIXTURES / name / "logits.npy")


def _without(*fields):
    return lambda config: {key: value for key, value in config.items() if key not in fields}


_YARN_SOURCES = (
    ("deepseek-v2-tiny", 10000.0),
    ("deepseek-v3-tiny", 10000.0),
    ("deepseek-v32-tiny", 10000.0),
    ("gpt-oss-tiny", 150000.0),
)


@attending("reference")
@pytest.mark.parametrize("name, edit", [
    # Gemma3TextConfig: GELU, global base 1e6 and local 1e4 by default.
    ("gemma3-tiny", _without("rope_parameters", "hidden_activation", "attn_logit_softcapping")),
    # Gemma2Config: GELU and a final cap of 30 by default.
    ("gemma2-tiny", _without("hidden_activation", "final_logit_softcapping")),
    # Olmo3Config: a record per kind at its default_theta of 500000.
    ("olmo3-tiny", _without("rope_parameters")),
    # A flat llama3 record whose base sits beside it, in either field.
    ("llama31-tiny", lambda config: {**config, "rope_theta": config["rope_parameters"]["rope_theta"],
                                     "rope_parameters": {key: value for key, value
                                                         in config["rope_parameters"].items()
                                                         if key != "rope_theta"}}),
    ("llama31-tiny", lambda config: {**_without("rope_parameters")(config),
                                     "rope_theta": config["rope_parameters"]["rope_theta"],
                                     "rope_scaling": {key: value for key, value
                                                      in config["rope_parameters"].items()
                                                      if key != "rope_theta"}}),
    # Gemma4TextConfig installs proportional full-layer rotary at 1e6 and plain
    # sliding rotary at 1e4 for an absent or null record, and GELU by default.
    ("gemma4-moe-tiny", _without("rope_parameters", "hidden_activation")),
    ("gemma4-moe-tiny", lambda config: {**config, "rope_parameters": None}),
    # A whole-head factor of 1 on the sliding layers' plain record, which the family reads.
    ("gemma4-moe-tiny", lambda config: {**config, "rope_parameters": {
        **config["rope_parameters"], "sliding_attention": {
            **config["rope_parameters"]["sliding_attention"], "partial_rotary_factor": 1.0}}}),
    # Phi3Config replaces rope_parameters with a legacy rope_scaling whole, and
    # its own original_max_position_embeddings replaces the record's.
    ("phi3-tiny", lambda config: {**config, "rope_parameters": {"rope_type": "default", "rope_theta": 500.0},
                                  "rope_scaling": {**config["rope_parameters"],
                                                   "original_max_position_embeddings": 16}}),
    # OLMo 3's class folds a legacy rope_scaling into the full layers' record.
    ("olmo3-yarn-tiny", lambda config: {
        **config,
        "rope_parameters": {**config["rope_parameters"],
                            "full_attention": {"rope_type": "default", "rope_theta": 500000.0}},
        "rope_scaling": {key: value for key, value in config["rope_parameters"]["full_attention"].items()
                         if key != "rope_theta"}}),
    # DeepSeek and GPT OSS read a legacy YaRN entry at the stated flat base.
    *[(name, lambda config: {
        **_without("rope_parameters")(config),
        "rope_theta": config["rope_parameters"]["rope_theta"],
        "rope_scaling": {**_without("rope_theta", "rope_type", "type")(config["rope_parameters"]),
                         "type": "yarn"}})
      for name, _ in _YARN_SOURCES],
    # An unstated base takes the family's own default, not another family's.
    *[(name, lambda config: {**config,
                            "rope_parameters": _without("rope_theta")(config["rope_parameters"])})
      for name, _ in _YARN_SOURCES],
    ("gpt-oss-tiny", lambda config: {
        **config, "rope_parameters": _without("factor")(config["rope_parameters"])}),
    # The Nemotron-H releases that carry their own remote code name the head width attention_head_dim.
    ("nemotron-h-tiny", lambda config: {**_without("head_dim")(config),
                                        "attention_head_dim": config["head_dim"]}),
    # NemotronHConfig reads a legacy name over the field's own where a config states both
    # (configuration_nemotron_h.py:145-162).
    ("nemotron-h-tiny", lambda config: {**config, "mamba_n_groups": config["n_groups"],
                                        "n_groups": 2 * config["n_groups"]}),
    ("llada-tiny", _without("n_kv_heads", "head_dim")),
    # Glm4MoeConfig fills an absent factor with half the head, the fixture's own.
    ("glm4-moe-tiny", lambda config: {**_without("partial_rotary_factor")(config),
                                      "rope_parameters": _without("partial_rotary_factor")(
                                          config["rope_parameters"])}),
    # MiMoV2FlashConfig installs per-kind bases 5e6 and 1e4 at a factor of 0.334 for an absent record.
    ("mimo-v2-flash-tiny", _without("rope_parameters")),
    ("llada-tiny", lambda config: {
        **_without("n_layers", "activation_type")(config),
        "num_layers": config["n_layers"], "hidden_activation": config["activation_type"]}),
])
def test_a_source_spelled_another_way_computes_the_reference_logits(name, edit, tmp_path):
    """A source that leaves its config class's defaults unstated, or spells
    its rope another way the class reads, loads to the model the fully
    spelled fixture is, and computes the reference's logits."""
    ours, theirs = _reference_logits(name, _respelled(name, tmp_path, edit))
    assert np.max(np.abs(ours - theirs)) < 1e-4


@attending("reference")
def test_a_plain_rotary_gpt_oss_exports_a_plain_record_that_reloads_to_its_logits(tmp_path):
    """GptOssConfig reads an omitted rope record as YaRN; a GPT OSS loaded with a plain one exports a
    plain one, which reloads to the logits it computed."""
    directory = _respelled("gpt-oss-tiny", tmp_path / "plain", lambda config: {
        **config, "rope_parameters": {"rope_type": "default",
                                      "rope_theta": config["rope_parameters"]["rope_theta"]}})
    ids = np.load(FIXTURES / "gpt-oss-tiny" / "input_ids.npy")
    model, variables = fp32_decoder(directory)
    PretrainedDecoder.from_model(model, variables).save(tmp_path / "export")
    restored, restored_variables = fp32_decoder(tmp_path / "export")
    np.testing.assert_array_equal(np.asarray(restored.apply(restored_variables, ids)),
                                  np.asarray(model.apply(variables, ids)))


CLASS_DEFAULTED = ("deepseek-v2-tiny", "deepseek-v3-tiny", "gpt-oss-tiny", "mistral-tiny", "mixtral-tiny",
                   "ministral-tiny", "llama4-tiny", "modernbert-tiny", "qwen2-tiny", "qwen2-moe-tiny",
                   "qwen3-tiny", "qwen3-moe-tiny", "gemma2-tiny", "gemma3-tiny", "olmo3-tiny", "phi3-tiny",
                   "glm4-moe-tiny", "muse-glimmer-text-tiny")
"""Fixtures of families whose transformers config class states their defaults."""
_IDENTITY = frozenset({"model_type", "architectures", "transformers_version", "dtype", "torch_dtype",
                       "auto_map", "_name_or_path"})


def _class_fills(name):
    """For each field of the fixture's transformers config class, what the class fills it with where
    the fixture's config leaves it out, everything else as stated: a fixed default, or one derived
    from the other fields (a layer pattern from the layer count). Each is a JSON value a file could
    state."""
    from huggingface_hub.errors import StrictDataclassClassValidationError
    from transformers import CONFIG_MAPPING

    config = fixture_config(name)
    cls = CONFIG_MAPPING[config["model_type"]]
    stated = {field: value for field, value in config.items() if field not in _IDENTITY}
    fills = {}
    for field in cls().to_dict():
        if field in _IDENTITY or field.startswith("_"):
            continue
        try:
            filled = cls(**{key: value for key, value in stated.items() if key != field}).to_dict().get(field)
        except (ValueError, StrictDataclassClassValidationError):
            continue  # the class refuses the config without it: there is no fill to read
        if json.loads(json.dumps(filled, default=lambda value: None)) == filled:
            fills[field] = filled
    return fills


def _translated(config):
    """The decoder a config translates to, or the refusal's kind where the translation refuses it or
    finds a field it requires missing."""
    try:
        return translate_config(config)
    except (ValueError, KeyError) as refused:
        return type(refused)


@attending("reference")
@pytest.mark.parametrize("name, theta", [
    ("llama31-tiny", 10000.0),
    *_YARN_SOURCES,
])
def test_a_plain_rope_scaling_clears_the_ramp_rope_parameters_names(tmp_path, name, theta):
    """The mixin replaces rope_parameters with a stated rope_scaling whole,
    so an explicit plain rope_scaling over a ramp is plain rope at the
    family's default base, as that spelling stated alone is. A family
    whose mixer reads one rope entry refuses per-kind records through the
    same loader, and GPT-OSS, whose mixer reads YaRN alone, other ramps."""
    plain = {"rope_type": "default"}
    conflicting = _respelled(name, tmp_path / "conflicting",
                             lambda config: {**config, "rope_scaling": plain})
    alone = _respelled(name, tmp_path / "alone",
                       lambda config: {**config, "rope_parameters": {**plain, "rope_theta": theta}})
    ids = np.load(FIXTURES / name / "input_ids.npy")
    logits = [np.asarray(model.apply(variables, ids))
              for model, variables in (fp32_decoder(conflicting), fp32_decoder(alone))]
    np.testing.assert_array_equal(*logits)
    reference = np.load(FIXTURES / name / "logits.npy")
    assert not np.array_equal(logits[0], reference)
    if name == "llama31-tiny":
        assert np.max(np.abs(logits[0] - reference)) > 1e-3
    else:
        llama3 = {"rope_type": "llama3", "factor": 4.0, "low_freq_factor": 1.0,
                  "high_freq_factor": 4.0, "original_max_position_embeddings": 16}
        # DeepSeek's latent attention takes Llama 3.1's ramp beside YaRN's; GPT-OSS's reads YaRN alone.
        for index, entry in enumerate((*(llama3,) * name.startswith("gpt-oss"),
                                       {"full_attention": plain, "sliding_attention": plain})):
            unsupported = _respelled(name, tmp_path / f"unsupported-{index}",
                                      lambda config, entry=entry: {**config, "rope_scaling": entry})
            with pytest.raises(ValueError):
                fp32_decoder(unsupported)


FP32_SEEDS = 8
"""The hybrid and classic families' declared draws of ids against transformers' logits (check 1), sized by
`seeds_for` paired with Dew's logits on the CPU."""


@attending("reference")
@pytest.mark.parametrize("name", [name for name in TINY + ROUTED + HYBRID if name not in (
    'bloom-tiny',
    'falcon-mha-tiny',
    'falcon-tiny',
    'gpt-neo-tiny',
    'gpt-neox-tiny',
    'gpt2-tiny',
    'gptj-tiny',
    'opt-tiny',
    'phi-tiny',
    'phi3-tiny',
)])
def test_fp32_logits_match_the_reference_implementation(name):
    """The parity claim: transformers' logits, our logits, same weights. A hybrid or classic family's
    are on par with transformers' run in the test from its float64 twin's over drawn ids (check 1),
    with its argmax on the first draw; every other family's within 1e-4 of the recorded logits, with
    their argmax."""
    directory = FIXTURES / name
    model, variables = fp32_decoder(directory)
    if name in HYBRID + CLASSIC:
        draw = fixture_ids(directory)
        theirs, truth = transformers_arms(transformers_model(directory), causal_logits)
        assert_as_exact(lambda ids: model.apply(variables, ids), theirs, draw, f"{name} logits",
                        seeds=FP32_SEEDS, truth_fn=truth)
        (ids,) = draw(0)
        reference = theirs(ids)
    else:
        ids = np.load(directory / "input_ids.npy")
        reference = np.load(directory / "logits.npy")
    logits = np.asarray(model.apply(variables, jnp.asarray(ids, jnp.int32)))
    if name not in HYBRID + CLASSIC:
        difference = float(np.max(np.abs(logits - reference)))
        assert difference < 1e-4, f"max |logit difference| {difference:.3e}"
    assert np.array_equal(np.argmax(logits, axis=-1), np.argmax(reference, axis=-1))


def causal_logits(model, ids):
    """A transformers causal LM's logits over `ids`, uncached (a `transformers_arms` run)."""
    return model(ids, use_cache=False).logits


HYBRID_SEEDS = 8
"""The Nemotron-H exports' declared draws of ids against transformers' logits over the fixture (check 1),
sized by `seeds_for` paired with the export's logits on the CPU."""


def biased_qwen3(rng):
    """The qwen3-tiny shape with the q/k/v/o biases its own config leaves off.

    nn.Dense starts a bias at zero, and zeros would let a mismapped bias name
    through the round-trip, so every bias gets its own draw.
    """
    config = {**translate_config(fixture_config("qwen3-tiny")), 'attention_bias': True}
    built = {**config, 'dtype': 'float32'}
    model = models.build('causal_transformer', **built)
    leaves, structure = jax.tree_util.tree_flatten_with_path(
        nn.unbox(model.init(rng, jnp.zeros((1, 4), jnp.int32))))
    return model, jax.tree_util.tree_unflatten(structure, [
        jax.random.normal(jax.random.fold_in(rng, index), leaf.shape, leaf.dtype) * 0.2
        if path[-1].key == 'bias' else leaf
        for index, (path, leaf) in enumerate(leaves)])


def transformers_logits(export, ids, tmp_path):
    """What transformers computes for `ids` on the checkpoint at `export`."""
    script = """
import sys
import numpy as np, torch
from transformers import AutoModelForCausalLM
directory, ids_path, out = sys.argv[1:4]
model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32)
model.eval()
model.set_attn_implementation("eager")
with torch.no_grad():
    logits = model(input_ids=torch.from_numpy(np.load(ids_path).astype(np.int64))).logits
np.save(out, logits.to(torch.float32).numpy())
"""
    ids_path, out = tmp_path / "ids.npy", tmp_path / "theirs.npy"
    np.save(ids_path, ids)
    subprocess.run([sys.executable, "-c", script, str(export), str(ids_path), str(out)],
                   check=True, capture_output=True)
    return np.load(out)


def assert_transformers_reads_the_export(model, variables, export, tmp_path) -> None:
    """`model`'s export to `export` is a checkpoint transformers reads, computing Dew's logits over the
    Qwen3 fixture's ids."""
    PretrainedDecoder.from_model(model, variables).save(export)
    ids = np.load(FIXTURES / "qwen3-tiny" / "input_ids.npy")
    ours = np.asarray(model.apply(variables, jnp.asarray(ids, jnp.int32)))
    difference = float(np.max(np.abs(transformers_logits(export, ids, tmp_path) - ours)))
    assert difference < 1e-4, f"max |logit difference| {difference:.3e}"


@attending("reference")
def test_our_export_loads_in_transformers_with_the_same_logits(tmp_path):
    """The export is a real HF checkpoint: transformers reads it and agrees."""
    model, variables = fp32_decoder(FIXTURES / "qwen3-tiny")
    assert_transformers_reads_the_export(model, variables, tmp_path / "exported", tmp_path)


@attending("reference")
def test_a_biased_qwen3_export_carries_its_biases_into_transformers(tmp_path, rng):
    """Qwen3Attention builds q, k, v and o with bias=config.attention_bias
    (modeling_qwen3.py:225-236), so the reference applies the biases where dew
    does and a biased export is a checkpoint it reads."""
    model, variables = biased_qwen3(rng)
    export = tmp_path / "biased"
    assert_transformers_reads_the_export(model, variables, export, tmp_path)

    again, reloaded = fp32_decoder(export)
    assert again == model
    for path, leaf in flat_tree(reloaded["params"]).items():
        assert np.array_equal(np.asarray(leaf), np.asarray(flat_tree(variables["params"])[path])), path


MIXED = ("sliding_attention", "full_attention")


def _diffusion_fp32(name):
    """A tiny diffusion fixture as a model plus variables, mask id stored on
    the model the way the backbone holds it."""
    from safetensors.numpy import load_file

    directory = FIXTURES / name
    config = translate_config(fixture_config(name))
    assert config["mask_token_id"] == 120
    model = models.build("causal_transformer", config, dtype="float32")
    assert model.mask_token_id == 120
    variables = translate_weights(load_file(str(directory / "model.safetensors")), config)
    return (model, variables, np.load(directory / "input_ids.npy"),
            np.load(directory / "logits.npy"), np.load(directory / "logits_f64.npy"))


LLADA_MOE = ('llada-moe-tiny', 'llada-moe-v2-tiny', 'llada2-tiny', 'llada21-tiny', 'llada22-tiny')


@pytest.fixture(scope='module', params=LLADA_MOE)
@attending("reference")
def llada_moe_source(request):
    """A LLaDA-MoE release's synthetic checkpoint, its forward's fields (`llada_fields`), one of its
    recording's draws for a single forward, and its recording of the release over seeds
    (tools/llada_moe_reference.py, `record_case`)."""
    name = request.param
    source = Pretrained.load(FIXTURES / name, dtype='float32')
    path = FIXTURES / name / 'released.npz'
    return name, source, llada_draw(0, source.model.vocab_size)['ids'], llada_fields(name, 2, 16), (
        recording(path), declared_seeds(path)[name])


def assert_released_logits(name, source, fields, recorded, forward, label):
    """`forward(ids)` as exact as the release's fp32 forward over its recording's seeds (check 1), both
    measured from the release run in float64, held through Dew's own float64 forward to the recorded
    truth's sketch (`indexed_recording`)."""
    from reference_error import indexed_recording, widened

    stored, seeds = recorded
    wide_model, wide_variables = source.model.clone(dtype=jnp.float64), widened(source.variables)
    wide = jax.jit(lambda ids: {'logits': wide_model.apply(wide_variables, ids, **fields)})
    draw, reference, truth = indexed_recording(
        stored, name, seeds, inputs_of=lambda seed: llada_draw(seed, source.model.vocab_size),
        truth_fn=lambda inputs: wide(inputs['ids']))
    assert_as_exact(lambda index, inputs: {'logits': forward(inputs['ids'])}, reference, draw,
                    f'{name} {label}', seeds=seeds, truth_fn=truth)


def llada22_routes(source, tokens, **fields) -> dict:
    """Each routed layer's chosen experts `[B, S, top_k]`, sorted, for `tokens` under `fields`: one
    compiled program a shape, where an eager call ran its layers op by op, nine calls 131 s (row 11914)."""
    routed = jax.jit(lambda variables, tokens, fields: source.model.apply(variables, tokens, **fields,
                                                                         mutable=['router']))
    _, state = routed(source.variables, jnp.asarray(tokens, jnp.int32), fields)
    return {layer: np.sort(np.asarray(values['mlp']['gate']['indices'][0]), axis=-1)
            for layer, values in state['router'].items()}


@attending("reference")
def test_llada22_block_routing_is_each_requests_own():
    """LLaDA2.2 routes each block of `block_size` places together. The release cuts its blocks from
    the batch flattened into one stream, so there a row's experts depend on the rows beside it; Dew
    numbers each request's blocks over its own real tokens (`numbered_blocks`), the release's blocks
    wherever a row is whole blocks (the recorded draws). Two requests 6 and 9 tokens long, neither a
    whole number of 4-token blocks, batched with left padding, route every real token to the experts
    it routes to alone: their blocks do not meet, and the padding votes for none. (The recorded draws
    are two 16-token rows, whole blocks, where Dew's routing is the release's.) Eight requests of
    5 to 15 tokens make the stream's blocks straddle rows and padding throughout."""
    source = Pretrained.load(FIXTURES / 'llada22-tiny', dtype='float32')
    assert source.model.mixture.routing_block == 4
    vocabulary = source.model.vocab_size
    requests = [llada_draw(seed, vocabulary)['ids'][seed % 2, :length]
                for seed, length in enumerate((6, 9, 5, 11, 7, 13, 10, 15), start=1)]
    width = max(len(request) for request in requests)
    padded = np.stack([np.pad(request, (width - len(request), 0)) for request in requests])
    valid = np.stack([np.arange(width) >= width - len(request) for request in requests])
    batched = llada22_routes(source, padded, attention_mask=jnp.asarray(valid))
    assert batched
    for row, request in enumerate(requests):
        alone = llada22_routes(source, request[None])
        for layer, chosen in alone.items():
            np.testing.assert_array_equal(batched[layer][row, width - len(request):], chosen[0],
                                          err_msg=f'request {row}, {layer}')


@attending("reference")
@pytest.mark.parametrize('derived', [False, True], ids=['source-layout', 'native-layout'])
def test_llada_moe_trained_exports_reload_and_run(llada_moe_source, tmp_path, derived):
    name, source, ids, fields, _ = llada_moe_source
    model, variables = source.model, source.variables
    loss, gradients = jax.value_and_grad(lambda params: jnp.mean(model.apply(
        {**variables, 'params': params}, ids, **fields) ** 2))(variables['params'])
    assert np.isfinite(loss) and all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradients))
    trained = {**variables, 'params': jax.tree.map(lambda p, g: p - 0.01 * g,
                                                 variables['params'], gradients)}
    before = model.apply(variables, ids, **fields)
    after = model.apply(trained, ids, **fields)
    # The update moves the logits, so the reload below, the trained model's bit for bit, could not pass
    # holding the source's values.
    assert not np.array_equal(np.asarray(after), np.asarray(before))
    if derived:
        PretrainedDecoder.from_model(model, trained).save(tmp_path)
    else:
        source.save(tmp_path, variables=trained, max_shard_size='30KB')
    reloaded = Pretrained.load(tmp_path, dtype='float32')
    actual = jax.jit(lambda tokens: reloaded.model.apply(reloaded.variables, tokens, **fields))
    expected = jax.jit(lambda tokens: model.apply(trained, tokens, **fields))
    # Saving and loading is an identity, so the reference is exact at every draw: each its seed's own
    # (`llada_draw`), so a sizing's seeds draw too.
    def drawn(seed):
        return (llada_draw(seed, model.vocab_size)['ids'],)

    assert_as_exact(as_given(actual), as_given(expected), drawn, name + ' trained export', seeds=8,
                    truth_fn=as_given(lambda tokens: np.asarray(expected(tokens), np.float64)))
    prompt = ids[:1, :4]
    generated = reloaded.text_generation()(prompt, 4, key=7, steps=3).host().tokens
    np.testing.assert_array_equal(generated[:, :4], prompt)
    assert generated.shape == (1, 8) and np.all(generated[:, 4:] != model.mask_token_id)


@pytest.fixture(scope='module')
@attending("reference")
def glm5_next_source():
    return Pretrained.load(FIXTURES / 'glm5-next-tiny', dtype='float32')


@attending("reference")
def test_glm5_prediction_index_reuse_does_not_change_forward_or_sft(glm5_next_source):
    source = glm5_next_source
    ids = jnp.asarray(np.load(source.source / "input_ids.npy")[:, :6], jnp.int32)
    enabled = source.model
    disabled = enabled.clone(index_share_for_mtp_iteration=False)

    def loss(model, variables):
        variables = {**source.variables, "params": variables}
        hidden = model.apply(variables, ids, method="hidden_states")
        predicted = model.apply(variables, hidden, ids, train=True, method="mtp_logits")[0]
        return jnp.mean(predicted ** 2)

    expected, expected_grad = jax.jit(jax.value_and_grad(lambda p: loss(disabled, p)))(
        source.variables["params"]
    )
    actual, actual_grad = jax.jit(jax.value_and_grad(lambda p: loss(enabled, p)))(source.variables["params"])
    np.testing.assert_array_equal(actual, expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual_grad), jax.tree.leaves(expected_grad), strict=True
    ):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)
    np.testing.assert_array_equal(enabled.apply(source.variables, ids), disabled.apply(source.variables, ids))


def assert_padded_speculation_is_greedy(source) -> None:
    """Three left-padded rows of a source's recorded ids (0, 2 and 4 pads) generate the same seven
    greedy tokens, lengths and terminations under speculation (`Speculative(block=3)`) as without."""
    from dew.nn.inputs import ModelInputs
    from dew.sampling import Sampling, Speculative

    tokens = np.load(source.source / "input_ids.npy")[[0, 1, 0], :5].copy()
    valid = np.arange(5)[None, :] >= np.asarray([0, 2, 4])[:, None]
    tokens[~valid] = 0
    inputs = ModelInputs(jnp.asarray(tokens), {"attention_mask": jnp.asarray(valid)})
    task = source.text_generation(sampling=Sampling(temperature=0))
    ordinary = task(inputs, max_new_tokens=7, key=0).host()
    speculative = task(inputs, max_new_tokens=7, key=0,
                       sampling=replace(task.sampling, strategy=Speculative(block=3))).host()
    np.testing.assert_array_equal(speculative.tokens, ordinary.tokens)
    np.testing.assert_array_equal(speculative.lengths, ordinary.lengths)
    np.testing.assert_array_equal(speculative.terminated, ordinary.terminated)


@attending("reference")
def test_glm5_prediction_index_reuse_preserves_public_padded_greedy_generation(glm5_next_source):
    assert_padded_speculation_is_greedy(glm5_next_source)


@attending("reference")
@pytest.mark.check1_shards(seeds=8, per_task=2)
def test_glm5_next_prefill_and_token_steps_match_parallel(glm5_next_source):
    """A prefill and single-token steps on par with the parallel forward at each step's width from float64
    over drawn rows that clear its indexer's and its routing's selections (check 1, ledger 2739)."""
    assert_decodes_as_it_scores(glm5_next_source, "glm5_next decode", seeds=GLM5_DECODE_SEEDS, prefill=4,
                                length=12, salt=0x2739)


GLM5_DECODE_SEEDS = 8
"""GLM-5 next's cached decode's declared check-1 seeds, sized by `seeds_for` on armada."""


def nemotron_step_source(directory, *, seed: int = 7):
    """The latent-MoE fixture with Nemotron 3 Ultra's prediction step, one
    depth of an attention block and a routed latent block
    (mtp_layers_block_type [attention, moe]), its tensors drawn under the
    released names `mtp.layers.{0,1}.*` (vLLM nemotron_h_mtp.py), written to
    `directory`; and the reference: transformers' own blocks composed as
    vLLM composes the step, at `dtype`, its trunk loaded once a dtype."""
    import torch
    from safetensors.numpy import load_file, save_file
    from transformers.models.nemotron_h import modeling_nemotron_h as reference
    from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

    source = FIXTURES / "nemotron-h-moe-latent-tiny"
    hf = {**fixture_config("nemotron-h-moe-latent-tiny"), "num_nextn_predict_layers": 1,
          "mtp_layers_block_type": ["attention", "moe"]}
    trunk = hf["layers_block_type"]
    # The step's blocks are built as layers past the trunk, as vLLM builds them.
    extended = NemotronHConfig.from_dict({**NemotronHConfig.from_pretrained(str(source)).to_dict(),
                                          "layers_block_type": [*trunk, "full_attention", "moe"]})
    extended._attn_implementation, extended._experts_implementation = "eager", "eager"
    torch.manual_seed(seed)
    step = torch.nn.ModuleDict({
        "enorm": reference.NemotronHRMSNorm(hf["hidden_size"], eps=hf["layer_norm_epsilon"]),
        "hnorm": reference.NemotronHRMSNorm(hf["hidden_size"], eps=hf["layer_norm_epsilon"]),
        "eh_proj": torch.nn.Linear(2 * hf["hidden_size"], hf["hidden_size"], bias=False),
        "attention": reference.NemotronHBlock(extended, layer_idx=len(trunk)),
        "moe": reference.NemotronHBlock(extended, layer_idx=len(trunk) + 1),
        "final_layernorm": reference.NemotronHRMSNorm(hf["hidden_size"], eps=hf["layer_norm_epsilon"]),
    })
    with torch.no_grad():
        for parameter in step.parameters():
            parameter.normal_(0.0, 0.3)
        bias = step["moe"].mixer.gate.e_score_correction_bias
        bias.copy_(torch.linspace(-0.4, 0.4, hf["n_routed_experts"]))
    names = {"enorm.weight": "mtp.layers.0.enorm.weight", "hnorm.weight": "mtp.layers.0.hnorm.weight",
             "eh_proj.weight": "mtp.layers.0.eh_proj.weight",
             "final_layernorm.weight": "mtp.layers.1.final_layernorm.weight"}
    tensors = load_file(str(source / "model.safetensors"))
    for name, tensor in step.state_dict().items():
        block, _, rest = name.partition(".")
        stored = tensor.to(torch.float32).numpy()
        if name in names:
            tensors[names[name]] = stored
        elif rest.startswith("mixer.experts."):
            # The release stores one tensor per expert.
            projection = rest.removeprefix("mixer.experts.")
            for expert, matrix in enumerate(stored):
                tensors[f"mtp.layers.1.mixer.experts.{expert}.{projection}.weight"] = matrix
        else:
            tensors[f"mtp.layers.{0 if block == 'attention' else 1}.{rest}"] = stored
    directory.mkdir()
    save_file(tensors, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps(hf))

    models = {}

    def logits(ids, dtype):
        if dtype not in models:
            models[dtype] = reference.NemotronHForCausalLM.from_pretrained(str(source), dtype=dtype).eval()
            # The eager experts run in float64, where torch's grouped matmul does not.
            models[dtype].config._experts_implementation = "eager"
        model, depth = models[dtype], step.to(dtype)
        with torch.no_grad():
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
            fused = depth["eh_proj"](torch.cat([depth["enorm"](model.model.embeddings(ids[:, 1:])),
                                                depth["hnorm"](hidden)], dim=-1))
            positions = torch.arange(fused.shape[1])[None]
            mask = reference.create_causal_mask(config=extended, inputs_embeds=fused, attention_mask=None,
                                                past_key_values=None, position_ids=positions)
            out = depth["moe"](depth["attention"](fused, attention_mask=mask, position_ids=positions))
            return model.lm_head(depth["final_layernorm"](out)).double().numpy()
    return logits


STEP_SEEDS = 8
"""The prediction step's declared draws of ids against the composed reference's logits (check 1), sized
by `seeds_for` paired with Dew's step on the CPU."""


@attending("reference")
def test_a_nemotron_h_prediction_step_loads_computes_the_reference_and_trains(tmp_path):
    """Nemotron 3 Ultra's prediction step over the latent-MoE fixture loads as
    `mtp_0`: the attention block's mixer and pre-norm, the routed block in
    its feed-forward slot, the step's input maps and final norm. Its logits
    are on par with what transformers' own blocks give composed as vLLM
    composes the step, from its float64 run, over drawn ids (check 1); and
    the LM objective's `mtp_weight` trains the step's weights."""
    import torch

    from _dew_torch.precision import float64

    reference = nemotron_step_source(tmp_path / "ultra-step")
    model, variables = fp32_decoder(tmp_path / "ultra-step")
    depth = variables["params"]["mtp_0"]
    assert set(depth) == {"enorm", "hnorm", "eh_proj", "block", "final_norm"}
    assert {"input_layernorm", "self_attn", "post_attention_layernorm", "mlp"} <= set(depth["block"])
    assert depth["block"]["mlp"]["experts"]["up_proj"]["kernel"].shape[0] == 8
    assert "mtp_0" in variables["moe"]

    draw = fixture_ids(FIXTURES / "nemotron-h-moe-latent-tiny")

    def step_logits(ids):
        return prediction_logits(model, variables, ids)

    @as_given
    def fp32(ids):
        return reference(torch.from_numpy(np.asarray(ids, np.int64)), torch.float32)

    @as_given
    def truth(ids):
        with float64():
            return reference(torch.from_numpy(np.asarray(ids, np.int64)), torch.float64)

    assert_as_exact(step_logits, fp32, draw, "nemotron-h prediction step logits", seeds=STEP_SEEDS,
                    truth_fn=truth)
    (ids,) = draw(0)
    assert np.array_equal(np.argmax(np.asarray(step_logits(ids)), -1), np.argmax(fp32(ids), -1))

    import optax

    from dew.objectives.lm import LMObjective
    from dew.training import Layout, Trainer

    objective = LMObjective(model, ids.shape[1] - 1, mtp_weight=0.5, variables=variables)
    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)), checkpoints=None,
                      tracker=None)
    state, _, _ = trainer.place()
    before = jax.device_get(state.variables["params"]["mtp_0"])
    batch = {"text": jnp.asarray(np.tile(ids, (max(1, jax.device_count() // len(ids)), 1)), jnp.int32)}
    trained, *_ = trainer.compile(state, batch)(state, batch)
    moved = jax.tree.map(lambda old, new: bool(np.any(old != np.asarray(new))), before,
                         jax.device_get(trained.variables["params"]["mtp_0"]))
    assert all(jax.tree.leaves(moved)), moved


def test_a_decoder_of_the_default_feed_forward_width_exports(tmp_path):
    """A decoder that leaves its feed-forward width unstated computes four times its residual's, which its
    export states, so the export reads back the model it was (`refuse_lossy_export`, ledger 3065): its
    logits after a round trip are its own."""
    from dew.interop.pretrained import Pretrained, PretrainedDecoder
    from dew.registry import models

    model = models.build("causal_transformer", vocab_size=64, emb_features=32, num_layers=2, num_heads=4,
                         max_seq_len=16, dtype="float32")
    assert model.mlp_features is None
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 4), jnp.int32)))
    PretrainedDecoder.from_model(model, variables).save(tmp_path)
    back = Pretrained.load(tmp_path, dtype="float32")
    ids = jnp.arange(8, dtype=jnp.int32)[None]
    np.testing.assert_array_equal(np.asarray(back.model.apply(back.variables, ids)),
                                  np.asarray(model.apply(variables, ids)))


@pytest.mark.parametrize("fixture", ["qwen2-tiny", "qwen3-tiny"])
def test_a_qwen_configs_layers_are_its_transformers_class_layers_without_importing_it(fixture):
    """Dew reads a Qwen config's layer kinds by its own rule (`native_layer_types`, ledger 2746), the
    rule its transformers class builds them by, over every way a config states its window: on or off,
    a window stated, null or left to the class, a first windowed layer stated or left to it."""
    from transformers import AutoConfig

    from dew.interop import decoder_parts

    config = json.loads((FIXTURES / fixture / "config.json").read_text())
    base = {name: value for name, value in config.items()
            if name not in ("layer_types", "max_window_layers", "use_sliding_window", "sliding_window")}
    for windowed in (False, True):
        for window in ({}, {"sliding_window": None}, {"sliding_window": 8}):
            for first in ({}, {"max_window_layers": 2}, {"max_window_layers": 30}):
                stated = {**base, "num_hidden_layers": 32, "use_sliding_window": windowed, **window, **first}
                expected = AutoConfig.for_model(stated["model_type"], **{
                    name: value for name, value in stated.items() if name != "model_type"}).layer_types
                read = decoder_parts.native_layer_types(stated, set(), stated["model_type"])
                assert read == tuple(expected), (windowed, window, first)


def test_an_export_of_a_qwen_model_imports_no_transformers(tmp_path):
    """`PretrainedDecoder.from_model` writes a Dew Qwen model's config from Dew's own rules, so an export
    imports no transformers, whose import alone takes most of the call's time (ledger 2746)."""
    script = (
        "import sys\n"
        "from dew.interop import Pretrained, PretrainedDecoder\n"
        f"loaded = Pretrained.load({str(FIXTURES / 'qwen3-tiny')!r}, dtype='float32')\n"
        "before = {name for name in sys.modules if name.split('.')[0] == 'transformers'}\n"
        f"PretrainedDecoder.from_model(loaded.model, loaded.variables).save({str(tmp_path / 'export')!r})\n"
        "after = {name for name in sys.modules if name.split('.')[0] == 'transformers'}\n"
        "assert after <= before, sorted(after - before)[:3]\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert done.returncode == 0, done.stderr[-2000:]
