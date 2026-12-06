#!/usr/bin/env python3
"""The Inkling 2 fixture tests/test_inkling2.py checks against, from transformers' own Inkling 2
(huggingface/transformers at REVISION, models/inkling2_loop/modeling_inkling2_loop.py), which the suite's
transformers predates: it runs in the suite's environment with that transformers over it, its cohort's
(`COHORT`, tools/reference_releases.py):

    uv pip install --target .inkling2 --no-deps \
        'transformers @ git+https://github.com/huggingface/transformers@3a96649547593bacad4b65d43442ccdf15d0ae0f'
    PYTHONPATH=.inkling2:src:tools:tests .venv-3.12/bin/python tools/inkling2_fixture.py \
        [--quantized | --draft] [--recording]

tests/fixtures/hf/inkling2-tiny/ is a random Inkling2LoopForCausalLM at `TEXT`, the release's text config
(thinkingmachines/Inkling-2-Mini's config.json) at eight layers: two global, one inside the loop's core
[2, 6) and one past it, its three passes merging their messages; blocks of two layers; windows shorter
than the drawn ids; eight experts; and a head scoring fewer rows than the embedding holds. Its config.json
is the release's wrapper over it and its model.safetensors holds the weights in the release's own names and
layout (`release_tensors`), which transformers' conversion (conversion_mapping.py `inkling2_loop_text`)
reads back to the same weights, as the write checks. `--recording` records instead its logits over check 1's
seeds, whole and at the shapes a cached decode computes them (`STEPPED`), against its float64 twin, as
recorded_logits.npz there (`recorded_references.record_logits`). `--quantized` writes or records
inkling2-tiny-nvfp4 instead: the same model with its experts stored as the release stores them
(`quantized_experts`), which transformers dequantizes on read (`Inkling2LoopDequantizeExperts`). `--draft`
writes the tiny multi-token-prediction draft beside inkling2-tiny's decoder (`DRAFT`, the release's
`mtp.safetensors` and `mtp_config`), and with `--recording` records the decoder's taps and the draft's
logits through vLLM's draft ported (tools/inkling2_draft_reference.py) as recorded_draft.npz there.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from reference_releases import commit

COHORT = 'inkling2'
"""The reference releases this tool runs against (tools/reference_releases.py)."""
REVISION = commit(COHORT, 'transformers')
TINY = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'hf' / 'inkling2-tiny'
QUANTIZED = TINY.parent / 'inkling2-tiny-nvfp4'
SMALL = TINY.parent / 'inkling2-small-tiny'
"""Inkling 2 Small's tiny model (`--small`), from transformers' models/inkling2 at its own cohort's commit
(`SMALL_COHORT`): `TEXT` without a loop, as Inkling-2-Small states it, in the release's names and layout."""
SMALL_COHORT = 'inkling2-small'
NVFP4_LAYERS = 6
"""The layers whose experts the quantized fixture stores NVFP4, the rest MXFP8, as the release stores its
first 20 of 24."""
SHAPE = (2, 40)
"""The ids' shape check 1 draws in."""
STEPPED = 24
"""The tokens a cached decode prefills before it steps a token at a time."""

TEXT = {
    'model_type': 'inkling2_loop_text', 'model_max_length': 4096, 'hidden_size': 64, 'num_hidden_layers': 8,
    'vocab_size': 136, 'unpadded_vocab_size': 128, 'num_attention_heads': 4, 'num_key_value_heads': 2,
    'head_dim': 16, 'swa_head_dim': 16, 'swa_num_attention_heads': 4, 'swa_num_key_value_heads': 2,
    'd_rel': 4, 'rel_extent': 32, 'q_bias': False, 'o_bias': False, 'log_scaling_n_floor': 8,
    'log_scaling_alpha': 0.1, 'rms_norm_eps': 1e-06, 'use_value_norm_no_gamma': True,
    'qk_l2_clip_threshold': 22.627416997969522, 'rel_l2_clip_threshold': 8.0,
    'local_layer_ids': [0, 1, 2, 4, 5, 6],
    'layer_types': ['hybrid_sliding'] * 3 + ['hybrid'] + ['hybrid_sliding'] * 3 + ['hybrid'],
    'sconv_kernel_size': 4, 'final_logit_softcapping': 30.0, 'sliding_window_size': 16,
    'n_layers_per_attn_res_block': 2, 'attn_res_normalize_values': True, 'n_routed_experts': 8,
    'num_experts_per_tok': 2, 'n_shared_experts': 0, 'intermediate_size': 32, 'mlp_gate_softcap': 4.0,
    'mlp_up_softcap': 25.0, 'route_scale': 8.0, 'use_gate_bias': True,
    'loop_config': {'core_start': 2, 'core_end': 6, 'num_passes': 3, 'gate_rank': 8, 'is_varloop': False}}
"""The tiny text config, in the release's fields. transformers reads its layers' kinds off `layer_types`
(each sixth layer global where it states none) and the release's code off `local_layer_ids`: both are
stated, alike. `log_scaling_n_floor` is low enough that the global layers' query temperature grows within
the drawn ids, and `rel_extent` reaches past the window, where a sliding layer's bank spans the window."""

VISION_TINY = TINY.parent / 'inkling2-vision-tiny'
VISION = {'model_type': 'inkling2_vision', 'text_hidden_size': TEXT['hidden_size'], 'temporal_patch_size': 2,
          'native_patch_size': 4, 'adapter_merge_size': 2, 'projection_hidden_dim': 48,
          'projector_bias': False,
          'hidden_size': 32, 'num_hidden_layers': 2, 'num_attention_heads': 4, 'mlp_ratio': 2.0,
          'posemb_grid_size': 5, 'layer_norm_eps': 1e-05}
"""The tiny vision config, in the release's fields (its config.json's vision_config): 4-pixel patches merged
two by two, a 5-square position table which every grid resamples, two layers."""

IMAGES = ((2, 3), (3, 2))
"""Each drawn image's grid, in language-model tokens (merge blocks): rectangular both ways, so the rotary's
columns and rows and the table's resampling read apart."""

PROMPT = 6
"""The text tokens before each image, and after the last."""

_VISION_SPELLINGS = (
    (r'^model\.vision_tower\.embeddings\.position_embedding\.weight$',
     'model.visual.backbone.embeddings.position_embedding'),
    (r'^model\.vision_tower\.embeddings\.', 'model.visual.backbone.embeddings.'),
    (r'^model\.vision_tower\.pre_layernorm\.', 'model.visual.backbone.ln_pre.'),
    (r'^model\.vision_tower\.merger\.linear_1\.', 'model.visual.proj_in.'),
    (r'^model\.vision_tower\.merger\.linear_2\.', 'model.visual.proj_out.'),
    (r'\.layernorm_before\.', '.ln_1.'), (r'\.layernorm_after\.', '.ln_2.'),
    (r'\.mlp\.fc1\.', '.mlp.c_fc.'), (r'\.mlp\.fc2\.', '.mlp.c_proj.'),
    (r'\.lambda_1$', '.ls_1.gamma'), (r'\.lambda_2$', '.ls_2.gamma'),
    (r'^model\.vision_tower\.layers\.', 'model.visual.backbone.layers.'),
)
"""transformers' vision names onto the release's: conversion_mapping.py's `inkling2` renames read
backwards."""

_SPELLINGS = (
    (r'^model\.final_input\.query$', 'model.attn_res.output_query'),
    (r'^model\.layers\.(\d+)\.mlp_input\.query$', r'model.attn_res.mlp_queries.\1'),
    (r'\.embed_tokens\.embed_norm\.', '.embed_norm.'), (r'\.embed_tokens\.', '.embed.'),
    (r'\.mlp\.experts\.gate_up_proj$', '.mlp.experts.w13_weight'),
    (r'\.mlp\.experts\.down_proj$', '.mlp.experts.w2_weight'),
    (r'\.mlp\.gate\.e_score_correction_bias$', '.mlp.gate.bias'),
    (r'\.self_attn\.q_proj\.linear\.', '.attn.wq_du.'), (r'\.self_attn\.k_proj\.linear\.', '.attn.wk_dv.'),
    (r'\.self_attn\.v_proj\.linear\.', '.attn.wv_dv.'), (r'\.self_attn\.q_proj\.norm\.', '.attn.q_l2_clip.'),
    (r'\.self_attn\.(k|v)_proj\.sconv\.conv1d\.weight$', r'.attn.\1_sconv.weight'),
    (r'\.self_attn\.(k|v)_proj\.sconv\.static_weight$', r'.attn.\1_sconv.static_w'),
    (r'\.self_attn\.(k|v)_proj\.sconv\.weight_proj\.weight$', r'.attn.\1_sconv.weight_proj'),
    (r'\.self_attn\.relative_position_bias\.linear\.', '.attn.wr_du.'),
    (r'\.self_attn\.relative_position_bias\.norm\.', '.attn.rel_l2_clip.'),
    (r'\.self_attn\.relative_position_bias\.proj$', '.attn.rel_logits_proj.proj'),
    (r'\.self_attn\.o_proj\.linear\.', '.attn.wo_ud.'),
    (r'\.self_attn\.o_proj\.gate_proj\.', '.attn.gate_attn.'),
    (r'\.self_attn\.sink_proj\.', '.attn.attn_sink_proj.'),
    (r'\.post_attention_convolution\.conv1d\.', '.attn_sconv.'),
    (r'\.post_mlp_convolution\.conv1d\.', '.mlp_sconv.'),
    (r'\.post_attention_layernorm\.', '.mlp_norm.'), (r'\.(q|k|v)_input_layernorm\.', r'.\1_input_norm.'),
    (r'\.input_layernorm\.', '.attn_norm.'),
    (r'\.q_message_gate\.', '.controllers.attn.'), (r'\.(k|v|mlp)_message_gate\.', r'.controllers.\1.'),
    (r'\.down_proj\.weight$', '.down_weight'), (r'\.forget_gate_proj\.weight$', '.forget_weight'),
    (r'\.message_gate_proj\.weight$', '.gain_weight'),
    (r'^model\.', 'model.llm.'),
)
"""transformers' names onto the release's: conversion_mapping.py's `inkling2_text` and `inkling2_loop_text`
renames read backwards, in an order where none rewrites another's result."""


def _modeling():
    from transformers.models.inkling2_loop import configuration_inkling2_loop, modeling_inkling2_loop

    return configuration_inkling2_loop, modeling_inkling2_loop


def _classes(directory: Path) -> tuple[dict, type, type]:
    """The text config, its config class and its causal LM class of the fixture at `directory`: Inkling 2
    Small's (`SMALL`, models/inkling2) or Mini's."""
    if directory != SMALL:
        configuration, modeling = _modeling()
        return TEXT, configuration.Inkling2LoopTextConfig, modeling.Inkling2LoopForCausalLM
    from transformers.models.inkling2 import configuration_inkling2, modeling_inkling2

    unlooped = {key: value for key, value in TEXT.items() if key != 'loop_config'}
    text = {**unlooped, 'model_type': 'inkling2_text', 'pre_norm_pre_affine': False,
            'final_norm_pre_affine': False}
    return text, configuration_inkling2.Inkling2TextConfig, modeling_inkling2.Inkling2ForCausalLM


def release_tensors(model, vocabulary: int) -> dict[str, torch.Tensor]:
    """`model`'s weights in the release's names and layout, its conversion read backwards (a wrapper's
    vision tower by `_VISION_SPELLINGS`, its text decoder as a causal LM's): each attention
    query one layer down (`Inkling2IndexOffsetWeightRename`), the loop's message queries as the two stacks
    the release keeps (`Inkling2LoopMergeMessageQueries`), each expert's gate and up rows interleaved
    (`Interleave(dim=1)`), and the head at the embedding's `vocabulary` rows, the release's padding rows
    random, which a load must leave unscored (`Inkling2UnpadVocab`)."""
    stored = {}
    for name, tensor in model.state_dict().items():
        tensor = tensor.detach()
        if name.startswith('model.vision_tower.'):
            for pattern, spelling in _VISION_SPELLINGS:
                name = re.sub(pattern, spelling, name)
            stored[name] = tensor
            continue
        # A wrapper's text decoder, as a causal LM's.
        name = name.replace('model.language_model.', 'model.', 1)
        if name == 'lm_head.weight':
            rows, width = tensor.shape
            padding = torch.randn(vocabulary - rows, width, generator=torch.Generator().manual_seed(7)) * 0.05
            stored['model.llm.unembed.weight'] = torch.cat([tensor, padding.to(tensor.dtype)])
            continue
        if name == 'model.message_input.query':
            stored['model.llm.middle_cycle_cross_pass_queries'] = tensor[:, [0, 3]].flatten(0, 1)
            stored['model.llm.middle_cycle_cross_pass_kv_queries'] = tensor[:, 1:3].flatten(0, 1)
            continue
        if (found := re.fullmatch(r'model\.layers\.(\d+)\.attention_input\.query', name)) is not None:
            stored[f'model.llm.attn_res.attn_queries.{int(found[1]) - 1}'] = tensor
            continue
        if name.endswith('.mlp.experts.gate_up_proj'):
            experts, rows, width = tensor.shape
            halves = tensor.reshape(experts, 2, rows // 2, width)
            tensor = halves.transpose(1, 2).reshape(experts, rows, width)
        for pattern, spelling in _SPELLINGS:
            name = re.sub(pattern, spelling, name)
        stored[name] = tensor
    return {name: tensor.contiguous() for name, tensor in stored.items()}


def write_tiny(directory: Path = TINY) -> None:
    """The tiny model at `directory` (Mini's, or Small's at `SMALL`), random, written in the release's layout
    and read back through transformers."""
    from safetensors.torch import save_file

    from dew.interop.verify import scatter_weights

    text, configured, causal = _classes(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = configured(**text)
    config._attn_implementation = 'eager'
    torch.manual_seed(0)
    model = causal(config).float().eval()
    scatter_weights(model, 1234)
    save_file(release_tensors(model, text['vocab_size']), directory / 'model.safetensors',
              metadata={'format': 'pt'})
    small = directory == SMALL
    wrapper = {'architectures': ['Inkling2ForConditionalGeneration' if small
                                 else 'Inkling2LoopForConditionalGeneration'],
               'model_type': 'inkling2' if small else 'inkling2_loop', 'text_config': text}
    (directory / 'config.json').write_text(json.dumps(wrapper, indent=2) + '\n')
    read = causal.from_pretrained(directory, config=config, dtype=torch.float32).state_dict()
    written = model.state_dict()
    differing = sorted(set(read) ^ set(written)) or [name for name in written
                                                     if not torch.equal(read[name], written[name])]
    if differing:
        raise SystemExit(f"transformers reads the written release back otherwise: {differing}")


def quantized_experts(name: str, shape: tuple[int, int, int], nvfp4: bool,
                      generator: torch.Generator) -> dict[str, torch.Tensor]:
    """One random expert bank `[experts, rows, columns]` in the release's storage of it: NVFP4's packed E2M1
    pairs under an F8_E4M3 scale per 16 and a per-expert `amax` over `outer_scale_denominator`, or MXFP8's
    F8_E4M3 values under a U8 exponent per 32, at the magnitudes `scatter_weights` draws."""
    experts, rows, columns = shape
    if not nvfp4:
        values = torch.randn(experts, rows, columns, generator=generator).to(torch.float8_e4m3fn)
        exponents = torch.randint(121, 125, (experts, rows, columns // 32), generator=generator)
        return {name: values, f'{name}_scale': exponents.to(torch.uint8)}
    codes = torch.randint(0, 256, (experts, rows, columns // 2), generator=generator).to(torch.uint8)
    scales = torch.rand(experts, rows, columns // 16, generator=generator) * 2 + 0.25
    return {name: codes, f'{name}_scale': scales.to(torch.float8_e4m3fn),
            f'{name}_amax': torch.rand(experts, generator=generator) + 1,
            f'{name}_outer_scale_denominator': torch.tensor([6.0 * 448.0])}


def write_quantized() -> None:
    """inkling2-tiny with its experts stored quantized (`quantized_experts`), its config stating the
    release's `quantization_config`."""
    from safetensors.torch import load_file, save_file

    QUANTIZED.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(11)
    stored = {}
    for name, tensor in load_file(TINY / 'model.safetensors').items():
        found = re.fullmatch(r'model\.llm\.layers\.(\d+)\.mlp\.experts\.w(13|2)_weight', name)
        if found is None:
            stored[name] = tensor
        else:
            experts, rows, columns = tensor.shape
            stored.update(quantized_experts(name, (experts, rows, columns), int(found[1]) < NVFP4_LAYERS,
                                            generator))
    save_file(stored, QUANTIZED / 'model.safetensors', metadata={'format': 'pt'})
    wrapper = {**json.loads((TINY / 'config.json').read_text()),
               'quantization_config': {'quant_method': 'modelopt', 'quant_algo': 'NVFP4'}}
    (QUANTIZED / 'config.json').write_text(json.dumps(wrapper, indent=2) + '\n')


def write_vision() -> None:
    """inkling2-vision-tiny: the tiny text decoder's weights (inkling2-tiny's, its model read back) beside
    a random vision tower and merger at `VISION`, an Inkling2LoopForConditionalGeneration, written in the
    release's names and read back through transformers to the same weights."""
    from safetensors.torch import save_file

    from dew.interop.verify import scatter_weights

    configuration, modeling = _modeling()
    VISION_TINY.mkdir(parents=True, exist_ok=True)
    config = configuration.Inkling2LoopConfig(text_config=TEXT, vision_config=VISION)
    config._attn_implementation = 'eager'
    torch.manual_seed(1)
    model = modeling.Inkling2LoopForConditionalGeneration(config).float().eval()
    scatter_weights(model, 4321)
    save_file(release_tensors(model, TEXT['vocab_size']), VISION_TINY / 'model.safetensors',
              metadata={'format': 'pt'})
    wrapper = {'architectures': ['Inkling2LoopForConditionalGeneration'], 'model_type': 'inkling2_loop',
               'text_config': TEXT, 'vision_config': VISION, 'image_token_id': IMAGE_TOKEN}
    (VISION_TINY / 'config.json').write_text(json.dumps(wrapper, indent=2) + '\n')
    read = modeling.Inkling2LoopForConditionalGeneration.from_pretrained(
        VISION_TINY, config=config, dtype=torch.float32).state_dict()
    written = model.state_dict()
    differing = sorted(set(read) ^ set(written)) or [name for name in written
                                                     if not torch.equal(read[name], written[name])]
    if differing:
        raise SystemExit(f"transformers reads the written release back otherwise: {differing}")


IMAGE_TOKEN = 120
"""The tiny bundle's image placeholder id, inside its scored vocabulary."""


def vision_draw(seed: int) -> dict[str, np.ndarray]:
    """Check 1's inputs of the vision bundle: `IMAGES`' images, each NCHW in [-1, 1] at its grid's pixels,
    and the ids around them, `PROMPT` text tokens before each and after the last, each image's placeholders
    one a merged token."""
    rng = np.random.default_rng(seed)
    side = VISION['native_patch_size'] * VISION['adapter_merge_size']
    images = [rng.uniform(-1, 1, (3, rows * side, columns * side)).astype(np.float32)
              for rows, columns in IMAGES]
    ids = []
    for rows, columns in IMAGES:
        ids += list(rng.integers(0, IMAGE_TOKEN, PROMPT)) + [IMAGE_TOKEN] * (rows * columns)
    ids += list(rng.integers(0, IMAGE_TOKEN, PROMPT))
    return {'input_ids': np.asarray([ids], np.int32),
            **{f'image_{index}': image for index, image in enumerate(images)}}


def reference_inputs(drawn: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """`vision_draw`'s inputs as transformers' processor gives them (processing_inkling2.py,
    image_processing_inkling2.py): each image's merged-token blocks `[side, side, 3]` in raster order and
    its grid `[1, rows, columns]` in merged tokens."""
    side = VISION['native_patch_size'] * VISION['adapter_merge_size']
    blocks, grids = [], []
    for index, (rows, columns) in enumerate(IMAGES):
        image = drawn[f'image_{index}'].transpose(1, 2, 0)
        blocked = image.reshape(rows, side, columns, side, 3).transpose(0, 2, 1, 3, 4)
        blocks.append(blocked.reshape(-1, side, side, 3))
        grids.append([1, rows, columns])
    return {'input_ids': torch.from_numpy(drawn['input_ids']).long(),
            'pixel_values': torch.from_numpy(np.concatenate(blocks)),
            'image_grid_thw': torch.tensor(grids)}


def write_vision_recording() -> None:
    """inkling2-vision-tiny as transformers reads it, fp32 on eager attention, and its float64 twin, recorded
    over check 1's seeds (`record_case`, its summary): each seed's merged image features (`image_features`,
    `get_image_features`' pooled output) and the wrapper's logits over the ids around the images
    (`logits`), as recorded_vision.npz there."""
    import jax
    import transformers
    from recorded_references import provenance, record_case, save

    from _dew_torch.precision import float64, float64_twin

    configuration, modeling = _modeling()
    config = configuration.Inkling2LoopConfig(text_config=TEXT, vision_config=VISION,
                                              image_token_id=IMAGE_TOKEN)
    model = modeling.Inkling2LoopForConditionalGeneration.from_pretrained(
        VISION_TINY, config=config, dtype=torch.float32, attn_implementation='eager').eval()
    model.config._experts_implementation = 'eager'
    wide = float64_twin(model, lambda: modeling.Inkling2LoopForConditionalGeneration(model.config))
    wide.config._experts_implementation = 'eager'

    def outputs(network, drawn):
        given = reference_inputs(drawn)
        pixels = given['pixel_values'].to(next(network.parameters()).dtype)
        with torch.no_grad():
            features = network.get_image_features(pixels, given['image_grid_thw'], return_dict=True)
            logits = network(input_ids=given['input_ids'], pixel_values=pixels,
                             image_grid_thw=given['image_grid_thw'], use_cache=False).logits
        # `pooler_output` is split image by image; the images' merged tokens in order.
        return {'image_features': torch.cat(features.pooler_output).numpy(), 'logits': logits.numpy()}

    def evaluate(drawn):
        with float64():
            truth = outputs(wide, drawn)
        return outputs(model, drawn), truth

    with jax.enable_x64(new_val=True):
        recording = record_case('vision', vision_draw, evaluate, store_inputs=False, summary=True)
    command = ('PYTHONPATH=.inkling2:src:tools:tests .venv-3.12/bin/python tools/inkling2_fixture.py '
               '--vision --recording')
    reference = 'Inkling2LoopForConditionalGeneration (transformers)'
    record = provenance(reference, f'huggingface/transformers@{REVISION}', 'cpu', command,
                        torch=torch.__version__, dtype='float32', attention='eager',
                        transformers=transformers.__version__)
    save(VISION_TINY / 'recorded_vision.npz', {**recording, 'vision.provenance': record},
         reference=reference, license='Apache-2.0')


def processor_draws() -> dict[str, np.ndarray]:
    """The raw images the processor recording reads, `[height, width, channels]` uint8: an RGB image
    whose sides are no whole merged tokens, an RGBA one laid over the checkerboard, and an RGB one of
    whole merged tokens."""
    rng = np.random.default_rng(0x13251)
    side = VISION['native_patch_size'] * VISION['adapter_merge_size']
    return {'rgb': rng.integers(0, 256, (13, 21, 3), np.uint8),
            'rgba': rng.integers(0, 256, (17, 9, 4), np.uint8),
            'whole': rng.integers(0, 256, (2 * side, 3 * side, 3), np.uint8)}


def write_processor_recording() -> None:
    """transformers' Inkling2ImageProcessor at the tiny bundle's merged-token side, over each of
    `processor_draws`' images: its `pixel_values` and `image_grid_thw`, as recorded_processor.npz in
    inkling2-vision-tiny (row 13251)."""
    import transformers
    from recorded_references import provenance, save
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor

    side = VISION['native_patch_size'] * VISION['adapter_merge_size']
    processor = Inkling2ImageProcessor(size={'height': side, 'width': side})
    fields = {}
    for name, image in processor_draws().items():
        out = processor(images=[image], return_tensors='np')
        fields[f'{name}.pixel_values'] = np.asarray(out['pixel_values'])
        fields[f'{name}.image_grid_thw'] = np.asarray(out['image_grid_thw'])
    reference = 'Inkling2ImageProcessor (transformers)'
    command = ('PYTHONPATH=.inkling2:src:tools:tests .venv-3.12/bin/python tools/inkling2_fixture.py '
               '--vision --processor')
    record = provenance(reference, f'huggingface/transformers@{REVISION}', 'cpu', command,
                        transformers=transformers.__version__)
    save(VISION_TINY / 'recorded_processor.npz', {**fields, 'processor.provenance': record},
         reference=reference, license='Apache-2.0')


DRAFT = {
    'hidden_size': TEXT['hidden_size'], 'num_hidden_layers': 3, 'num_attention_heads': 4,
    'num_key_value_heads': 2, 'head_dim': 16, 'intermediate_size': 96,
    'max_position_embeddings': TEXT['model_max_length'], 'torch_dtype': 'bfloat16', 'q_bias': False,
    'o_bias': False, 'rms_norm_eps': 1e-06, 'rope_theta': 1000000.0,
    'local_layer_ids': [0, 2], 'sliding_window_size': 16, 'block_size': 8, 'markov_rank': 16,
    'markov_head_type': 'rnn_hidden', 'target_layer_ids': [1, 7, 13, 16]}
"""The tiny draft's config, in the release's fields (its config.json's mtp_config): the release's three
layers, the outer two local, at the decoder's width, over a window shorter than the drawn ids; its taps a
prelude layer's visit, the core's second pass's (visit 7, layer 3) and its third's last (visit 13, layer 5),
and the final states (visit 16, the decoder's count: 2 + 4 x 3 + 2)."""


def draft_tensors() -> dict[str, torch.Tensor]:
    """The tiny draft's weights in the release's names, shapes and dtype (`mtp.safetensors`, bf16): random,
    its norms' weights about one, its taps' mixing weights apart."""
    c, rows = DRAFT, TEXT['vocab_size']
    width, rank, heads = c['hidden_size'], c['markov_rank'], c['head_dim']
    generator = torch.Generator().manual_seed(12945)

    def normal(*shape, scale=0.08):
        return torch.randn(*shape, generator=generator) * scale

    def norm(size):
        return 1.0 + normal(size, scale=0.1)

    tensors = {'fuse_weight': normal(c['num_hidden_layers'] + 1, len(c['target_layer_ids']), scale=1.0),
               'mask_embed': normal(width, scale=1.0), 'norm.weight': norm(width),
               'markov_head.dflare_norm.weight': norm(width),
               'markov_head.hidden_out.weight': normal(width, rank, scale=0.3),
               'markov_head.hidden_out.bias': normal(width),
               'markov_head.markov_w1.weight': normal(rows, rank, scale=1.0),
               'markov_head.rnn_proj.weight': normal(3 * rank, 2 * rank + 2 * width, scale=0.2),
               'markov_head.rnn_proj.bias': normal(3 * rank)}
    queries, keys = c['num_attention_heads'] * heads, c['num_key_value_heads'] * heads
    for layer in range(c['num_hidden_layers']):
        own = {'input_layernorm.weight': norm(width), 'post_attention_layernorm.weight': norm(width),
               'dflare_norm.weight': norm(width), 'self_attn.q_norm.weight': norm(heads),
               'self_attn.k_norm.weight': norm(heads), 'self_attn.k_norm_ctx.weight': norm(heads),
               'self_attn.q_proj.weight': normal(queries, width),
               'self_attn.k_proj.weight': normal(keys, width), 'self_attn.v_proj.weight': normal(keys, width),
               'self_attn.o_proj.weight': normal(width, queries),
               'self_attn.k_proj_ctx.weight': normal(keys, width),
               'self_attn.v_proj_ctx.weight': normal(keys, width),
               'mlp.gate_proj.weight': normal(c['intermediate_size'], width),
               'mlp.up_proj.weight': normal(c['intermediate_size'], width),
               'mlp.down_proj.weight': normal(width, c['intermediate_size'])}
        tensors.update({f'layers.{layer}.{name}': tensor for name, tensor in own.items()})
    return {name: tensor.to(torch.bfloat16).contiguous() for name, tensor in tensors.items()}


def write_draft() -> None:
    """The tiny draft beside inkling2-tiny's decoder (row 12945): its weights as the release's
    `mtp.safetensors` and its config as the wrapper's `mtp_config`, the decoder's files as they are."""
    from safetensors.torch import save_file

    save_file(draft_tensors(), TINY / 'mtp.safetensors', metadata={'format': 'pt'})
    wrapper = json.loads((TINY / 'config.json').read_text())
    (TINY / 'config.json').write_text(json.dumps({**wrapper, 'mtp_config': DRAFT}, indent=2) + '\n')


DRAFT_SHAPE = (2, 40)
"""The ids' shape the draft's recording draws: the context, the anchor drawn after it."""


def draft_draw(seed: int) -> dict[str, np.ndarray]:
    """A draft recording's draw: ids over the head's rows, each row's anchor and the tokens fed back at
    each drafted place (`forced`), uniform over the head's rows."""
    rng = np.random.default_rng(seed)
    rows, vocabulary = DRAFT_SHAPE[0], TEXT['unpadded_vocab_size']
    return {'input_ids': rng.integers(0, vocabulary, DRAFT_SHAPE).astype(np.int32),
            'anchor': rng.integers(0, vocabulary, (rows,)).astype(np.int32),
            'forced': rng.integers(0, vocabulary, (rows, DRAFT['block_size'] - 1)).astype(np.int32)}


def write_draft_recording() -> None:
    """inkling2-tiny's decoder as transformers reads it (eager) and its draft as vLLM runs it, ported
    (tools/inkling2_draft_reference.py), in fp32 (`draft`) and in bf16 (`draft_bf16`, the release's dtype,
    the decoder's weights rounded to it), against their float64 twin, over check 1's seeds (`record_case`,
    its summary): each seed's taps (`context`: the tapped visits' partial blocks and the final states) and
    the draft's logits after them from its anchor, each place fed its `forced` token before it (`logits`),
    as recorded_draft.npz there (row 12945). For fp32, each draw clears the precision gate's top-k
    margin at every router visit in the float64 forward; the recording keeps the selected draw keys."""
    import jax
    import transformers
    from inkling2_draft_reference import VLLM, Draft, visit_taps
    from recorded_references import provenance, record_case, save
    from safetensors.torch import load_file
    from selection_margins import MARGIN, clearing, top_margin

    from _dew_torch.precision import float64

    model, wide = text_pair(TINY)
    narrow = text_model(TINY, torch.bfloat16)
    stored = load_file(TINY / 'mtp.safetensors')
    visits = DRAFT['target_layer_ids'][:-1]

    def outputs(network, drawn, dtype):
        ids = torch.from_numpy(drawn['input_ids'].astype(np.int64))
        taps = visit_taps(network, ids, visits)
        drafter = Draft(stored, DRAFT, network.model.embed_tokens, network.lm_head.weight,
                        TEXT['final_logit_softcapping'], dtype)
        with torch.no_grad():
            logits = drafter.draft(taps, torch.from_numpy(drawn['anchor'].astype(np.int64)),
                                   torch.from_numpy(drawn['forced'].astype(np.int64)))
        # A bf16 array as its fp32 value, which holds it exactly.
        return {name: (value.float() if value.dtype == torch.bfloat16 else value).numpy()
                for name, value in (('context', taps), ('logits', logits))}

    def evaluate_at(network, dtype):
        def evaluate(drawn):
            with float64():
                truth = outputs(wide, drawn, torch.float64)
            return outputs(network, drawn, dtype), truth
        return evaluate

    def clears(drawn):
        gaps = []

        def observe(router, _inputs, output):
            scores = router.score_fn(output[0]) + router.e_score_correction_bias
            gaps.append(top_margin(scores.numpy(), router.top_k).min())

        routers = [layer.mlp.gate for layer in wide.model.layers]
        hooks = [router.register_forward_hook(observe) for router in routers]
        try:
            with float64(), torch.no_grad():
                wide.model(input_ids=torch.from_numpy(drawn['input_ids'].astype(np.int64)), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return min(gaps) > 2 * MARGIN

    choose = clearing(lambda key: (key, draft_draw(key)), lambda pair: clears(pair[1]))
    selected = {}

    def stable_draw(seed):
        key, drawn = choose(seed)
        selected[seed] = key
        return drawn

    recording = {}
    with jax.enable_x64(new_val=True):
        recording.update(record_case('draft', stable_draw, evaluate_at(model, torch.float32),
                                     store_inputs=False, summary=True, start=64))
        recording['draft.draw_keys'] = np.asarray(
            [selected[seed] for seed in range(len(recording['draft.input_digest']))], dtype=np.int64)
        recording.update(record_case('draft_bf16', draft_draw, evaluate_at(narrow, torch.bfloat16),
                                     store_inputs=False, summary=True))
    command = ('PYTHONPATH=.inkling2:src:tools:tests .venv-3.12/bin/python tools/inkling2_fixture.py '
               '--draft --recording')
    reference = f'Inkling2LoopForCausalLM (transformers) and vLLM {VLLM} Inkling2DSparkModel (ported)'
    records = {f'{site}.provenance': provenance(reference, f'huggingface/transformers@{REVISION}', 'cpu',
                                                command, torch=torch.__version__, dtype=dtype,
                                                attention='eager', transformers=transformers.__version__,
                                                vllm=VLLM)
               for site, dtype in (('draft', 'float32'), ('draft_bf16', 'bfloat16'))}
    save(TINY / 'recorded_draft.npz', {**recording, **records}, reference=reference, license='Apache-2.0')


def draw(seed: int) -> dict[str, np.ndarray]:
    """Check 1's ids, uniform over the embedding's rows."""
    return {'input_ids': np.random.default_rng(seed).integers(0, TEXT['vocab_size'], SHAPE).astype(np.int32)}


def text_model(directory: Path, dtype: torch.dtype = torch.float32):
    """The fixture at `directory` as transformers reads it at `dtype` (its router's weights fp32, as its
    class keeps them), its experts dequantized where stored quantized, on eager attention."""
    text, configured, causal = _classes(directory)
    model = causal.from_pretrained(directory, config=configured(**text), dtype=dtype,
                                   attn_implementation='eager').eval()
    # The experts' own loop (`Inkling2LoopExperts.forward`), which runs in float64 as torch's grouped
    # products do not; its modules read the choice off the config at each call (integrations/moe.py:633).
    model.config._experts_implementation = 'eager'
    return model


def text_pair(directory: Path):
    """The fixture at `directory` in fp32 (`text_model`) and its float64 twin."""
    from _dew_torch.precision import float64_twin

    _, _, causal = _classes(directory)
    model = text_model(directory)
    truth = float64_twin(model, lambda: causal(model.config))
    truth.config._experts_implementation = 'eager'
    return model, truth


def write_recording(directory: Path) -> None:
    """The fixture at `directory` (`text_pair`) recorded over check 1's seeds, whole and stepped."""
    import transformers
    from recorded_references import record_logits

    model, truth = text_pair(directory)
    flag = {QUANTIZED: ' --quantized', SMALL: ' --small'}.get(directory, '')
    command = ('PYTHONPATH=.inkling2:src:tools:tests .venv-3.12/bin/python tools/inkling2_fixture.py'
               f'{flag} --recording')
    revision = commit(SMALL_COHORT, 'transformers') if directory == SMALL else REVISION
    record_logits(directory, model, truth, command, draw=draw, stepped=STEPPED,
                  reference=f'{type(model).__name__} (transformers)',
                  revision=f'huggingface/transformers@{revision}', license='Apache-2.0',
                  transformers=transformers.__version__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--quantized', action='store_true',
                        help="the fixture whose experts are stored as the release stores them")
    parser.add_argument('--vision', action='store_true',
                        help="the bundle of the tiny decoder beside a tiny vision tower and merger")
    parser.add_argument('--recording', action='store_true',
                        help="record the tiny model's logits over the seeds")
    parser.add_argument('--processor', action='store_true',
                        help="record transformers' image processor's fields over drawn raw images")
    parser.add_argument('--draft', action='store_true',
                        help="the tiny multi-token-prediction draft beside the tiny decoder")
    parser.add_argument('--small', action='store_true',
                        help="Inkling 2 Small's tiny model, at its own cohort's transformers (SMALL_COHORT)")
    arguments = parser.parse_args()
    if arguments.small:
        write_recording(SMALL) if arguments.recording else write_tiny(SMALL)
    elif arguments.draft:
        write_draft_recording() if arguments.recording else write_draft()
    elif arguments.vision and arguments.processor:
        write_processor_recording()
    elif arguments.vision:
        write_vision_recording() if arguments.recording else write_vision()
    elif arguments.recording:
        write_recording(QUANTIZED if arguments.quantized else TINY)
    elif arguments.quantized:
        write_quantized()
    else:
        write_tiny()
