"""MiMo-V2.6's text decoder (`mimo_v2`) against its own remote code at
XiaomiMiMo/MiMo-V2.6-Pro-MOPD@6a7f202: tools/remote_code_reference.py writes
tests/fixtures/hf/mimo-v2-tiny in the release class's split layout, and the
fused layout the Pro release stores is built here from the same weights as
vLLM reads it (mimo_v2.py `_shard_fp8_qkv_proj` at 78b32b3): one run a key
head, each holding its query, key and value rows in turn."""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from flax.traverse_util import flatten_dict
from interop_support import respelled
from model_support import attending, encoded_form
from real_tokenizers import tokenizer_files
from safetensors.numpy import load_file, save_file

from dew.interop import Pretrained, codecs
from dew.interop.sources import load_shards
from dew.quantization import QUANTIZATION

TINY = Path(__file__).parent / 'fixtures' / 'hf' / 'mimo-v2-tiny'
WHOLE = Path(__file__).parent / 'fixtures' / 'hf' / 'mimo-v2-vl-tiny'
"""The release with its towers, its audio tokenizer's folder and its prediction layer
(tools/remote_code_reference.py), whose check 1 against the release is
tests/test_remote_code_releases.py's."""


def fixture(name):
    return np.load(TINY / f'{name}.npy')


def logits(directory, **options):
    loaded = Pretrained.load(directory, dtype='float32', **options)
    return loaded, np.asarray(loaded.model.apply(loaded.variables, fixture('input_ids')))


def fused(tensors, config):
    """The split q, k and v projections fused as the Pro release stores them, in runs over each layer's key
    heads: a sliding layer's of its `swa_*` geometry, a full layer's of the model's."""
    out = dict(tensors)
    for layer, slides in enumerate(config['hybrid_layer_pattern']):
        prefix = 'swa_' if slides else ''
        runs, heads = config[f'{prefix}num_key_value_heads'], config[f'{prefix}num_attention_heads']
        width = config[f'{prefix}head_dim']
        widths = (heads // runs * width, width, config['v_head_dim'])
        stem = f'model.layers.{layer}.self_attn.'
        parts = [out.pop(f'{stem}{part}_proj.weight').reshape(runs, part_width, -1)
                 for part, part_width in zip('qkv', widths, strict=True)]
        out[f'{stem}qkv_proj.weight'] = np.concatenate(parts, axis=1).reshape(-1, parts[0].shape[-1])
    return out


@attending("reference")
def test_a_fused_qkv_source_loads_to_the_same_model_and_saves_back_fused(tmp_path):
    """The same weights stored fused, in runs over the key heads, load to the
    split source's model leaf for leaf, compute its logits bit for bit, and
    save back to the fused tensors they were read from."""
    config = json.loads((TINY / 'config.json').read_text())
    source = tmp_path / 'fused'
    source.mkdir()
    (source / 'config.json').write_text(json.dumps({**config, 'attention_projection_layout': 'fused_qkv'}))
    tensors = fused(load_file(TINY / 'model.safetensors'), config)
    save_file(tensors, source / 'model.safetensors')
    _, expected = logits(TINY)
    loaded, actual = logits(source)
    np.testing.assert_array_equal(actual, expected)
    loaded.save(tmp_path / 'saved')
    written = load_file(tmp_path / 'saved' / 'model.safetensors')
    assert sorted(written) == sorted(tensors)
    for name, tensor in tensors.items():
        np.testing.assert_array_equal(written[name], tensor, err_msg=name)


@attending("reference")
@pytest.mark.parametrize('stated', ['absent', 'null'])
def test_a_window_named_by_sliding_window_size_alone_loads_the_same_model(tmp_path, stated):
    """The author's `sliding_window_size` sizes the sliding layers' window
    where `sliding_window` is absent or null: the same model, its logits bit
    for bit, and the config written back as it was published."""
    config = json.loads((TINY / 'config.json').read_text())
    config.pop('sliding_window')
    if stated == 'null':
        config['sliding_window'] = None
    source = respelled(TINY, tmp_path / 'size', lambda _: config)
    expected, reference = logits(TINY)
    loaded, actual = logits(source)
    assert loaded.model == expected.model
    np.testing.assert_array_equal(actual, reference)
    loaded.save(tmp_path / 'saved')
    assert json.loads((tmp_path / 'saved' / 'config.json').read_text()) == config


@attending("reference")
def test_the_towers_of_a_config_that_names_none_ride_along_unread(tmp_path):
    """A checkpoint's tower tensors beside a config that names no tower, which
    its text decoder never runs, leave its logits as they were and are
    written back as they came."""
    source = tmp_path / 'release'
    shutil.copytree(TINY, source)
    tensors = load_file(TINY / 'model.safetensors')
    extra = {'visual.blocks.0.attn.qkv.weight': np.full((6, 4), 0.25, np.float32),
             'audio_encoder.layers.0.mlp.fc1.weight': np.arange(8, dtype=np.float32).reshape(2, 4),
             'speech_embeddings.0.weight': np.ones((3, 4), np.float32)}
    save_file({**tensors, **extra}, source / 'model.safetensors')
    loaded, actual = logits(source)
    np.testing.assert_array_equal(actual, logits(TINY)[1])
    loaded.save(tmp_path / 'saved')
    written = load_file(tmp_path / 'saved' / 'model.safetensors')
    for name, tensor in extra.items():
        np.testing.assert_array_equal(written[name], tensor, err_msg=name)


@attending("reference")
def test_a_release_with_its_towers_loads_whole_and_saves_back_as_it_came(tmp_path):
    """MiMo-V2.6 with its towers is a bundle its family reads whole (row 357): the decoder at the config's
    root, the ViT and its merger, the audio encoder over the codes of the tokenizer the release keeps in a
    folder of its own, and the prediction layer vLLM drafts with, here one of two (a decoder of two or
    more was refused as its tree was checked). It saves back, and so does its language
    model alone (`text_only`), every tensor it read under its own name, the folder's in the folder beside
    the folder's config, the config as it was published, and loads again to the same variables; its
    language model alone (`text_only`) computes the bundle's logits over text bit for bit."""
    import jax

    from dew.nn.multimodal import MultimodalTransformer

    release = respelled(WHOLE, tmp_path / 'release', lambda config: {**config, 'num_nextn_predict_layers': 2})
    held = load_file(release / 'model.safetensors')
    save_file({**held, **{name.replace('.mtp.layers.0.', '.mtp.layers.1.'): tensor
                          for name, tensor in held.items()}}, release / 'model.safetensors')
    loaded = Pretrained.load(release, dtype='float32')
    model = loaded.model
    assert isinstance(model, MultimodalTransformer)
    assert None not in (model.vision, model.projection, model.audio)
    assert model.num_nextn_predict_layers == 2
    loaded.save(tmp_path / 'saved')
    text = Pretrained.load(release, dtype='float32', text_only=True)
    # Its language model alone keeps every other tensor, the folder's among them, and writes it back.
    text.save(tmp_path / 'text')
    for folder, root in ((Path(), 'saved'), (Path('audio_tokenizer'), 'saved'), (Path(), 'text'),
                         (Path('audio_tokenizer'), 'text')):
        saved, released = tmp_path / root / folder, release / folder
        assert (json.loads((saved / 'config.json').read_text())
                == json.loads((released / 'config.json').read_text()))
        written, read = load_file(saved / 'model.safetensors'), load_file(released / 'model.safetensors')
        assert sorted(written) == sorted(read)
        for name, tensor in read.items():
            np.testing.assert_array_equal(written[name], tensor, err_msg=name)
    for root in ('saved', 'text'):
        again = Pretrained.load(tmp_path / root, dtype='float32')
        jax.tree.map(np.testing.assert_array_equal, again.variables, loaded.variables)
    ids = np.load(WHOLE / 'input_ids.npy')
    np.testing.assert_array_equal(np.asarray(model.apply(loaded.variables, ids)),
                                  np.asarray(text.model.apply(text.variables, ids)))


@attending("reference")
@pytest.mark.parametrize('emptied', [('audio_config',), ('vision_config',),
                                     ('vision_config', 'audio_config')],
                         ids=['vision alone', 'audio alone', 'text alone'])
def test_a_tower_section_that_states_nothing_builds_no_tower(tmp_path, emptied):
    """MiMoV2Config reads an absent tower section as `{}` and MiMoV2ForCausalLM builds a tower only for a
    section that states something, so a release that saves one empty is the model without that tower: its
    other tower loads, without the audio tokenizer's folder where audio is gone, an audio-only release
    states no image placeholder, and with neither the release is its text decoder. The decoder computes
    the whole release's logits over text, bit for bit, and the absent tower's tensors ride along."""
    from dew.nn.multimodal import MultimodalTransformer

    def edit(config):
        config.update({section: {} for section in emptied})
        if 'vision_config' in emptied:
            config['image_token_id'] = None
        return config

    source = respelled(WHOLE, tmp_path / 'release', edit)
    if 'audio_config' in emptied:
        shutil.rmtree(source / 'audio_tokenizer')
    loaded = Pretrained.load(source, dtype='float32')
    whole = Pretrained.load(WHOLE, dtype='float32')
    model = loaded.model
    if len(emptied) == 2:
        assert not isinstance(model, MultimodalTransformer)
    else:
        assert isinstance(model, MultimodalTransformer)
        assert (model.vision is None, model.audio is None) == ('vision_config' in emptied,
                                                              'audio_config' in emptied)
    ids = np.load(WHOLE / 'input_ids.npy')
    np.testing.assert_array_equal(np.asarray(model.apply(loaded.variables, ids)),
                                  np.asarray(whole.model.apply(whole.variables, ids)))


SLIDING_TINY = Path(__file__).parent / 'fixtures' / 'hf' / 'mimo-v2-sliding-tiny'
"""The tiny trunk whose sliding layers attend in a geometry of their own, half the full layers' query
heads, one key head and twice their width, their values the model's, its weights the release's class drew
(tools/remote_code_reference.py --draw), its logits held to that class's by tests/test_remote_code_releases.py
(ledger 4290)."""

SLIDING = ('swa_num_attention_heads', 'swa_num_key_value_heads', 'swa_head_dim')
"""The sliding layers' own geometry, as MiMoV2Attention reads it."""


def sliding_source(directory: Path, layout: str) -> dict:
    """`SLIDING_TINY` stored `layout` ('split', as the release draws it, or fused in each layer's own runs,
    'fused_qkv') at `directory`: the tensors it holds."""
    config = {**json.loads((SLIDING_TINY / 'config.json').read_text()), 'attention_projection_layout': layout}
    tensors = dict(load_file(SLIDING_TINY / 'model.safetensors'))
    if layout == 'fused_qkv':
        tensors = fused(tensors, config)
    directory.mkdir()
    (directory / 'config.json').write_text(json.dumps(config))
    save_file(tensors, directory / 'model.safetensors')
    return tensors


@attending("reference")
def test_sliding_layers_of_their_own_geometry_load_split_or_fused_and_save_back_as_they_came(tmp_path):
    """A trunk whose sliding layers state query heads, key heads and a width of their own (`SLIDING_TINY`,
    MiMoV2Attention's `swa_*`) builds them in a kind of that geometry, the full layers in the model's,
    whose logits tests/test_remote_code_releases.py holds to the release's; stored fused, each layer's runs
    split by its own kind (`Packed.owner`), it computes the split source's logits bit for bit; each saves
    back every tensor as it came and the `swa_*` geometry it was read with. Values of another width than
    the model's, which no kind sets apart, are refused by name (ledger 4290)."""
    from dew.interop.hf_decoders import translate_config

    split = sliding_source(tmp_path / 'split', 'split')
    fused_tensors = sliding_source(tmp_path / 'fused', 'fused_qkv')
    config = json.loads((tmp_path / 'split' / 'config.json').read_text())
    sliding = translate_config(config)['kinds']['sliding_attention']
    assert (sliding['num_heads'], sliding['num_kv_heads'], sliding['head_dim']) == (2, 1, 24)
    with pytest.raises(ValueError):
        translate_config({**config, 'swa_v_head_dim': 12})
    loaded, expected = logits(tmp_path / 'split')
    reread, actual = logits(tmp_path / 'fused')
    np.testing.assert_array_equal(actual, expected)
    for source, tensors in ((loaded, split), (reread, fused_tensors)):
        saved = tmp_path / f'saved-{len(tensors)}'
        source.save(saved)
        written = load_file(saved / 'model.safetensors')
        assert sorted(written) == sorted(tensors)
        for name, tensor in tensors.items():
            np.testing.assert_array_equal(written[name], tensor, err_msg=name)
        stated = json.loads((saved / 'config.json').read_text())
        assert {key: stated[key] for key in SLIDING} == {key: config[key] for key in SLIDING}


STORED = {'quant_method': 'fp8', 'fmt': 'e4m3', 'weight_block_size': [128, 128],
          'activation_scheme': 'dynamic', 'store_dtype': 'mxfp4', 'mxfp4_block_size': 32}
"""The Pro release's quantization_config, its ignored_layers set per source."""


def block_scales(weight, runs: int) -> np.ndarray:
    """The float32 scale DeepGEMM's FP8 cast (`per_block_cast_to_fp8`) gives each 128 x 128 block of each of
    `runs` equal runs of `weight`'s rows: the block's largest magnitude, at least 1e-4, over 448, rounded
    once."""
    def scales(run):
        return np.asarray([[max(np.abs(run[row:row + 128, column:column + 128]).max(), np.float32(1e-4))
                            / np.float32(448) for column in range(0, run.shape[1], 128)]
                           for row in range(0, run.shape[0], 128)], np.float32)
    return np.concatenate([scales(run) for run in np.split(np.asarray(weight, np.float32), runs)])


@attending("reference")
def test_a_store_dtype_mxfp4_source_loads_its_decoded_weights_and_saves_its_codes_back(tmp_path):
    """The tiny stored as the Pro release stores itself: the fused qkv in FP8
    blocks a run a key head, the dense MLP in FP8 blocks, the routed experts
    in MXFP4 and o_proj as it is (ignored_layers). On its weights alone it loads
    to the model its decoded weights make, logits bit for bit, and as declared
    it rounds its FP8 Linears' inputs. It saves back every FP8 and
    E2M1 code and every E8M0 exponent it read; an FP8 block's float32 scale
    comes back as DeepGEMM's cast computes it from the decoded block
    (`block_scales`), bit for bit."""
    config = json.loads((TINY / 'config.json').read_text())
    tensors = fused(load_file(TINY / 'model.safetensors'), config)
    store = codecs.mxfp4_store(128, config['num_key_value_heads'])
    quantized = [name for name in tensors if name.endswith(('qkv_proj.weight', 'mlp.gate_proj.weight',
                                                            'mlp.up_proj.weight', 'mlp.down_proj.weight'))]
    stored = encoded_form(store, tensors, quantized)
    ignored = sorted(name.removesuffix('.weight') for name in tensors if name.endswith('o_proj.weight'))
    source, dense = tmp_path / 'stored', tmp_path / 'decoded'
    for directory, quantization, weights in ((source, {**STORED, 'ignored_layers': ignored}, stored),
                                             (dense, None, store.dequantize(stored))):
        directory.mkdir()
        fields = {**config, 'attention_projection_layout': 'fused_qkv'}
        (directory / 'config.json').write_text(json.dumps(
            fields if quantization is None else {**fields, 'quantization_config': quantization}))
        save_file(weights, directory / 'model.safetensors')
    np.testing.assert_array_equal(logits(source, unrounded_inputs=True)[1], logits(dense)[1])
    loaded, _ = logits(source)
    marked = flatten_dict(loaded.variables[QUANTIZATION])
    assert loaded.model.expert_inputs is None and {path[-2] for path in marked} == {
        'q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj', 'down_proj'}
    loaded.save(tmp_path / 'saved')
    written = load_shards(tmp_path / 'saved')
    assert sorted(written) == sorted(stored)
    decoded = store.dequantize(stored)
    for name, tensor in stored.items():
        if name.endswith('_scale_inv'):
            weight = name.removesuffix('_scale_inv')
            runs = config['num_key_value_heads'] if weight.endswith('.self_attn.qkv_proj.weight') else 1
            np.testing.assert_array_equal(written[name], block_scales(decoded[weight], runs), err_msg=name)
        else:
            assert written[name].dtype == tensor.dtype, name
            np.testing.assert_array_equal(written[name].view(np.uint8), tensor.view(np.uint8), err_msg=name)


@pytest.mark.parametrize("source", ["mimo_v2", "inkling2"])
def test_a_source_dew_runs_the_processor_of_reads_one_image_alike_however_it_is_given(tmp_path, source):
    """A processor of Dew's own (`OWN_PROCESSORS`) reads an image as an array, a PIL image, a path or its
    encoded bytes to the same fields, a path being one image and never its characters; pads a batch's rows as
    its tokenizer pads; and reads a chat's image part as its own call reads the template's text beside it."""
    from PIL import Image
    from transformers import AutoTokenizer

    from dew.interop.processors import OWN_PROCESSORS

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_files("gpt2"), local_files_only=True)
    marks = ["<|start|>", "<|image|>", "<|end|>"]
    tokenizer.add_special_tokens({"additional_special_tokens": marks, "pad_token": "<|pad|>"})
    start, image, end = tokenizer.convert_tokens_to_ids(marks)
    mimo = source == "mimo_v2"
    held = "".join(marks) if mimo else marks[1]
    tokenizer.chat_template = ("{% for message in messages %}{% for part in message['content'] %}"
                               "{{ part['text'] if part['type'] == 'text' else '" + held + "' }}"
                               "{% endfor %}{% endfor %}")
    config = ({"processor_config": {"vision_start_token_id": start, "vision_end_token_id": end,
                                    "image_token_id": image}} if mimo else
              {"image_token_id": image,
               "vision_config": {"native_patch_size": 14, "adapter_merge_size": 2}})
    processor = OWN_PROCESSORS[source](tokenizer, config)
    # 2 by 3 merged blocks of 28 pixels a side, which neither source resizes.
    pixels = np.random.default_rng(0).integers(0, 256, (56, 84, 3), dtype=np.uint8)
    path = tmp_path / "image.png"
    Image.fromarray(pixels).save(path)

    texts = [f"one image {held} here", "a longer row of text that holds no image, for the other's padding"]

    def read(images, text=texts):
        return {name: np.asarray(value) for name, value in processor(text=text, images=images).items()}

    fields = read(pixels)
    first, second = (list(tokenizer.encode(text)) for text in texts)
    at = first.index(image)
    first = first[:at] + [image] * 6 + first[at + 1:]
    width = max(len(first), len(second))
    assert [row[kept.astype(bool)].tolist() for row, kept in
            zip(fields["input_ids"], fields["attention_mask"], strict=True)] == [first, second]
    assert fields["input_ids"].shape == (2, width) and tokenizer.pad_token_id in fields["input_ids"]
    if mimo:
        assert fields["image_grid_thw"].tolist() == [[1, 4, 6]] and len(fields["pixel_values"]) == 24
    else:
        assert fields["image_grid_thw"].tolist() == [[1, 2, 3]]
        np.testing.assert_array_equal(fields["pixel_values"][1],
                                      (pixels[:28, 28:56].astype(np.float32) - 127.5) / np.float32(127.5))
    for given in (Image.open(path), path, str(path), path.read_bytes(), [str(path)]):
        again = read(given)
        assert again.keys() == fields.keys()
        for name, value in fields.items():
            np.testing.assert_array_equal(again[name], value)

    # A photo stored on its side, as a camera's orientation tag (8, a quarter turn) says, reads upright; and
    # a transparent pixel shows what each source lays an image over, white or a checkerboard, never its own
    # colour.
    sideways, tag = Image.fromarray(np.rot90(pixels, -1)), Image.Exif()
    tag[0x0112] = 8
    sideways.save(tmp_path / "sideways.png", exif=tag)
    clear = Image.fromarray(np.dstack([pixels, np.zeros(pixels.shape[:2], np.uint8)]))
    clear.save(tmp_path / "clear.png")
    tiles = (np.arange(56)[:, None] // 8 + np.arange(84)[None, :] // 8) % 2
    under = np.where(tiles == 0, 204, 153)[..., None] if not mimo else np.full((56, 84, 1), 255)
    laid = np.repeat(under, 3, axis=2).astype(np.uint8)
    for name, shown in (("sideways.png", pixels), ("clear.png", laid)):
        np.testing.assert_array_equal(read(tmp_path / name)["pixel_values"], read(shown)["pixel_values"])

    if mimo:
        # An EXIF block that cannot be read states no orientation, as the reference's loader takes one.
        for name, stated in (("whole.jpg", b""), ("broken.jpg", b"Exif\0\0no TIFF header")):
            Image.fromarray(pixels).save(tmp_path / name, dpi=(72, 72), exif=stated)
        np.testing.assert_array_equal(read(tmp_path / "broken.jpg")["pixel_values"],
                                      read(tmp_path / "whole.jpg")["pixel_values"])

    chat = [{"role": "user", "content": [{"type": "image", "image": str(path)},
                                         {"type": "text", "text": "what?"}]}]
    asked = processor.apply_chat_template(chat, tokenize=True, return_dict=True)
    direct = read([pixels], text=f"{held}what?")
    assert isinstance(asked, Mapping) and asked.keys() == direct.keys()
    for name, value in direct.items():
        np.testing.assert_array_equal(asked[name], value)
    with pytest.raises(ValueError):
        processor(text=[held * 2], images=[pixels])
    with pytest.raises(ValueError):
        processor(text=[held], images=[pixels], videos=[pixels])
