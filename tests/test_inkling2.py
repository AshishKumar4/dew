"""Inkling 2's text decoder against transformers' own (huggingface/transformers at 3a96649,
models/inkling2_loop/modeling_inkling2_loop.py), which the suite's transformers predates:
tools/inkling2_fixture.py writes tests/fixtures/hf/inkling2-tiny in the release's names and layout, and
inkling2-tiny-nvfp4 with its experts stored as the release stores them (NVFP4 and MXFP8), and records their
logits there, whole and at the shapes a cached decode computes them."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import allocated_cache, attending, steps_from
from reference_error import assert_as_exact, declared_seeds, dew_path, indexed_recording, recording, widened

from dew.interop import Pretrained
from dew.interop.hf_decoders import translate_config

FIXTURES = Path(__file__).parent / 'fixtures' / 'hf'
TINY = FIXTURES / 'inkling2-tiny'
SHAPE = (2, 40)
"""The ids' shape check 1 draws in, as the recorder drew them (tools/inkling2_fixture.py)."""
STEPPED = 24
"""The tokens the recorder's cached decode prefills before it steps a token at a time."""
RELEASE = json.loads((TINY / 'config.json').read_text())


def load(fixture):
    return Pretrained.load(FIXTURES / fixture, dtype='float32')


def draw(seed):
    """Check 1's ids, uniform over the embedding's rows, as the recorder drew them."""
    vocabulary = RELEASE['text_config']['vocab_size']
    return np.random.default_rng(seed).integers(0, vocabulary, SHAPE).astype(np.int32)


def decoded(model, variables, ids):
    """`ids`' logits from a cached decode: the first `STEPPED` prefilled, then a token a call."""
    cache = allocated_cache(model, variables, ids.shape[0])
    prefilled, state = model.apply({**variables, 'cache': cache}, ids[:, :STEPPED], decode=True,
                                   mutable=['cache'])
    steps, _ = steps_from(model, variables, state['cache'], ids[:, STEPPED:])
    return jnp.concatenate([prefilled, steps], axis=1)


@attending("reference")
@pytest.mark.parametrize('leaf', ['logits', 'stepped_logits'])
@pytest.mark.parametrize('fixture', ['inkling2-tiny', 'inkling2-tiny-nvfp4', 'inkling2-small-tiny'])
def test_its_logits_are_on_par_with_transformers(fixture, leaf):
    """The release-layout load's fp32 logits, whole (`logits`) and through its cache (`stepped_logits`: 24
    ids prefilled, then one a call through the loop's per-pass caches, the depth reads' blocks and the
    short convolutions' histories), on par with transformers' fp32 run from its float64 twin (check 1),
    over its recording's seeds: Dew's own float64 whole forward is the truth, held at every seed to the
    recording's sketch. The head scores the release's unpadded rows alone; the NVFP4 and MXFP8 experts
    decode as transformers dequantizes them (`codecs.inkling2_experts`). Inkling 2 Small's
    (`inkling2-small-tiny`, its own code, models/inkling2, which builds no first layer's attention input and
    a head of its unpadded rows alone) is read as Mini's release is (`INKLING2_SMALL`)."""
    loaded = load(fixture)
    wide = loaded.model.clone(dtype=jnp.float64)
    path = FIXTURES / fixture / 'recorded_logits.npz'
    seeds = declared_seeds(path)['logits']
    truth_of = jax.jit(lambda ids: {leaf: wide.apply(widened(loaded.variables), ids)})
    recorded, reference, truth = indexed_recording(
        recording(path), 'logits', seeds, truth_fn=lambda inputs: truth_of(inputs['input_ids']),
        inputs_of=lambda seed: {'input_ids': draw(seed)}, leaves=(leaf,))
    model, variables = loaded.model, loaded.variables
    run = (jax.jit(lambda ids: model.apply(variables, ids)) if leaf == 'logits'
           else jax.jit(lambda ids: decoded(model, variables, ids)))
    assert_as_exact(lambda index, inputs: {leaf: run(inputs['input_ids'])}, reference, recorded, 'Inkling 2',
                    seeds=seeds, truth_fn=truth)


@attending("reference")
def test_a_cached_decode_at_given_places_scores_as_its_whole_call():
    """The release-layout load decoding at places the caller gives from 100 on (24 prefilled, then one a
    call), on par with its whole call at those places (check 1, the whole call in float64 the truth): its
    relative bias reads each token's slot in the stream against each key's, as transformers' does
    (`get_relative_distance`), and its temperatures the places themselves."""
    loaded = load('inkling2-tiny')
    model, variables = loaded.model, loaded.variables
    places = jnp.broadcast_to(jnp.arange(SHAPE[1]) + 100, SHAPE)

    def stepped(variables, ids):
        cache = allocated_cache(model, variables, ids.shape[0])
        prefilled, state = model.apply({**variables, 'cache': cache}, ids[:, :STEPPED], decode=True,
                                       positions=places[:, :STEPPED], mutable=['cache'])

        def step(cache, column):
            token, place = column
            logits, state = model.apply({**variables, 'cache': cache}, token[:, None], decode=True,
                                        positions=place[:, None], mutable=['cache'])
            return state['cache'], logits[:, 0]

        # The steps one program under a scan (`steps_from`'s), where unrolled they compiled 16 decodes.
        _, steps = jax.lax.scan(step, state['cache'], (jnp.moveaxis(ids[:, STEPPED:], 1, 0),
                                                       jnp.moveaxis(places[:, STEPPED:], 1, 0)))
        return jnp.concatenate([prefilled, jnp.moveaxis(steps, 0, 1)], axis=1)

    wide = model.clone(dtype=jnp.float64)
    whole = jax.jit(lambda variables, ids: model.apply(variables, ids, positions=places))
    held = widened(variables)
    truth = jax.jit(lambda _, ids: wide.apply(held, ids, positions=places))
    assert_as_exact(jax.jit(stepped), dew_path(whole), lambda seed: (variables, draw(seed)),
                    'Inkling 2 at given places', seeds=8, truth_fn=truth)


def test_a_source_whose_loop_changed_is_refused_its_save():
    """A save writes the release's config as published, so a loaded source whose loop computes otherwise
    than its config states is refused before a tensor is written (row 13561): one whose
    messages mix their summaries as they are, where the release's normalize them. One run at another pass
    count is refused before that, as a model: its draft's taps name the loop's visits."""
    import dataclasses

    from dew.interop.decoder_parts import ExportRefused

    loaded = load('inkling2-tiny')
    loop = loaded.model.loop
    plain = dataclasses.replace(loop, messages=dataclasses.replace(
        loop.messages, normalize_values=not loop.messages.normalize_values))
    with pytest.raises(ExportRefused):
        dataclasses.replace(loaded, model=loaded.model.clone(loop=plain)).export()
    passes = dataclasses.replace(loaded.model.loop, steps=loaded.model.loop.steps + 1)
    with pytest.raises(ValueError):
        dataclasses.replace(loaded, model=loaded.model.clone(loop=passes)).export()


@pytest.mark.parametrize(('section', 'change'), [
    ('text_config', {'local_layer_ids': [0, 1, 2, 3, 4, 5]}), ('text_config', {'rope_theta': 10000.0}),
    ('text_config', {'loop_config': {**RELEASE['text_config']['loop_config'], 'core_step': 1}}),
    ('text_config', {'scoring_func': 'softmax'}), ('mtp_config', {'markov_head_type': 'bigram'}),
    ('mtp_config', {'q_bias': True}), ('mtp_config', {'hidden_size': 32}),
    ('mtp_config', {'dflare_mode': 'mean'}), ('mtp_config', {'max_position_embeddings': 64}),
], ids=['kinds-disagreeing', 'unknown-field', 'unknown-loop-field', 'softmax-router', 'draft-bigram-head',
        'draft-query-bias', 'draft-narrower', 'draft-unknown-field', 'draft-short-reach'])
def test_a_config_it_cannot_compute_is_refused(section, change):
    """A text config whose layers' kinds transformers and the release's own fields state apart, stating a
    field the release states none of, or scoring its router otherwise, or a draft (`mtp_config`, row 12945)
    whose head, biases, width or reach the release's states otherwise, or stating a field it states none
    of, is refused rather than read as some other model; the fixture's own config, which each changes one
    field of, reads (the logits' test)."""
    translate_config(RELEASE)
    with pytest.raises(ValueError):
        translate_config({**RELEASE, section: {**RELEASE[section], **change}})


def test_an_edit_inside_an_mxfp8_group_whose_scale_is_nan_is_refused():
    """A finite value edited into an MXFP8 group whose E8M0 scale is 0xff, whose every code decodes to NaN,
    is refused rather than written back as NaN (audit 2026-11-27 P04); the same edit in a finite group is
    written, and the NaN group left as loaded keeps its codes."""
    import ml_dtypes

    from dew.interop.codecs import inkling2_experts

    name = 'model.llm.layers.2.mlp.experts.down_proj'
    codes = np.full((1, 2, 32), 1.0, ml_dtypes.float8_e4m3fn)
    stored = {name: codes, name + '_scale': np.asarray([[[0xff], [127]]], np.uint8)}
    codec = inkling2_experts(stored, {name: 'float32'})
    held = np.asarray(codec.decode(stored, name), np.float32)
    edited = held.copy()
    edited[0, 0, 0] = 1.0
    with pytest.raises(ValueError):
        codec.encode(name, edited)
    finite = held.copy()
    finite[0, 1, 0] = 2.0
    written = codec.encode(name, finite)[name].view(np.uint8)
    np.testing.assert_array_equal(written[0, 0], codes.view(np.uint8)[0, 0])
    assert written[0, 1, 0] == np.asarray(ml_dtypes.float8_e4m3fn(2.0)).view(np.uint8)


def test_a_release_and_its_vision_tower_load_without_their_weights_at_their_shapes():
    """A load without its weights (`Pretrained.load(..., weights=False)`, how tools/lineage_reference.py
    reads a release) builds the model the full load builds, every variable at its shape and dtype: the
    vision tower's patch map and class position laid out by their shapes alone, no value asked."""
    full = load('inkling2-vision-tiny')
    shapes = Pretrained.load(FIXTURES / 'inkling2-vision-tiny', weights=False, dtype='float32')
    assert shapes.model == full.model
    assert jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), shapes.variables) == jax.tree.map(
        lambda leaf: (leaf.shape, leaf.dtype), full.variables)


def test_its_expert_banks_are_read_by_their_layout_whatever_type_or_format_states_them():
    """Inkling 2's expert banks are read by their tensor layout, fused `w13_weight` and `w2_weight` beside
    their scales (`codecs.with_expert_banks`), not by the release's model_type: a release of another type
    storing them under ModelOpt NVFP4 (Inkling-2-Small), or its MXFP8 banks alone under fp8 `[1, 32]` ue8m0
    blocks (Inkling-2-Small-MXFP8), names and decodes each bank as Inkling 2's own codec does."""
    from dew.interop import codecs
    from dew.interop.sources import load_shards

    tensors = load_shards(FIXTURES / 'inkling2-tiny-nvfp4')
    own = codecs.inkling2_experts()
    banks = own.names(tensors)
    nvfp4 = [name for name in banks if name + '_amax' in tensors]
    mxfp8 = [name for name in banks if name not in nvfp4]
    assert nvfp4 and mxfp8
    mxfp8_only = {name: tensor for name, tensor in tensors.items()
                  if not any(name.startswith(bank) for bank in nvfp4)}
    stated = ((tensors, banks, {'quant_method': 'modelopt', 'quant_algo': 'NVFP4'}),
              (mxfp8_only, mxfp8, {'quant_method': 'fp8', 'activation_scheme': 'dynamic',
                                   'weight_block_size': [1, 32], 'scale_fmt': 'ue8m0',
                                   'modules_to_not_convert': ['model.llm.unembed',
                                                              'model.llm.layers.*.attn.*']}))
    for held, named, quantization in stated:
        codec = codecs.source_quantization({'model_type': 'inkling2', 'quantization_config': quantization})
        assert codec is not None and codec.names(held) == tuple(named)
        for name in named:
            np.testing.assert_array_equal(codec.decode(held, name), own.decode(held, name))


def test_a_release_stating_a_variable_pass_count_loads_as_its_reference_computes(tmp_path):
    """A release stating fields its reference reads nowhere (TML-d24-varloop-research's
    `tool_call_author_name_mode`, and `loop_config.is_varloop`, a pass count chosen at inference) loads as
    transformers computes it: its loop at the fixed passes, the model and every variable the release's
    without them, and both named unread in its record (`Pretrained.lineage`)."""
    import shutil

    directory = Path(shutil.copytree(FIXTURES / 'inkling2-tiny', tmp_path / 'varloop'))
    config = json.loads((directory / 'config.json').read_text())
    text = config['text_config']
    config['text_config'] = {**text, 'tool_call_author_name_mode': 'tool',
                             'loop_config': {**text['loop_config'], 'is_varloop': True}}
    (directory / 'config.json').write_text(json.dumps(config))
    stated, own = Pretrained.load(directory, dtype='float32'), load('inkling2-tiny')
    assert stated.model == own.model
    jax.tree.map(np.testing.assert_array_equal, stated.variables, own.variables)
    assert stated.lineage['unread'] == ['loop_config.is_varloop', 'tool_call_author_name_mode']
