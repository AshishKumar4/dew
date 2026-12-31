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
from model_support import allocated_cache, attending, float64_twin, steps_from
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


def load(fixture, **options):
    return Pretrained.load(FIXTURES / fixture, dtype='float32', **options)


def draw(seed):
    """Check 1's ids, uniform over the embedding's rows, as the recorder drew them."""
    vocabulary = RELEASE['text_config']['vocab_size']
    return np.random.default_rng(seed).integers(0, vocabulary, SHAPE).astype(np.int32)


def decoded(model, variables, ids, places=None):
    """Prefill, then scan one token at a time with the same position convention."""
    cache = allocated_cache(model, variables, ids.shape[0])
    prefix = {} if places is None else {'positions': places[:, :STEPPED]}
    prefilled, state = model.apply({**variables, 'cache': cache}, ids[:, :STEPPED], decode=True,
                                   mutable=['cache'], **prefix)
    steps, _ = steps_from(model, variables, state['cache'], ids[:, STEPPED:],
                          positions=None if places is None else places[:, STEPPED:])
    return jnp.concatenate([prefilled, steps], axis=1)


@attending("reference")
@pytest.mark.parametrize('leaf', ['logits', 'stepped_logits'])
@pytest.mark.parametrize('fixture', ['inkling2-tiny', 'inkling2-tiny-nvfp4', 'inkling2-small-tiny'])
def test_its_logits_are_on_par_with_transformers(fixture, leaf):
    """Compare unpadded logits to the recorded reference for the whole sequence and cached steps.
    Both use the wide forward as truth, checked against each recorded sketch. transformers dequantizes a
    release's experts and rounds none of their inputs (tests/test_contracts_coded_experts.py holds them)."""
    loaded = load(fixture, unrounded_inputs=True)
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
        return decoded(model, variables, ids, places)

    wide = model.clone(dtype=jnp.float64)
    whole = jax.jit(lambda variables, ids: model.apply(variables, ids, positions=places))
    held = widened(variables)
    truth = jax.jit(lambda _, ids: wide.apply(held, ids, positions=places))
    assert_as_exact(jax.jit(stepped), dew_path(whole), lambda seed: (variables, draw(seed)),
                    'Inkling 2 at given places', seeds=8, truth_fn=truth)


@attending("reference")
def test_blocks_kept_in_part_score_as_its_whole_call():
    """Six speculative verifies of five candidates behind a prefilled prompt, each row keeping none, some or
    all of each block, the rest wrong tokens: the logits of the kept tokens are on par with the whole call's
    (check 1, the whole call in float64 the truth). Each site's ring of four inputs wraps several times, the
    two rows at places of their own, and no layer's keys, message or count reads a dropped candidate."""
    from dew.nn.kv_cache import STAGED, staged
    from dew.nn.staged_steps import committed

    loaded = load('inkling2-tiny')
    model, variables = loaded.model, loaded.variables
    kept_of = jnp.array([(1, 3), (5, 2), (0, 4), (2, 1), (4, 3), (3, 2)], jnp.int32)
    (rows, length), width = SHAPE, 5
    scored = STEPPED + int(kept_of[:, 0].sum())
    assert scored == STEPPED + int(kept_of[:, 1].sum()) < length

    def verified(variables, ids):
        ids = jnp.asarray(ids)
        logits, state = model.apply({**variables, 'cache': allocated_cache(model, variables, rows)},
                                    ids[:, :STEPPED], decode=True, mutable=['cache'])
        out = jnp.zeros((rows, length, logits.shape[-1]), logits.dtype).at[:, :STEPPED].set(logits)

        def block(carry, kept):
            cache, count, out = carry
            places, keeps = count[:, None] + jnp.arange(width), jnp.arange(width) < kept[:, None]
            tokens = jnp.take_along_axis(ids, jnp.minimum(places, length - 1), axis=1)
            fed = jnp.where(keeps, tokens, (tokens + 1) % logits.shape[-1])
            with staged():
                got, left = model.apply({**variables, 'cache': cache}, fed, decode=True,
                                        mutable=['cache', STAGED])
            out = out.at[jnp.arange(rows)[:, None], jnp.where(keeps, places, length)].set(got, mode='drop')
            return (committed(cache, left['cache'], left[STAGED], kept), count + kept, out), None

        (_, _, out), _ = jax.lax.scan(block, (state['cache'], jnp.full((rows,), STEPPED), out), kept_of)
        return out[:, :scored]

    wide, held = model.clone(dtype=jnp.float64), widened(variables)
    whole = jax.jit(lambda variables, ids: model.apply(variables, ids)[:, :scored])
    truth = jax.jit(lambda _, ids: wide.apply(held, ids)[:, :scored])
    assert_as_exact(jax.jit(verified), dew_path(whole), lambda seed: (variables, draw(seed)),
                    'Inkling 2 in blocks kept in part', seeds=8, truth_fn=truth)


def test_a_source_whose_loop_changed_is_refused_its_save():
    """An unchanged release exports all its tensors, but a different loop needs a new layout."""
    import dataclasses

    from safetensors.numpy import load_file

    from dew.interop.decoder_parts import ExportRefused
    from dew.interop.sources import load_shards

    loaded = load('inkling2-tiny')
    original, written = load_shards(TINY), loaded.export()
    original.update({'mtp.' + name: value for name, value in load_file(TINY / 'mtp.safetensors').items()})
    assert set(written) == set(original)
    for name in written:
        np.testing.assert_array_equal(written[name], original[name], err_msg=name)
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
    blocks (Inkling-2-Small-MXFP8), names and decodes each bank as Inkling 2's own codec does. A load's
    storage of each (`dequantize`), its experts decoded apart into the dtype the load keeps, holds bit for
    bit the float32 bank cast to it."""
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
        kept = {dtype: codec.dequantize(held, param_dtype=dtype) for dtype in ('bfloat16', 'auto')}
        for name in named:
            whole = np.asarray(own.decode(held, name))
            np.testing.assert_array_equal(codec.decode(held, name), whole)
            for dtype, bits in (('bfloat16', np.uint16), ('auto', np.uint32)):
                expected = whole.astype(whole.dtype if dtype == 'auto' else jnp.dtype(dtype))
                assert kept[dtype][name].dtype == expected.dtype
                np.testing.assert_array_equal(np.asarray(kept[dtype][name]).view(bits), expected.view(bits))


@pytest.mark.parametrize('spellings', [('model.llm.',), ('llm.',), ('model.llm.', 'llm.')],
                         ids=['prefixed', 'unprefixed', 'both'])
def test_its_expert_banks_load_packed_bit_for_bit_and_export_byte_for_byte(tmp_path, spellings):
    """Inkling 2's expert banks loaded packed (`packed_weights=True`, `codecs.inkling2_experts`), NVFP4 ones
    as words and its last layers' MXFP8 ones as their stored planes, no float32 decode of their bytes: the
    fused `w13_weight` bound to its two kernels along strided output columns and `w2_weight` whole, each
    moved out of `params`; each bank's values, the -0.0 NVFP4's code 8 holds among them, bit for bit the
    dense load's, at the shapes and dtypes a load without weights states; the release exported byte for
    byte; its logits the dense load's against float64 truth; scales of other blocks than its codes refused.
    Beside a vision tower (a media wrapper, which reads its decoder spelled either way), a release spelling
    its decoder `llm.*`, or storing both spellings together, loads and exports packed alike under its own
    names, each bank bound once."""
    import collections

    import ml_dtypes
    from flax.traverse_util import flatten_dict

    from dew.interop.codecs import inkling2_experts
    from dew.interop.sources import load_shards
    from dew.nn.kernels import formats
    from dew.quantization import QUANTIZATION, packed_values

    directory = FIXTURES / 'inkling2-tiny-nvfp4'
    if spellings != ('model.llm.',):
        directory = _nvfp4_release(tmp_path / 'release', {
            spelled: tensor for name, tensor in load_shards(directory).items()
            for spelled in ([spelling + name.removeprefix('model.llm.') for spelling in spellings]
                            if name.startswith('model.llm.') else [name])})
    # Its packed products read their rows in bfloat16: a load computing in float32 is refused, not rounded.
    with pytest.raises(ValueError):
        Pretrained.load(directory, dtype='float32', packed_weights=True)
    abstract = Pretrained.load(directory, dtype='bfloat16', weights=False, packed_weights=True)
    dense = Pretrained.load(directory, dtype='bfloat16', packed_weights=False)
    packed = Pretrained.load(directory, dtype='bfloat16', packed_weights=True)

    def banks(loaded):
        flat = flatten_dict(dict(loaded.variables.get(QUANTIZATION, {})),
                            is_leaf=lambda _, leaf: isinstance(leaf, formats.PACKED_BANKS))
        return {path: leaf for path, leaf in flat.items() if isinstance(leaf, formats.PACKED_BANKS)}

    def planes(bank):
        return jax.tree.map(lambda plane: (tuple(plane.shape), np.dtype(plane.dtype)), bank)

    held, shapes = banks(packed), banks(abstract)
    # Each bank bound once, however many spellings store it: the interleaved `w13_weight` as its two
    # kernels, `w2_weight` as one.
    release = load_shards(FIXTURES / 'inkling2-tiny-nvfp4')
    expected = collections.Counter()
    for name in (scale.removesuffix('_scale') for scale in release if scale.endswith('_weight_scale')):
        kernels = 2 if name.endswith('w13_weight') else 1
        expected[formats.NvFp4 if name + '_amax' in release else formats.MxFp8Bank] += kernels
    assert set(expected) == {formats.NvFp4, formats.MxFp8Bank}
    assert collections.Counter(type(bank) for bank in held.values()) == expected
    assert set(shapes) == set(held)
    assert not set(held) & set(flatten_dict(dict(packed.variables['params'])))
    dense_params = flatten_dict(dict(dense.variables['params']))
    for path, bank in held.items():
        assert planes(shapes[path]) == planes(bank)
        values = (packed_values(bank) if isinstance(bank, formats.NvFp4)
                  else bank.checked().decoded(jnp.float32))
        np.testing.assert_array_equal(np.asarray(values, np.float32).view(np.uint32),
                                      np.asarray(dense_params[path], np.float32).view(np.uint32))
    exported = packed.export()
    for name, stored in load_shards(directory).items():
        np.testing.assert_array_equal(np.asarray(exported[name]).view(np.uint8),
                                      np.asarray(stored).view(np.uint8), err_msg=name)
    wrong_blocks = {'k': np.zeros((8, 64, 32), np.uint8),
                    'k_scale': np.ones((1, 64, 4), ml_dtypes.float8_e4m3fn),
                    'k_amax': np.ones((8,), np.float32),
                    'k_outer_scale_denominator': np.ones((8,), np.float32)}
    with pytest.raises(ValueError):
        inkling2_experts().as_packed(wrong_blocks, 'k')
    wide = float64_twin(dense.model)
    widened_variables = widened(dense.variables)

    def tokens(seed):
        return (jnp.asarray(np.random.default_rng(seed).integers(0, 64, (2, 8)), jnp.int32),)

    assert_as_exact(jax.jit(lambda ids: packed.model.apply(packed.variables, ids, train=False)),
                    jax.jit(lambda ids: dense.model.apply(dense.variables, ids, train=False)), tokens,
                    'packed Inkling 2', seeds=8,
                    truth_fn=jax.jit(lambda ids: wide.apply(widened_variables, ids, train=False)))


def test_a_packed_load_exports_mxfp8_codes_below_bfloat16s_range(tmp_path):
    """A release whose MXFP8 bank holds E4M3's least code under E8M0's least byte, `2 ** -136`, which bfloat16
    rounds to zero: loaded packed at bfloat16 and exported, every tensor is the release's, byte for byte."""
    from dew.interop.sources import load_shards

    tensors = dict(load_shards(FIXTURES / 'inkling2-tiny-nvfp4'))
    bank = next(name.removesuffix('_scale') for name in tensors if name.endswith('.w2_weight_scale')
                and name.removesuffix('_scale') + '_amax' not in tensors)
    codes, scales = np.array(tensors[bank]), np.array(tensors[bank + '_scale'])
    codes.view(np.uint8)[0, 0, :32], scales[0, 0, 0] = 1, 0
    directory = _nvfp4_release(tmp_path / 'release', {**tensors, bank: codes, bank + '_scale': scales})
    exported = Pretrained.load(directory, dtype='bfloat16', packed_weights=True).export()
    for name, tensor in load_shards(directory).items():
        np.testing.assert_array_equal(np.asarray(exported[name]).view(np.uint8),
                                      np.asarray(tensor).view(np.uint8), err_msg=name)


def _nvfp4_release(directory: Path, tensors):
    """inkling2-tiny-nvfp4's decoder as `tensors` hold it beside inkling2-vision-tiny's tower (the same
    decoder's), one release, saved at `directory`: a media wrapper, whose decoder its load reads spelled
    `model.llm.*` or `llm.*`."""
    from safetensors.numpy import save_file

    from dew.interop.sources import load_shards

    vision = FIXTURES / 'inkling2-vision-tiny'
    quantization = json.loads((FIXTURES / 'inkling2-tiny-nvfp4' / 'config.json').read_text())
    config = {**json.loads((vision / 'config.json').read_text()),
              'quantization_config': quantization['quantization_config']}
    tower = {name: tensor for name, tensor in load_shards(vision).items() if name.startswith('model.visual.')}
    directory.mkdir()
    (directory / 'config.json').write_text(json.dumps(config))
    save_file({name: np.asarray(tensor) for name, tensor in {**tensors, **tower}.items()},
              str(directory / 'model.safetensors'))
    return directory


@pytest.mark.parametrize('factors', ['stored', 'one_row'])
@pytest.mark.parametrize('agrees', [True, False], ids=['equal', 'different'])
def test_a_packed_banks_dense_spelling_is_checked_against_its_values(tmp_path, agrees, factors):
    """A release storing an NVFP4 bank beside a dense spelling of it (its `llm.*` alias decoded, which a
    wrapper reads as the same weight) loads packed where the two hold equal values, the bank bound in the
    dense leaf's place, and is refused where they differ: the alias is checked on the source's values, an
    expert at a time, before the bank takes its place (`quantized_weights.source_aliases`); its experts'
    factors stored as the fixture stores them or as one row `[1, experts]` over a scalar denominator."""
    from dew.interop import codecs
    from dew.interop.sources import load_shards
    from dew.quantization import QUANTIZATION

    tensors = dict(load_shards(FIXTURES / 'inkling2-tiny-nvfp4'))
    bank = next(name.removesuffix('_amax') for name in tensors if name.endswith('w2_weight_amax'))
    if factors == 'one_row':
        tensors[bank + '_amax'] = np.asarray(tensors[bank + '_amax']).reshape(1, -1)
        tensors[bank + '_outer_scale_denominator'] = np.asarray(
            tensors[bank + '_outer_scale_denominator']).reshape(())
        assert tensors[bank + '_amax'].size > 1
    dense = np.array(codecs.inkling2_experts().decode(tensors, bank), np.float32)
    if not agrees:
        dense.flat[0] += 1.0
    alias = 'llm.' + bank.removeprefix('model.llm.')
    directory = _nvfp4_release(tmp_path / 'aliased', {**tensors, alias: dense})
    if not agrees:
        with pytest.raises(ValueError):
            Pretrained.load(directory, dtype='bfloat16', packed_weights=True)
        return
    packed = Pretrained.load(directory, dtype='bfloat16', packed_weights=True)
    reference = Pretrained.load(_nvfp4_release(tmp_path / 'alone', tensors), dtype='bfloat16',
                                packed_weights=True)
    assert (jax.tree.structure(dict(packed.variables[QUANTIZATION]))
            == jax.tree.structure(dict(reference.variables[QUANTIZATION])))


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
