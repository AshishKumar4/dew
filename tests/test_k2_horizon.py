"""K2 Horizon's dense decoder and its mixture of value experts against their own remote code:
tools/k2_horizon_reference.py writes tests/fixtures/hf/k2-horizon-tiny and
k2-horizon-mova-tiny, and pins the released configs. Both fixtures' logits and
greedy continuations are held to the remote code in
tests/test_hf_reference_decoders.py."""

import json
from pathlib import Path

import jax
import numpy as np
import pytest
from interop_support import reference_read
from model_support import attending
from reference_error import assert_as_exact

from dew.interop import Pretrained, PretrainedDecoder

ROOT = Path(__file__).parent / 'fixtures' / 'hf'
TINY = ROOT / 'k2-horizon-tiny'
MOVA = ROOT / 'k2-horizon-mova-tiny'


def load():
    return Pretrained.load(TINY, dtype='float32')


def fixture(name):
    return np.load(TINY / f'{name}.npy')


YARN_EXPORT_SEEDS = 8
"""The single-group export's declared draws of ids against transformers' Llama read of it (check 1),
sized by `seeds_for` paired with Dew's logits on the CPU."""


@attending("reference")
def test_a_single_group_exports_as_llama_with_its_yarn(tmp_path):
    """The 0.9B's shape, one group under YaRN, exports as Llama, whose norm
    is the same product in fp32 and whose rotary builds the same YaRN:
    transformers' LlamaForCausalLM reads it back on par with its fp32 forward
    from its float64 one over drawn ids (check 1)."""
    from tools.decoder_export_reference import Case

    loaded = load()
    single = loaded.model.clone(norms=None)
    PretrainedDecoder.from_model(single, loaded.variables).save(tmp_path)
    config = json.loads((tmp_path / 'config.json').read_text())
    assert config['model_type'] == 'llama'
    shape = np.shape(fixture('input_ids'))
    case = Case('llama', 'k2-horizon-tiny')

    def draw(seed):
        return (np.random.default_rng(seed).integers(0, config['vocab_size'], shape).astype(np.int32),)

    def read(wide):
        return reference_read(case, tmp_path, wide=wide)

    assert_as_exact(lambda ids: single.apply(loaded.variables, ids), read(wide=False), draw,
                    'Llama YaRN export', seeds=YARN_EXPORT_SEEDS, truth_fn=read(wide=True))


@attending("reference")
def test_value_experts_sit_on_the_routed_layers_and_a_gate_activation_on_a_gate():
    """Value experts without a mixture route no layer, and an output gate's activation needs the gate:
    both are refused, as is an activation the attention does not know."""
    loaded = Pretrained.load(MOVA, dtype='float32')
    ids = np.load(MOVA / 'input_ids.npy')
    for fields in ({'mixture': None}, {'output_gate': False}, {'output_gate_activation': 'tanh'}):
        with pytest.raises(ValueError):
            loaded.model.clone(**fields).init(jax.random.key(0), ids)
