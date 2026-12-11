"""Ouro's looped decoder against its own remote code on transformers 4.56.2:
tools/ouro_reference.py writes tests/fixtures/hf/ouro-tiny and the 1.4B probe."""

from pathlib import Path

import numpy as np
from interop_support import assert_reloads, assert_same_stored_tensors
from model_support import attending

from dew.interop import Pretrained
from dew.interop.sources import load_shards

ROOT = Path(__file__).parent / 'fixtures' / 'hf'
TINY = ROOT / 'ouro-tiny'
def load():
    return Pretrained.load(TINY, dtype='float32')


def fixture(name):
    return np.load(TINY / f'{name}.npy')



@attending("reference")
def test_a_saved_checkpoint_reloads_bit_for_bit(tmp_path):
    loaded = load()
    loaded.save(tmp_path)
    assert_same_stored_tensors(load_shards(tmp_path), load_shards(TINY))
    assert_reloads(loaded, tmp_path, fixture('input_ids'))
    # Rebound at two passes, its save publishes the model it holds, which reloads at two (`rebased_config`).
    rebound = loaded.with_model(loaded.model.with_passes(2), key=0)
    rebound.save(tmp_path / 'rebound')
    assert_reloads(rebound, tmp_path / 'rebound', fixture('input_ids'))


