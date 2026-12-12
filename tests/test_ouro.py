"""Ouro's looped decoder against its own remote code on transformers 4.56.2:
tools/ouro_reference.py writes tests/fixtures/hf/ouro-tiny and the 1.4B probe."""

import json
import shutil
from pathlib import Path

import numpy as np
from interop_support import assert_reloads, assert_same_stored_tensors
from model_support import attending

from dew.interop import Pretrained
from dew.interop.sources import load_shards

TINY = Path(__file__).parent / 'fixtures' / 'hf' / 'ouro-tiny'


@attending("reference")
def test_a_saved_checkpoint_reloads_bit_for_bit(tmp_path):
    source = shutil.copytree(TINY, tmp_path / "source")
    path = source / "config.json"
    # The explicit last step wins over the source's probability threshold.
    config = json.loads(path.read_text())
    config.update(total_ut_steps=4, early_exit_step=3, early_exit_threshold=0.6)
    path.write_text(json.dumps(config))
    loaded = Pretrained.load(source, dtype='float32')
    rebound = loaded.with_model(loaded.model.with_passes(2), key=0)
    saved = tmp_path / "saved"
    rebound.save(saved)
    assert_same_stored_tensors(load_shards(saved), load_shards(TINY))
    assert_reloads(rebound, saved, np.load(TINY / 'input_ids.npy'))


