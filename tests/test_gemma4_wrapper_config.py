"""Raw Gemma 4 configs retain the text class their wrapper declares."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
from interop_support import respelled
from model_support import attending

from dew.interop import Pretrained

SOURCE = Path(__file__).parent / 'fixtures' / 'hf' / 'gemma4-native-tiny'


@attending("reference")
def test_gemma4_unshared_layers_ignore_the_double_width_flag(tmp_path):
    def doubled(config):
        assert config['text_config']['num_kv_shared_layers'] == 0
        return {**config, 'text_config': {**config['text_config'], 'use_double_wide_mlp': True}}

    checkpoint = respelled(SOURCE, tmp_path / 'unshared', doubled)
    loaded = Pretrained.load(checkpoint, dtype='float32')
    original = Pretrained.load(SOURCE, dtype='float32')
    ids = jnp.asarray(np.load(SOURCE / 'input_ids.npy'))
    np.testing.assert_array_equal(loaded.model.apply(loaded.variables, ids),
                                  original.model.apply(original.variables, ids))
