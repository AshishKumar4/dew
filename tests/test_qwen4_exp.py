"""Qwen4-Exp (ledger 849): tools/qwen4_exp_reference.py writes qwen4-exp-tiny from transformers' own class,
whose logits and greedy continuation tests/test_hf_reference_decoders.py holds Dew's to; this file holds
what the tiny cannot: the release's n-gram lookups, whose primes it cannot hold, its write-back and the
release's wrapper."""

from pathlib import Path

import numpy as np
from interop_support import assert_reloads, fixture_ids, transformers_arms
from model_support import attending
from reference_error import assert_as_exact

from dew.interop import Pretrained, PretrainedDecoder

ROOT = Path(__file__).parent / 'fixtures' / 'hf'
TINY = ROOT / 'qwen4-exp-tiny'


EXPORT_SEEDS = 16
"""The export's declared draws of ids against transformers' read of it (check 1), sized by `seeds_for`
paired with Dew's logits on armada."""


@attending("reference")
def test_an_export_opens_in_transformers_as_the_model_it_was(tmp_path):
    """qwen4-exp-tiny written back (a qwen4_exp_text config, its experts fused, its n-gram table in its row
    shards beside the buffers the class holds) opens in transformers' Qwen4ExpForCausalLM with no tensor
    missing, left over or misshapen, which computes Dew's logits on par from its float64 twin (check 1),
    and Dew reads it back as the model it was."""
    import torch
    from transformers import AutoModelForCausalLM

    loaded = Pretrained.load(TINY, dtype='float32')
    PretrainedDecoder.from_model(loaded.model, loaded.variables).save(tmp_path)
    model, report = AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.float32, attn_implementation='eager', experts_implementation='eager',
        output_loading_info=True)
    assert not any(report[key] for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys')), report
    reference, truth = transformers_arms(model.eval(), lambda model, ids: model(ids, use_cache=False).logits)
    assert_as_exact(lambda ids: loaded.model.apply(loaded.variables, ids), reference, fixture_ids(TINY),
                    'Qwen4-Exp export', seeds=EXPORT_SEEDS, truth_fn=truth)
    assert_reloads(loaded, tmp_path, np.load(TINY / 'input_ids.npy'))
