"""Temporary armada probe: change only the CPU individual-dot option on the joined Muon step."""
import jax
import numpy as np
import pytest
from test_plan import needs, one_device

from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import options
from dew.objectives.lm import LMObjective
from dew.optim import Muon, OptimConfig
from dew.training import Trainer


def joined_need(monkeypatch, emb):
    model = CausalTransformer(
        vocab_size=64, emb_features=emb, num_layers=4, num_heads=2, mlp_features=2 * emb, max_seq_len=32,
        layer_types=("sliding_attention", "sliding_attention", "full_attention", "full_attention"),
        kinds={"sliding_attention": {"window": 4}})
    config = OptimConfig(optimizer=Muon(), lr=1e-2)
    trainer = one_device(Trainer(LMObjective(model, seq_len=32), config, key=jax.random.key(0), split=1))
    text = (np.arange(66).reshape(2, 33) * 7 % 64).astype(np.int32)
    return needs(monkeypatch, trainer, lambda: trainer.fit(Pipeline(Memory({"text": text})).repeat().batch(2), steps=1))


@pytest.mark.parametrize("emb", (128, 384))
def test_individual_dot_reclaims_joined_muon_memory(monkeypatch, emb):
    jax.config.update("jax_enable_compilation_cache", False)
    flag = "xla_cpu_experimental_ynn_fusion_type"
    other = "LIBRARY_FUSION_TYPE_INDIVIDUAL_CONVOLUTION,LIBRARY_FUSION_TYPE_REDUCE"
    results = {}
    for enabled, value in ((False, other), (True, "LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT," + other)):
        options.release()
        with options.compiled_with({flag: value}), monkeypatch.context() as measuring:
            assert options.compiler_options()[flag] == value
            results[enabled] = joined_need(measuring, emb)
    off, on = results[False], results[True]
    print(f"MUON-INDIVIDUAL-DOT emb={emb}: off={off} on={on} recovered={off - on}", flush=True)
    assert off - on >= 1_000_000, (emb, off, on)
