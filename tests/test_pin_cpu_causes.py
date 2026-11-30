import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp

import test_chunked_cross_entropy as ce
from test_pin_cpu_probe import monitor


def test_ce_bounded_fma(monkeypatch):
    def affine(logits, scale, bias):
        if scale is None or bias is None:
            return original(logits, scale, bias)
        return jax.lax.fma(*jnp.broadcast_arrays(logits, scale.astype(logits.dtype), bias.astype(logits.dtype)))

    original = ce.chunked.scaled_logits
    monkeypatch.setattr(ce.chunked, 'scaled_logits', affine)
    monitor(monkeypatch)
    ce.test_the_scale_and_bias_gradients_match_full_logits_under_the_float64_rule(jnp.float32, (3, 11))


def test_gemm_restored_single_dot():
    repo = Path(__file__).resolve().parents[1]
    from dew._xla_flags import overridden

    flags = overridden(os.environ.get('XLA_FLAGS', ''),
                       '--xla_cpu_experimental_ynn_fusion_type=individual_dot,individual_convolution,reduce')
    target = 'tests/test_contracts_gemm.py::test_a_ternary_weight_product_holds_every_order[normal]'
    subprocess.run([sys.executable, '-m', 'pytest', '-q', target], cwd=repo,
                   env={**os.environ, 'XLA_FLAGS': flags}, check=True)
