"""ModernBERT against transformers 5.17.0 under check 1 of the accuracy gate."""

from pathlib import Path

import jax.numpy as jnp
from arm_arithmetic import ahead_on_the_host
from interop_support import fixture_ids, transformers_arms, transformers_model
from reference_error import assert_as_exact

from dew.interop import Pretrained
from dew.nn.backbones.causal_transformer import CausalTransformer

FIXTURES = Path(__file__).parent / 'fixtures' / 'hf'
DIRECTORY = FIXTURES / 'modernbert-tiny'
BF16_SEEDS = 8
"""The bf16 states' declared draws of ids on a GPU's kernels (check 1), sized by `seeds_for` paired there."""


def modernbert_states_in_bf16_on_the_gpu_kernels():
    """'auto' runs the global layers on cuDNN and keeps the local layers'
    two-sided window off it, which cuDNN refuses; the bf16 states are on par
    with ModernBertModel's own bf16 run over drawn ids (check 1), from the
    float64 twin of its float32 load."""
    with ahead_on_the_host():
        # Loaded on the host in a GPU tier prepare, which computes nothing on its GPU (rows 7858, 7859),
        # its weights host arrays (`on_host`) so the arm's statement holds no device sharding.
        loaded = Pretrained.load(DIRECTORY, dtype='bfloat16', on_host=True)
    model, variables = loaded.model, loaded.variables
    reference, truth = transformers_arms(
        transformers_model(DIRECTORY, masked=True, dtype='bfloat16'),
        lambda model, ids: model.model(ids).last_hidden_state,
        source=transformers_model(DIRECTORY, masked=True))

    def states(ids):
        return model.apply(variables, ids, method=CausalTransformer.hidden_states)

    # The fixture's ids as a JAX array, so the gate traces the arm alone: a NumPy draw runs every plain
    # arm once eagerly to catch NumPy arithmetic (`reference_error._refuse_numpy_arms`), which compiled this
    # model op by op on a GPU.
    drawn = fixture_ids(DIRECTORY)
    assert_as_exact(lambda ids: states(ids).astype(jnp.float32), reference,
                    lambda seed: tuple(jnp.asarray(ids) for ids in drawn(seed)),
                    'ModernBERT bf16 states', seeds=BF16_SEEDS, truth_fn=truth)
