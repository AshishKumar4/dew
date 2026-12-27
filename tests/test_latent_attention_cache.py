"""A latent attention's decode cache, which it keeps in the attention cache (`open_kv_cache`)."""

import jax
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P
from model_support import assert_leaves_equal, attending, decode_through, initialized

from dew.mesh import SEQUENCE_AXIS
from dew.nn.mla import MultiHeadLatentAttention
from dew.training import MeshSpec


@attending("xla")
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("index_topk", [None, 4], ids=["dense", "sparse"])
def test_a_sequence_split_prefill_keeps_the_same_latent_cache_and_continuation(index_topk):
    """A split prefill and two subsequent tokens keep the same slots and outputs as on one device."""
    module = MultiHeadLatentAttention(
        emb_features=32, num_heads=2, max_seq_len=16, q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=8,
        qk_rope_head_dim=4, v_head_dim=8, index_topk=index_topk, index_n_heads=2 if index_topk else None,
        index_head_dim=8 if index_topk else None)
    hidden = jax.random.normal(jax.random.key(7), (2, 10, 32))
    weights = initialized(module, hidden)

    @jax.jit
    def decoded(inputs):
        outputs, _, cache = decode_through(module, weights, inputs, prefill=8)
        return outputs, cache

    whole = decoded(hidden)
    mesh = MeshSpec(sequence=2).build(jax.devices()[:2])
    with jax.set_mesh(mesh):
        split = decoded(jax.device_put(hidden, NamedSharding(mesh, P(None, SEQUENCE_AXIS, None))))
    assert_leaves_equal(split, whole)
