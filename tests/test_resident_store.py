"""A decode's resident store (`dew.inference.tasks.resident`): a store held on the host has each run of
layers a scanned stack reads stacked there as its one-stage scan reads it, stacked by stage, before it is
placed, and one a task owns on the devices (a load's) at its load, through the host, and the cache its
holders open so, which each step reads and writes where they lie (row 14219), drawing what the stack run
unrolled draws over the same store; a store a task borrows on the devices a layer at a time has its runs
stacked once beside the caller's arrays (row 14305), as a host-memory layout's and a training split's are
not; the weights a released server's reload borrows are read where they lie where laid out as it holds
them."""

import jax
import jax.numpy as jnp
import pytest
from serving_support import (
    BUDGETS,
    DELTA_NET,
    PROMPTS,
    VOCAB,
    assert_same_generation,
    hybrid_model,
    hybrid_task,
    stacked_runs,
)

from dew.inference import TextGeneration
from dew.nn.backbones.causal_transformer import CausalTransformer

pytestmark = pytest.mark.usefixtures("scanned_stacks")
"""A task's resident store holds its runs as the scan reads them, which a stack under
`layer_scan="scanned"` does (`scanned_stacks`), every layer unrolled the default (row 4074)."""


def periodic_hybrid_model(vocab_size: int = VOCAB, width: int = 16) -> CausalTransformer:
    """`LM_HYBRID`'s pattern at toy size, two periods of three gated delta nets to an attention layer, which
    a scanned stack runs as one periodic run (`decoder_stages.one_stage_runs`)."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=8, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=64, dtype="float32",
        layer_types=(("linear_attention",) * 3 + ("full_attention",)) * 2,
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": DELTA_NET}}})


def host_task(stack=hybrid_model) -> TextGeneration:
    """`stack`'s greedy task (`hybrid_task`) over its drawn weights held on the host, which its resident
    store stacks there before it places them."""
    bound = hybrid_task(stack)
    return bound.bind(jax.device_get(bound.variables))


def test_a_store_a_task_owns_on_the_devices_stacks_each_run_once_handing_its_layers_over():
    """A store a task owns on the devices (a load's, `projections.staged_owned`) has each run its scan reads
    stacked by stage through the host, each layer's arrays given up as its run's bank is placed, so the
    devices hold one copy of the weights; no decode step stacks a run of its weights or states again (row
    14219, where every step stacked a load's runs into their banks), and it draws what the same weights
    held on the host draw (`tasks.resident`'s stacking)."""
    from dew.nn.backbones.layer_names import stacked_by_stage
    from dew.nn.projections import packed_owned, staged_owned

    bound = hybrid_task(periodic_hybrid_model)
    given = jax.tree.map(jnp.array, bound.variables)
    layers = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(given)
              if "layers_" in jax.tree_util.keystr(path)]
    owned = staged_owned(bound.model, packed_owned(bound.model, given))
    assert stacked_by_stage(owned["params"]) and all(leaf.is_deleted() for leaf in layers)
    assert not (stacked := stacked_runs(bound.model, bound.variables, 4, held=owned)), stacked
    loaded, host = bound.bind(owned), host_task(periodic_hybrid_model)
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        assert_same_generation(loaded(prompt, budget, key=index), host(prompt, budget, key=index))


