"""A decode's resident store (`dew.inference.tasks.resident`): a store held on the host has each run of like
layers its decode scans stacked there as its one-stage scan reads it, stacked by stage, before it is placed,
and one a task owns on the devices (a load's) at its load, through the host, and the cache its holders open
so, which each step reads and writes where they lie (row 14219), one body a run in the step's program,
drawing what the stack run unrolled draws over the same store; a store a task borrows on the devices a layer
at a time is read where the caller's arrays lie, its layers unrolled, as a host-memory layout's and a
training split's are; the weights a released server's reload borrows are read where they lie where laid out
as it holds them."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import decoder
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
from dew.inference.tasks import resident
from dew.nn import programs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.layer_names import stacked_by_stage
from dew.nn.kernels import generation


def periodic_hybrid_model(vocab_size: int = VOCAB, width: int = 16, periods: int = 2) -> CausalTransformer:
    """`LM_HYBRID`'s pattern at toy size, `periods` of three gated delta nets to an attention layer, which a
    scanned stack runs as one periodic run (`decoder_stages.one_stage_runs`)."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=4 * periods, num_heads=2, num_kv_heads=2,
        head_dim=8, mlp_features=2 * width, max_seq_len=64, dtype="float32",
        layer_types=(("linear_attention",) * 3 + ("full_attention",)) * periods,
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": DELTA_NET}}})


def looped_model(periods: int) -> CausalTransformer:
    """As many like layers, all but the first and last run twice a token (`Loop`)."""
    layers = 4 * periods
    return decoder().clone(vocab_size=VOCAB, num_layers=layers, max_seq_len=64,
                           loop=Loop(2, layers=(1, layers - 1)))


def host_task(stack=hybrid_model) -> TextGeneration:
    """`stack`'s greedy task (`hybrid_task`) over its drawn weights held on the host, which its resident
    store stacks there before it places them."""
    bound = hybrid_task(stack)
    return bound.bind(jax.device_get(bound.variables))


def step_products(model: CausalTransformer, held) -> int:
    """The matrix products in the program of one decode step of `model` over `held`, a scanned body's once."""
    cache = model.apply(held, 2, method="init_cache", mutable=["cache"])[1]["cache"]
    traced = jax.make_jaxpr(lambda held, cache: model.apply(
        {**held, "cache": cache}, jnp.ones((2, 1), jnp.int32), decode=True, mutable=["cache"]))(held, cache)
    return sum(each.primitive.name == "dot_general" for each in programs.equations(traced.jaxpr))


@pytest.mark.parametrize(("stack", "named"), [
    (periodic_hybrid_model, {"layer_scan": "scanned"}), (looped_model, {})], ids=["periodic", "looped"])
def test_a_decode_step_holds_one_body_a_run_whatever_its_depth(stack, named):
    """A decode over a store held on the host, where its run names the layer scan, or its decoder is looped
    and its run names none, holds each run of like layers once: a stack twice as deep steps through as many
    products, and draws the tokens its layers draw unrolled. No scan named, a store borrowed on the devices
    stacks none: it steps through its layers one by one, each leaf its caller holds read where it lies but
    the projections a call packs."""
    shallow, deep = (functools.partial(stack, periods=periods) for periods in (2, 4))
    with generation.chosen(**named):
        host = host_task(shallow), host_task(deep)
        products = [step_products(task.model, resident(task.model, task.variables)) for task in host]
        drawn = host[1](PROMPTS[0], BUDGETS[1], key=0).host()
    assert products[0] == products[1] > 0
    with generation.chosen(layer_scan="plain"):
        unrolled = host_task(deep)(PROMPTS[0], BUDGETS[1], key=0).host()
    np.testing.assert_array_equal(drawn.tokens, unrolled.tokens)

    given = hybrid_task(deep)
    borrowed = resident(given.model, given.variables)
    assert step_products(given.model, borrowed) > products[1]
    lent = dict(jax.tree_util.tree_leaves_with_path(given.variables))
    read = [(leaf, lent[path]) for path, leaf in jax.tree_util.tree_leaves_with_path(borrowed)
            if path in lent]
    assert not stacked_by_stage(borrowed["params"]) and read
    assert all(leaf.unsafe_buffer_pointer() == own.unsafe_buffer_pointer() for leaf, own in read)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_store_a_task_owns_on_the_devices_stacks_each_run_once_handing_its_layers_over():
    """A store a task owns on the devices (a load's, `projections.staged_owned`) has each run its scan reads
    stacked by stage through the host; no decode step stacks a run of its weights or states again (row 14219,
    where every step stacked a load's runs into their banks), and it draws what the same weights held on the
    host draw (`tasks.resident`'s stacking)."""
    from dew.nn.projections import packed_owned, staged_owned

    bound = hybrid_task(periodic_hybrid_model)
    owned = staged_owned(bound.model, packed_owned(bound.model, jax.tree.map(jnp.array, bound.variables)))
    assert stacked_by_stage(owned["params"])
    assert not (stacked := stacked_runs(bound.model, bound.variables, 4, held=owned)), stacked
    loaded, host = bound.bind(owned), host_task(periodic_hybrid_model)
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        assert_same_generation(loaded(prompt, budget, key=index), host(prompt, budget, key=index))


@pytest.mark.parametrize("room", ["for a stack", "once the layers left", "of the stacks' bytes",
                                  "beside a stack"])
def test_a_loads_stacks_wait_on_the_host_only_for_a_block_of_the_device_that_holds_them(monkeypatch, room):
    """A load's layers stacked on a device whose allocator states its largest free block. Where one holds a
    stack at any time, each stack goes back before the next leaves, so the host holds one, not the model's
    weights (row 19958). Where none does until every layer has left, as on a device its weights nearly fill,
    every stack waits. Where the layers leave one block of just the stacks' bytes, which the allocator hands
    whole to one past half of what is left of it, each finds room. Where one placed early lies among what the
    layers leave, so that no block holds the rest (row 19971), it comes back, and as that leaves room, no
    other does. The weights are the same bits each way."""
    from dew.distributed.placement import allocated_bytes
    from dew.nn.projections import packed_owned, staged_owned

    bound = hybrid_task(lambda: decoder().clone(vocab_size=VOCAB, num_layers=4, max_seq_len=64))
    packed = packed_owned(bound.model, jax.tree.map(jnp.array, bound.variables))
    layers = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(packed)
              if "layers_" in jax.tree_util.keystr(path)]
    with generation.chosen(layer_scan="scanned"):
        expected = staged_owned(bound.model, jax.tree.map(jnp.array, packed))
    sizes = sorted((allocated_bytes(leaf) for path, leaf in jax.tree_util.tree_leaves_with_path(expected)
                    if "stages" in jax.tree_util.keystr(path)), reverse=True)
    banks, left, put, early = [], [], jax.device_put, 2

    def placed(part, *args, **kwargs):
        assert part.nbytes <= block(), "the device has no block for the stack"
        left.append(sum(leaf.is_deleted() for leaf in layers))
        banks.append(put(part, *args, **kwargs))
        return banks[-1]

    def block() -> int:
        among = room == "beside a stack" and len(banks) >= early and not banks[early - 1].is_deleted()
        if room == "for a stack" or (room == "beside a stack" and not among):
            return 1 << 30
        if not all(leaf.is_deleted() for leaf in layers):
            return 0
        if among:
            return sum(sizes[early:]) // 2
        if room == "once the layers left":
            return 1 << 30
        # A BFC pool splits a block this small for a request of half of it at most, else hands it over whole.
        free = sum(sizes)
        for size in map(allocated_bytes, banks):
            free = free - size if 2 * size <= free else 0
        return free

    with monkeypatch.context() as patched, generation.chosen(layer_scan="scanned"):
        patched.setattr(jax, "device_put", placed)
        patched.setattr(jax.Device, "memory_stats", lambda _: {
            "bytes_limit": 1 << 40, "bytes_in_use": 0, "pool_bytes": 1 << 40,
            "largest_free_block_bytes": block()})
        owned = staged_owned(bound.model, packed)
    jax.tree.map(np.testing.assert_array_equal, owned, expected)
    stacks = len(set(left))
    if room == "for a stack":
        # A stack is placed each time another's rows have left.
        assert left == sorted(left) and stacks == len(left) > 2, left
    elif room != "beside a stack":
        assert set(left) == {len(layers)} and not any(bank.is_deleted() for bank in banks), left
    else:
        # The later of the early ones went again, once all have left, with the rest.
        assert left[early - 1] < left[early] == left[-1] == len(layers), left
        assert [bank.is_deleted() for bank in banks[:early]] == [False] * (early - 1) + [True]
