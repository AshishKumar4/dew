"""DeepSeek sparse attention executed over the selection, not a mask.

`sparse_latent_attention` attends each query's top-k keys in MLA's latent
space. The reference is the attention the V3.2 reference computes: expanded
keys and values under the selection folded into a `[B, S, T]` mask, which
`tests/test_mla.py` holds against transformers 5.16.1 (the V3.2 fixture's
seven tokens exceed its top-k of four, so that parity test runs this path).
The selection is on par with it from the reference in float64 over drawn
inputs (check 1, tests/reference_error.py), and a dropped-out adapter's call,
which keeps the masked kernel, with the masked kernel's call: two programs,
which XLA holds to no common bits. A quantized kv_b_proj's call is still held
to the masked kernel's bit for bit: its FP8 rounding of the latents parts
float32 from float64 at 7 seeds of 1024 (the input scale's, on armada), a
whole FP8 step at an element, so check 1's control did not resolve within
512 seeds; its draw needs a margin on those roundings, the frozen product's
cotangents' too, first.
"""

import collections
import contextlib
import itertools
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from model_support import attending
from reference_error import as_given, assert_as_exact, dew_path, widened

from dew.lora import LoRA
from dew.nn.kernels.generation import device_generation
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.sparse_selection import selection_mask, top_k_selection
from dew.quantization import QUANTIZATION, InputQuantization

HEADS, RANK, NOPE, ROPE, VALUE = 4, 24, 16, 8, 12


def pieces(length, batch=2, seed=0, rank=RANK, rope=ROPE):
    keys = jax.random.split(jax.random.key(seed), 7)
    q_nope = jax.random.normal(keys[0], (batch, length, HEADS, NOPE))
    q_rot = jax.random.normal(keys[1], (batch, length, HEADS, rope))
    latent = jax.random.normal(keys[2], (batch, length, rank))
    rot = jax.random.normal(keys[3], (batch, length, rope))
    key_weight = jax.random.normal(keys[4], (rank, HEADS, NOPE)) / np.sqrt(rank)
    value_weight = jax.random.normal(keys[5], (rank, HEADS, VALUE)) / np.sqrt(rank)
    scores = jax.random.normal(keys[6], (batch, length, length))
    return q_nope, q_rot, latent, rot, key_weight, value_weight, scores

SEEDS = {'selection': 8, 'templated selection': 8, 'packed selection': 8, 'sparse layer': 8,
         'indexer scores': 8, 'indexer scores, one query': 8, 'indexer scores over pages': 8,
         'dropped-out adapter': 16,
         'act-quantized kv_b_proj': 8, 'weight-quantized kv_b_proj': 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada)."""


def causal_selection(scores, top_k, segments=None):
    length = scores.shape[-1]
    keep = jnp.tril(jnp.ones((length, length), bool))[None]
    if segments is not None:
        keep = keep & (segments[:, :, None] == segments[:, None, :]) & (segments[:, :, None] != 0)
    return top_k_selection(scores, keep, top_k)


@attending("reference")
def test_the_layer_runs_the_selection_and_matches_its_masked_kernel():
    """The V3.2 layer past its top-k takes the sparse path; an open `qk`
    collection sends the same call through the masked dense kernel, on par
    (check 1), its truth that kernel in float64."""
    layer = MultiHeadLatentAttention(
        emb_features=32, num_heads=HEADS, max_seq_len=64, q_lora_rank=16, kv_lora_rank=RANK,
        qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, v_head_dim=VALUE,
        index_topk=5, index_n_heads=2, index_head_dim=16)
    variables = layer.init(jax.random.key(3), jnp.zeros((2, 21, 32)))

    def masked(variables, hidden):
        return layer.apply(variables, hidden, mutable=["qk"])[0]

    assert_as_exact(jax.jit(partial(layer.apply, variables)), dew_path(jax.jit(partial(masked, variables))),
                    hidden_draw, 'sparse layer', seeds=SEEDS['sparse layer'],
                    truth_fn=partial(masked, widened(variables)))


def hidden_draw(seed):
    """Check 1's draw of a layer's hidden states."""
    return (jax.random.normal(jax.random.fold_in(jax.random.key(2), seed), (2, 21, 32)),)


@attending("reference")
def test_an_adapter_dropping_out_kv_b_proj_keeps_the_masked_kernel():
    """LoRA dropout on kv_b_proj draws a mask per token and latent dimension.
    The absorbed path applies kv_b_proj to the identity, where the same draw
    would be one mask for every token, so such a training call runs the
    masked kernel: on par (check 1) with the same call with `qk` open, rng for
    rng, its truth that call in float64 under the same mask. The rate is a
    float32, so the mask draws float32 uniforms under x64 too: a float rate
    would draw float64 ones from other bits, another mask."""
    layer = MultiHeadLatentAttention(
        emb_features=32, num_heads=HEADS, max_seq_len=64, q_lora_rank=16, kv_lora_rank=RANK,
        qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, v_head_dim=VALUE,
        index_topk=5, index_n_heads=2, index_head_dim=16)
    adapter = LoRA(rank=4, modules=("kv_b_proj",), alpha=8.0, dropout=np.float32(0.5)).apply(
        layer, layer.init(jax.random.key(3), jnp.zeros((2, 21, 32))), key=3)
    adapted, variables = adapter.model, adapter.variables
    factor = variables["params"]["kv_b_proj"]["lora_B"]
    variables["params"]["kv_b_proj"]["lora_B"] = jax.random.normal(jax.random.key(4), factor.shape)
    rngs = {"dropout": jax.random.key(5)}

    def masked(variables, hidden):
        return adapted.apply(variables, hidden, rngs=rngs, mutable=["qk"])[0]

    assert_as_exact(jax.jit(lambda hidden: adapted.apply(variables, hidden, rngs=rngs)),
                    dew_path(jax.jit(partial(masked, variables))), hidden_draw, 'dropped-out adapter',
                    seeds=SEEDS['dropped-out adapter'], truth_fn=partial(masked, widened(variables)))


@attending("reference")
@pytest.mark.parametrize("quantized", ["input", "frozen"])
def test_a_quantized_kv_b_proj_keeps_the_masked_kernel(quantized):
    """A checkpoint's FP8 input scale at kv_b_proj, or a frozen FP8 product
    there, rounds the latents themselves. The absorbed path applies kv_b_proj
    to the identity, where the rounding would land on the identity instead,
    so such a call runs the masked kernel: its output and every gradient are
    the same call's with `qk` open."""
    layer = MultiHeadLatentAttention(
        emb_features=32, num_heads=HEADS, max_seq_len=64, q_lora_rank=16, kv_lora_rank=RANK,
        qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, v_head_dim=VALUE,
        index_topk=5, index_n_heads=2, index_head_dim=16)
    hidden = jax.random.normal(jax.random.key(2), (2, 21, 32))
    variables = layer.init(jax.random.key(3), hidden)
    if quantized == "input":
        record = InputQuantization(sites=(("kv_b_proj", "fp8"),))
        held = {"kv_b_proj": {"fp8_input_scale": jnp.asarray(0.01, jnp.float32)}}
    else:
        record = InputQuantization(frozen_fp8=("kv_b_proj",), measured_on=device_generation())
        held = record.packed(variables["params"])
    model = record.apply(layer)
    cotangent = jax.random.normal(jax.random.key(4), hidden.shape)

    def run(*, qk: bool):
        def loss(params, x):
            tree = {"params": params, QUANTIZATION: held}
            output = model.apply(tree, x, mutable=["qk"])[0] if qk else model.apply(tree, x)
            return jnp.sum(output * cotangent), output

        (_, output), gradients = jax.value_and_grad(loss, (0, 1), has_aux=True)(variables["params"], hidden)
        return output, gradients

    for sparse, masked in zip(jax.tree.leaves(run(qk=False)), jax.tree.leaves(run(qk=True)), strict=True):
        np.testing.assert_array_equal(np.asarray(sparse), np.asarray(masked))


def latent_layer() -> MultiHeadLatentAttention:
    """The V3.2 layer the quantized kv_b_proj checks run, its selection narrower than its keys."""
    return MultiHeadLatentAttention(
        emb_features=32, num_heads=HEADS, max_seq_len=64, q_lora_rank=16, kv_lora_rank=RANK,
        qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, v_head_dim=VALUE,
        index_topk=5, index_n_heads=2, index_head_dim=16)


def produced_shapes(jaxpr) -> set[tuple[int, ...]]:
    """Every shape an equation of `jaxpr`, or of a program nested in one, produces."""
    shapes = set()
    for equation in jaxpr.eqns:
        shapes |= {tuple(var.aval.shape) for var in equation.outvars if hasattr(var.aval, "shape")}
        for parameter in equation.params.values():
            for nested in parameter if isinstance(parameter, tuple | list) else (parameter,):
                program = getattr(nested, "jaxpr", nested)
                if hasattr(program, "eqns"):
                    shapes |= produced_shapes(program)
    return shapes


@attending("reference")
@pytest.mark.parametrize("weight_only", [False, True], ids=["act", "weight"])
def test_a_qwix_quantized_kv_b_proj_attends_as_its_latents_allow(weight_only):
    """Qwix's fake-quantized products at kv_b_proj (`dew.quantization.Quantization`). Quantizing their
    activations rounds kv_b_proj's input, the latents themselves; the absorbed path applies kv_b_proj
    to the identity, where the rounding would land on the identity instead, so such a call runs the
    masked kernel, whose logits are `[B, H, S, T]`. Weight-only, the product stays linear in the
    latents, and the absorbed path reads the quantized matrix itself, so the call stays on the
    selection and holds no such logits. Either is on par (check 1) with the same call with `qk` open,
    its truth that call in float64, each seed drawing its own weights."""
    pytest.importorskip("qwix")
    from dew.quantization import Quantization

    layer = latent_layer()
    model = Quantization(patterns=("kv_b_proj",), weight_only=weight_only).apply(layer)
    init = jax.jit(layer.init)

    def draw(seed):
        return (init(jax.random.key(seed), jnp.zeros((2, 21, 32))), *hidden_draw(seed))

    def masked(variables, hidden):
        return model.apply(variables, hidden, mutable=["qk"])[0]

    traced = jax.make_jaxpr(model.apply)(*draw(0))
    assert ((2, HEADS, 21, 21) in produced_shapes(traced.jaxpr)) == (not weight_only)
    label = 'weight-quantized kv_b_proj' if weight_only else 'act-quantized kv_b_proj'
    assert_as_exact(jax.jit(model.apply), dew_path(jax.jit(masked)), draw, label, seeds=SEEDS[label],
                    truth_fn=as_given(lambda variables, hidden: masked(widened(variables), hidden)))


@attending("reference")
def test_a_provider_dew_did_not_configure_keeps_kv_b_proj_on_the_masked_kernel():
    """A model quantized through `quantize_with` by a provider of its caller's own, under the caller's
    opaque cache key (here 7), computes under no Dew quantization whose rules a layer can read, so MLA
    takes kv_b_proj to be quantized however the provider may: it runs the masked kernel, computing the
    same call with `qk` open bit for bit."""
    qwix = pytest.importorskip("qwix")
    from dew.quantization import quantize_with

    layer = latent_layer()
    provider = qwix.QtProvider([qwix.QtRule(module_path="kv_b_proj", weight_qtype="int8", act_qtype="int8")])
    model = quantize_with(layer, provider, key=7)
    variables, hidden = layer.init(jax.random.key(3), jnp.zeros((2, 21, 32))), hidden_draw(0)[0]
    np.testing.assert_array_equal(np.asarray(model.apply(variables, hidden)),
                                  np.asarray(model.apply(variables, hidden, mutable=["qk"])[0]))


def test_a_querys_empty_selection_slots_leave_the_next_querys_keys_alone():
    """A selection's -1 slots (`top_k_selection` leaves them where fewer keys are allowed than the top
    k) mark no key in `selection_mask`, so packed documents keep their own keys: the second query, the
    first of its document, sees its own key alone and never the first query's key 0."""
    segments = jnp.asarray([[1, 2, 2, 2]])
    indices = causal_selection(jnp.zeros((1, 4, 4)), 2, segments)
    np.testing.assert_array_equal(np.asarray(indices)[0, :2], [[0, -1], [1, -1]])
    expected = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0]], bool)
    np.testing.assert_array_equal(np.asarray(jax.jit(selection_mask, static_argnums=1)(indices, 4))[0],
                                  expected)


def a_top_k_mask_is_its_selection_and_its_keys_bits_are_its_runs(kernel: str, *, traced: bool) -> None:
    """`top_k_keys`, its k-th key found with no sort (Rime's launch, `rime`, `traced` off a GPU for an H100,
    its meaning, or launched on the GPU it runs on; XLA's top-k of its order keys, `xla`), is
    `top_k_selection`'s mask bit for bit over scores tied in runs, a row allowing fewer entries than k and one
    allowing none; it takes -0 as 0, ties to the lower entry, and a NaN above every number, each route alike,
    and keeps a quota its digit's last key closes from the next digit's keys under it (a radix pick's bin
    boundary); rows of 20000 and 65536 entries keep their quotas and their ties across a block's tiles; and a
    window selection's keys' bits (`selected_bits`, QSA's) hold exactly the keys its runs (`selected_runs`)
    and each query's own run do."""
    from dew.nn import attention_masks
    from dew.nn.attention_masks import KeyBits
    from dew.nn.kernels import generation
    from dew.nn.sparse_selection import selected_bits, selected_runs, top_k_keys

    rng = np.random.default_rng(16707)
    rows, queries, windows, picks, ratio = 3, 7, 160, 24, 4
    scores = rng.integers(-3, 4, (rows, queries, windows)).astype(np.float32) / 2
    complete = rng.random((rows, queries, windows)) < 0.6
    complete[1, 0] = np.arange(windows) % 16 == 0
    complete[1, 1] = False
    signed = np.asarray([[[-0.0, 0.0, 1.0, np.nan, -0.0, 0.0] + [-1.0] * 122]], np.float32)
    # Rows wider than a block's threads hold, their ties across its tiles.
    wide = rng.integers(-40, 41, (1, 2, 20000)).astype(np.float32)
    allowed = rng.random(wide.shape) < 0.7
    widest = rng.integers(-300, 301, (1, 1, 65536)).astype(np.float32)
    # 24 scores of 1 among 40 of 0.375: their order keys' top bytes are 0xBF and 0xBE, so the quota ends at
    # the last key of the top byte's bin with keys in the bin under it.
    closing = np.where(np.arange(64) % 8 < 3, 1.0, 0.375).astype(np.float32)[None, None]
    assumed = generation.assumed("sm90") if traced else contextlib.nullcontext()
    with assumed, generation.chosen(top_k=kernel):
        mask = top_k_keys(jnp.asarray(scores), jnp.asarray(complete), picks)
        edges = top_k_keys(jnp.asarray(signed), jnp.ones(signed.shape, bool), 3)
        tiled = {picked: top_k_keys(jnp.asarray(wide), jnp.asarray(allowed), picked)
                 for picked in (700, 9000)}
        unstaged = top_k_keys(jnp.asarray(widest), jnp.ones(widest.shape, bool), 30000)
        closed = top_k_keys(jnp.asarray(closing), jnp.ones(closing.shape, bool), 24)
    expected = selection_mask(top_k_selection(jnp.asarray(scores), jnp.asarray(complete), picks), windows)
    np.testing.assert_array_equal(np.asarray(mask), np.asarray(expected))
    np.testing.assert_array_equal(np.asarray(edges)[0, 0, :6], [True, False, True, True, False, False])
    np.testing.assert_array_equal(np.asarray(closed), closing == 1)
    for picked, found in tiled.items():
        np.testing.assert_array_equal(np.asarray(found), np.asarray(selection_mask(
            top_k_selection(jnp.asarray(wide), jnp.asarray(allowed), picked), wide.shape[-1])))
    np.testing.assert_array_equal(np.asarray(unstaged), np.asarray(selection_mask(
        top_k_selection(jnp.asarray(widest), jnp.ones(widest.shape, bool), 30000), widest.shape[-1])))

    bounds = np.stack([np.arange(windows) * ratio, np.arange(windows) * ratio + ratio], axis=-1)
    keys = windows * ratio
    start = np.where(complete, bounds[:, 1], 0).max(axis=-1)
    own = jnp.asarray(np.stack([start, np.minimum(start + rng.integers(0, 9, start.shape), keys)],
                               axis=-1).astype(np.int32))
    groups = jnp.asarray(np.broadcast_to(np.arange(keys) // ratio, (rows, keys)).astype(np.int32))
    bits = selected_bits(mask, groups, own)
    runs = selected_runs(top_k_selection(jnp.asarray(scores), jnp.asarray(complete), picks),
                         jnp.asarray(bounds.astype(np.int32)), own=own, causal=False)
    assert isinstance(bits, KeyBits) and bits.words.shape == (rows, -(-keys // 32), queries)
    def kept(within):
        return np.asarray(attention_masks.dense(attention_masks.spans(queries, keys, rows, runs=within)))

    np.testing.assert_array_equal(kept(bits), kept(runs))


@pytest.mark.parametrize("kernel", ["xla", "rime"])
def test_a_top_k_mask_found_with_no_sort_is_its_selection_and_its_keys_bits_are_its_runs(kernel):
    """Each route off a GPU, Rime's by its launch's meaning traced for an H100: its decomposition, not the
    launch's own, which the attention kernels' GPU flow runs (tests/test_gpu_attention_kernels.py)."""
    a_top_k_mask_is_its_selection_and_its_keys_bits_are_its_runs(kernel, traced=kernel == "rime")


def test_a_selection_of_no_keys_packs_no_word():
    """`selected_bits` of a call with no keys reads no choice and packs no word: as many as hold its keys,
    which its attention's walks read (`key_words`)."""
    from dew.nn.sparse_selection import selected_bits

    bits = selected_bits(jnp.zeros((2, 4, 0), jnp.bool_), jnp.zeros((2, 0), jnp.int32))
    assert bits.words.shape == (2, 0, 4), bits.words.shape


def test_a_packing_sets_each_keys_bit_as_its_entrys_choice():
    """Rime's packing of a selection's keys (`composites.packed_bits`, a GPU's own launch: row 17106, XLA's
    packing took 6.13 ms of a B200's QSA step at 32768 queries), its meaning here, over blocks a launch fills
    in part (100 queries, 11 words), its own runs and ids each given or not (the operands' count): key k's bit
    of a query's word is its entry's choice, a key of no entry none's, or within the query's own run where it
    has one; with documents, for the queries of its id alone, a key of id 0 for none."""
    from dew._rime import composites

    rng = np.random.default_rng(17106)
    rows, queries, entries, words = 2, 100, 80, 11
    keys = 32 * words
    chosen = rng.random((rows, queries, entries)) < 0.3
    entry = rng.integers(-2, entries + 3, (rows, keys)).astype(np.int32)
    first = rng.integers(0, keys, (rows, queries))
    own = np.stack([first, np.minimum(first + rng.integers(0, 40, first.shape), keys)], -1).astype(np.int32)
    query_ids = rng.integers(0, 3, (rows, queries), np.int32)
    key_ids = rng.integers(0, 3, (rows, keys), np.int32)
    named = (entry >= 0) & (entry < entries)
    read = np.broadcast_to(np.clip(entry, 0, entries - 1)[:, None, :], (rows, queries, keys))
    place = np.arange(keys)[None, None]
    picked = np.take_along_axis(chosen, read, axis=2) & named[:, None, :]
    seen = picked | ((place >= own[..., :1]) & (place < own[..., 1:]))
    alike = (key_ids[:, None, :] == query_ids[..., None]) & (key_ids[:, None, :] != 0)

    def words_of(bits):
        weighed = bits.reshape(rows, queries, words, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64)
        return weighed.sum(-1).astype(np.uint32).view(np.int32).transpose(0, 2, 1)

    for runs, documents, expected in ((own, None, seen), (own, (query_ids, key_ids), seen & alike),
                                      (None, (query_ids, key_ids), picked & alike)):
        held = None if documents is None else tuple(map(jnp.asarray, documents))
        bounds = None if runs is None else jnp.asarray(runs)
        got = composites.packed_bits(jnp.asarray(chosen), jnp.asarray(entry), bounds, held)
        np.testing.assert_array_equal(np.asarray(got), words_of(expected))
    # Disjoint document IDs across query tiles and word blocks must short-circuit to exact zeros (row 19032).
    disjoint_q = np.full((rows, queries), 5, np.int32)
    disjoint_k = np.full((rows, keys), 2, np.int32)
    got_empty = composites.packed_bits(jnp.asarray(chosen), jnp.asarray(entry), jnp.asarray(own),
                                       (jnp.asarray(disjoint_q), jnp.asarray(disjoint_k)))
    np.testing.assert_array_equal(np.asarray(got_empty), np.zeros_like(np.asarray(got_empty)))
    # Multi-document packed sequence with both contiguous blocks and an interleaved document ID (row 19032).
    p_rows, p_queries, p_entries, p_words = 2, 256, 64, 16
    p_keys = 32 * p_words
    p_chosen = rng.random((p_rows, p_queries, p_entries)) < 0.25
    p_entry = rng.integers(-1, p_entries + 1, (p_rows, p_keys)).astype(np.int32)
    p_q_ids = np.repeat(np.arange(1, 5, dtype=np.int32), 64)[None, :]
    p_q_ids = np.broadcast_to(p_q_ids, (p_rows, p_queries)).copy()
    p_k_ids = np.repeat(np.arange(1, 5, dtype=np.int32), 128)[None, :]
    p_k_ids = np.broadcast_to(p_k_ids, (p_rows, p_keys)).copy()
    p_k_ids[1, 384:416] = 1  # non-contiguous doc 1 reappearing in a distant word block
    p_named = (p_entry >= 0) & (p_entry < p_entries)
    p_read = np.broadcast_to(np.clip(p_entry, 0, p_entries - 1)[:, None, :], (p_rows, p_queries, p_keys))
    p_picked = np.take_along_axis(p_chosen, p_read, axis=2) & p_named[:, None, :]
    p_alike = (p_k_ids[:, None, :] == p_q_ids[..., None]) & (p_k_ids[:, None, :] != 0)
    p_expected = ((p_picked & p_alike).reshape(p_rows, p_queries, p_words, 32).astype(np.uint64)
                  << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32).view(np.int32).transpose(
                      0, 2, 1)
    p_got = composites.packed_bits(jnp.asarray(p_chosen), jnp.asarray(p_entry), None,
                                   (jnp.asarray(p_q_ids), jnp.asarray(p_k_ids)))
    np.testing.assert_array_equal(np.asarray(p_got), p_expected)


def _launched_on_meshes(fn, args_of, target: str) -> tuple[list[int], list[int], list]:
    """`fn`'s launches (custom calls of `target`, or Rime's launches of a `rime.*` one, its program's one
    kernel) of the arguments `args_of(rows)` builds, lowered for B300s: their count on two devices whose Auto
    data axis splits the rows (two of them, each argument's) and on two whose tensor axis splits a layer's
    heads (replicated); and on four of Auto data replicas beside an Explicit tensor axis (two rows,
    replicated) and beside an Explicit fsdp axis splitting the batch (four rows, `MeshSpec(fsdp=2,
    explicit=("fsdp",))`'s, then two, which the fsdp axis leaves the data axis none of), each launch's first
    operand's leading dimension (the rows a device holds) and its map's placement of that operand's batch."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from kernel_compile import Expected, compiling_for, lowered_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn import programs
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import custom_calls, kernel_calls

    def launches(lowered) -> list[tuple[int, ...]]:
        # Each launch's first operand's shape.
        if target.startswith("rime."):
            return [call.signature[0][0][0] for call in kernel_calls(lowered)
                    if call.kind == "rime" and call.name == target.removeprefix("rime.")]
        return [call.operands[0] for call in custom_calls(lowered) if call.target == target]

    args = args_of(2)
    split = Expected((("data", 2),), (PartitionSpec("data"),) * len(args), frozenset())
    heads = Expected((("tensor", 2),), (PartitionSpec(),) * len(args), frozenset())
    devices = np.array(compile_only_gpus("sm103", count=4)).reshape(2, 2)
    rows, batches = [], []
    with nn.logical_axis_rules(DEFAULT_RULES):
        counts = [len(launches(lowered_for(jax.jit(fn), args, "sm103", mesh))) for mesh in (split, heads)]
        for axis, batch, placed in (("tensor", 2, PartitionSpec()), ("fsdp", 4, PartitionSpec("fsdp")),
                                    ("fsdp", 2, PartitionSpec("fsdp"))):
            mixed = Mesh(devices, ("data", axis), axis_types=(AxisType.Auto, AxisType.Explicit))
            # Its devices' mesh set whole (`jax.set_mesh`): an Explicit axis's types carry the abstract mesh
            # alone, which names no device to lower for.
            with compiling_for("sm103", mixed), jax.set_mesh(mixed):
                traced = jax.jit(fn).trace(*(
                    jax.ShapeDtypeStruct(arg.shape, arg.dtype, sharding=NamedSharding(mixed, placed))
                    for arg in args_of(batch)))
                lowered = traced.lower()
            rows += [shape[0] for shape in launches(lowered)]
            batches += [eq.params["in_specs"][0][0] for eq in programs.equations(traced.jaxpr.jaxpr)
                        if eq.primitive.name == "shard_map"]
    return counts, rows, batches


@COMPILES_ON_CPU
def test_a_b300s_qsa_selection_packs_its_bits_in_a_launch_of_its_own():
    """A QSA selection packed as its attention reads it (`selected_bits` at 4096 queries over 1024 windows of
    4 keys, with documents): on a B300 its words Rime's launch's (`rime.packed_bits`), where XLA's reduction
    laid them out down the selection's columns; on two B300s whose automatic data axis splits its rows, the
    launch on each device's own; on two whose tensor axis splits a QSA layer's heads, the launch on each, its
    words whole as the attention takes them; on four whose Explicit axis sits beside two Auto data replicas,
    each launch on its replica's own batch row; on a T4, which Rime launches nothing on, XLA's."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.sparse_selection import selected_bits

    queries, entries = 4096, 1024

    def selection(rows):
        return (jax.ShapeDtypeStruct((rows, queries, entries), jnp.bool_),
                *(jax.ShapeDtypeStruct(shape, jnp.int32) for shape in ((rows, queries), (rows, queries, 2),
                                                                         (rows, queries))))

    args = selection(2)

    def packed(chosen, groups, own, docs):
        return selected_bits(chosen, groups, own, (docs, docs)).words

    def packings(target: str) -> list:
        return [call for call in kernel_calls(lowered_for(jax.jit(packed), args, target))
                if call.kind == "rime" and call.name == "packed_bits"]

    assert len(packings("sm103")) == 1, packings("sm103")
    # One launch a device, each of the mixed meshes' on a device's one batch row.
    # The rows placed as the attention reads its words, the layout's batch axes in its order.
    launched = _launched_on_meshes(packed, selection, "rime.packed_bits")
    assert launched == ([1, 1], [1, 1, 1], ["data", ("data", "fsdp"), "fsdp"]), launched
    assert not packings("sm75")


@pytest.mark.parametrize("label", ["indexer scores", "indexer scores, one query"])
def test_a_gpus_indexer_scores_sum_each_heads_relu_as_the_written_scores_do_interpreted(label):
    """`rime.indexer_scores`, a GPU's own launch of a lightning indexer's scores (row 17199: XLA wrote a QSA
    layer's per-head agreements, 8.59 GB of fp32 at 32768 queries, only to sum them), its meaning here
    (`composites.indexer_scores`; the launch on a GPU), over 100 queries or a decode step's one against 200
    keys, 3 heads of 48: on par with `sum_h relu(q_h . k) * scale` written out (Check 1)."""
    from dew._rime.composites import indexer_scores

    scale, length = 48 ** -0.5, 1 if "one query" in label else 100

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 2)
        return (jax.random.normal(streams[0], (2, length, 3, 48), jnp.bfloat16),
                jax.random.normal(streams[1], (2, 200, 48), jnp.bfloat16))

    def written(query, keys):
        wide = jnp.promote_types(query.dtype, jnp.float32)
        agreements = jnp.einsum('bshd,btd->bsht', query.astype(wide), keys.astype(wide))
        return jnp.sum(jnp.maximum(agreements, 0), axis=-2) * scale

    assert_as_exact(lambda query, keys: indexer_scores(query, keys, scale), written, draw, label,
                    seeds=SEEDS[label])


def test_a_gpus_indexer_scores_read_a_paged_caches_own_live_windows_alone():
    """`rime.indexer_scores` over a paged cache's windows where they lie (`PagedEntries`; row 19335: a decode
    step gathered each row's whole capacity of them first), its meaning here: 201 windows of four slots a
    row, in pages of six that every other window spans, lying in the page its last slot does (its `per` and
    `size`), each row's pages anywhere in the pool. The rows hold 70 and 150 of them: on par with the held
    windows' written scores (Check 1), zero past them. Every page neither row holds
    keeps another's keys, thousands wide, which the tables name past each row's own, so a score that reads
    one is far off."""
    from dew._rime.composites import indexer_scores
    from dew.nn.paged_entries import PagedEntries

    per, size, columns, live, scale = 4, 6, 134, np.array([70, 150], np.int32), 48 ** -0.5
    closing = np.arange(columns * size // per, dtype=np.int32) * per + per - 1
    column, offset = closing // size, closing % size // per
    order = np.random.default_rng(19335).permutation(2 * columns + 8).astype(np.int32)
    table, foreign = order[:2 * columns].reshape(2, columns), order[2 * columns:]
    unheld = np.arange(columns) > column[live - 1][:, None]
    foreign = np.concatenate([foreign, table[unheld]])
    held = np.arange(len(closing)) < live[:, None]

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 2)
        pool = jax.random.normal(streams[1], (len(order), 2, 48), jnp.bfloat16)
        return (jax.random.normal(streams[0], (2, 5, 3, 48), jnp.bfloat16),
                pool.at[foreign].set(4096))

    def written(query, pool):
        wide = jnp.promote_types(query.dtype, jnp.float32)
        keys = jnp.where(held[..., None], pool[table[:, column], offset], 0)
        agreements = jnp.einsum('bshd,btd->bsht', query.astype(wide), keys.astype(wide))
        return jnp.sum(jnp.maximum(agreements, 0), axis=-2) * scale

    def scored(query, pool):
        keys = PagedEntries(pool, jnp.asarray(table), per, size)
        return indexer_scores(query, keys, scale, live=jnp.asarray(live))

    label = 'indexer scores over pages'
    assert_as_exact(scored, written, draw, label, seeds=SEEDS[label])


def test_a_key_no_row_holds_scores_zero_even_against_a_nan_query():
    """The indexer's scores of a key its row does not hold are zero, a NaN query's too, in XLA's program
    (`held_scores`) as in Rime's launch: a slice starting before the first key (`offset=-1`, two windows; the
    launch reads no negative position, `window_slice`'s bounds at both ends), a paged cache's keys past a
    row's live ones (5 of 8) and in a page its table names none of (a sentinel, which the cache's readers of
    entries read as zero too), while a held key's score is the whole keys' (a NaN query's NaN), dense keys
    and a paged cache's alike."""
    from dew._rime.composites import indexer_scores
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.sparse_selection import held_scores, index_agreements

    streams = jax.random.split(jax.random.key(19335), 2)
    query = jax.random.normal(streams[0], (2, 3, 2, 16), jnp.bfloat16).at[0, 1].set(jnp.nan)
    keys = jax.random.normal(streams[1], (2, 8, 16), jnp.bfloat16)
    paged = PagedEntries(keys.reshape(4, 4, 16), jnp.asarray([[0, 1], [2, 3]], jnp.int32), 1, 4)
    whole = np.asarray(held_scores(index_agreements(query, keys), None, 1.0))
    assert np.isnan(whole[0, 1]).all() and not np.isnan(whole[1]).any()
    for held in (keys, paged):
        sliced = np.asarray(indexer_scores(query, held, 1.0, offset=jnp.int32(-1), window_count=2))
        np.testing.assert_array_equal(sliced[..., 0], np.zeros_like(sliced[..., 0]))
        np.testing.assert_array_equal(sliced[..., 1], whole[..., 0])
    lived = np.asarray(indexer_scores(query, paged, 1.0, live=jnp.asarray([5, 8], jnp.int32)))
    np.testing.assert_array_equal(lived[0, :, 5:], np.zeros_like(lived[0, :, 5:]))
    np.testing.assert_array_equal(lived[0, :, :5], whole[0, :, :5])
    np.testing.assert_array_equal(lived[1], whole[1])
    # A page its table names none of (a negative sentinel, one past the pool) holds no key: one page of twos
    # read by queries of ones scores 32 a key of its own page, and zero on either side.
    ones, page = jnp.ones((1, 1, 1, 16), jnp.bfloat16), jnp.full((1, 4, 16), 2, jnp.bfloat16)
    sentinel = PagedEntries(page, jnp.asarray([[-1, 0, 1]], jnp.int32), 1, 4)
    named = np.asarray(indexer_scores(ones, sentinel, 1.0, live=jnp.asarray([12], jnp.int32)))
    np.testing.assert_array_equal(named[0, 0], np.repeat(np.float32([0, 32, 0]), 4))
    # Its readers of entries read none there either: zero, every entry in order and each one asked.
    twos = np.repeat(np.float32([0, 2, 0]), 4)[None, :, None] * np.ones((1, 1, 16), np.float32)
    np.testing.assert_array_equal(np.asarray(sentinel.gathered(), np.float32), twos)
    asked = jnp.asarray([[0, 5, 9]], jnp.int32)
    np.testing.assert_array_equal(np.asarray(sentinel.at(asked), np.float32), twos[:, [0, 5, 9]])


def _indexer_scores_compiled(target: str, queries: int, *, heads: int = 8, width: int = 128,
                             windows: int = 1024, paged: bool = False) -> tuple[list[str], list]:
    """A call of two rows of `queries` queries, `heads` heads of `width` each, over `windows` windows, lowered
    for the CUDA generation `target` and compiled: the Rime launches it lowers to, and the binaries of the
    indexer's (`assembled.binaries`: each one's registers and stack frame a thread and the shared bytes its
    launch stages); the windows whole, or `paged`, a cache's of 16 a page, read through each row's table to
    its live ones."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled, compiling
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.sparse_selection import summed_agreements

    def scored(query, keys, live=None):
        return summed_agreements(query, keys, width ** -0.5, live=live)

    query = jax.ShapeDtypeStruct((2, queries, heads, width), jnp.bfloat16)
    keys = (PagedEntries(jax.ShapeDtypeStruct((160, 16, width), jnp.bfloat16),
                         jax.ShapeDtypeStruct((2, windows // 16), jnp.int32), 4, 64),
            jax.ShapeDtypeStruct((2,), jnp.int32)) if paged else (
        jax.ShapeDtypeStruct((2, windows, width), jnp.bfloat16),)
    lowered = lowered_for(scored, (query, *keys), target)
    compiled = compiling.xla_compiled(lowered, None)
    found = [binary for binary in assembled.binaries(compiled) if binary.kind == "rime"]
    return reached_operations(lowered, rime_launch), found


@COMPILES_ON_CPU
def test_a_single_querys_indexer_scores_launch_is_a_tiles_alone():
    """A decode step's indexer scores, one query of 8 heads of 128 over 1024 windows, two rows (row 17334: a
    launch took 64 query rows a head, 63 of them masked), compiled for an A100 and a B200: its one Rime launch
    stages fewer shared bytes than the launch of 64 queries, a prefill's, and no more than the launch of 16
    queries (its heads packed into one query's stage), which stages no more than the prefill's; over a paged
    cache's windows, read through each row's table to its live ones, at least as many as over dense windows
    (its table's tile beside them) and still fewer than the prefill's."""
    def staged(target, queries, **shape) -> int:
        launches, (binary,) = _indexer_scores_compiled(target, queries, **shape)
        assert launches == ["rime.indexer_scores"], launches
        return binary.shared

    for target in ("sm80", "sm100"):
        one, tile, whole = (staged(target, queries) for queries in (1, 16, 64))
        paged = staged(target, 1, paged=True)
        assert one < whole and one <= tile <= whole and one <= paged < whole, (
            target, one, tile, whole, paged)


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm80", "sm90", "sm100", "sm103"])
def test_an_indexers_scores_compile_within_one_memory_at_any_count_of_heads(target):
    """An indexer's scores compile to one Rime launch (`rime.indexer_scores`) on an A100, an H100, a B200
    and a B300 whatever the heads its model gives it: 16 of 16 over 32 windows (row 19869), over a paged
    cache's live windows too, a long context's 32768 queries over 8192 windows at 4 heads of 64, and at 8, 16
    and 64 of 128 (a V3.2 indexer's), where its launch stages as many shared bytes at 64 heads as at 8 and
    holds no more registers a thread, spilling none (row 19893)."""
    shapes = [(64, {"heads": 16, "width": 16, "windows": 32}),
              (64, {"heads": 16, "width": 16, "paged": True}),
              (32768, {"heads": 4, "width": 64, "windows": 8192})]
    for queries, shape in shapes:
        launches, found = _indexer_scores_compiled(target, queries, **shape)
        assert launches == ["rime.indexer_scores"] and len(found) == 1, (shape, launches, found)
    held = {heads: _indexer_scores_compiled(target, 32768, heads=heads, windows=8192)
            for heads in (8, 16, 64)}
    assert all(launches == ["rime.indexer_scores"] and len(found) == 1
               for launches, found in held.values()), held
    binaries = {heads: found[0] for heads, (_, found) in held.items()}
    assert len({binary.shared for binary in binaries.values()}) == 1, binaries
    assert all(binary.registers <= binaries[8].registers and binary.frame == 0
               for binary in binaries.values()), binaries


@COMPILES_ON_CPU
def test_a_library_arm_marked_with_the_indexer_is_refused_another_rime_launch():
    """A library arm marked to make Rime's call as the indexer's kernel (`truths_ahead.library_arm`'s
    `kernel`), checked on its executable compiled for an H100 (`library_checked`): the indexer's scores
    (`summed_agreements`) pass; a top-k mask over the same scores, Rime's `__rime$kernel` too and no dot of
    XLA's, is refused, its kernels none of them the indexer's, though the call alone would pass it."""
    from kernel_compile import lowered_for
    from truths_ahead import NotTheLibrary, library_checked

    from dew.nn.kernels import compiling
    from dew.nn.sparse_selection import summed_agreements, top_k_keys

    query = jax.ShapeDtypeStruct((2, 64, 4, 64), jnp.bfloat16)
    keys = jax.ShapeDtypeStruct((2, 512, 64), jnp.bfloat16)
    scores = jax.ShapeDtypeStruct((2, 64, 512), jnp.float32)

    def compiled(fn, *args):
        return compiling.xla_compiled(lowered_for(jax.jit(fn), args, "sm90"), None)

    def scored(q, k):
        return summed_agreements(q, k, 0.125)

    def masked(s):
        return top_k_keys(s, jnp.ones(s.shape, bool), 16)

    mark = ("__rime$kernel", "gpu", "indexer")
    library_checked(compiled(scored, query, keys), mark, "the indexer's scores")
    library_checked(compiled(masked, scores), (*mark[:2], None), "a top-k mask, its call alone")
    with pytest.raises(NotTheLibrary):
        library_checked(compiled(masked, scores), mark, "a top-k mask")


@COMPILES_ON_CPU
@pytest.mark.parametrize("held", ["each lane's keys", "each lane's own pool",
                                  "each lane's own pool and offset", "keys every lane shares"])
def test_an_indexers_scores_mapped_over_lanes_are_one_launch_over_their_rows(held):
    """`summed_agreements` mapped over two lanes (`jax.vmap`: bf16 queries `[2, 1, 4096, 8, 64]` over each
    lane's keys `[2, 1, 1024, 64]`, a paged cache whose pool each lane holds its own read through each row's
    table to its live windows, at a slice of 256 from an offset each lane states its own, or keys every lane
    shares `[1, 1024, 64]`), lowered and compiled for a B300: one Rime launch over both lanes
    (`sparse_selection._folded`: each lane's rows, its table moved to its own pages, its offset each of its
    rows' own `[2]`; or each lane's queries along its row's, the shared keys read where they lie, one copy),
    never the decomposition a composite's map evaluates past one lane nor a launch a lane, its binary through
    XLA's passes, its frame none."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled, compiling
    from dew.nn.kernels.lowered import kernel_calls, reached_operations, rime_launch
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.sparse_selection import summed_agreements

    query = jax.ShapeDtypeStruct((2, 1, 4096, 8, 64), jnp.bfloat16)
    paged = (jax.ShapeDtypeStruct((2, 80, 16, 64), jnp.bfloat16), jax.ShapeDtypeStruct((2, 1, 64), jnp.int32),
             jax.ShapeDtypeStruct((2, 1), jnp.int32))
    if held == "each lane's own pool":
        def scored(query, pool, table, live):
            return summed_agreements(query, PagedEntries(pool, table, 4, 64), 0.125, live=live)

        operands, axes, launched = paged, 0, [(2, 4096, 1024)]
    elif held == "each lane's own pool and offset":
        def scored(query, pool, table, live, offset):
            return summed_agreements(query, PagedEntries(pool, table, 4, 64), 0.125, live=live, offset=offset,
                                     window_count=256)

        operands, axes, launched = (*paged, jax.ShapeDtypeStruct((2,), jnp.int32)), 0, [(2, 4096, 256)]
    else:
        def scored(query, keys):
            return summed_agreements(query, keys, 0.125)

        shared = held == "keys every lane shares"
        operands = (jax.ShapeDtypeStruct((1, 1024, 64) if shared else (2, 1, 1024, 64), jnp.bfloat16),)
        axes = (0, None) if shared else 0
        launched = [(1, 2 * 4096, 1024)] if shared else [(2, 4096, 1024)]
    mapped = jax.vmap(scored, in_axes=axes)
    lowered = lowered_for(mapped, (query, *operands), "sm103")
    assert reached_operations(lowered, rime_launch) == ["rime.indexer_scores"], lowered
    (call,) = [each for each in kernel_calls(lowered, unrun=True) if each.name.startswith("indexer_scores")]
    assert [shape for shape, _ in call.signature[1]] == launched, call
    if held == "keys every lane shares":
        assert (1, 1024, 64) in [shape for shape, _ in call.signature[0]], call
    if held == "each lane's own pool and offset":
        assert (2,) in [shape for shape, _ in call.signature[0]], call
    found = assembled.binaries(compiling.xla_compiled(lowered, None))
    scored_binaries = [binary for binary in found if binary.kind == "rime" and "indexer" in binary.kernel]
    assert scored_binaries and all(binary.frame == 0 for binary in scored_binaries), [
        binary.kernel for binary in found]


@COMPILES_ON_CPU
@pytest.mark.parametrize("held", ["rows a data axis splits", "lanes sharing them"])
def test_an_indexers_launch_reads_each_rows_own_offset_beside_its_rows(held):
    """`summed_agreements` of bf16 queries over four rows' own keys, each row's slice of 256 from an offset of
    its own `[4]`, lowered for B300s: on rows a data axis of two splits, each shard's launch reads its own
    rows' offsets `[2]` beside its rows (`sparse_selection._launched`), never every row's; mapped over two
    lanes of their own keys sharing those offsets (`jax.vmap`, the offsets unmapped), the one launch over
    both lanes' rows reads each folded row's own `[8]` (`sparse_selection._offset_rows`), the offsets
    repeated over the lanes."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.sparse_selection import summed_agreements

    def scored(query, keys, offset):
        return summed_agreements(query, keys, 0.125, offset=offset, window_count=256)

    offset = jax.ShapeDtypeStruct((4,), jnp.int32)
    if held == "rows a data axis splits":
        operands = (jax.ShapeDtypeStruct((4, 512, 8, 64), jnp.bfloat16),
                    jax.ShapeDtypeStruct((4, 1024, 64), jnp.bfloat16), offset)
        split = Expected((("data", 2),), (PartitionSpec("data"),) * 3, frozenset())
        lowered, expected = lowered_for(jax.jit(scored), operands, "sm103", split), (2,)
    else:
        operands = (jax.ShapeDtypeStruct((2, 4, 512, 8, 64), jnp.bfloat16),
                    jax.ShapeDtypeStruct((2, 4, 1024, 64), jnp.bfloat16), offset)
        lowered = lowered_for(jax.vmap(scored, in_axes=(0, 0, None)), operands, "sm103")
        expected = (8,)
    (call,) = [each for each in kernel_calls(lowered, unrun=True) if each.name.startswith("indexer_scores")]
    offsets = [shape for shape, kind in call.signature[0] if kind == "i32" and len(shape) == 1]
    assert offsets == [expected], call.signature


@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
def test_the_keys_an_indexer_scores_at_each_rows_own_offset_are_each_rows_slice(paged):
    """The keys an indexer's scores read (`taken_keys`, its launch's decomposition's) over two rows of 96
    keys, dense or a paged cache's, each row's slice of 32 from an offset of its own `[2]` (one launch over
    lanes of distinct offsets, `sparse_selection._folded`): each row's its own slice, as the row read alone
    at its offset reads it, within bounds alike."""
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.sparse_selection import taken_keys

    rng = np.random.default_rng(21152)
    dense = jnp.asarray(rng.normal(size=(2, 96, 16)), jnp.float32)
    pool, table = dense.reshape(2 * 6, 16, 16), jnp.arange(12, dtype=jnp.int32).reshape(2, 6)
    keys = PagedEntries(pool, table, 1, 16) if paged else dense
    offsets = jnp.asarray([8, 80], jnp.int32)
    taken, valid = taken_keys(keys, offset=offsets, window_count=32)
    for row in range(2):
        held = PagedEntries(pool, table[row:row + 1], 1, 16) if paged else dense[row:row + 1]
        alone, alone_valid = taken_keys(held, offset=int(offsets[row]), window_count=32)
        np.testing.assert_array_equal(np.asarray(taken[row:row + 1]), np.asarray(alone))
        np.testing.assert_array_equal(np.asarray(valid[row:row + 1]), np.asarray(alone_valid))


def test_a_grouped_pools_uint8_tables_read_each_groups_own_pages():
    """A pool of three groups of 128 pages, each row's uint8 table naming pages within its own group's part
    (one row a group; the second's last entry its part's size: no page): read whole (`ungrouped`, its
    tables indexing the whole pool in int32, `whole_pool_table`), each row reads its own group's pages, the
    sentinel's none, as its group's part alone does, never a wrapped page of another group's."""
    from dew.nn.paged_entries import PagedEntries

    pool = jax.random.normal(jax.random.key(0), (3 * 128, 16, 8), jnp.float32)
    table = jnp.asarray([[0, 127], [5, 128], [127, 0]], jnp.uint8)
    whole = PagedEntries(pool, table, 4, 64, groups=3).gathered()
    apart = jnp.concatenate([PagedEntries(pool[128 * group:128 * (group + 1)], table[group:group + 1], 4, 64)
                             .gathered() for group in range(3)])
    np.testing.assert_array_equal(np.asarray(whole), np.asarray(apart), strict=True)
    assert not np.asarray(whole)[1, 16:].any()


@pytest.mark.parametrize("narrow", [False, True], ids=["int32 tables", "uint8 tables of 128 pages a lane"])
def test_an_indexers_lanes_each_read_their_own_pool_past_a_sentinel_page(narrow):
    """Three lanes each holding a pool of one page, the middle lane's table naming a second (its pool's size:
    no page), mapped over the lanes (`jax.vmap`) as one launch over their rows (`sparse_selection._folded`,
    each lane's tables indexing the lanes' pools whole, `whole_pool_table`): each lane reads its own page
    alone, the sentinel's windows none, never the next lane's page, as each lane's call alone does."""
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.sparse_selection import _scored

    def scored(query, pool, table):
        return _scored(query, PagedEntries(pool, table, 4, 64), None, scale=0.125, window_count=None)

    streams = jax.random.split(jax.random.key(0), 2)
    query = jax.random.normal(streams[0], (3, 1, 2, 2, 32), jnp.bfloat16)
    pages = 128 if narrow else 1
    pool = jax.random.normal(streams[1], (3, pages, 16, 32), jnp.bfloat16)
    table = jnp.asarray([[[0, pages - 1]], [[0, pages]], [[pages - 1, 0]]],
                        jnp.uint8 if narrow else jnp.int32)
    mapped = jax.vmap(scored)(query, pool, table)
    alone = jnp.stack([scored(query[lane], pool[lane], table[lane]) for lane in range(3)])
    np.testing.assert_array_equal(np.asarray(mapped), np.asarray(alone), strict=True)
    assert not np.asarray(mapped)[1, ..., 16:].any()


def test_a_qsa_models_draw_of_its_variables_stages_no_launch():
    """A language-model objective's draw of a bf16 QSA decoder's variables (its `init` under
    `generation.drawing`, as a trainer draws them), its 32 tokens past its two kept windows of two, so its
    selection is read as its keys' bits (the indexer's scores, `summed_agreements`, and their packing,
    `selected_bits`), for an assumed H100: its program holds no Rime launch, each selector taking XLA's
    program in a draw (`INDEXER_SCORES`, `SELECTED_BITS`), where both staged launches at a batch no step
    runs."""
    from test_causal_transformer import tiny as decoder

    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.objectives.lm import LMObjective
    from dew.registry import mixers

    mixer = mixers.build("qsa_attention", indexer_n_heads=2, indexer_head_dim=16, indexer_budget=4,
                         indexer_compress_ratio=2)
    objective = LMObjective(decoder(mixer=mixer, max_seq_len=32, dtype="bfloat16"), 32)
    with generation.assumed("sm90"), generation.drawing():
        traced = jax.make_jaxpr(objective.init)(jax.random.key(0))
    launches = [eq.params["name"] for eq in programs.equations(traced.jaxpr)
                if eq.primitive.name == "composite" and eq.params["name"].startswith("rime.")]
    assert not launches, launches


@COMPILES_ON_CPU
def test_a_b300s_qsa_scores_its_windows_in_a_launch_its_agreements_formed_only_for_an_observer():
    """QSA's selection (`qsa_bits`) of 4096 bf16 queries over 1024 windows, 8 indexer heads of 96 (a
    contraction its tile pads), on a B300: its scores summed in an `indexer_scores` launch reading its
    operands unpadded and no `[B, S, H, G]` agreements in its program, under a gradient as without one (its
    mask integers: its scores' operands' tangents stop before the launch); where its caller opens the
    selections (`SELECTIONS`), the same launch's scores ranking and the agreements formed beside for the
    observer; on a T4, XLA's. Its launch alone (`summed_agreements`), one a device on meshes as
    `packed_bits`' is, on a device's own rows; over a paged cache's windows, a pool of a group a row, alike,
    each device of two reading its own group's pages."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.nn.kernels.lowered import kernel_calls, reached_operations, typed
    from dew.nn.mla import SELECTIONS
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.qsa import QSA, QSAIndexer, qsa_bits
    from dew.nn.sparse_selection import summed_agreements

    spec, length = QSA(8, 96, 2048, 4), 4096
    indexer = QSAIndexer(spec, dtype=jnp.bfloat16)

    def choose(module, x, docs):
        query, keys = module(x)
        bits = qsa_bits(spec, query, keys, docs, None, lambda turned, first: turned, module,
                        kept=x.size * x.dtype.itemsize)
        return bits.words, query

    def selected(variables, x, docs):
        return indexer.apply(variables, x, docs, method=choose)[0]

    def sown(variables, x, docs):
        (words, _), held = indexer.apply(variables, x, docs, method=choose, mutable=[SELECTIONS])
        return words, held[SELECTIONS]["selection"][0]["agreements"]

    def scored(module, x, docs):
        words, query = choose(module, x, docs)
        return jnp.sum(query.astype(jnp.float32)), words

    def trained(variables, x, docs):
        # The indexer's own query's sum beside its selection: the gradient the query's alone.
        return jax.grad(lambda held: indexer.apply(held, x, docs, method=scored), has_aux=True)(variables)

    x = jax.ShapeDtypeStruct((1, length, 256), jnp.bfloat16)
    docs = jax.ShapeDtypeStruct((1, length), jnp.int32)
    variables = jax.eval_shape(lambda: indexer.init(jax.random.key(0), jnp.zeros(x.shape, x.dtype),
                                                    jnp.ones(docs.shape, docs.dtype), method=choose))
    agreements = ((1, length, spec.indexer_n_heads, length // 4), "f32")

    def formed(lowered) -> bool:
        # Whether any operation a run of its program reaches produces the heads' agreements: none of a Rime
        # launch's decomposition, which the launch runs in place of.
        return bool(reached_operations(lowered,
                                       lambda operation: agreements in typed(operation.results) or None))

    def scores(lowered) -> int:
        # Its Rime launches of the indexer's scores.
        return sum(call.kind == "rime" and call.name == "indexer_scores" for call in kernel_calls(lowered))

    for fn in (selected, trained):
        lowered = lowered_for(jax.jit(fn), (variables, x, docs), "sm103")
        assert scores(lowered) == 1, kernel_calls(lowered)
        assert not formed(lowered)
        # The launch reads the queries and windows as they are, its tile's lanes past 96 none of theirs.
        read = [call.signature[0] for call in kernel_calls(lowered) if call.name == "indexer_scores"]
        assert read == [(((1, length, 8, 96), "bf16"), ((1, length // 4, 96), "bf16"))], read
    # Observed, its scores still the launch's, which rank alike; the agreements formed for the observer.
    lowered = lowered_for(jax.jit(sown), (variables, x, docs), "sm103")
    assert scores(lowered) == 1 and formed(lowered), kernel_calls(lowered)
    on_t4 = lowered_for(jax.jit(selected), (variables, x, docs), "sm75")
    assert not scores(on_t4)

    def heads(rows):
        return (jax.ShapeDtypeStruct((rows, length, 8, 96), jnp.bfloat16),
                jax.ShapeDtypeStruct((rows, length // 4, 96), jnp.bfloat16))

    each_device = ([1, 1], [1, 1, 1], ["data", ("data", "fsdp"), "fsdp"])
    launched = _launched_on_meshes(lambda query, keys: summed_agreements(query, keys, 0.125), heads,
                                   "rime.indexer_scores")
    assert launched == each_device, launched

    def pooled(rows):
        return (heads(rows)[0], jax.ShapeDtypeStruct((80 * rows, 16, 96), jnp.bfloat16),
                jax.ShapeDtypeStruct((rows, 64), jnp.int32), jax.ShapeDtypeStruct((rows,), jnp.int32))

    def over_pages(query, pool, table, live):
        keys = PagedEntries(pool, table, 4, 64, groups=table.shape[0])
        return summed_agreements(query, keys, 0.125, live=live)

    launched = _launched_on_meshes(over_pages, pooled, "rime.indexer_scores")
    assert launched == each_device, launched
    split = Expected((("data", 2),), (PartitionSpec("data"),) * 4, frozenset())
    (call,) = kernel_calls(lowered_for(jax.jit(over_pages), pooled(2), "sm103", split))
    assert ((80, 16, 96), "bf16") in call.signature[0], call.signature


def test_a_qsa_querys_tail_starts_at_its_documents_last_complete_window_however_documents_lie():
    """Each query's unfinished prefix starts at the end of its document's last complete window closed at or
    before it (`qsa._tail_starts`: a binary search over `document_windows`' windows), as reducing every
    query's windows says (row 16992): documents interleaved with invalid tokens and padding among them in
    one row, contiguous in the other."""
    from dew.nn.block_sparse import window_runs
    from dew.nn.documents import document_windows
    from dew.nn.qsa import _tail_starts

    rng = np.random.default_rng(16992)
    length, rate = 96, 4
    docs = rng.integers(0, 4, (2, length)).astype(np.int32)
    docs[1] = np.sort(docs[1])
    docs = jnp.asarray(docs)
    real = (docs != 0) & jnp.asarray(rng.random((2, length)) < 0.85)
    windows = document_windows(docs, real, rate)
    ends = window_runs(windows)[..., 1]
    slots = jnp.arange(length)[None, :, None]
    complete = (windows.live[:, None] & (ends[:, None] <= slots + 1)
                & (windows.document[:, None] == docs[..., None]))
    expected = jnp.max(jnp.where(complete, ends[:, None], 0), axis=-1)
    places = jnp.broadcast_to(jnp.arange(1, length + 1), docs.shape)
    found = _tail_starts(windows, ends, docs, places)
    assert np.asarray(expected).any(), expected
    np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    from dew.nn.programs import equations

    traced = jax.make_jaxpr(_tail_starts)(windows, ends, docs, places).jaxpr
    scans = [eqn for eqn in equations(traced)
             if eqn.primitive.name == "scan" and eqn.params.get("length") == ends.shape[1].bit_length()]
    assert len(scans) == 2 and all(eqn.params.get("unroll") == 1 for eqn in scans), scans


@pytest.mark.parametrize("length", [32768, 131072])
def test_a_qsa_selection_hands_its_top_k_choice_to_its_packer_as_its_search_wrote_it(length):
    """QSA's selection (`qsa_bits`) of bf16 queries over windows of four traced for a B300: both 32768 queries
    over 8192 windows and 131072 over 32768 take Rime's top-k launch (`rime.top_k_mask`, forming its order
    keys from `scores` and `keep` in its walk, no standalone selection-sized `int32` order-key buffer); its
    bits packed by Rime's launch (`rime.packed_bits`): the search's uint8 choice `[B, S, G]` read by the
    packer as the search wrote it (`top_k_chosen`), no comparison or conversion of a selection-sized array
    between them, where the mask's `!= 0` and the packer's `astype` each formed one, and its `& keep` another
    pass (20.4 GB a step at 32768 tokens of a 40-layer model on eight B300s)."""
    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.qsa import QSA, QSAIndexer, qsa_bits

    spec = QSA(8, 96, 2048, 4)
    indexer = QSAIndexer(spec, dtype=jnp.bfloat16)

    def choose(module, x, docs):
        query, keys = module(x)
        return qsa_bits(spec, query, keys, docs, None, lambda turned, first: turned, module,
                        kept=x.size * x.dtype.itemsize).words

    x = jax.ShapeDtypeStruct((1, length, 256), jnp.bfloat16)
    docs = jax.ShapeDtypeStruct((1, length), jnp.int32)
    variables = jax.eval_shape(lambda: indexer.init(jax.random.key(0), jnp.zeros(x.shape, x.dtype),
                                                    jnp.ones(docs.shape, docs.dtype), method=choose))
    with generation.assumed("sm103"):
        traced = jax.make_jaxpr(lambda v, x, d: indexer.apply(v, x, d, method=choose))(variables, x, docs)
    flat, _, _ = programs.flattened(traced.jaxpr)
    equations = flat.eqns
    size = length * (length // spec.indexer_compress_ratio)

    def selection_sized(var) -> bool:
        aval = getattr(var, "aval", None)
        return getattr(aval, "size", 0) == size and aval.dtype in (jnp.uint8, jnp.bool_)

    by_out = {out: eq for eq in equations for out in eq.outvars}
    kernels = [str(eq.params.get("name")) for eq in equations
               if eq.primitive in programs.NATIVE_KERNELS or programs.is_rime_composite(eq)]
    assert "rime.top_k_mask" in kernels, kernels
    packers = [eq for eq in equations
               if programs.is_rime_composite(eq) and eq.params.get("name") == "rime.packed_bits"]
    assert len(packers) == 1, (packers, kernels)
    choice_inputs = [v for v in packers[0].invars if selection_sized(v)]
    assert len(choice_inputs) == 1, (choice_inputs, packers[0])
    cur = choice_inputs[0]
    # Through views and the tags a value carries (a launch's output dimensions, `set_xla_metadata`).
    while cur in by_out and by_out[cur].primitive.name in ("reshape", "squeeze", "stop_gradient", "name",
                                                         "xla_metadata_value"):
        cur = by_out[cur].invars[0]
    handoff = by_out.get(cur)
    assert (handoff is not None and programs.is_rime_composite(handoff)
            and handoff.params["name"] == "rime.top_k_mask"), (handoff, kernels)
    order_keys = [(eq.primitive.name, str(v.aval)) for eq in equations for v in eq.outvars
                  if getattr(getattr(v, "aval", None), "size", 0) == size
                  and getattr(getattr(v, "aval", None), "dtype", None) == jnp.int32]
    assert not order_keys, order_keys


@COMPILES_ON_CPU
@pytest.mark.parametrize(("entries", "picked", "target"), [
    (1024, 256, "sm90"), (1024, 256, "sm103"), (8192, 256, "sm90"), (32768, 256, "sm90"),
    (32768, 256, "sm100"), (32768, 256, "sm103"), (16384, 8192, "sm90"), (16384, 8192, "sm100"),
    (16384, 8192, "sm103")])
def test_a_top_k_mask_compiles_for_an_h100_without_a_sort_or_a_spill(entries, picked, target):
    """`top_k_keys` of a QSA layer's window scores (`[2, 512, entries]`, its top `picked`; 8192 a
    32768-token call's 4-token blocks, 32768 a 131072-token one's, 16384 a 65536-token one's keeping 8192)
    compiled for a compile-only H100, B200 or B300 (`kernel_compile.lowered_for`): its one Rime launch
    (`rime.top_k_mask`, whatever it keeps) spilling nothing, and no sort in the program. On B300s whose Auto
    data axis splits the rows, whose tensor axis splits a layer's heads (which the scores have summed), or of
    an Explicit tensor axis beside Auto data replicas, the launch on each device's own rows (8192 and 32768
    entries)."""
    from kernel_compile import lowered_for

    from dew.nn import programs
    from dew.nn.kernels import assembled, generation
    from dew.nn.sparse_selection import top_k_keys

    def chosen(s, k):
        return top_k_keys(s, k, picked)

    scores = jax.ShapeDtypeStruct((2, 512, entries), jnp.float32)
    keep = jax.ShapeDtypeStruct((2, 512, entries), jnp.bool_)
    with generation.assumed(target):
        equations = list(programs.equations(jax.make_jaxpr(chosen)(scores, keep).jaxpr))
    assert [eq.params["name"] for eq in equations if programs.is_rime_composite(eq)] == [
        "rime.top_k_mask"] and not any(eq.primitive is jax.lax.sort_p for eq in equations), equations
    compiled = lowered_for(chosen, (scores, keep), target).compile()
    found = [binary for binary in assembled.binaries(compiled)
             if binary.kind == "rime" and "topk" in binary.kernel]
    assert found and all(binary.frame == 0 for binary in found), found
    if (entries, target) in ((8192, "sm90"), (32768, "sm103")):
        # One launch a device, each of the mixed meshes' on a device's 512 rows (a batch row's queries).
        launched = _launched_on_meshes(chosen, lambda rows: tuple(
            jax.ShapeDtypeStruct((rows, *each.shape[1:]), each.dtype) for each in (scores, keep)),
            "rime.top_k_mask")
        assert launched == ([1, 1], [512, 512, 512], ["data", ("data", "fsdp"), "fsdp"]), launched


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("split", ["keep", "both"])
def test_a_top_k_mask_of_scores_and_a_keep_split_apart_runs_on_each_rows_own_shard(split):
    """`top_k_keys` on Rime's launch (its meaning, traced for an H100) of scores and a `keep` Explicit axes
    split apart: replicated scores beside a `keep` split by row (`keep`), or scores split by row over one axis
    beside a `keep` split by query over the other (`both`, a 2 x 2 mesh): the rows the order keys of both
    would split, each shard's own, the mask the unplaced call's bit for bit, split as those keys would be."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.nn.kernels import generation
    from dew.nn.sparse_selection import top_k_keys

    rng = np.random.default_rng(16988)
    scores = rng.integers(-3, 4, (4, 6, 160)).astype(np.float32) / 2
    keep = rng.random(scores.shape) < 0.6
    if split == "keep":
        mesh = jax.make_mesh((2,), ("data",), (AxisType.Explicit,), devices=jax.devices()[:2])
        placed, held, rows = P(), P("data"), P("data")
    else:
        mesh = jax.make_mesh((2, 2), ("data", "seq"), (AxisType.Explicit,) * 2, devices=jax.devices()[:4])
        placed, held, rows = P("data"), P(None, "seq"), P("data", "seq")
    with generation.assumed("sm90"), generation.chosen(top_k="rime"):
        alone = top_k_keys(jnp.asarray(scores), jnp.asarray(keep), 24)
        given = (jax.device_put(scores, NamedSharding(mesh, placed)),
                 jax.device_put(keep, NamedSharding(mesh, held)))
        with jax.set_mesh(mesh):
            mask = jax.jit(lambda s, k: top_k_keys(s, k, 24))(*given)
    np.testing.assert_array_equal(np.asarray(mask), np.asarray(alone))
    assert mask.sharding.is_equivalent_to(NamedSharding(mesh, rows), mask.ndim)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("layout", ["queries along sequence alone",
                                    "rows along data, queries along sequence",
                                    "one row's entries along sequence"])
def test_a_top_k_mask_of_scores_split_by_rows_and_queries_keeps_both_on_their_devices(layout):
    """`top_k_keys` of scores whose queries an Explicit sequence axis splits, alone or beside rows an Explicit
    data axis splits (row 21505), traced with no mesh set (its rows mapped by `sharding.row_shards`,
    every leading dimension named): each device searches its own rows and queries, the mask placed as the
    scores are, the scores and the keep mask never gathered over the queries, and the unplaced call's bit for
    bit; and one row of entries `[T]` the sequence axis splits, its k chosen among them all, never each
    shard's own k as though its entries were rows."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels import generation
    from dew.nn.sparse_selection import top_k_keys

    rng = np.random.default_rng(21481)
    shape, spec = {"queries along sequence alone": ((1, 8, 160), (None, "sequence", None)),
                   "rows along data, queries along sequence": ((2, 8, 160), ("data", "sequence", None)),
                   "one row's entries along sequence": ((160,), ("sequence",))}[layout]
    scores = rng.integers(-3, 4, shape).astype(np.float32) / 2
    keep = rng.random(scores.shape) < 0.6
    axes = ("data", "sequence") if "data" in spec else ("sequence",)
    mesh = jax.make_mesh((2,) * len(axes), axes, (AxisType.Explicit,) * len(axes),
                         devices=jax.devices()[:2 ** len(axes)])
    split = NamedSharding(mesh, PartitionSpec(*spec))
    with generation.chosen(top_k="xla"):
        unplaced = top_k_keys(jnp.asarray(scores), jnp.asarray(keep), 24)
        mask = jax.jit(lambda s, k: top_k_keys(s, k, 24))(jax.device_put(scores, split),
                                                         jax.device_put(keep, split))
    np.testing.assert_array_equal(np.asarray(mask), np.asarray(unplaced))
    # The entries a row chooses among come whole to each device; its leading dimensions stay as they lie.
    laid = split if len(shape) > 1 else NamedSharding(mesh, PartitionSpec())
    assert mask.sharding.is_equivalent_to(laid, mask.ndim), mask.sharding


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("layout", ["scores along data beside a keep along tensor", "heads along tensor"])
def test_a_top_k_mask_within_an_active_mesh_lays_its_operands_alike_and_keeps_every_leading_split(layout):
    """Row 21519: `top_k_keys` within an active Explicit mesh of data and tensor (`jax.set_mesh`), as outside
    one (`sharding.row_shards`): scores `[B, Q, T]` whose rows data splits beside a keep whose rows
    tensor splits, laid alike at the scores' split (the first splitting them), or scores `[B, Q, H, T]` whose
    rows data splits and heads tensor splits: each device searches its own rows and heads, the mask placed
    as the scores are, and the unplaced call's bit for bit."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels import generation
    from dew.nn.sparse_selection import top_k_keys

    rng = np.random.default_rng(21519)
    heads = layout.startswith("heads")
    scores = rng.integers(-3, 4, (4, 6, 2, 160) if heads else (4, 6, 160)).astype(np.float32) / 2
    keep = rng.random(scores.shape) < 0.6
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), (AxisType.Explicit,) * 2, devices=jax.devices()[:4])
    by_scores = NamedSharding(mesh, PartitionSpec("data", None, "tensor") if heads else PartitionSpec("data"))
    by_keep = by_scores if heads else NamedSharding(mesh, PartitionSpec("tensor"))
    with generation.chosen(top_k="xla"):
        unplaced = top_k_keys(jnp.asarray(scores), jnp.asarray(keep), 24)
        with jax.set_mesh(mesh):
            mask = jax.jit(lambda s, k: top_k_keys(s, k, 24))(jax.device_put(scores, by_scores),
                                                             jax.device_put(keep, by_keep))
    np.testing.assert_array_equal(np.asarray(mask), np.asarray(unplaced))
    assert mask.sharding.is_equivalent_to(by_scores, mask.ndim), mask.sharding


@pytest.mark.mesh(devices=4)
def test_a_selections_bits_are_placed_as_its_queries_on_an_explicit_data_and_sequence_mesh():
    """`selected_bits` packed by XLA's program (`generation.chosen(selected_bits="xla")`) of a selection whose
    rows an Explicit data axis splits and whose queries an Explicit sequence axis splits (a 2 x 2 mesh), with
    each query's own run and its documents: its words are the same selection's unplaced, bit for bit, placed
    as its queries are (`[B, W, Q]` on data and sequence, as the Triton launch's), where its packing
    resharded each input to the rows and every shard's words to each of its sequence shards."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels import generation
    from dew.nn.sparse_selection import selected_bits

    rng = np.random.default_rng(17431)
    rows, queries, entries, keys = 2, 8, 6, 40
    chosen = rng.random((rows, queries, entries)) < 0.5
    groups = rng.integers(-1, entries, (rows, keys)).astype(np.int32)
    own = np.broadcast_to(np.stack([np.arange(queries), np.arange(queries) + 3], axis=-1),
                          (rows, queries, 2)).astype(np.int32)
    query_ids = rng.integers(1, 3, (rows, queries)).astype(np.int32)
    key_ids = rng.integers(0, 3, (rows, keys)).astype(np.int32)

    def packed(chosen, groups, own, query_ids, key_ids):
        return selected_bits(chosen, groups, own, (query_ids, key_ids)).words

    mesh = jax.make_mesh((2, 2), ("data", "sequence"), (AxisType.Explicit,) * 2, devices=jax.devices()[:4])
    by_query = NamedSharding(mesh, PartitionSpec("data", "sequence"))
    by_key = NamedSharding(mesh, PartitionSpec("data"))
    with generation.chosen(selected_bits="xla"):
        alone = packed(*map(jnp.asarray, (chosen, groups, own, query_ids, key_ids)))
        with jax.set_mesh(mesh):
            words = jax.jit(packed)(*(jax.device_put(array, placed) for array, placed in (
                (chosen, by_query), (groups, by_key), (own, by_query), (query_ids, by_query),
                (key_ids, by_key))))
    np.testing.assert_array_equal(np.asarray(words), np.asarray(alone))
    assert words.sharding.is_equivalent_to(NamedSharding(mesh, PartitionSpec("data", None, "sequence")), 3)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("layout", ["rows along data", "rows along data, queries along sequence"])
def test_a_selections_key_runs_are_each_rows_own_where_an_explicit_axis_splits_its_rows(layout):
    """`selected_runs` of a selection whose rows an Explicit axis splits (a gathered loop's step, row 16548),
    its queries along another or not, with each query's own run and without: each row's runs, sorted, a
    repeat and an empty run after the rest, are the runs of the same rows unplaced, bit for bit, split as the
    selection is, its queries never gathered; its sorts' iotas were asked to be placed as the selection is."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.sparse_selection import selected_runs

    rng = np.random.default_rng(16548)
    rows, queries, entries, blocks = 4, 6, 3, 5
    selected = rng.integers(-1, blocks, (rows, queries, entries)).astype(np.int32)
    bounds = np.stack([np.arange(blocks) * 2, np.arange(blocks) * 2 + 3], axis=-1).astype(np.int32)
    own = np.broadcast_to(np.stack([np.arange(queries), np.arange(queries) + 1], axis=-1),
                          (rows, queries, 2)).astype(np.int32)
    axes = ("data",) if layout == "rows along data" else ("data", "sequence")
    mesh = jax.make_mesh((2,) * len(axes), axes, (AxisType.Explicit,) * len(axes),
                         devices=jax.devices()[:2 ** len(axes)])
    split = NamedSharding(mesh, PartitionSpec(*axes))
    for given in (None, own):
        alone = selected_runs(jnp.asarray(selected), jnp.asarray(bounds),
                              own=None if given is None else jnp.asarray(given))
        with jax.set_mesh(mesh):
            runs = jax.jit(lambda chosen, mine: selected_runs(chosen, jnp.asarray(bounds), own=mine))(
                jax.device_put(selected, split), None if given is None else jax.device_put(given, split))
        np.testing.assert_array_equal(np.asarray(runs), np.asarray(alone))
        assert runs.sharding.is_equivalent_to(split, runs.ndim)


class _DecodeRanking(NamedTuple):
    """A decode step's ranking (`_decode_ranking`): its operands (queries, blocks, starts, places), its
    windows' kept count, its operands' bytes and the call ranking them."""

    operands: tuple
    kept: int
    own: int
    ranked: Callable


def _decode_ranking() -> _DecodeRanking:
    """A decode step's ranking of nine queries a row over 321 windows, two heads 16 wide, 16 kept."""
    from dew.nn.qsa import QSA, QSAIndexer, decode_slots

    per, kept, heads, width, total = 4, 16, 2, 16, 321
    spec = QSA(heads, width, kept * per, per)
    indexer = QSAIndexer(spec, dtype=jnp.bfloat16)
    rng = np.random.default_rng(21021)
    blocks = jnp.asarray(rng.normal(size=(2, total, width)), jnp.bfloat16)
    query = jnp.asarray(rng.normal(size=(2, 9, heads, width)), jnp.bfloat16)
    place = jnp.asarray(np.tile([[300 * per + 1], [210 * per + 2]], (1, 9)) - np.arange(9) * per, jnp.int32)
    start = jnp.zeros_like(place)
    variables = indexer.init(jax.random.key(0), jnp.zeros((1, 1, width), jnp.bfloat16),
                             method=lambda m, x: m.pooled(m(x)[1]))

    def ranked(q, b, s, p):
        return indexer.apply(variables, q, b, None, s, p, method=lambda m, *a: decode_slots(spec, *a, m))

    operands = (query, blocks, start, place)
    return _DecodeRanking(operands, kept, sum(leaf.size * leaf.dtype.itemsize for leaf in operands), ranked)


@pytest.mark.parametrize("widest", [128, 40], ids=["tiles", "less than a tile"])
def test_a_ranking_interpreted_for_a_gpu_sizes_its_passes_by_that_gpus_memory(widest):
    """A decode step's ranking of nine queries a row over 321 windows, its kernels interpreted on this CPU for
    an H100 (`generation.assumed(..., interpreted=True)`) and no server's workspace: its passes are sized by
    the assumed GPU's own memory (`qsa._planned`, `qsa._passes_held`), so where it states room for passes of
    128 windows at most the program ranks the table in passes no wider, and so where it states room for 40,
    fewer than a tile of Rime's scores launch (`qsa.RANK_TILE`): passes of 40 (`qsa._pass_widths`), never a
    tile's that passes the room; each computes, on this CPU, the slots its run on the GPU's whole memory
    does, bit for bit."""
    from jax.core import ShapedArray

    from dew.nn import programs, qsa
    from dew.nn.kernels import generation

    ranking = _decode_ranking()
    query, blocks, start, place = ranking.operands
    ranked, heads = ranking.ranked, query.shape[2]
    room = ranking.own + qsa._pass_scratch(query, blocks, widest, ranking.kept, observing=False)
    narrow = generation.gpu_target("sm90").replace(memory=room)
    with generation.assumed(narrow, interpreted=True):
        program = jax.make_jaxpr(ranked)(query, blocks, start, place)
        passes = ranked(query, blocks, start, place)
    # Each pass's heads' agreements `[B, Q, H, width]`, as wide as the pass (a query's own `[B, Q, H, D]`).
    scored = {aval.shape[-1] for eqn in programs.equations(program.jaxpr) for var in eqn.outvars
              if isinstance(aval := var.aval, ShapedArray) and aval.shape[:3] == (2, 9, heads)}
    assert scored and max(scored) <= widest, scored
    with generation.assumed(generation.gpu_target("sm90"), interpreted=True):
        whole = ranked(query, blocks, start, place)
    for got, want in zip(passes, whole, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_a_decode_rankings_trace_holds_on_the_width_its_workspace_admits_never_its_bytes():
    """A decode step's ranking of nine queries a row over 321 windows traced within a server's admitted
    workspace (`dew._cache.WORKSPACE`) of room for passes of 100 windows, as a server's step traces it: what
    its trace holds on of the workspace is the width it admits (`qsa._passes_held`), never its bytes, which
    its declared derivatives' capture carries to no rule traced later (`dew._cache.captured`), so the trace
    holds under another start's workspace a byte larger, admitting the same width, as a restart replays it
    (`dew._facts.still`), and is traced again under one admitting 64."""
    from dew import _cache, _facts
    from dew.nn import qsa

    ranking = _decode_ranking()
    query, blocks, _, _ = ranking.operands

    def room(windows: int) -> int:
        return qsa._pass_scratch(query, blocks, windows, ranking.kept, observing=False)

    with _cache.WORKSPACE(room(100)), _facts.recording() as reads:
        jax.make_jaxpr(ranking.ranked)(*ranking.operands)
    assert [answer for _, answer in _facts.of(qsa._passes_held, reads).values()] == [100], reads
    assert not [key for key in _facts.of(_cache.context_value, reads) if _cache.WORKSPACE.label in str(key)]
    with _cache.WORKSPACE(room(100) + 1):
        assert _facts.still(reads)
    with _cache.WORKSPACE(room(64)):
        assert not _facts.still(reads)


@pytest.mark.parametrize("way", ["priced", "unpriced", "declined at its widest"])
def test_a_rankings_pass_is_the_cheapest_its_room_admits_and_no_width_is_priced_past_an_unpriced_one(way):
    """A chunked ranking over 384 windows within room for passes of 200 (`qsa._cheapest_width` of the widths
    `qsa._pass_widths` admits): where each pass is priced (here a launch and a scores tile apiece), two
    passes of 192, whole tiles of the scores launch (`qsa.RANK_TILE`), for less than two of the room's own
    200, though narrower; where a pass's price is none (Rime's planner prices no scores launch yet), no other
    width is priced past the first, and the room's widest runs; and where the planner declines that widest
    and takes the next unpriced, the next, never the width it declined."""
    from dew.nn import qsa
    from dew.nn.kernels import launches

    asked = []

    def pass_priced(width: int) -> launches.Mixed:
        asked.append(width)
        if way == "declined at its widest" and width == 200:
            return launches.Mixed(None, "a pass of 200 declined")
        return launches.Mixed(0.5 + -(-width // qsa.RANK_TILE) if way == "priced" else None)

    chosen = qsa._cheapest_width(qsa._pass_widths(384, 200), 384, pass_priced)
    assert (chosen, asked) == {"priced": (192, [200, 192, 128, 64]), "unpriced": (200, [200]),
                               "declined at its widest": (192, [200, 192])}[way]


def test_a_mixed_price_quotes_the_launches_its_program_keeps_beside_the_work_around_them():
    """`launches.mixed_seconds` of a product on Rime's GEMM (bf16 [256, 512] by [384, 512]^T) whose rows XLA
    then sums, for a B200, from one trace held for a call alike: the launch as Rime's planner quotes it
    (`composites.quote`) beside the sum as Rime prices XLA's work, each priced alone; a launch the program
    drops quoted nowhere, its price the work it keeps; and where the GPU's facts leave the planner declining
    the launch (4 KiB of shared memory a block), no price, the planner's reason stated, never the work
    around it alone."""
    from dew._rime import composites, rows_dispatch
    from dew.nn.kernels import generation, launches
    from dew.nn.kernels.targets import GpuTarget

    traced = []

    def product(a, b) -> jax.Array:
        made = composites.gemm(a, b)
        assert isinstance(made, jax.Array), made
        return made

    def summed_rows(made):
        return jnp.sum(made.astype(jnp.float32), axis=-1)

    def summed(a, b):
        traced.append(None)
        return summed_rows(product(a, b))

    def dropped(a, b):
        product(a, b)
        return summed_rows(a)

    a = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16)
    b = jax.ShapeDtypeStruct((384, 512), jnp.bfloat16)
    with generation.assumed("sm100"):
        sm = rows_dispatch.target_sm()
        assert sm is not None
        quoted = composites.quote(sm, ("product",), product, a, b)
        launched = launches.mixed_seconds(("product",), product, a, b)
        around = launches.mixed_seconds(("its rows summed",), summed_rows, jax.eval_shape(product, a, b))
        whole = launches.mixed_seconds(("product, summed",), summed, a, b)
        again = launches.mixed_seconds(("product, summed",), summed, a, b)
        kept = launches.mixed_seconds(("product dropped",), dropped, a, b)
        alone = launches.mixed_seconds(("an operand summed",), lambda a, b: summed_rows(a), a, b)
    assert quoted.seconds and launched == launches.Mixed(quoted.seconds), (quoted, launched)
    assert around.seconds and len(traced) == 1, (around, traced)
    assert whole == again == launches.Mixed(quoted.seconds + around.seconds), (whole, quoted, around)
    assert kept == alone and kept.seconds, (kept, alone)
    small = GpuTarget("sm100", "NVIDIA B200", shared_limit=4 * 1024, multiprocessors=148, host_links={})
    with generation.assumed(small):
        declined = launches.mixed_seconds(("product, summed",), summed, a, b)
    assert declined.seconds is None and declined.declined, declined


@pytest.mark.parametrize("queries", [64, 1], ids=["a piece's", "a decode step's"])
def test_an_observed_qsa_piece_ranks_past_its_budget_in_chunks(queries):
    """A long-budget QSA piece (one row of 64 queries, 4 indexer heads of 32, kept 512 of 4096 windows) whose
    caller opens its selections (`SELECTIONS`), within a workspace holding its observed pass of 256 windows
    (`dew._cache.WORKSPACE`, `qsa._pass_scratch`): its pass (256 windows, the widest fitting, no pass priced
    off a GPU) is narrower than its kept windows, and its program forms its agreements a pass at a time,
    never the 512 windows wide its kept-windows shortcut would; and so does a decode step's one query, whose
    scores take less room than its keys (`qsa._held_whole`), which ranks the table in one pass only where
    that pass fits the room it is admitted, its passes then as many as the table takes, with no loop or
    branch whose predicate a GPU would read back on the host (row 19031)."""
    from dew import _cache
    from dew.nn import programs, qsa
    from dew.nn.mla import SELECTIONS
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.qsa import QSA, QSAIndexer, piece_bits

    spec = QSA(4, 32, 2048, 4)
    indexer = QSAIndexer(spec, dtype=jnp.bfloat16)
    variables = jax.eval_shape(
        lambda: indexer.init(jax.random.key(0), jnp.zeros((1, 1, 32), jnp.bfloat16),
                             method=lambda m, x: m.pooled(m(x)[1])))
    table = jax.ShapeDtypeStruct((1, 256), jnp.int32)
    held = (jax.ShapeDtypeStruct((1, queries, 4, 32), jnp.bfloat16),
            PagedEntries(jax.ShapeDtypeStruct((300, 16, 32), jnp.bfloat16), table, 4, 64),
            PagedEntries(jax.ShapeDtypeStruct((300, 16), jnp.int32), table, 4, 64),
            jax.ShapeDtypeStruct((1, queries), jnp.int32), jax.ShapeDtypeStruct((1, 16384), jnp.int32),
            jax.ShapeDtypeStruct((1, 16384), jnp.bool_))

    def observed(v, *operands):
        return indexer.apply(v, *operands, method=lambda m, *a: piece_bits(spec, *a, m), mutable=[SELECTIONS])

    def traced(room: int | None) -> list:
        with _cache.WORKSPACE(room):
            return list(programs.equations(jax.make_jaxpr(observed)(variables, *held).jaxpr))

    def branching(found: list) -> collections.Counter:
        return collections.Counter(name for eqn in found if (name := eqn.primitive.name) in {"while", "cond"})

    found = traced(qsa._pass_scratch(held[0], held[1], 256, spec.blocks, observing=True))
    widths = {shape[-1] for eqn in found for var in eqn.outvars
              if (shape := tuple(getattr(var.aval, "shape", ())))[:3] == (1, queries, 4)}
    assert 256 in widths and not any(width >= 512 for width in widths), widths
    # Against the call in one pass (no room stated off a GPU): a piece's passes loop to its rows' live
    # windows, a decode step's add no loop or branch.
    passes, whole = branching(found), branching(traced(None))
    if queries == 1:
        assert passes == whole, (passes, whole)
    else:
        assert passes["while"] > whole["while"], (passes, whole)


def _check_sm103_chunked_qsa_compile():
    """Verify `sm103` `decode_slots` ranks a decode step's few queries in one pass, no loop or branch whose
    predicate the host would read (row 19031), long-budget `B=1, Q=32, budget=2048, T=16384` `piece_bits`
    within a workspace holding a pass of 1,024 windows (`dew._cache.WORKSPACE`) emits `indexer_scores`
    launches of one width a pass may take no wider (`qsa._pass_widths`, priced by Rime's planner), below the
    table's, and Rime's `packed_slot_bits` launch (`selected_bits='rime'`) of the piece's 512 words; each
    program compiled keeps its indexer launch as Rime's binary, its stack frame none."""
    from kernel_compile import lowered_for

    from dew import _cache
    from dew.nn import qsa
    from dew.nn.attention_masks import key_words
    from dew.nn.kernels import assembled, compiling, generation
    from dew.nn.kernels.lowered import kernel_calls, operations
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.qsa import QSA, QSAIndexer, decode_slots, piece_bits

    big_spec = QSA(4, 32, 32 * 4, 4)
    big_idx = QSAIndexer(big_spec, dtype=jnp.bfloat16)
    big_vars = jax.eval_shape(
        lambda: big_idx.init(jax.random.key(0), jnp.zeros((1, 1, 32), jnp.bfloat16),
                             method=lambda m, x: m.pooled(m(x)[1])))
    s_q = jax.ShapeDtypeStruct((2, 2, 4, 32), jnp.bfloat16)
    s_tab = jax.ShapeDtypeStruct((2, 128), jnp.int32)
    s_b = PagedEntries(jax.ShapeDtypeStruct((300, 16, 32), jnp.bfloat16), s_tab, 4, 64)
    s_f = PagedEntries(jax.ShapeDtypeStruct((300, 16), jnp.int32), s_tab, 4, 64)
    s_p = jax.ShapeDtypeStruct((2, 2), jnp.int32)

    # Representative long-budget QSA piece: B=1, Q=32, budget=2048 (512 windows * 4), T=16384 (4096 windows).
    v_spec = QSA(4, 32, 2048, 4)
    v_idx = QSAIndexer(v_spec, dtype=jnp.bfloat16)
    v_vars = jax.eval_shape(
        lambda: v_idx.init(jax.random.key(0), jnp.zeros((1, 1, 32), jnp.bfloat16),
                           method=lambda m, x: m.pooled(m(x)[1])))
    vq = jax.ShapeDtypeStruct((1, 32, 4, 32), jnp.bfloat16)
    vtab = jax.ShapeDtypeStruct((1, 256), jnp.int32)
    vb = PagedEntries(jax.ShapeDtypeStruct((300, 16, 32), jnp.bfloat16), vtab, 4, 64)
    vf = PagedEntries(jax.ShapeDtypeStruct((300, 16), jnp.int32), vtab, 4, 64)
    vp = jax.ShapeDtypeStruct((1, 32), jnp.int32)
    vst = jax.ShapeDtypeStruct((1, 16384), jnp.int32)
    vhd = jax.ShapeDtypeStruct((1, 16384), jnp.bool_)

    def compiled_decode(v, q, b, f, s, p):
        return big_idx.apply(v, q, b, f, s, p, method=lambda m, *a: decode_slots(big_spec, *a, m))

    def compiled_piece(v, q, b, f, p, st, hd):
        with generation.chosen(selected_bits="rime"):
            return v_idx.apply(v, q, b, f, p, st, hd, method=lambda m, *a: piece_bits(v_spec, *a, m))

    with generation.assumed("sm103"):
        lowered = lowered_for(jax.jit(compiled_decode), (big_vars, s_q, s_b, s_f, s_p, s_p), "sm103")
        # Its scratch as on the GPU, whose launch sums the heads' agreements (`sums_in_launch`).
        room = qsa._pass_scratch(vq, vb, 1024, v_spec.blocks, observing=False)
        with _cache.WORKSPACE(room):
            lowered_p = lowered_for(jax.jit(compiled_piece), (v_vars, vq, vb, vf, vp, vst, vhd), "sm103")
    assert not {"stablehlo.while", "stablehlo.case", "stablehlo.if"} & set(operations(lowered))
    score_calls = [c for c in kernel_calls(lowered, unrun=True) if c.name.startswith("indexer_scores")]
    assert score_calls, [c.name for c in kernel_calls(lowered, unrun=True)]
    assert all(out_shape[-1] == 2048 for c in score_calls for out_shape, _ in c.signature[1]), score_calls
    v_calls = kernel_calls(lowered_p, unrun=True)
    v_scores = [c for c in v_calls if c.name.startswith("indexer_scores")]
    widths = {out_shape[-1] for c in v_scores for out_shape, _ in c.signature[1]}
    assert len(widths) == 1 and widths <= set(qsa._pass_widths(4096, 4096)) and max(widths) <= 1024, widths
    v_pack = [c for c in v_calls if c.kind == "rime" and c.name == "packed_slot_bits"]
    assert v_pack, [c.name for c in v_calls]
    expected_words = key_words(16384)
    assert all(out_shape == (1, expected_words, 32)
               for c in v_pack for out_shape, _ in c.signature[1]), v_pack
    # Each program compiled: its indexer launch survives XLA's passes as Rime's binary, its frame none.
    for each in (lowered, lowered_p):
        found = assembled.binaries(compiling.xla_compiled(each, None))
        scored = [binary for binary in found if binary.kind == "rime" and "indexer" in binary.kernel]
        assert scored and all(binary.frame == 0 for binary in scored), [binary.kernel for binary in found]


def _check_row_sharded_and_fp64_paged_qsa(spec, indexer, vars_idx, q_arr, blocks_paged, firsts_paged,
                                          start, place, ref_sl, ref_ct, starts_row, held_row, ref_bits):
    """Verify multi-row `slice_at(live=None)`, `rime.packed_slot_bits`' meaning's parity, multi-chunk
    `float64` portable scores (`lax.while_loop` carry dtype), and row-sharded multi-document decode/piece_bits
    with rank-2 scalar `INDEX_FIRSTS` pools (both `Auto` and `Explicit` row meshes)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew._rime import composites
    from dew.nn.qsa import QSAIndexer, decode_slots, piece_bits
    from dew.nn.sparse_selection import _laid_keys

    # Multi-row slice_at with live=None must broadcast cleanly without reshape failure.
    sliced_all, held_all = blocks_paged.slice_at(4, 16, live=None)
    assert bool(np.all(np.asarray(held_all)))
    assert sliced_all.shape == (blocks_paged.table.shape[0], 16, blocks_paged.pool.shape[-1])
    np.testing.assert_array_equal(np.asarray(sliced_all), np.asarray(blocks_paged.gathered()[:, 4:20]))

    # Rime's slot packing's meaning matches XLA's bit for bit (the zero-start document layout `ref_bits`'), of
    # the keys' ids laid as the selection lays them.
    docs = (jnp.ones_like(place), _laid_keys(held_row.astype(jnp.int32), held_row.shape[0], 0))
    piece_sl, piece_ct = indexer.apply(
        vars_idx, q_arr, blocks_paged, firsts_paged, jnp.zeros_like(place), place,
        method=lambda m, *a: decode_slots(spec, *a, m))
    slot_words = composites.packed_slot_bits(piece_sl, piece_ct, docs)
    np.testing.assert_array_equal(np.asarray(slot_words), np.asarray(ref_bits.words))

    # Multi-chunk float64 portable scores carry float64 through `lax.while_loop` without dtype mismatch.
    with jax.enable_x64(new_val=True):
        idx_f64 = QSAIndexer(spec, dtype=jnp.float64)
        vars_f64 = jax.tree.map(lambda a: a.astype(jnp.float64), vars_idx)
        q_f64 = _asked(q_arr, 6).astype(jnp.float64)
        assert q_f64.dtype == jnp.dtype(jnp.float64)
        b_f64 = blocks_paged.replace(pool=blocks_paged.pool.astype(jnp.float64))
        sl_f64, ct_f64 = idx_f64.apply(vars_f64, q_f64, b_f64, firsts_paged, _asked(start, 6),
                                       _asked(place, 6), method=lambda m, *a: decode_slots(spec, *a, m))
        assert isinstance(sl_f64, jax.Array) and isinstance(ct_f64, jax.Array)
        assert sl_f64.shape == _asked(ref_sl, 6).shape and ct_f64.shape == _asked(ref_ct, 6).shape

    # Row-sharded multi-document decode & piece_bits with rank-2 scalar INDEX_FIRSTS pool (Auto + Explicit,
    # both ungrouped replicated pool and 2-group sharded pool).
    if len(jax.devices()) >= 2:
        half_p = blocks_paged.pool.shape[0]
        g_b_pool = jnp.concatenate([blocks_paged.pool, blocks_paged.pool], axis=0)
        g_f_pool = jnp.concatenate([firsts_paged.pool, firsts_paged.pool], axis=0)
        g_tab = blocks_paged.table
        assert g_b_pool.shape[0] == 2 * half_p
        for axis_type in (AxisType.Auto, AxisType.Explicit):
            mesh = Mesh(np.array(jax.devices()[:2]), ("data",), axis_types=(axis_type,))
            rep_sh = NamedSharding(mesh, P())
            row2_sh = NamedSharding(mesh, P("data", None))
            row3_sh = NamedSharding(mesh, P("data", None, None))
            with jax.set_mesh(mesh):
                q_s = jax.device_put(q_arr, NamedSharding(mesh, P("data", None, None, None)))
                st_s = jax.device_put(start, row2_sh)
                pl_s = jax.device_put(place, row2_sh)
                sr_s = jax.device_put(starts_row, row2_sh)
                hd_s = jax.device_put(held_row, row2_sh)
                cases = (
                    (blocks_paged.replace(pool=jax.device_put(blocks_paged.pool, rep_sh),
                                          table=jax.device_put(g_tab, row2_sh)),
                     firsts_paged.replace(pool=jax.device_put(firsts_paged.pool, rep_sh),
                                          table=jax.device_put(g_tab, row2_sh))),
                    (blocks_paged.replace(pool=jax.device_put(g_b_pool, row3_sh),
                                          table=jax.device_put(g_tab, row2_sh), groups=2),
                     firsts_paged.replace(pool=jax.device_put(g_f_pool, row2_sh),
                                          table=jax.device_put(g_tab, row2_sh), groups=2)),
                )
                for b_s, f_s in cases:
                    sh_sl, sh_ct = jax.jit(lambda q, b, f, s, p: indexer.apply(
                        vars_idx, q, b, f, s, p, method=lambda m, *a: decode_slots(spec, *a, m)))(
                            q_s, b_s, f_s, st_s, pl_s)
                    sh_bits = jax.jit(lambda q, b, f, p, sr, hd: indexer.apply(
                        vars_idx, q, b, f, p, sr, hd, method=lambda m, *a: piece_bits(spec, *a, m)))(
                            q_s, b_s, f_s, pl_s, sr_s, hd_s)
                    np.testing.assert_array_equal(np.asarray(sh_ct), np.asarray(ref_ct))
                    np.testing.assert_array_equal(np.asarray(sh_sl), np.asarray(ref_sl))
                    np.testing.assert_array_equal(np.asarray(sh_bits.words), np.asarray(ref_bits.words))


def _check_explicit_slots_and_cpu_packed(ref_sl, ref_ct, held_row) -> None:
    """Verify row 19557 (direct Explicit XLA `_packed_slots_xla` and `_shard_pack`-backed
    `selected_slot_bits` value + sharding)."""
    from dew.nn.sparse_selection import _laid_keys, _packed_slots_xla, selected_slot_bits

    if len(jax.devices()) < 4:
        return
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    mesh4 = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "seq"),
                 axis_types=(AxisType.Explicit, AxisType.Explicit))
    sl_e = jnp.pad(ref_sl, ((0, 0), (0, 1), (0, 0)))
    ct_e = jnp.pad(ref_ct, ((0, 0), (0, 1)))
    qd_e, kd_e = jnp.ones_like(ct_e), held_row.astype(jnp.int32)
    ref_e = np.asarray(_packed_slots_xla(sl_e, ct_e, (qd_e, _laid_keys(kd_e, kd_e.shape[0], 0))))
    want = NamedSharding(mesh4, P("data", None, "seq"))
    with jax.set_mesh(mesh4):
        args_e = (
            jax.device_put(sl_e, NamedSharding(mesh4, P("data", "seq", None))),
            jax.device_put(ct_e, NamedSharding(mesh4, P("data", "seq"))),
            jax.device_put(qd_e, NamedSharding(mesh4, P("data", "seq"))),
            jax.device_put(kd_e, NamedSharding(mesh4, P("data", None))),
        )
        direct_e = jax.jit(lambda s, c, qd, kd: _packed_slots_xla(
            s, c, (qd, _laid_keys(kd, kd.shape[0], 0))))(*args_e)
        got_e = jax.jit(lambda s, c, qd, kd: selected_slot_bits(s, c, (qd, kd)).words)(*args_e)
    # The same placed operands with no ambient mesh, as a cached call hands them (row 19617).
    outside_got = jax.jit(lambda s, c, qd, kd: selected_slot_bits(s, c, (qd, kd)).words)(*args_e)
    for arr in (direct_e, got_e, outside_got):
        assert arr.sharding.is_equivalent_to(want, 3)
        np.testing.assert_array_equal(np.asarray(arr), ref_e)


def _check_observed_live_chunks_and_explicit_slots(
    spec, indexer, vars_idx, q_arr, blocks_paged, firsts_paged, start, place,
    ref_sl, ref_ct, ref_sc, ref_agr, ref_comp, ref_col, held_row,
) -> None:
    """Verify rows 19555 (explicit `selection_bounds` dispatched by `selection_margins.margin`), 19556
    (runtime chunk count with `effects_barrier` + unordered counts), plus 19554/19557."""
    from collections.abc import Mapping

    from reference_error import assert_within_roundings
    from selection_margins import bounded_indexer_margins, indexer_margins, margin

    from dew import _cache
    from dew.nn import qsa
    from dew.nn.mla import SELECTIONS
    from dew.nn.qsa import decode_slots

    per, kept = spec.indexer_compress_ratio, spec.blocks
    rows_n, queries_n = place.shape

    def run_decode(m, q, b, f, s, p):
        return decode_slots(spec, q, b, f, s, p, m)

    (obs_sl, obs_ct), obs_col = indexer.apply(
        vars_idx, q_arr, blocks_paged, firsts_paged, start, place, method=run_decode, mutable=[SELECTIONS])
    np.testing.assert_array_equal(np.asarray(obs_ct), np.asarray(ref_ct))
    np.testing.assert_array_equal(np.asarray(obs_sl), np.asarray(ref_sl))
    assert "selection" not in obs_col[SELECTIONS]
    obs_rec = obs_col[SELECTIONS]["selection_bounds"][0]
    assert isinstance(obs_rec, Mapping)
    for field in ("kept_min", "rejected_max", "max_score", "zero_gap", "max_agreement"):
        leaf = obs_rec[field]
        assert isinstance(leaf, jax.Array) and leaf.shape == (rows_n, queries_n), (field, leaf)
    got_margin = bounded_indexer_margins(
        obs_rec["kept_min"], obs_rec["rejected_max"], obs_rec["max_score"],
        obs_rec["zero_gap"], obs_rec["max_agreement"])
    ref_margin = indexer_margins(
        np.asarray(ref_sc, np.float64), np.asarray(ref_agr, np.float64), np.asarray(ref_comp, bool), kept)
    np.testing.assert_array_equal(np.isinf(got_margin), np.isinf(ref_margin))
    finite = np.isfinite(ref_margin)
    if np.any(finite):
        assert_within_roundings(jnp.asarray(got_margin[finite]), jnp.asarray(ref_margin[finite]),
                                roundings=4, dtype=jnp.float32)
    got_s = margin({"mixer": {"index_topk": kept}}, obs_col, "qsa_decode_bounds")
    ref_s = margin({"mixer": {"index_topk": kept}}, ref_col, "qsa_ref_raw")
    assert_within_roundings(jnp.asarray([got_s]), jnp.asarray([ref_s]), roundings=4, dtype=jnp.float32)

    seen_offsets: list[int] = []
    orig_scores = qsa._scores

    def traced_scores(*args, **kwargs):
        jax.debug.callback(lambda off: seen_offsets.append(int(off)), kwargs.get("offset", 0))
        return orig_scores(*args, **kwargs)

    qsa._scores = traced_scores
    try:
        # Each count of queries reads its rows' live windows a chunk at a time: the table in one pass where
        # its keys' bytes hold its scores (`qsa._held_whole`: a decode step's few queries), past it the passes
        # the rows fill, each the widest whose scratch the workspace holds (`qsa._pass_scratch`; on a CPU no
        # pass is priced), the narrowest where none does; 64 times the queries take several.
        def offsets(times: int, live_hi: int) -> list[int]:
            asked, total = _asked(q_arr, times), blocks_paged.count
            if qsa._held_whole(asked, blocks_paged, observing=False):
                return [0]
            widths = qsa._pass_widths(total, total)
            room = _cache.WORKSPACE.value
            chunk = next((width for width in widths
                          if qsa._pass_scratch(asked, blocks_paged, width, kept, observing=False) <= room),
                         widths[-1])
            return [0] if total <= chunk else list(range(0, live_hi, chunk))

        cases = [(times, live_hi, offsets(times, live_hi))
                 for times, live_hi in ((3, 40), (3, 150), (2, 150), (1, 150), (64, 150))]
        assert len(cases[-1][2]) > 1, cases
        for times, live_hi, expected_offs in cases:
            seen_offsets.clear()
            p_cur = jnp.asarray([[20 * per, 18 * per, -1], [live_hi * per, 25 * per, 10 * per]], jnp.int32)
            out_sl, _ = jax.jit(lambda q_, p_: indexer.apply(
                vars_idx, q_, blocks_paged, None, jnp.zeros_like(p_), p_, method=run_decode))(
                    _asked(q_arr, times), _asked(p_cur, times))
            jax.block_until_ready(out_sl)
            jax.effects_barrier()
            assert collections.Counter(seen_offsets) == collections.Counter(expected_offs), (
                live_hi, seen_offsets)
    finally:
        qsa._scores = orig_scores
    _check_explicit_slots_and_cpu_packed(ref_sl, ref_ct, held_row)


def _asked(rows, times: int) -> jax.Array:
    """`rows` `[B, Q, ...]` of the queries' asked `times` over."""
    return jnp.concatenate([rows] * times, axis=1)


def _expand_chosen_ref(chosen, firsts, start, place, *, per: int, kept: int, total: int):
    """Expand reference boolean window mask `chosen` `[B, Q, total]` to `(slots, count)`."""
    rows_n, queries_n = place.shape
    ch = chosen.reshape(-1, total)
    ff = jnp.repeat(firsts, queries_n, axis=0)
    sr, pr = start.reshape(-1), place.reshape(-1)
    rows_i = jnp.arange(ch.shape[0])[:, None]
    ord_i = jnp.where(ch, jnp.cumsum(ch, axis=1, dtype=jnp.int32) - 1, kept)
    taken = jnp.zeros((ch.shape[0], kept), jnp.int32).at[rows_i, ord_i].set(ff, mode="drop")
    win_n = jnp.sum(ch, axis=1, dtype=jnp.int32)[:, None] * per
    pref = (sr + (pr - sr + 1) // per * per)[:, None]
    held_n = win_n + jnp.where(pr[:, None] >= 0, pr[:, None] + 1 - pref, 0)
    at_i = jnp.arange(kept * per + per - 1, dtype=jnp.int32)
    sl = jnp.where(at_i < win_n, taken[:, jnp.minimum(at_i // per, kept - 1)] + at_i % per,
                   jnp.where(at_i < held_n, pref + at_i - win_n, 0))
    return sl.reshape(rows_n, queries_n, -1), held_n[:, 0].reshape(rows_n, queries_n)


@COMPILES_ON_CPU
def test_chunked_live_paged_qsa_selection_emits_winning_entries_without_full_table_buffer():
    """Rows 19417, 19335, 19554-19557: chunked live-bounded paged QSA selection (`decode_slots` and
    `piece_bits`) carries `PagedEntries` page ownership and per-row live spans through ranking in both
    unobserved and `mutable=[SELECTIONS]` modes (row 19555), executes only live chunks (verified via runtime
    offset trace at short vs medium live cursor on a 512-window table, row 19556), handles recycled foreign
    pages and cross-chunk equal-score ties bit-for-bit identically to full-table ranking, shares Explicit
    `(data, seq)` sharding with `selected_bits` (row 19557), and compiles `sm103` `indexer_scores` with zero
    spills beside Rime's `packed_slot_bits`."""
    from dew import _cache
    from dew.nn import qsa
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.qsa import QSA, QSAIndexer, _scores, decode_slots
    from dew.nn.sparse_selection import top_k_keys

    rng = np.random.default_rng(19417)
    per, page_size, columns, total = 4, 6, 214, 214 * 6 // 4  # 321 windows > a pass of 128
    kept, heads, width, rows_n, queries_n = 16, 2, 16, 2, 3
    spec = QSA(heads, width, kept * per, per)
    indexer = QSAIndexer(spec, dtype=jnp.bfloat16)
    closing = np.arange(total, dtype=np.int32) * per + per - 1
    col_of, off_of = closing // page_size, (closing % page_size) // per
    order = rng.permutation(rows_n * columns + 12).astype(np.int32)
    table = order[:rows_n * columns].reshape(rows_n, columns)
    live = np.array([10, 210], np.int32)  # row 0 < kept, row 1 spans 2 chunks (chunk 2 untouched)

    keys_pool = rng.normal(size=(len(order), 2, width)).astype(np.float32)
    keys_pool[table[1, col_of[135]], off_of[135]] = keys_pool[table[1, col_of[5]], off_of[5]]
    unheld = np.arange(columns) > col_of[live - 1][:, None]
    foreign = np.concatenate([order[rows_n * columns:], table[unheld]])
    keys_pool[foreign] = 4096.0
    firsts_pool = np.full((len(order), 2), -1, np.int32)
    for r in range(rows_n):
        for g in range(live[r]):
            firsts_pool[table[r, col_of[g]], off_of[g]] = g * per
    firsts_pool[table[1, col_of[20]], off_of[20]] = 999 * per
    firsts_pool[foreign] = 777 * per

    q_arr = jnp.asarray(rng.normal(size=(rows_n, queries_n, heads, width)), jnp.bfloat16)
    place = jnp.asarray([[live[0] * per - 1, live[0] * per, -1],
                         [live[1] * per - 1, 140 * per + 2, 200 * per + 1]], jnp.int32)
    start = jnp.asarray([[0, 0, 0], [0, 4 * per, 0]], jnp.int32)
    blocks_paged = PagedEntries(jnp.asarray(keys_pool, jnp.bfloat16), jnp.asarray(table), per, page_size)
    firsts_paged = PagedEntries(jnp.asarray(firsts_pool), jnp.asarray(table), per, page_size)
    owned_dense = firsts_paged.slice_owned(0, total, jnp.asarray(live))
    vars_idx = indexer.init(jax.random.key(0), jnp.zeros((1, 1, width), jnp.bfloat16),
                            method=lambda m, x: m.pooled(m(x)[1]))

    def ref_full_table(m, q, b, f, s, p):
        from dew.nn.mla import sow_selection

        live_r = (jnp.max(p, axis=1) + 1) // per
        sc, agr = _scores(spec, q, b, m, live=live_r)
        first = f[:, None, :]
        opened = first - s[..., None]
        comp = ((p >= 0)[..., None] & (first >= 0) & (opened >= 0) & (opened % per == 0)
                & (first + per <= p[..., None] + 1))
        sow_selection(m, sc, agr, comp, kept)
        return top_k_keys(sc, comp, kept), sc, agr, comp

    def run_decode(m, q, b, f, s, p):
        return decode_slots(spec, q, b, f, s, p, m)

    # A server's steps' room (`dew._cache.WORKSPACE`) holding an observed pass of 128 windows over nine
    # queries a row: the table ranked a pass of 128 at a time, below its own width, past one tile.
    with _cache.WORKSPACE(qsa._pass_scratch(_asked(q_arr, 3), blocks_paged, 128, kept, observing=True)):
        _ranked_within_room(spec, indexer, vars_idx, q_arr, (blocks_paged, firsts_paged, owned_dense),
                            start, place, ref_full_table, run_decode, live, per=per, kept=kept, total=total)
    _check_sm103_chunked_qsa_compile()


def _ranked_within_room(spec, indexer, vars_idx, q_arr, paged, start, place, ref_full_table, run_decode, live,
                        *, per: int, kept: int, total: int) -> None:
    """`test_chunked_live_paged_qsa_selection_emits_winning_entries_without_full_table_buffer`'s runs within
    its workspace, over its keys, first slots and their owned dense form (`paged`)."""
    from collections.abc import Mapping

    from dew.nn.attention_masks import KeyBits
    from dew.nn.mla import SELECTIONS
    from dew.nn.qsa import piece_bits
    from dew.nn.sparse_selection import selected_bits

    blocks_paged, firsts_paged, owned_dense = paged
    rows_n, queries_n = place.shape

    (ref_chosen, ref_sc, ref_agr, ref_comp), ref_col = indexer.apply(
        vars_idx, q_arr, blocks_paged, owned_dense, start, place,
        method=ref_full_table, mutable=[SELECTIONS])
    ref_sl, ref_ct = _expand_chosen_ref(ref_chosen, owned_dense, start, place, per=per, kept=kept,
                                        total=total)
    # Three queries' windows are ranked in one pass, nine queries' a chunk at a time.
    for f_arg, times in itertools.product((firsts_paged, owned_dense), (1, 3)):
        got_sl, got_ct = indexer.apply(vars_idx, _asked(q_arr, times), blocks_paged, f_arg,
                                       _asked(start, times), _asked(place, times), method=run_decode)
        np.testing.assert_array_equal(np.asarray(got_ct), np.asarray(_asked(ref_ct, times)))
        np.testing.assert_array_equal(np.asarray(got_sl), np.asarray(_asked(ref_sl, times)))

    single_dense = jnp.broadcast_to(jnp.arange(total, dtype=jnp.int32) * per, (rows_n, total))
    short_place = jnp.asarray([[8 * per + 1, 5 * per, -1], [12 * per + 2, 10 * per, 3 * per]], jnp.int32)
    for p_case, s_case in ((place, start), (short_place, jnp.zeros_like(short_place))):
        r_ch, *_ = indexer.apply(vars_idx, q_arr, blocks_paged, single_dense, s_case, p_case,
                                 method=ref_full_table)
        r_sl, r_ct = _expand_chosen_ref(r_ch, single_dense, s_case, p_case, per=per, kept=kept, total=total)
        g_sl, g_ct = indexer.apply(vars_idx, q_arr, blocks_paged, None, s_case, p_case, method=run_decode)
        np.testing.assert_array_equal(np.asarray(g_ct), np.asarray(r_ct))
        np.testing.assert_array_equal(np.asarray(g_sl), np.asarray(r_sl))

    capacity = total * per
    starts_row = jnp.zeros((rows_n, capacity), jnp.int32)
    held_row = jnp.arange(capacity)[None, :] < (live * per + 2)[:, None]
    got_bits, obs_pcol = indexer.apply(
        vars_idx, q_arr, blocks_paged, firsts_paged, place, starts_row, held_row,
        method=lambda m, *a: piece_bits(spec, *a, m), mutable=[SELECTIONS])
    assert isinstance(got_bits, KeyBits) and "selection" not in obs_pcol[SELECTIONS]
    p_rec = obs_pcol[SELECTIONS]["selection_bounds"][0]
    assert isinstance(p_rec, Mapping)
    p_kept = p_rec["kept_min"]
    assert isinstance(p_kept, jax.Array) and p_kept.shape == (rows_n, queries_n)
    ref_p_chosen, *_ = indexer.apply(vars_idx, q_arr, blocks_paged, owned_dense, jnp.zeros_like(place),
                                     place, method=ref_full_table)
    key_idx = jnp.arange(capacity, dtype=jnp.int32)[None]
    groups = jnp.where(held_row, (starts_row + (key_idx - starts_row) // per * per) // per, -1)
    prefix = (jnp.maximum(place, 0) + 1) // per * per
    runs = jnp.where((place >= 0)[..., None], jnp.stack((prefix, jnp.maximum(place + 1, prefix)), -1), 0)
    ref_bits = selected_bits(ref_p_chosen, groups, runs, (jnp.ones_like(place), held_row.astype(jnp.int32)))
    np.testing.assert_array_equal(np.asarray(got_bits.words), np.asarray(ref_bits.words))
    _check_observed_live_chunks_and_explicit_slots(
        spec, indexer, vars_idx, q_arr, blocks_paged, firsts_paged, start, place,
        ref_sl, ref_ct, ref_sc, ref_agr, ref_comp, ref_col, held_row)
    _check_row_sharded_and_fp64_paged_qsa(
        spec, indexer, vars_idx, q_arr, blocks_paged, firsts_paged, start, place,
        ref_sl, ref_ct, starts_row, held_row, ref_bits)
