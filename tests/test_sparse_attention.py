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
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from model_support import attending
from reference_error import as_given, assert_as_exact, dew_path, widened

from dew.lora import LoRA
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.sparse_selection import selection_mask, top_k_selection

HEADS, RANK, NOPE, ROPE, VALUE = 4, 24, 16, 8, 12


SEEDS = {'selection': 8, 'templated selection': 8, 'packed selection': 8, 'sparse layer': 8,
         'indexer scores': 8, 'indexer scores, one query': 8, 'indexer scores over pages': 8,
         'dropped-out adapter': 16,
         'act-quantized kv_b_proj': 8, 'weight-quantized kv_b_proj': 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada)."""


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


@pytest.mark.parametrize("label", ["indexer scores", "indexer scores, one query"])
def test_a_gpus_indexer_scores_sum_each_heads_relu_as_the_written_scores_do_interpreted(label):
    """`rime.indexer_scores`, a GPU's own launch of a lightning indexer's scores (row 17199: XLA wrote a QSA
    layer's per-head agreements, 8.59 GB of fp32 at 32768 queries, only to sum them), its meaning here
    (`composites.rows.indexer_scores`; the launch on a GPU), over 100 queries or a decode step's one against
    200 keys, 3 heads of 48: on par with `sum_h relu(q_h . k) * scale` written out (Check 1)."""
    from dew._rime.composites.rows import indexer_scores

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

    from dew._rime.composites import rows as rime_rows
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
    slot_words = rime_rows.packed_slot_bits(piece_sl, piece_ct, docs)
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
