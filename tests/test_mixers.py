"""The mixer seam: one declared value naming a layer's mixer, by kind.

The backbone takes a `mixer` value from the `mixers` registry (None for
today's grouped-query causal attention), and each kind builds its own
`DecoderBlock` factory from the layer's context. A new kind needs only its
value and plugs in with no branch on the backbone, which `ScaleMixer` here
proves by being one: a member that exists only in this file, named by its
import path, yet builds, runs and refuses unknown fields through the same
paths a reference kind will. Records (`mixer={"class": ..., "fields": ...}`)
and values agree, and an unknown kind or field raises naming what was asked for.
"""

import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import TINY_DECODER, decode_logits
from reference_error import assert_as_exact, assert_rows_near, dew_path, logits_operands, with_gradients
from residual_orders import orders, permuted, residual_width
from selection_margins import MARGIN, capturing, clearing, margin

from dew.layout import coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import BlockWiring, DecoderBlock
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.memory import Gate, InContextMemory, MLPMemory
from dew.nn.mixer_base import MixerRefused
from dew.nn.mixers import MixerContext
from dew.registry import mixers

VOCAB = 37
TINY = {"vocab_size": VOCAB, **TINY_DECODER}


def tiny(**overrides):
    return CausalTransformer(**{**TINY, **overrides})


DOCUMENTS = (5, 70, 7)
"""Three packed documents' lengths, all uneven: the first shorter than a conv's history would carry,
the second across the chunked rules' 64-token chunk boundary, the third starting mid-chunk after it."""

PADDING = 3
"""Segment-0 slots after the documents, the packer's tail."""


def documents_alone(model, tokens, documents=DOCUMENTS):
    """The logits of each document of `tokens` `[1, sum(documents)]` run alone, concatenated, as a
    function of the variables."""
    starts = (0, *itertools.accumulate(documents))

    def alone(variables):
        return jnp.concatenate([model.apply(variables, tokens[:, begin:end])
                                for begin, end in itertools.pairwise(starts)], axis=1)

    return alone


def pulled(forward, variables, cotangent):
    """`forward`'s logits and the variables' gradient under `cotangent`, pulled back through the gate
    (`reference_error.with_gradients`) from one trace of `forward`: the logits held at the cotangent's
    dtype, the draws' float32 or the truth's float64 (the gate widens a draw's inputs for it), which
    holds every value they take, and the cotangent pulled back at the logits' own."""
    return with_gradients(lambda variables: forward(variables).astype(cotangent.dtype))(variables, cotangent)


def packed_row(tokens, documents=DOCUMENTS):
    """The documents' `tokens` `[1, sum(documents)]` packed in one row (positions restarting per document,
    then PADDING slots) and the row's coordinates, their segment ids given."""
    total = sum(documents)
    assert tokens.shape == (1, total)
    segments = [jnp.full((1, length), i + 1, jnp.int32) for i, length in enumerate(documents)]
    segments = jnp.concatenate([*segments, jnp.zeros((1, PADDING), jnp.int32)], axis=1)
    positions = jnp.concatenate([*(jnp.arange(length)[None] for length in documents),
                                 jnp.zeros((1, PADDING), jnp.int32)], axis=1)
    row = jnp.concatenate([tokens, jnp.zeros((1, PADDING), tokens.dtype)], axis=1)
    return row, coordinates(segments=segments, positions=positions, max_segments=len(documents) + 1)


def packed_forward(model, tokens, *, documents=DOCUMENTS):
    """The forward of the documents' `tokens` packed in one row (`packed_row`), the logits of their slots,
    whose PADDING the loss ignores."""
    row, tokens_at = packed_row(tokens, documents)

    def forward(variables):
        return model.apply(variables, row, coordinates=tokens_at)[:, :sum(documents)]

    return forward


KIND_FIELDS = {"mlp": ({"intermediate_size": 64}, {}), "llama4": ({}, {"qk_norm": False}),
               # MoBA's chunks of two tokens, a query's own and the one earlier its gate picks: the second
               # document's 70 tokens 35 chunks.
               "block_sparse_attention": ({"block": 2, "top_k": 2}, {}),
               "deepseek_v4": ({"rope_head_dim": 8}, {"kinds": {"full_attention": LayerKind(window=8)}}),
               "kimi_delta_attention": ({"linear_num_heads": 2, "linear_head_dim": 32}, {}),
               "lightning_attention": ({"block_size": 64}, {"num_heads": 8, "head_dim": 16}),
               # QSA keeps two blocks of two keys and the last one: it picks among a document's keys from
               # six on.
               "qsa_attention": ({"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 4,
                                  "indexer_compress_ratio": 2}, {}),
               "mamba2": ({"num_heads": 8, "head_dim": 32, "state_size": 32, "n_groups": 4,
                           "chunk_size": 64}, {}),
               "mamba3": ({"head_dim": 16, "state_size": 16, "chunk_size": 16}, {}),
               "gated_delta_net": ({"linear_num_key_heads": 2, "linear_num_value_heads": 4,
                                    "linear_key_head_dim": 16, "linear_value_head_dim": 16}, {}),
               "memory": ({"memory": InContextMemory(
                   network=MLPMemory(hidden=(16,)), heads=2, head_features=8, chunk=4, normalize=True,
                   learning_rate=Gate(scale=0.1), momentum=Gate(), retention=Gate(bias=-2.0))}, {}),
               # Falcon-H1's layers: Mamba-2 beside attention on one norm, each scaled in and out.
               "parallel": ({"branches": [
                   {"name": "mamba", "input_multiplier": 1.3, "output_multiplier": 0.7,
                    "mixer": {"class": "mamba2", "fields": {"num_heads": 8, "head_dim": 32, "state_size": 32,
                                                            "n_groups": 4, "chunk_size": 64}}},
                   {"name": "attention", "input_multiplier": 0.8, "output_multiplier": 0.6,
                    "mixer": {"class": "attention", "fields": {}}}]}, {})}
"""The fields a kind needs beyond its defaults to build in `tiny`: its own, then the model's. The
recurrent kinds default to their models' heads (Kimi Linear's 64 of 128, Qwen3.5's 32 of 128), whose
per-key pairwise decays alone take 134 MB a chunk in KDA's portable math."""

SEEDS = {"attention": 64, "deepseek_v4": 256, "deepseek_v4 csa": 256, "deepseek_v4 csa2": 256,
         "deepseek_v4 hca": 256, "gated_delta_net": 512, "kimi_delta_attention": 64,
         "kpool_sparse_attention": 16, "kpool_sparse_attention notail": 16, "lightning_attention": 16,
         "llama4": 128, "mamba": 32, "mamba2": 256, "mamba3": 512, "memory": 256,
         "mla": 16,
         "block_sparse_attention": 256, "block_sparse_attention nsa": 256, "mlp": 16, "parallel": 64,
         "qsa_attention": 128, "short_conv": 16}
"""Each kind's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` per kind (on armada): the
fewest for which documents run alone compared with themselves resolve PARITY in every logit and parameter
gradient, or for a kind so stated, paired with the packed row (ledger 2889). Mamba2's 8 heads of 32 over a
state of 32 in 64-token chunks (`KIND_FIELDS`) take 256 at 0.04 s a seed, where its defaults (128 heads of
64 over 128) took 256 at 30 minutes a run. Kimi delta attention's heads are 32 wide (`KIND_FIELDS`): at 16
the reference compared with itself did not resolve within 2048 seeds, one seed carrying up to 68% of a
leaf's summed error, near-collinear keys' erases in fp32; at 32 it carries at most 5%. 16 is no path of
its own: the portable math this site runs has no width-specific code, and the port pads every key width
below 64 to 64 (`recurrence_chunk._blocked_rule`), which tests/test_fla_gdn.py's any-width site holds at
32. The packed row no longer runs a 16-wide Kimi layer or Mamba2's defaults (128 heads of 64 over a state
of 128 in 256-token chunks, where these documents sit in one chunk); the scan's packed resets within a
chunk stay held by tests/test_mamba2.py at its own geometries. Lightning
attention runs 8 heads of 16 in 64-token chunks (`KIND_FIELDS`): at the model's 4 heads, of 8, 16 or 32
channels, the reference compared with itself did not resolve within 512 seeds (2048 at 8); at 8 heads
of 16 it resolves at 16. Kimi delta attention's 64 are sized paired (`seeds_for` with
the packed row as its Dew arm, on armada, ledger 2828): compared with themselves its documents alone take
512. Mamba-3's 512 are sized paired too: compared with themselves its documents alone do not resolve its B
and C biases' and norms' gradients within 512."""


SHARDED = {"deepseek_v4", "gated_delta_net", "kimi_delta_attention", "kpool_sparse_attention", "mamba",
           "mamba2", "mamba3", "memory"}
"""The kinds whose packed rows' draws run as armada's map tasks (`check1_shards`), each a test of its own."""


@pytest.mark.parametrize("kind", sorted(set(mixers.paths) - SHARDED))
def test_a_packed_row_computes_what_its_documents_compute_alone(kind):
    """`assert_packs_as_alone` over every mixer in the registry but the sharded ones (`SHARDED`)."""
    assert_packs_as_alone(kind)


@pytest.mark.check1_shards(seeds=64, per_task=8)
def test_a_packed_row_of_kimi_delta_attention_computes_what_its_documents_compute_alone():
    """`assert_packs_as_alone` over Kimi delta attention, whose 64 seeds took 60 s of 120 cold on
    armada's CI CPU: CI draws them in map tasks of 8 (ledger 3901)."""
    assert_packs_as_alone("kimi_delta_attention")


@pytest.mark.check1_shards(seeds=32, per_task=8)
def test_a_packed_row_of_mamba_computes_what_its_documents_compute_alone():
    """`assert_packs_as_alone` over Mamba, whose 32 seeds took 133 s in train 1005's CI (main f4ee27d20):
    CI draws them in map tasks of 8 (row 7475)."""
    assert_packs_as_alone("mamba")


@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_a_packed_row_of_mamba3_computes_what_its_documents_compute_alone():
    """`assert_packs_as_alone` over Mamba-3, whose 512 seeds took 141 s alone uncached on armada's CI CPU
    and 180 s in train 1142's CI: CI draws them in map tasks of 128 (row 10820)."""
    assert_packs_as_alone("mamba3")


@pytest.mark.check1_shards(seeds=256, per_task=64)
def test_a_packed_row_of_in_context_memory_computes_what_its_documents_compute_alone():
    """`assert_packs_as_alone` over the in-context memory, whose 256 seeds, each its packed row and every
    document alone through a looped stack, took 102 s of 131 cold on armada's CI CPU: CI draws them in map
    tasks of 64 (ledger 3773)."""
    assert_packs_as_alone("memory")


def assert_packs_as_alone(kind):
    """A mixer `kind` of the registry: a row packing documents (segment ids, positions restarting),
    one across a chunk of the chunked rules, gives each document's logits and the parameters' gradients
    its documents give run one at a time, within the float64 gate, so no layer carries a conv history,
    a recurrent state or attention across a document boundary, nor between the documents and the
    segment-0 padding after them. Each draw has fresh tokens, parameters and cotangents, with the
    residual channels consistently permuted (`residual_orders`). Both fp32 runs use IEEE products;
    the float64 truth runs each document alone under the same order."""
    fields, overrides = KIND_FIELDS.get(kind, ({}, {}))
    documents = DOCUMENTS
    total = sum(documents)
    model = tiny(mixer=mixers.build(kind, **fields), max_seq_len=max(128, total + PADDING), **overrides)
    assert_packed_as_alone(model, f"packed {kind}", SEEDS[kind])


COMPRESSED = {"hca": {"compressor": "hca", "compress_rate": 4},
              "csa": {"compressor": "csa", "compress_rate": 4, "index_topk": 2, "index_n_heads": 2,
                      "index_head_dim": 16},
              "csa2": {"compressor": "csa2", "compress_rate": 4, "index_topk": 2, "index_n_heads": 2,
                       "index_head_dim": 16}}
"""DeepSeek V4's compressed windows, a layer of each compressor at a rate of 4, so the documents' windows
straddle each other's boundaries packed: the first's one window and its partial second, the second's
seventeen, the third's one."""


CHECK1_SHARDS = {
    "test_a_packed_row_pools_each_documents_compressed_windows_as_it_alone_does[csa]": {"seeds": 256,
                                                                                         "per_task": 64},
    "test_a_packed_row_pools_each_documents_compressed_windows_as_it_alone_does[csa2]": {"seeds": 256,
                                                                                          "per_task": 64},
    "test_a_packed_row_pools_each_documents_compressed_windows_as_it_alone_does[hca]": {"seeds": 256,
                                                                                         "per_task": 64},
}
"""Each compressor's packed row a check-1 site of its own whose seeds run as map tasks (`check1_shards`), by
node id, a literal the CI plan reads as it reads a mark's (tools/armada/ci.py): one mark over the test's three
had each task draw every compressor, 98 to 117 s a task (armada, run IG-TIMING2)."""


def compressors() -> list:
    """`COMPRESSED`'s compressors as parameters, each marked from `CHECK1_SHARDS` by its node id."""
    test = "test_a_packed_row_pools_each_documents_compressed_windows_as_it_alone_does"
    return [pytest.param(name, id=name, marks=pytest.mark.check1_shards(**CHECK1_SHARDS[f"{test}[{name}]"]))
            for name in sorted(COMPRESSED)]


@pytest.mark.parametrize("compressor", compressors())
def test_a_packed_row_pools_each_documents_compressed_windows_as_it_alone_does(compressor):
    """DeepSeek V4's compressed windows over a packed row (`document_windows`, ledger 2679): each
    document's windows pool its own real tokens from its first, rotate at its own places and are read by
    its own queries alone, an indexer selecting among them alone, so a row packing documents gives each
    document's logits and the parameters' gradients its documents give run one at a time, from float64
    (check 1), as `test_a_packed_row_computes_what_its_documents_compute_alone` holds every mixer. Its 256
    seeds took 91 s alone cold, 60 s of it the draws' arms and truth computing, on armada's CI CPU and 147 s
    in train 1020's CI: CI draws them in map tasks of 64 (row 7851)."""
    fields, overrides = KIND_FIELDS["deepseek_v4"]
    total = sum(DOCUMENTS)
    model = tiny(mixer=mixers.build("deepseek_v4", **fields, **COMPRESSED[compressor]),
                 max_seq_len=max(128, total + PADDING), **overrides)
    assert_packed_as_alone(model, f"packed deepseek_v4 {compressor}", SEEDS[f"deepseek_v4 {compressor}"])


def test_a_packed_row_of_nsa_attention_computes_what_its_documents_compute_alone():
    """NSA's block-selected attention (`selection="nsa"`): each document's compressed keys (two every
    stride of two, through φ), the blocks of four their weights select and its window of four, each from its
    own first token, so a row packing documents gives each document's logits and the parameters' gradients
    its documents give run one at a time (check 1), as `assert_packs_as_alone` holds every mixer."""
    total = sum(DOCUMENTS)
    model = tiny(mixer=mixers.build("block_sparse_attention", selection="nsa", block=4, top_k=2, nsa_stride=2,
                                    nsa_length=4, nsa_window=4), max_seq_len=max(128, total + PADDING))
    assert_packed_as_alone(model, "packed block_sparse_attention nsa", SEEDS["block_sparse_attention nsa"])


def _nsa(**fields):
    """NSA's block-selected attention at `fields` over its defaults (`selection="nsa"`)."""
    return mixers.build("block_sparse_attention", selection="nsa", **fields)


def _stepped(model, variables, ids, **call):
    """`model`'s logits of `ids` and every parameter's gradient of their sum against a fixed cotangent."""
    cotangent = jnp.asarray(np.random.default_rng(0x1958).normal(size=(*ids.shape, VOCAB)), jnp.float32)

    def loss(params):
        logits = model.apply({**variables, "params": params}, ids, **call)
        return jnp.sum(logits * cotangent), logits

    (_, logits), grads = jax.jit(jax.value_and_grad(loss, has_aux=True))(variables["params"])
    return np.asarray(logits), grads


def _finite(grads) -> None:
    for leaf in jax.tree.leaves(grads):
        assert np.all(np.isfinite(np.asarray(leaf))), leaf


def test_nsa_attention_at_its_defaults_runs_calls_shorter_than_its_blocks_and_strides():
    """NSA at its public defaults (blocks of 512, compressed keys every 16): a decoder initialized on 8 tokens
    (fewer than a stride, no compressed key or block at all) runs its 128-token call (no complete block)
    over the same parameters, each of its first 8 tokens' logits the 8-token call's, and both calls' gradients
    finite (row 21958: an empty block table crashed the geometry)."""
    from flax import linen as nn

    model = tiny(mixer=_nsa(), dtype="float32", max_seq_len=128)
    ids = jnp.asarray(np.random.default_rng(21958).integers(0, VOCAB, (1, 128)), jnp.int32)
    variables = nn.unbox(model.init(jax.random.key(0), ids[:, :8]))
    short, short_grads = _stepped(model, variables, ids[:, :8])
    long, long_grads = _stepped(model, variables, ids)
    assert_rows_near(long[0, :8], short[0], "nsa's first tokens at its defaults", scaled=1e-5)
    _finite((short_grads, long_grads))


def test_nsa_attention_reads_a_documents_real_keys_across_a_hole_as_the_document_alone():
    """A document with a hole in it (`segments` and `valid` `[1, 1, 0, 1, 1, 1, 1, 1]`): NSA's window of four
    keys reads each query's four real keys up to it, across the hole, so each real token's logits are the
    document's run alone (row 21959: the window started at a slot its rank counted, dropping a real key)."""
    from flax import linen as nn

    from dew.layout import coordinates

    model = tiny(mixer=_nsa(block=2, top_k=1, nsa_stride=1, nsa_length=2, nsa_window=4), dtype="float32")
    real = np.array([[1, 1, 0, 1, 1, 1, 1, 1]], bool)
    ids = jnp.asarray(np.random.default_rng(21959).integers(1, VOCAB, (1, 8)), jnp.int32)
    alone = ids[:, real[0]]
    variables = nn.unbox(model.init(jax.random.key(0), alone))
    holed = coordinates(segments=jnp.asarray(real, jnp.int32), valid=jnp.asarray(real))
    found = np.asarray(model.apply(variables, ids, coordinates=holed))[0, real[0]]
    assert_rows_near(found, np.asarray(model.apply(variables, alone))[0], "nsa across a hole", scaled=1e-5)


@pytest.mark.parametrize("fields", [{"exclusive_self_attention": True}, {}], ids=["exclusive", "loop"])
def test_nsa_attention_trains_in_a_differential_loop_and_with_exclusive_self_attention(fields):
    """NSA whose each branch leaves its token's own value out (`exclusive_self_attention`, row 21961), and NSA
    in a loop whose second pass differences its heads against its reference's (`differential_attention`,
    row 21960: its gate sized by the paired heads, twice the first pass's): each initializes and trains, its
    logits and every gradient finite, its gates' gradient not zero."""
    from flax import linen as nn

    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads

    loop = {} if fields else {"loop": Loop(2, step_norm=False, rule=ResidualReads(
        1, TimeReads(3), differential_attention=True))}
    model = tiny(mixer=_nsa(block=2, top_k=1, nsa_stride=1, nsa_length=2, nsa_window=4, **fields),
                 dtype="float32", **loop)
    ids = jnp.asarray(np.random.default_rng(21960).integers(0, VOCAB, (2, 12)), jnp.int32)
    variables = nn.unbox(model.init(jax.random.key(0), ids))
    logits, grads = _stepped(model, variables, ids)
    assert np.all(np.isfinite(logits))
    _finite(grads)
    gates = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(grads) if "nsa_gate" in str(path)]
    assert gates and all(np.any(np.asarray(leaf)) for leaf in gates), gates


@pytest.mark.mesh(devices=2)
def test_nsa_attention_split_over_its_heads_computes_as_on_one_device():
    """NSA's block-selected attention on a mesh whose tensor axis splits its heads (`MeshSpec(tensor=2)`):
    each group's two key and value heads, its selected branch's and its window's, lie side by side
    (`BlockSparseSelfAttention._nsa`), so a split by whole groups holds each pair on one shard and the
    loss and every parameter's gradient are the call's on one device."""
    from flax import linen as nn

    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout, MeshSpec

    model = tiny(mixer=mixers.build("block_sparse_attention", selection="nsa", block=4, top_k=2, nsa_stride=2,
                                    nsa_length=4, nsa_window=4), dtype="float32", max_seq_len=32)
    rng = np.random.default_rng(0x17b)
    ids = jnp.asarray(rng.integers(0, VOCAB, (2, 32)), jnp.int32)
    cotangent = jnp.asarray(rng.normal(size=(2, 32, VOCAB)), jnp.float32)
    abstract = jax.eval_shape(model.init, jax.random.key(0), ids)
    variables = nn.unbox(model.init(jax.random.key(0), ids))

    def step(variables):
        def loss(params):
            return jnp.sum(model.apply({**variables, "params": params}, ids) * cotangent)
        return jax.value_and_grad(loss)(variables["params"])

    whole = jax.jit(step)(variables)
    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    axes, layout = boxed_axes(abstract), Layout(min_shard=1)
    with boxed(axes):
        placed = layout.shardings(mesh, nn.unbox(abstract))
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(axes):
        split = jax.jit(step)(jax.device_put(variables, placed))
    for ours, theirs in zip(jax.tree.leaves(split), jax.tree.leaves(whole), strict=True):
        ours, theirs = np.asarray(ours).reshape(1, -1), np.asarray(theirs).reshape(1, -1)
        assert_rows_near(ours, theirs, "nsa attention split over its heads", scaled=2e-5)


@pytest.mark.check1_shards(seeds=16, per_task=8)
def test_a_packed_row_of_kpool_attention_without_tails_computes_what_its_documents_compute_alone():
    """The k-pool layer selecting whole pools alone (`index_kpool_always_select_tail=False`): a document's
    first queries, before its first pool completes, select nothing and read every key of their own
    document alike, as the document alone reads its row's, so a row packing documents gives each
    document's logits and the parameters' gradients its documents give run one at a time (check 1);
    those queries read the whole packed row's keys alike, other documents' and the padding's among them
    (the spec pass's review of T2). Its 16 seeds drawn in map tasks of 8, as the layer with tails draws
    them (123 s whole in train 1158's CI, row 10961)."""
    total = sum(DOCUMENTS)
    model = tiny(mixer=mixers.build("kpool_sparse_attention", index_kpool_always_select_tail=False),
                 max_seq_len=max(128, total + PADDING))
    assert_packed_as_alone(model, "packed kpool_sparse_attention without tails",
                           SEEDS["kpool_sparse_attention notail"])


def assert_packed_as_alone(model, what: str, seeds: int):
    """Check 1 of `model`'s packed row of `DOCUMENTS` against each document run alone, logits and
    parameter gradients, each draw fresh tokens, parameters and cotangents with the residual channels
    consistently permuted (`residual_orders`), the float64 truth each document alone. A model that selects
    draws inputs its packed row's selections clear by MARGIN (`selection_margins.clearing`), so its
    float32 and float64 runs select alike; one whose packed row sows no selection, its capture's tree
    empty by its shapes alone, draws every seed's own inputs, as clearing would."""
    documents = DOCUMENTS
    total = sum(documents)
    initialize = jax.jit(model.init)
    shapes = jax.eval_shape(initialize, jax.random.key(4), jax.ShapeDtypeStruct((1, total), jnp.int32))
    width = residual_width(shapes)

    def drawn(seed):
        tokens = jax.random.randint(jax.random.key(3 + 3 * seed), (1, total), 0, VOCAB)
        variables = initialize(jax.random.key(4 + 3 * seed), tokens)
        cotangent = jax.random.normal(jax.random.key(5 + 3 * seed), (1, total, VOCAB))
        order = orders(width, 2, seed)[1]
        return permuted(variables, order), tokens, cotangent

    @jax.jit
    def captured(variables, tokens):
        row, tokens_at = packed_row(tokens, documents)
        return capturing(model, variables, row, coordinates=tokens_at)[1]

    def clears(inputs) -> bool:
        held = captured(*inputs[:2])
        return not jax.tree.leaves(held) or margin({}, held, what) >= MARGIN

    def evaluated(model, variables, tokens, cotangent, *, packed):
        forward = (packed_forward(model, tokens, documents=documents) if packed
                   else documents_alone(model, tokens, documents))
        with jax.default_matmul_precision("highest"):
            logits, grads = pulled(forward, variables, cotangent)
        return {"logits": logits, "grads": grads}

    dew = jax.jit(functools.partial(evaluated, model, packed=True))
    # Each document alone through the same model: an invariance claim, one of Dew's own paths.
    reference = dew_path(jax.jit(functools.partial(evaluated, model, packed=False)))
    truth = jax.jit(functools.partial(evaluated, model.clone(dtype=jnp.float64), packed=False))
    selects = jax.tree.leaves(jax.eval_shape(captured, shapes, jax.ShapeDtypeStruct((1, total), jnp.int32)))
    assert_as_exact(dew, reference, clearing(drawn, clears) if selects else drawn, what, seeds=seeds,
                    truth_fn=truth)


def embedded(module, tokens):
    """The scaled token embeddings the model's first layer reads, which `input_embeddings` replace."""
    return module.scaled_embeddings(module.token_embeddings(tokens))


@pytest.mark.parametrize("kind", sorted(mixers.paths))
def test_no_token_reaches_another_document(kind):
    """Every mixer in the registry, on every backend: in a packed row (DOCUMENTS' first two, then
    segment-0 padding), changing the first document's tokens and the padding's leaves the second's
    logits, the parameters' gradients of a loss on them alone and its gradient at the second's
    embedded tokens bitwise as they were. The same program on the same shapes, so any difference is
    information crossing a document boundary. The delta rule's port runs each document as a sequence
    of its own, so it holds bitwise too.

    The loss is differentiated at the embedded tokens, not through the lookup: the table's gradient
    adds each position's by a scatter, which a GPU's deterministic XLA (`--xla_gpu_deterministic_ops`)
    sums in an order every id in the row decides, so new ids in the first document reorder the
    second's sums though nothing crosses."""
    fields, overrides = KIND_FIELDS.get(kind, ({}, {}))
    model = tiny(mixer=mixers.build(kind, **fields), max_seq_len=128, **overrides)
    first, second = DOCUMENTS[:2]
    total = first + second + PADDING
    segments = jnp.asarray([[1] * first + [2] * second + [0] * PADDING], jnp.int32)
    positions = jnp.asarray([[*range(first), *range(second)] + [0] * PADDING], jnp.int32)
    tokens = jax.random.randint(jax.random.key(3), (1, total), 0, VOCAB)
    changed = tokens.at[:, :first].set((tokens[:, :first] + 7) % VOCAB)
    changed = changed.at[:, first + second:].set((changed[:, first + second:] + 5) % VOCAB)
    variables = jax.jit(model.init)(jax.random.key(4), tokens)
    weight = jax.random.normal(jax.random.key(5), (1, total, VOCAB))
    weight = weight.at[:, :first].set(0).at[:, first + second:].set(0)
    tokens_at = coordinates(segments=segments, positions=positions, max_segments=3)

    @jax.jit
    def second_document(variables, row):
        """One program over both rows, the row its argument: the second document's logits, the parameters'
        gradients and the gradient at its embedded tokens."""
        def loss(variables, inputs):
            logits = model.apply(variables, row, input_embeddings=inputs, coordinates=tokens_at)
            return jnp.sum(logits * weight), logits[:, first:first + second]

        inputs = model.apply(variables, row, method=embedded)
        (_, logits), (grads, at_inputs) = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(
            variables, inputs)
        return logits, grads, at_inputs[:, first:first + second]

    moved = second_document(variables, changed)
    for (path, mine), theirs in zip(jax.tree_util.tree_leaves_with_path(moved),
                                    jax.tree.leaves(second_document(variables, tokens)), strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs),
                                      err_msg=jax.tree_util.keystr(path))


POLICY_VALUES = {"force_fp32_for_softmax": False, "attn_logit_softcap": 30.0, "attention_sinks": True,
                 "value_scale": 0.5, "key_multiplier": 0.5, "o_proj_bias": True,
                 "attention_dropout_rate": 0.1, "wide_logits": True}
"""A value each attention policy (`MixerContext.policies`) asks with."""

KIND_CONTEXT = {"llama4": {"qk_norm": False}, "deepseek_v4": {"sliding_window": 8}}
"""Layer fields a kind needs to build at all, beyond the test's context."""

ATTENDS_NOTHING = {"mlp", "gated_delta_net", "kimi_delta_attention", "lightning_attention", "mamba", "mamba2",
                  "mamba3", "memory", "short_conv"}
"""The registry's kinds that mix tokens without attention, whose layers' attention policies are not theirs."""


POLICY_DTYPES = {"force_fp32_for_softmax": jnp.bfloat16, "wide_logits": jnp.bfloat16}
"""The policies whose arithmetic shows in narrow inputs alone: a softmax, or logits, formed in bfloat16."""


POLICIES = sorted(POLICY_VALUES)
"""The policies in turn: each attending kind asked the two after its place, so each is asked of two kinds."""


@pytest.mark.parametrize("kind, policy", [
    (kind, POLICIES[(at + step) % len(POLICIES)])
    for at, kind in enumerate(sorted(set(mixers.paths) - ATTENDS_NOTHING)) for step in (0, 1)],
    ids=lambda value: value)
def test_every_attention_mixer_computes_or_refuses_each_policy_it_is_asked(kind, policy):
    """A layer asking an attention policy builds a mixer that computes it, or refuses it by name
    (`MixerRefused`); no attention-family kind computes without it (row 4425). A block of the mixer asked
    gives another output than the block not asked over the same weights where both hold them, a bias or a
    sink the policy adds set off zero, trained where the policy reads training (attention dropout) and in
    bfloat16 where it changes a narrow input's arithmetic (`POLICY_DTYPES`), and its gradient is finite,
    reaching every weight the policy adds. A parallel layer computes it in its branch that attends. Wide
    logits show in the program alone, as no CPU output shows them: its attention's logits multiplied from a
    query and keys widened to fp32 or wider over bfloat16 inputs, the block not asked's from 16-bit ones
    (`logits_operands`)."""
    dtype = POLICY_DTYPES.get(policy, jnp.float32)
    # The test decoder's geometry (`TINY`), which each kind's fields are sized for (`KIND_FIELDS`).
    context = MixerContext(emb_features=32, num_heads=4, num_kv_heads=2, head_dim=8, max_seq_len=32,
                           dtype=dtype, **KIND_CONTEXT.get(kind, {}))
    asked = dataclasses.replace(context, **{policy: POLICY_VALUES[policy]})
    assert asked.policies()[policy] and not context.policies()[policy]
    value = mixers.build(kind, **KIND_FIELDS.get(kind, ({}, {}))[0])
    plain = value.build(context)
    try:
        taken = value.build(asked)
    except MixerRefused as refused:
        assert policy in refused.names
        return
    plain_block, asked_block = (DecoderBlock(mixer=factory, feedforward=None, emb_features=32,
                                             wiring=BlockWiring(), dtype=dtype) for factory in (plain, taken))
    x = jax.random.normal(jax.random.key(1), (2, 8, 32), dtype)
    weights = plain_block.init(jax.random.key(0), x)
    drawn = asked_block.init(jax.random.key(0), x)
    shared = dict(jax.tree_util.tree_leaves_with_path(weights))
    added = [path for path, _ in jax.tree_util.tree_leaves_with_path(drawn) if path not in shared]
    variables = jax.tree_util.tree_map_with_path(
        lambda path, leaf: shared[path] if path in shared else leaf + jnp.asarray(0.5, leaf.dtype), drawn)
    train = policy == "attention_dropout_rate"
    rngs = {"dropout": jax.random.key(2)}

    def output(block, variables):
        return block.apply(variables, x, train=train, rngs=rngs)

    if policy == "wide_logits":
        # Six tokens, so the values' product contracts six keys, not the heads' 8-wide axis the logits' does
        # (the projections contract the 32 features).
        tokens = jax.random.normal(jax.random.key(1), (2, 6, 32), dtype)

        def logits(block, held):
            return logits_operands(lambda held: block.apply(held, tokens), held, width=context.head_dim)

        wide, narrow = logits(asked_block, variables), logits(plain_block, weights)
        assert wide and all(jnp.finfo(found).bits >= 32 for found in wide)
        assert narrow and all(jnp.finfo(found).bits == 16 for found in narrow)
    else:
        assert not np.array_equal(np.asarray(output(asked_block, variables), np.float32),
                                  np.asarray(output(plain_block, weights), np.float32))
    gradient = jax.grad(lambda held: jnp.sum(jnp.square(output(asked_block, held).astype(jnp.float32))))(
        variables)
    leaves = dict(jax.tree_util.tree_leaves_with_path(gradient))
    assert all(np.isfinite(np.asarray(leaf, np.float32)).all() for leaf in leaves.values())
    assert all(np.any(np.asarray(leaves[path], np.float32)) for path in added)


RECURRENT = ("gated_delta_net", "kimi_delta_attention", "lightning_attention", "mamba", "mamba2", "mamba3",
             "memory")
"""The registered recurrent kinds, each beside attention in a hybrid."""


@pytest.mark.parametrize(("stack", "kind", "residual_in_fp32"), [
    *(("decoder", kind, wide) for kind in sorted(set(mixers.paths) - {"mlp"}) for wide in (True, False)),
    *(("hybrid", kind, False) for kind in RECURRENT)])
def test_a_decoder_of_no_compute_dtype_over_bfloat16_weights_decodes(stack, kind, residual_in_fp32):
    """A decoder computing in no dtype of its own over bfloat16 weights decodes, every holder's cache keeping
    what its forward writes: of each kind that keeps a decode cache, its stream summing in fp32 or not, each
    norm reads an fp32 stream in its weight's dtype (`RMSNorm.weight_dtype_reads`, mamba_ssm's Block) and
    Mamba-2's projection its scan in its projections' dtype (transformers' Mamba2Mixer), where the attention
    kinds' keys and a short conv's history came in fp32 to a bfloat16 cache and were refused by the leaf's
    name (row 6215; Falcon-H1's parallel mixer among them); and a hybrid of a recurrent kind beside full
    attention keeps its stream in the weights' dtype, each recurrent layer's scan read back in its
    projections' dtype where its reference casts it, where a gated delta net's, Kimi's or lightning's fp32
    scan widened the stream and the attention's keys were refused (row 6935)."""
    fields, overrides = KIND_FIELDS.get(kind, ({}, {}))
    if stack == "hybrid":
        model = tiny(max_seq_len=32, num_layers=2, layer_types=("recurrent", "full_attention"),
                     kinds={"recurrent": {"mixer": {"class": kind, "fields": fields}}},
                     **{key: value for key, value in overrides.items() if key != "num_layers"})
    else:
        model = tiny(mixer=mixers.build(kind, **fields), max_seq_len=32, residual_in_fp32=residual_in_fp32,
                     **overrides)
    tokens = jnp.asarray(np.random.default_rng(6215).integers(0, VOCAB, (2, 8)), jnp.int32)
    variables = jax.tree.map(
        lambda leaf: leaf.astype(jnp.bfloat16) if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf,
        jax.jit(model.init)(jax.random.key(0), tokens))
    logits = decode_logits(model, variables, tokens[:, :5], tokens[:, 5:])
    assert logits.shape == (2, 4, VOCAB) and bool(jnp.all(jnp.isfinite(logits)))


@pytest.mark.check1_shards(seeds=256, per_task=64)
def test_a_packed_row_of_deepseek_v4_computes_what_its_documents_compute_alone():
    """`assert_packs_as_alone` over DeepSeek V4's attention, its 256 seeds drawn in map tasks of 64
    (row 14100)."""
    assert_packs_as_alone("deepseek_v4")


@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_a_packed_row_of_gated_delta_net_computes_what_its_documents_compute_alone():
    """`assert_packs_as_alone` over the gated delta net, its 512 seeds drawn in map tasks of 128
    (ledger 4039)."""
    assert_packs_as_alone("gated_delta_net")


@pytest.mark.parametrize("placement", ["alibi", "learned"])
def test_attention_named_without_a_placement_places_tokens_as_its_decoders_position_embedding(placement):
    """A decoder naming attention without a placement of its own (`AttentionMixer()`), as its mixer or a
    layer kind's, computes what the decoder naming none computes: ALiBi's bias on unrotated heads, or a
    learned table and no rotation, as its `position_embedding` places its tokens
    (`AttentionMixer.positions`), where the kind's own two False defaults rotated the heads and dropped the
    bias (the Pass-1 audit's positional override)."""
    from dew.nn.mixers import AttentionMixer

    implicit = tiny(position_embedding=placement)
    tokens = jax.random.randint(jax.random.key(1), (2, 12), 1, VOCAB)
    variables = implicit.init(jax.random.key(0), tokens)
    want = np.asarray(implicit.apply(variables, tokens))
    kinds = {"full_attention": LayerKind(mixer=AttentionMixer())}
    for named in (tiny(position_embedding=placement, mixer=AttentionMixer()),
                  tiny(position_embedding=placement, kinds=kinds)):
        np.testing.assert_array_equal(np.asarray(named.apply(variables, tokens)), want)


@pytest.mark.parametrize(("stated", "placed"), [({}, (True, True)), ({"alibi": False}, (True, False))],
                         ids=["following its decoder", "stating no ALiBi"])
def test_a_point_overriding_a_decoders_placement_places_the_attention_kinds_following_it(stated, placed):
    """A run whose attention kind is a bare record and whose point overrides its decoder's placement
    (`RunConfig.override`, a sweep's) places that kind as the point says where it follows its decoder, and as
    it states where it states its own (ALiBi off): the run's record states a following kind's positions as
    following (None), not the placement the default resolved them to (row 21902)."""
    from dew.config.lm import LMRunConfig
    from dew.nn.mixers import AttentionMixer
    from dew.registry import ModelConfig

    mixer = {"class": "attention", "fields": stated}
    config = LMRunConfig(model=ModelConfig(functools.partial(CausalTransformer, **TINY, mixer=mixer)))
    built = config.override({"model.position_embedding": "alibi"}).model.build()
    assert isinstance(built.mixer, AttentionMixer), built.mixer
    assert built.mixer.positions(built.position_embedding) == placed
