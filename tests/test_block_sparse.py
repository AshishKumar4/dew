"""Block-selected attention (`dew.nn.block_sparse`): each selection against its definition written out in
numpy, the runs a selection gives against the keys it reads, and the attention over a selection on par with
the reference over its dense mask (check 1)."""


import jax
import jax.numpy as jnp
import numpy as np
from attention_oracle import qkv
from model_support import compiled_init
from reference_error import assert_as_exact, with_gradients
from test_mixers import VOCAB, tiny

from dew.layout import coordinates
from dew.nn import block_sparse, sparse_selection
from dew.nn.attention import scaled_dot_product_attention
from dew.registry import mixers

SEEDS = 8
"""The draws each check-1 site here takes (`reference_error.seeds_for`, sized: 8 each)."""

def _selected_mask(selected: np.ndarray, block: int, keys: int, *, own: bool) -> np.ndarray:
    """`[B, Q, K]`: each query's selected blocks' keys up to its own, and its own block's, written out."""
    rows, queries, _ = selected.shape
    mask = np.zeros((rows, queries, keys), bool)
    for row in range(rows):
        for query in range(queries):
            chosen = {int(b) for b in selected[row, query] if b >= 0}
            if own:
                chosen.add(query // block)
            for b in chosen:
                mask[row, query, b * block:min((b + 1) * block, keys, query + 1)] = True
    return mask


def _own_runs(rows: int, queries: int, block: int) -> jax.Array:
    """`[B, Q, 2]`: each query's own block of `block` along its row, up to it."""
    index = jnp.arange(queries, dtype=jnp.int32)
    return jnp.broadcast_to(jnp.stack([index // block * block, index + 1], axis=-1), (rows, queries, 2))


def _drawn(rows: int, queries: int, heads: int, groups: int, width: int):
    """A seed's bf16 queries `[B, Q, H, D]`, keys and values of `groups` heads, and output cotangents."""
    def draw(seed):
        query, key, value = qkv((rows, queries, heads, width), jnp.bfloat16, seed=seed,
                                kv_shape=(rows, queries, groups, width))
        dout = jax.random.normal(jax.random.PRNGKey(seed + 1000), (rows, queries, heads, width), jnp.bfloat16)
        return query, key, value, dout

    return draw


def test_attention_over_a_groups_selection_holds_check_1_against_its_dense_mask():
    """`selected_attention` over a selection a GQA group (two key heads, four query heads each, its groups
    taken into the call's batch): the output and every gradient on par with the reference attention over
    the selection's dense mask (check 1)."""
    rows, queries, heads, groups, width, block = 1, 128, 8, 2, 32, 16
    rng = np.random.default_rng(1)
    selected = jnp.asarray(rng.integers(-1, queries // block, size=(rows, groups, queries, 3)), jnp.int32)
    mask = np.stack([_selected_mask(np.asarray(selected[:, group]), block, queries, own=True)
                     for group in range(groups)], axis=1)
    dense = jnp.asarray(np.repeat(mask, heads // groups, axis=1))

    draw = _drawn(rows, queries, heads, groups, width)

    def ours(query, key, value):
        return sparse_selection.selected_attention(query, key, value, selected,
                                                   sparse_selection.block_runs(queries, block),
                                                   own=_own_runs(rows, queries, block))

    def reference(query, key, value):
        return scaled_dot_product_attention(query, key, value, mask=dense, implementation="xla")

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(reference)), draw,
                    "block-selected attention over its groups' selections", seeds=SEEDS)


def test_nsa_attention_holds_check_1_against_its_branches_written_out():
    """NSA's attention (`nsa_attention`): the compressed branch (each compressed key `length` keys every
    `stride`, read once a query reaches its last), the selected blocks its weights pick (through the
    template's indexed form) and the sliding window over its own keys and values, gated, on par with the
    branches written out over dense masks (check 1), the output and every gradient."""
    rows, queries, heads, groups, width, stride, length, block, window = 1, 128, 4, 2, 32, 8, 16, 16, 32
    compressed = (queries - length) // stride + 1

    draw = _drawn(rows, queries, heads, groups, width)

    streams = jax.random.split(jax.random.PRNGKey(7), 5)
    compressed_key, compressed_value = (jax.random.normal(stream, (rows, compressed, groups, width),
                                                          jnp.bfloat16) for stream in streams[:2])
    window_key, window_value = (jax.random.normal(stream, (rows, queries, groups, width), jnp.bfloat16)
                                for stream in streams[3:])
    gates = jax.nn.sigmoid(jax.random.normal(streams[2], (rows, queries, heads, 3)))
    settings = {"stride": stride, "length": length, "block": block, "top_k": 2, "window": window}

    def ours(query, key, value):
        return block_sparse.nsa_attention(query, key, value, compressed_key, compressed_value, gates,
                                          window_key=window_key, window_value=window_value, **settings)

    def compressed_weights(query, dtype):
        # The compressed branch's weights over the compressed keys each query reaches, in `dtype`.
        reach = jnp.arange(compressed)[None, :] * stride + length <= jnp.arange(queries)[:, None] + 1
        grouped = query.reshape(rows, queries, groups, heads // groups, width).astype(dtype)
        logits = jnp.einsum("bqghd,bcgd->bghqc", grouped, compressed_key.astype(dtype)) * width ** -0.5
        return jnp.where(reach, jax.nn.softmax(jnp.where(reach, logits, -jnp.inf), axis=-1), 0.0)

    def reference(query, key, value):
        per = heads // groups
        # The branches in the operands' widest type, the selection from the run's fp32 weights (discrete,
        # detached: the truth selects as the run does).
        wide = jnp.promote_types(query.dtype, jnp.float32)
        cmp = jnp.einsum("bghqc,bcgd->bqghd", compressed_weights(query, wide), compressed_value.astype(wide))
        selected = block_sparse.nsa_selection(compressed_weights(query.astype(jnp.float32), jnp.float32),
                                              stride=stride, length=length, block=block, top_k=2,
                                              queries=queries)
        index = jnp.arange(queries)
        dense = jnp.any((index[None, None, None, None, :] // block == selected[..., None])
                        & (selected[..., None] >= 0), axis=-2) & (index[None, :] <= index[:, None])
        held = jnp.repeat(dense, per, axis=1)
        chosen = scaled_dot_product_attention(query, key, value, mask=held, implementation="xla")
        sliding = scaled_dot_product_attention(query, window_key, window_value, causal=True,
                                               sliding_window=window, implementation="xla")
        branches = jnp.stack([cmp.reshape(rows, queries, heads, -1).astype(chosen.dtype), chosen, sliding],
                             axis=-1)
        return jnp.sum(branches * gates[..., None, :].astype(branches.dtype), axis=-1)

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(reference)), draw,
                    "NSA attention's three branches gated", seeds=SEEDS)


def test_infllm_v2s_cut_counts_the_keys_its_ids_and_validity_both_hold():
    """An InfLLM-V2 decoder row of 128 slots, 96 of one document (its ids, padding 0) and a validity hiding
    one of those and none of the padding, its real keys 95, compiled. Under a cut of 96 it attends densely:
    its real queries' logits are, bit for bit, those of the program cut at 128, which takes the dense branch
    at any count of this row; where the validity alone counted 127, or the ids alone 96, it took the
    selection. Over a cut of 80 it reads its selection, blocks of 16, three a query, which leaves out real
    keys the dense call reads, so its logits differ from the dense call's and are those of the program cut
    at 16. No cut passes the row's 128 slots, so every program is one form, its branch taken by the row's
    count."""
    slots, ids = 128, 96
    tokens = jax.random.randint(jax.random.key(0), (1, slots), 0, VOCAB)
    segments = (jnp.arange(slots) < ids).astype(jnp.int32)[None]
    valid = jnp.ones((1, slots), bool).at[0, 10].set(False)
    rows = coordinates(segments=segments, valid=valid, max_segments=1, right_padded=True)
    real = np.flatnonzero(np.asarray(segments[0]) & np.asarray(valid[0]))

    def decoder(dense_below):
        return tiny(mixer=mixers.build("block_sparse_attention", selection="infllm", block=16, top_k=3,
                                       dense_below=dense_below), dtype="float32")

    params = compiled_init(decoder(slots), jax.random.key(1), tokens)

    def logits(dense_below):
        compiled = jax.jit(lambda params: decoder(dense_below).apply(params, tokens, coordinates=rows))
        return np.asarray(compiled(params))[0, real]

    dense, selected = logits(slots), logits(16)
    assert (selected != dense).any()
    np.testing.assert_array_equal(logits(96), dense)
    np.testing.assert_array_equal(logits(80), selected)


def test_msas_teacher_keeps_its_logits_fp32_sums():
    """MSA's teacher (`block_sparse.msa_scores`) at width 64 in bf16 on a CPU: a query `(256, 8)` against
    keys `(128, 0)` and `(128, 1)` at the scale 1/8 has the logits 4096 and 4097, its products' fp32 sums
    scaled after (jax.nn's form, its attention route's), where its bf16 dot rounded both to 4096 before the
    indexer's fp32 cast and a uniform student's indexer gradient read 0 (audit 2026-11-27, row 13992)."""
    from dew.nn import block_sparse

    width = 64
    query = jnp.zeros((1, 1, width), jnp.bfloat16).at[0, 0, 0].set(256.0).at[0, 0, 1].set(8.0)
    key = jnp.zeros((1, 2, width), jnp.bfloat16).at[0, :, 0].set(128.0).at[0, 1, 1].set(1.0)
    logits = block_sparse.msa_scores(jnp.bfloat16, None)(query, key, jnp.ones((1, 1, 2), bool))
    assert logits.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(logits)[0, 0], [4096.0, 4097.0])


