"""dew.nn.kernels.templates.attention: the attention template's shared core. Its visibility (`KeySpans`)
keeps the keys Dew's masks keep for every call form; its block map visits every visible entry and calls
a tile whole only where every entry is visible; and its XLA arithmetic (`reference`), hooks and all, is
on par with Dew's reference attention from float64 (check 1)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import exact_attention, kept
from kernel_matrix import product_params
from reference_error import assert_as_exact

from dew.batch import coordinates
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.attention_masks import alibi_bias, alibi_slopes, chunk_mask, key_spans
from dew.nn.documents import CrossDocuments, cross_document_mask, document_mask
from dew.nn.inputs import counted_places
from dew.nn.kernels.templates import attention as template
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.precision import FP32_SUMS
from dew.nn.visibility import windowed

QUERIES, KEYS = 100, 96
"""A call's query and key counts, neither a multiple of a tile, so the block map's edges pad; a call of
its own documents attends over its own tokens, `QUERIES` of each (`geometry`)."""

ROWS = 2


def own_documents():
    """A call's own packed documents `[2, 100]`: three and two documents, then padding (0)."""
    return jnp.asarray([[1] * 30 + [2] * 40 + [3] * 20 + [0] * 10, [4] * 55 + [5] * 45], jnp.int32)


def cross_documents():
    """Another sequence's documents: queries `[2, 100]` in any order, keys `[2, 96]` ascending, padding
    after them, the second row's second document holding no query."""
    queries = jnp.asarray([[2] * 20 + [1] * 50 + [0] * 30, [7] * 100], jnp.int32)
    keys = jnp.asarray([[1] * 60 + [2] * 30 + [0] * 6, [7] * 70 + [8] * 26], jnp.int32)
    return CrossDocuments(queries, keys)


LENGTHS = (96, 61)
STARTS = (0, 17)


def key_validity(keys: int) -> jax.Array:
    """Which of a call's first `keys` keys are real `[2, keys]`: holes of a key and of five in the first row,
    one across `own_documents`' boundary at 30; every seventh key in the second, and a run of thirty from
    60, longer than the cases' window, so the queries late in it whose window it covers read no key."""
    index = np.arange(QUERIES)
    first = ~((index == 5) | ((index >= 28) & (index < 33)) | ((index >= 40) & (index < 45)))
    second = (index % 7 != 3) & ~((index >= 60) & (index < 90))
    return jnp.asarray(np.stack([first, second])[:, :keys])


CASES = {
    "full": {},
    "causal": {"causal": True},
    "causal-window": {"causal": True, "sliding_window": 24},
    "two-sided-window": {"sliding_window": 24},
    "chunk": {"chunk": 32},
    "causal-chunk": {"causal": True, "chunk": 32},
    "documents": {"segment_ids": "own"},
    "causal-documents-window": {"causal": True, "sliding_window": 24, "segment_ids": "own"},
    "cross-documents": {"segment_ids": "cross"},
    "cross-causal": {"causal": True, "segment_ids": "cross"},
    "cross-window": {"sliding_window": 24, "segment_ids": "cross"},
    "cross-causal-window": {"causal": True, "sliding_window": 24, "segment_ids": "cross"},
    "lengths": {"lengths": True},
    "lengths-starts": {"lengths": True, "starts": True},
    "documents-lengths": {"segment_ids": "own", "lengths": True},
    "cross-causal-lengths-starts": {"causal": True, "segment_ids": "cross", "lengths": True, "starts": True},
    "documents-causal-chunk-places": {"causal": True, "chunk": 16, "segment_ids": "own", "positions": True},
    "cross-causal-chunk": {"causal": True, "chunk": 32, "segment_ids": "cross"},
    "widest-window": {"sliding_window": 2 ** 31 - 1},
    "causal-widest-window": {"causal": True, "sliding_window": 2 ** 31 - 1},
    "block-causal": {"causal": True, "block_groups": True},
    "documents-block-causal-window": {"causal": True, "sliding_window": 24, "segment_ids": "own",
                                      "block_groups": True},
    "cross-block-causal-window": {"causal": True, "sliding_window": 24, "segment_ids": "cross",
                                  "block_groups": True},
    "valid": {"valid": True},
    "causal-window-valid": {"causal": True, "sliding_window": 24, "valid": True},
    "documents-causal-valid": {"causal": True, "segment_ids": "own", "valid": True},
    "cross-causal-window-valid": {"causal": True, "sliding_window": 24, "segment_ids": "cross",
                                  "valid": True},
    "documents-window-valid-places": {"causal": True, "sliding_window": 24, "segment_ids": "own",
                                      "valid": True, "positions": True},
}


OPTIONS = ((20, 4, 10), (10, 3, 12))
"""Each row's decision layout over its call's 100 tokens (`decision_runs`): its prefix's length, then its
options' count and width, the second row's options leaving a fragment empty."""


def decision_runs() -> tuple[np.ndarray, np.ndarray]:
    """A parallel decision layout's runs `[2, 100, 6, 2]` and places `[2, 100]` (`dew.decision.layout`): a
    shared token reads every fragment of its row, the prefix, each option and the suffix, each a run of its
    own; an option's token reads the prefix, its own option and the suffix, the rest empty. The places
    restart at each option, the suffix continuing after the widest, so they never decrease within a run."""
    runs = np.zeros((ROWS, QUERIES, 6, 2), np.int32)
    places = np.zeros((ROWS, QUERIES), np.int32)
    for row, (prefix, count, width) in enumerate(OPTIONS):
        after = prefix + count * width
        fragments = [(0, prefix), *((prefix + k * width, prefix + (k + 1) * width) for k in range(count)),
                     (after, QUERIES)]
        places[row] = np.concatenate([np.arange(prefix), *(np.arange(prefix, prefix + width),) * count,
                                      np.arange(prefix + width, prefix + width + QUERIES - after)])
        for query in range(QUERIES):
            option = (query - prefix) // width if prefix <= query < after else None
            kept = fragments if option is None else [fragments[0], fragments[1 + option], fragments[-1]]
            runs[row, query, :len(kept)] = kept
    return runs, places


RUN_CASES = {
    "runs": {"runs": True},
    "runs-window-places": {"runs": True, "sliding_window": 6, "positions": True},
    "runs-causal": {"runs": True, "causal": True},
    "runs-documents-valid": {"runs": True, "segment_ids": "own", "valid": True},
    "runs-chunk-places": {"runs": True, "chunk": 8, "positions": True},
}
"""Call forms over runs (`template.spans`'s `runs`): a decision row's, under a two-sided window over its
places, under causality, beside packed documents and key validity, and in chunks of its places, which
restart at each option, so a suffix's chunk holds keys of every option."""


def band_runs(width: int) -> np.ndarray:
    """One run a query `[2, 100, 1, 2]`, the `width` keys up to its own, as a chunked or banded
    local-attention layer passes its runs (`local_attention.chunk_runs`)."""
    index = np.arange(QUERIES, dtype=np.int32)
    run = np.stack([np.maximum(index + 1 - width, 0), index + 1], axis=-1)
    return np.broadcast_to(run[None, :, None], (ROWS, QUERIES, 1, 2))


ONE_RUN = {"band": 12}
"""A call over one run a query (`band_runs`), which `template.spans` keeps as one key interval a query, the
form every mainloop walks (ledger 1991)."""


def geometry(case: dict) -> tuple[int, int]:
    """`case`'s query and key counts: a call's own documents, or blocks of its own tokens, are its keys, so
    it has as many of each; a cache call's blocks are its keys'."""
    own = (case.get("segment_ids") == "own" or case.get("runs") or case.get("band")
           or (case.get("block_groups") and case.get("segment_ids") is None))
    return (QUERIES, QUERIES) if own else (QUERIES, KEYS)


def block_groups(keys: int = QUERIES) -> tuple[np.ndarray, np.ndarray]:
    """Two layouts of contiguous blocks over a call's first `keys` keys `[2, keys]`, -1 outside any, read as
    whole blocks and as images: blocks of a token, blocks across `own_documents`' boundaries (at 30 and 70 in
    the first row, 55 in the second) and `cross_documents`' (at 60 in the first, 70 in the second), a block
    of padding, blocks ending the row, blocks longer than the cases' window; and the images over the
    blocks, as a kind reading both does."""
    first = np.full((ROWS, QUERIES), -1, np.int32)
    for row, runs in enumerate((((3, 4), (10, 22), (25, 35), (50, 60), (58, 64), (68, 72), (90, 100)),
                                ((0, 1), (40, 50), (52, 58), (60, 61), (66, 99)))):
        for group, (lo, hi) in enumerate(runs):
            first[row, lo:hi] = group
    second = np.full((ROWS, QUERIES), -1, np.int32)
    second[:, 15:40] = 7
    second[:, 41:43] = 8
    return first[:, :keys], second[:, :keys]


def arguments(case: dict) -> dict:
    """`case`'s `template.spans` keywords, its documents and key bounds materialized."""
    ids = {"own": own_documents, "cross": cross_documents}
    keywords = {name: value for name, value in case.items() if name in ("causal", "sliding_window", "chunk")}
    if "segment_ids" in case:
        keywords["segment_ids"] = ids[case["segment_ids"]]()
    if case.get("lengths"):
        keywords["lengths"] = jnp.asarray(LENGTHS, jnp.int32)
    if case.get("starts"):
        keywords["starts"] = jnp.asarray(STARTS, jnp.int32)
    if case.get("block_groups"):
        keywords["block_groups"], keywords["image_groups"] = block_groups(geometry(case)[1])
    if case.get("valid"):
        keywords["valid"] = key_validity(geometry(case)[1])
    if case.get("band"):
        keywords["runs"] = jnp.asarray(band_runs(case["band"]))
    if case.get("runs"):
        runs, places = decision_runs()
        keywords["runs"] = jnp.asarray(runs)
        if case.get("positions"):
            keywords["positions"] = (jnp.asarray(places), jnp.asarray(places))
            return keywords
    if case.get("positions"):
        # Each token's place in its own document, as a packed row's coordinates count it, over its real
        # tokens where only some are (`counted_places`).
        places = (coordinates(segments=keywords["segment_ids"]).positions if "valid" not in keywords
                  else counted_places(keywords["segment_ids"], keywords["valid"]))
        keywords["positions"] = (places, places)
    return keywords


def case_keep(case: dict) -> np.ndarray:
    """The keys each query of `case` sees, `[B, Q, K]`: its spans as a mask (`template.dense`), whose meaning
    the written-out cases hold (`CORE_CASES`, `SLOT_CASES` and the window, block and image cases)."""
    queries, keys = geometry(case)
    return np.asarray(template.dense(template.spans(queries, keys, ROWS, **arguments(case))))


@pytest.mark.parametrize("case", [*CASES.values(), *RUN_CASES.values(), ONE_RUN],
                         ids=[*CASES, *RUN_CASES, "one-run"])
def test_key_spans_traced_keep_the_keys_they_keep_eagerly(case):
    """Each call form's spans (`template.spans`, `template.dense`) keep the same keys under `jax.jit`, the
    bounds traced, as eagerly."""
    expected = case_keep(case)
    queries, keys = geometry(case)
    static = {name: case[name] for name in ("causal", "sliding_window", "chunk") if name in case}
    if case is CASES["block-causal"]:
        # A block runs to its end, past the query's own place.
        assert expected[0, 10, 21] and not expected[0, 9, 10]
    if case is CASES["documents-block-causal-window"]:
        # The second row's image of 15 to 40 sees ahead and, behind, only within the window of 24, and its
        # whole block of 66 to 99 past the window too, but no further; the first row's image stops at the
        # document's end at 30.
        assert expected[1, 16, 39] and expected[1, 39, 16] and not expected[1, 39, 15]
        assert expected[1, 98, 66] and not expected[1, 98, 65]
        assert expected[0, 16, 29] and not expected[0, 16, 30]
    if case is CASES["causal-window-valid"]:
        # The second row's queries 84 to 89, whose window of 24 behind holds only the run of invalid keys
        # from 60, read none; query 90 reads itself.
        assert not expected[1, 84:90].any() and expected[1, 90, 90]
    if case is CASES["documents-window-valid-places"]:
        # The window counts real tokens: query 27, across the hole at 5, keeps key 3, 23 real tokens behind
        # it and 24 slots, and not key 2.
        assert expected[0, 27, 3] and not expected[0, 27, 2]
    if case is CASES["cross-block-causal-window"]:
        # A cache call's query 68 sits at slot 58, whose block runs to 64 past its document's last key
        # at 59: it sees 59 and not 60. The second row's first 30 queries hold no slot, so see nothing.
        assert expected[0, 68, 59] and not expected[0, 68, 60] and not expected[1, :30].any()
    if case is CASES["documents-causal-chunk-places"]:
        # The second document opens at token 30, so its chunk 0 holds tokens 30 to 45: chunks counted
        # from the row's start would part tokens 31 and 32.
        assert expected[0, 32, 31]
    traced = jax.jit(lambda keywords: template.dense(
        template.spans(queries, keys, ROWS, **keywords, **static)))
    dynamic = {name: value for name, value in arguments(case).items()
               if name not in ("causal", "sliding_window", "chunk")}
    np.testing.assert_array_equal(np.asarray(traced(dynamic)), expected)


BLOCKS = [(16, 16), (32, 16), (16, 64), (64, 32)]


def uniform_documents(ids, block: int) -> np.ndarray:
    """Each block's document id `[B, N // block]` where every one of its tokens carries that one id,
    else 0, the padding id, from the call's ids themselves; a block running past them is 0 unless its
    tokens are all padding too."""
    ids = np.asarray(ids)
    padded = np.zeros((ids.shape[0], -(-ids.shape[1] // block) * block), ids.dtype)
    padded[:, :ids.shape[1]] = ids
    blocks = padded.reshape(ids.shape[0], -1, block)
    return np.where((blocks == blocks[..., :1]).all(axis=-1), blocks[..., 0], 0)


@pytest.mark.parametrize("block_q, block_k", BLOCKS)
@pytest.mark.parametrize("case", [*CASES.values(), *RUN_CASES.values()], ids=[*CASES, *RUN_CASES])
def test_a_block_map_visits_every_visible_entry_and_calls_a_tile_whole_only_where_it_is(case, block_q,
                                                                                         block_k):
    """At each tile shape, every visible entry lies in a tile its query block visits (`lo` to `hi`), and
    its key block's query range (`q_lo` to `q_hi`) holds that query block; each block's one document
    (`query_doc`, `key_doc`) is the one its tokens carry in the spans' ids, its documents' and its invalid
    keys' padding id (`uniform_documents`); every tile in a query
    block's whole range (`full_lo` to `full_hi`) whose blocks carry one document, or which has no
    documents, has every entry visible, the padding past the call's queries and keys excluded from no
    tile; with no narrowing, every tile inside the call is whole, and a call of its own documents has
    whole tiles inside them. A key block's query range is its readers' own, its first and last query blocks
    each reading it. Over runs the block visits only its ranges (`ranges`), each tile once, and every
    tile of its whole range, its widest run's tiles every query sees through that run, has every entry
    visible; a tile its queries see whole through other runs is not called whole, so the whole range over
    runs is sound, not exact."""
    queries_, keys_ = geometry(case)
    spans = template.spans(queries_, keys_, ROWS, **arguments(case))
    blocks = template.block_map(spans, block_q, block_k)
    seen = np.asarray(template.dense(spans))
    lo, hi, full_lo, full_hi, q_lo, q_hi = (np.asarray(x) for x in (
        blocks.lo, blocks.hi, blocks.full_lo, blocks.full_hi, blocks.q_lo, blocks.q_hi))
    rows, queries, keys = np.nonzero(seen)
    i, j = queries // block_q, keys // block_k
    assert np.all((lo[rows, i] <= j) & (j < hi[rows, i]))
    assert np.all((q_lo[rows, j] <= i) & (i < q_hi[rows, j]))
    # A key block's query range is its readers' own: its first and last query blocks each read it.
    ranges = (np.asarray(blocks.ranges) if blocks.ranges is not None
              else np.stack([lo, hi], axis=-1)[:, :, None, :])
    read_rows, read = np.nonzero(q_hi > q_lo)
    for reader in (q_lo[read_rows, read], q_hi[read_rows, read] - 1):
        own = ranges[read_rows, reader]
        assert ((own[..., 0] <= read[:, None]) & (read[:, None] < own[..., 1])).any(axis=-1).all()
    if blocks.ranges is not None:
        ranges = np.asarray(blocks.ranges)
        # The ranges are sorted, disjoint, nonempty first: a walk of them visits each tile once.
        lengths = ranges[..., 1] - ranges[..., 0]
        assert np.all(lengths >= 0)
        assert np.all(ranges[..., 1:, 0][lengths[..., 1:] > 0] >= ranges[..., :-1, 1][lengths[..., 1:] > 0])
        assert np.all(np.diff((lengths > 0).astype(int), axis=-1) <= 0)
        covered = np.any((ranges[rows, i, :, 0] <= j[:, None]) & (j[:, None] < ranges[rows, i, :, 1]), -1)
        assert covered.all()
    query_doc = key_doc = None
    if spans.query_ids is not None and spans.key_ids is not None:
        query_doc = uniform_documents(spans.query_ids, block_q)
        key_doc = uniform_documents(spans.key_ids, block_k)
        np.testing.assert_array_equal(np.asarray(blocks.query_doc), query_doc)
        np.testing.assert_array_equal(np.asarray(blocks.key_doc), key_doc)
    padded = np.zeros((ROWS, -(-queries_ // block_q) * block_q, -(-keys_ // block_k) * block_k), bool)
    padded[:, :queries_, :keys_] = seen
    whole = 0
    for row in range(ROWS):
        for block in range(lo.shape[1]):
            assert lo[row, block] <= full_lo[row, block] <= full_hi[row, block] <= hi[row, block]
            for tile in range(full_lo[row, block], full_hi[row, block]):
                if query_doc is not None and not (query_doc[row, block] == key_doc[row, tile] != 0):
                    continue
                entries = padded[row, block * block_q:(block + 1) * block_q,
                                 tile * block_k:(tile + 1) * block_k]
                assert entries.all(), (row, block, tile)
                whole += 1
    # Every tile whose entries are all visible, of one document where there are any, is in a whole range.
    tiles = padded.reshape(ROWS, padded.shape[1] // block_q, block_q, -1, block_k).all(axis=(2, 4))
    if query_doc is not None:
        tiles &= kept(query_doc.shape[1], key_doc.shape[1], segment_ids=query_doc,
                      key_segment_ids=key_doc)[:, 0]
    assert whole == tiles.sum() if blocks.ranges is None else whole <= tiles.sum()
    if (case is CASES["documents"] or case is RUN_CASES["runs"]) and (block_q, block_k) == (16, 16):
        assert whole > 0


SEEDS = 8
"""The reference arithmetic's declared draws (check 1), sized by `seeds_for`."""


def drawing(queries: int, keys: int, dtype=jnp.float32):
    """A draw of queries `[2, queries, 4, 32]` over keys and values `[2, keys, 2, 32]` in `dtype`, two
    query heads a key head."""
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(stream, (ROWS, count, heads, 32), jnp.float32).astype(dtype)
                     for stream, count, heads in zip(streams, (queries, keys, keys), (4, 2, 2), strict=True))

    return draw


SINKS = (0.5, -1.0, 2.0, -3.0)
SOFTCAP = 0.5


HOOKS = {
    "none": {},
    "softcap": {"softcap": True},
    "sinks": {"sinks": True},
    "alibi": {"alibi": True},
    "softcap-sinks-alibi": {"softcap": True, "sinks": True, "alibi": True},
}


def hooks_of(hooks: dict, queries: int) -> template.Hooks:
    """The template's hooks for `hooks`: a softcap and ALiBi as one score_mod, sinks as the softmax's
    initial state."""
    slopes = jnp.asarray(alibi_slopes(4))
    cap = SOFTCAP if hooks.get("softcap") else None

    def score_mod(s, q_pos, k_pos, *params):
        if cap is not None:
            s = cap * jnp.tanh(s / cap)
        if hooks.get("alibi"):
            s = s + params[0].astype(s.dtype) * k_pos.astype(s.dtype)
        return s

    params = (Side(slopes, template.Kind.HEAD),) if hooks.get("alibi") else ()
    initial = (template.sinks(jnp.asarray(SINKS, jnp.float32), ROWS, queries, 32)
               if hooks.get("sinks") else None)
    used = cap is not None or hooks.get("alibi")
    return template.Hooks(score=Hook(score_mod if used else None, params), initial=initial)


ARITHMETIC = ("full", "causal-window", "causal-documents-window", "cross-causal-lengths-starts")


@pytest.mark.parametrize("case", [CASES[name] for name in ARITHMETIC], ids=ARITHMETIC)
def test_the_scores_hide_exactly_the_keys_their_spans_hide(case):
    """`template.scores`, which `reference`'s softmax takes, under every score hook: -inf where the
    call's spans hide the key, finite where they keep it."""
    queries, keys = geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    query, key, _ = drawing(queries, keys)(0)
    logits = template.scores(query, key, spans, hooks_of(HOOKS["softcap-sinks-alibi"], queries))
    seen = np.broadcast_to(np.asarray(template.dense(spans))[:, None], logits.shape)
    np.testing.assert_array_equal(np.isfinite(np.asarray(logits)), seen)


DTYPES = [jnp.float32, jnp.bfloat16]


@pytest.mark.parametrize("case,hooks,dtype", product_params({
    "case": [pytest.param(CASES[name], id=name) for name in ARITHMETIC],
    "hooks": [pytest.param(hooks, id=name) for name, hooks in HOOKS.items()],
    "dtype": [pytest.param(dtype, id=jnp.dtype(dtype).name) for dtype in DTYPES]}))
def test_the_templates_arithmetic_is_on_par_with_dews_reference_attention(case, hooks, dtype):
    """`template.reference` over each call form's spans and each hook, on par with Dew's reference path
    (`scaled_dot_product_attention`, 'reference', the same keys as a mask) over the site's draws, both
    measured from float64 (`exact_attention` under that mask); a query that keeps no key reads zero on
    both. The template sums its fp32 products as the kernels it stands for do, so the reference path
    sums its own as an accelerator does (`FP32_SUMS`)."""
    mask = jnp.asarray(case_keep(case))[:, None]
    queries, keys = geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    sinks = jnp.asarray(SINKS, jnp.float32) if hooks.get("sinks") else None
    softcap = SOFTCAP if hooks.get("softcap") else None
    alibi = alibi_bias(jnp.arange(keys)[None], 4, dtype=jnp.float32) if hooks.get("alibi") else None

    def ours(query, key, value):
        return template.reference(query, key, value, spans, hooks_of(hooks, queries))

    def dews(query, key, value):
        bias = None if alibi is None else alibi.astype(query.dtype)
        return scaled_dot_product_attention(query, key, value, mask=mask, bias=bias, sinks=sinks,
                                            softcap=softcap, implementation="reference")

    def summed(query, key, value):
        with jax.default_matmul_precision(FP32_SUMS):
            return dews(query, key, value)

    def exact(query, key, value):
        return exact_attention(query, key, value, None if sinks is None else sinks.astype(query.dtype),
                               softcap=softcap, mask=np.asarray(mask))

    # `exact_attention` takes no bias: under ALiBi the truth is Dew's reference path in float64.
    assert_as_exact(jax.jit(ours), jax.jit(summed), drawing(queries, keys, dtype),
                    f"template arithmetic {case} {hooks} {jnp.dtype(dtype).name}",
                    seeds=SEEDS, truth_fn=dews if alibi is not None else exact)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_a_calls_alibi_over_its_keys_places_is_its_key_score_hook(dtype):
    """A call's ALiBi bias over its keys' logical places (`alibi_bias`, `[B, H, 1, K]`, places that hold
    still across padding and restart at a document, as the attention mixer counts them) runs on the
    template (`implementation='template'`) as its key score hook, after a softcap, on par with Dew's
    reference path over the same bias (check 1, the reference in float64 its truth)."""
    queries, keys = 6, 6
    places = jnp.asarray([[0, 1, 1, 2, 0, 1], [0, 0, 1, 2, 3, 3]])
    segment_ids = jnp.asarray([[1, 1, 1, 1, 2, 2], [1, 1, 1, 1, 1, 1]])
    bias = alibi_bias(places, 4, dtype=jnp.float32)

    def attend(implementation):
        def run(query, key, value):
            return scaled_dot_product_attention(query, key, value, causal=True, segment_ids=segment_ids,
                                                bias=bias.astype(query.dtype), softcap=SOFTCAP,
                                                implementation=implementation)
        return run

    def summed(query, key, value):
        with jax.default_matmul_precision(FP32_SUMS):
            return attend("reference")(query, key, value)

    assert_as_exact(jax.jit(attend("template")), jax.jit(summed), drawing(queries, keys, dtype),
                    f"template alibi {jnp.dtype(dtype).name}", seeds=SEEDS, truth_fn=attend("reference"))


LAYOUTS = ("causal-documents-window", "cross-causal-lengths-starts")


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: jnp.dtype(dtype).name)
@pytest.mark.parametrize("case", [CASES[name] for name in LAYOUTS], ids=LAYOUTS)
def test_every_parameter_layout_and_the_output_hook_are_on_par(case, dtype):
    """A score hook reading a parameter of each score layout, a query's temperature, a key's bias and a
    dense bias, `s * t_q + b_k + B_qk`, and an output gate `o * sigmoid(g)`, on par with Dew's reference
    path taking them as it can: the temperature in the queries, the biases as one dense bias, the gate
    on its output; both measured from float64."""
    mask = jnp.asarray(case_keep(case))[:, None]
    queries, keys = geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    streams = jax.random.split(jax.random.key(5), 4)
    temperature = jax.random.uniform(streams[0], (ROWS, 4, queries), jnp.float32, 0.5, 1.5)
    key_bias = jax.random.normal(streams[1], (ROWS, 4, keys), jnp.float32)
    dense_bias = 0.5 * jax.random.normal(streams[2], (ROWS, 4, queries, keys), jnp.float32)
    gate = jax.random.normal(streams[3], (ROWS, queries, 4, 32), jnp.float32)

    def score_mod(s, q_pos, k_pos, t, b, bias):
        return s * t.astype(s.dtype) + b.astype(s.dtype) + bias.astype(s.dtype)

    def output_mod(o, g):
        return o * jax.nn.sigmoid(g.astype(o.dtype))

    hooks = template.Hooks(score=Hook(score_mod, (Side(temperature, template.Kind.QUERY),
                                                  Side(key_bias, template.Kind.KEY),
                                                  Side(dense_bias, template.Kind.TILE))),
                           output=Hook(output_mod, (Side(gate, template.Kind.OUTPUT),)))

    def ours(query, key, value):
        return template.reference(query, key, value, spans, hooks)

    def dews(query, key, value):
        wide = jnp.promote_types(query.dtype, jnp.float32)
        scaled = (query.astype(wide) * jnp.swapaxes(temperature, 1, 2)[..., None]).astype(query.dtype)
        # Each bias widened before the sum, as the template widens each parameter: a float64 truth sums
        # them in float64, not their fp32 sum widened after its rounding.
        bias = (key_bias[:, :, None, :].astype(wide) + dense_bias.astype(wide)).astype(query.dtype)
        out = scaled_dot_product_attention(scaled, key, value, mask=mask, bias=bias,
                                           implementation="reference")
        return (out.astype(wide) * jax.nn.sigmoid(gate.astype(wide))).astype(query.dtype)

    assert_as_exact(jax.jit(ours), jax.jit(dews), drawing(queries, keys, dtype),
                    f"template layouts {case} {jnp.dtype(dtype).name}", seeds=SEEDS)


def halves(spans: template.KeySpans, half: int) -> tuple[template.KeySpans, template.KeySpans]:
    """`spans` over the keys before `half` and over those from it, each in its own keys' indices."""
    ids = spans.key_ids
    return (dataclasses.replace(spans, start=jnp.minimum(spans.start, half),
                                end=jnp.minimum(spans.end, half),
                                key_ids=None if ids is None else ids[:, :half], keys=half),
            dataclasses.replace(spans, start=jnp.maximum(spans.start - half, 0),
                                end=jnp.maximum(spans.end - half, 0),
                                key_ids=None if ids is None else ids[:, half:], keys=spans.keys - half))


@pytest.mark.parametrize("case,hooks,dtype,split", product_params({
    "case": [pytest.param(CASES[name], id=name) for name in ARITHMETIC],
    "hooks": [pytest.param(HOOKS[name], id=name) for name in ("none", "sinks")],
    "dtype": [pytest.param(dtype, id=jnp.dtype(dtype).name) for dtype in DTYPES],
    "split": ["sliced-at-a-tile-edge", "spanned-at-the-half"]}))
def test_a_resumed_partial_is_on_par_with_one_pass_over_its_keys(case, hooks, dtype, split):
    """The softmax over a call's first keys, its output, maxima and denominators resumed as the initial
    state of one over the rest (`template.Initial`, its numerator the output times the denominator, a
    query that saw nothing resuming from no state), gives the output, maxima and denominators of one
    pass over every key, on par from float64 over the site's draws: the keys parted at a tile's edge
    into two arrays, as a split-KV launch parts them, or parted at their half by the spans over the
    whole arrays. The resume's contract is at the cuts launches make, tile edges. (Sliced into arrays of
    50 or 64 of these 100 keys, XLA:CPU's fp32 product of the queries with the keys rounds the logits
    1.555 times as far from float64 as the whole 100-key product does on the same entries, over 20
    draws; sliced at 48 or 100, alike: the reference's own dot rounding by its shape, which the
    spanned half keeps the whole call's. Recorded 2026-10-21.)"""
    queries, keys = geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    start = hooks_of(hooks, queries)
    if split == "sliced-at-a-tile-edge":
        edge = keys // 2 // 32 * 32
        first, rest = halves(spans, edge)

        def parted(array):
            return array[:, :edge], array[:, edge:]
    else:
        edge = keys // 2
        first = dataclasses.replace(spans, start=jnp.minimum(spans.start, edge),
                                    end=jnp.minimum(spans.end, edge))
        rest = dataclasses.replace(spans, start=jnp.maximum(spans.start, edge))

        def parted(array):
            return array, array

    def resumed(query, key, value):
        (key_first, key_rest), (value_first, value_rest) = parted(key), parted(value)
        out, m, total = template.reference(query, key_first, value_first, first, start, residuals=True)
        acc = jnp.swapaxes(out.astype(jnp.float32), 1, 2) * total[..., None]
        state = template.Initial(jnp.where(total > 0, m, -jnp.inf), total, acc)
        return template.reference(query, key_rest, value_rest, rest, template.Hooks(initial=state),
                                  residuals=True)

    def whole(query, key, value):
        return template.reference(query, key, value, spans, start, residuals=True)

    assert_as_exact(jax.jit(resumed), jax.jit(whole), drawing(queries, keys, dtype),
                    f"template resumed {case} {hooks} {jnp.dtype(dtype).name} {split}", seeds=SEEDS)


@pytest.mark.parametrize("case", [CASES[name] for name in CASES], ids=list(CASES))
def test_the_spans_form_says_what_their_intervals_hold(case):
    """`KeySpans.form`, which a kernel resolves at trace time, agrees with the spans' own visibility:
    'full' every key for every query, 'causal' keys 0 to i for query i, 'spans' anything narrower."""
    queries, keys = geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    seen = np.asarray(template.dense(spans))
    if spans.form == "full":
        assert seen.all()
    elif spans.form == "causal":
        np.testing.assert_array_equal(seen, np.broadcast_to(np.tri(queries, keys, dtype=bool), seen.shape))
    else:
        assert spans.form == "spans"


@pytest.mark.parametrize("case", [*CASES.values(), *RUN_CASES.values()], ids=[*CASES, *RUN_CASES])
def test_a_query_reads_a_key_exactly_where_its_spans_hold_one(case):
    """`template.reads`, the queries a call's spans leave a key, is where their visibility holds one."""
    queries, keys = geometry(case)
    spans = template.spans(queries, keys, ROWS, **arguments(case))
    np.testing.assert_array_equal(np.asarray(template.reads(spans)),
                                  np.asarray(template.dense(spans)).any(-1))


def test_key_validity_hides_keys_by_their_ids_and_keeps_a_cross_calls_alignment():
    """Key validity is the documents' padding id on the invalid keys (`template.spans`): a cross call's
    spans, which its alignment to the documents' last keys bounds, are the same with it and without it, its
    invalid keys id 0, its queries' ids its own; a call of no documents gives its queries and valid keys 1."""
    case = CASES["cross-causal-window-valid"]
    queries, keys = geometry(case)
    given = arguments(case)
    valid = given.pop("valid")
    plain = template.spans(queries, keys, ROWS, **given)
    hidden = template.spans(queries, keys, ROWS, **given, valid=valid)
    for field in ("start", "end", "query_ids"):
        np.testing.assert_array_equal(np.asarray(getattr(hidden, field)), np.asarray(getattr(plain, field)))
    assert plain.key_ids is not None
    np.testing.assert_array_equal(np.asarray(hidden.key_ids), np.where(valid, plain.key_ids, 0))
    bare = template.spans(queries, keys, ROWS, causal=True, valid=valid)
    np.testing.assert_array_equal(np.asarray(bare.query_ids), 1)
    np.testing.assert_array_equal(np.asarray(bare.key_ids), np.asarray(valid, np.int32))


@pytest.mark.parametrize("ids, keywords", [
    ([[1, 2, 1, 2, 2, 3, 1, 0]], {"causal": True, "starts": [3]}),
    ([[1, 2, 1, 2, 2, 3, 1, 0]], {"sliding_window": 2}),
    ([[2, 1, 2]], {"causal": True, "starts": [1], "lengths": [2]}),
], ids=["causal-starts", "two-sided-window", "interval-of-another-document"])
def test_reads_count_the_keys_of_interleaved_documents(ids, keywords):
    """Interleaved documents, whose keys no interval holds alone: a query reads a key where its document
    holds one inside its interval, so a query whose interval holds only another document's keys (the
    third row's last, over key 1 alone) reads none."""
    ids = jnp.asarray(ids, jnp.int32)
    starts, lengths = (None if name not in keywords else jnp.asarray(keywords[name], jnp.int32)
                       for name in ("starts", "lengths"))
    spans = template.spans(ids.shape[1], ids.shape[1], 1, segment_ids=ids,
                           causal=keywords.get("causal", False),
                           sliding_window=keywords.get("sliding_window"), starts=starts, lengths=lengths)
    np.testing.assert_array_equal(np.asarray(template.reads(spans)),
                                  np.asarray(template.dense(spans)).any(-1))


@pytest.mark.parametrize("valid, ids", [
    ([[1, 0, 0, 1, 1, 1, 0, 1]], None),
    ([[1, 0, 0, 1, 1, 1, 0, 1], [1, 1, 0, 0, 0, 1, 1, 1]],
     [[1, 1, 1, 1, 2, 2, 2, 2], [3, 3, 3, 4, 4, 4, 4, 4]]),
], ids=["padding-inside", "documents"])
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "two-sided"])
def test_a_window_counts_the_places_it_is_given(valid, ids, causal):
    """A window over a call's places (`counted_places`, each padding slot at the place before it) keeps the
    real keys within w - 1 places of the query, in its document: behind query 3 of the first row, padding
    inside, a window of two keeps key 0, where one over slots would drop it. The second row's second
    document opens with padding that took the first document's place, which no real key's window reads."""
    valid = jnp.asarray(valid, bool)
    ids = None if ids is None else jnp.asarray(ids, jnp.int32)
    places = counted_places(ids, valid)
    assert places is not None
    real = np.asarray(valid)[:, None, :]
    for window in (1, 2, 3):
        spans = template.spans(8, 8, valid.shape[0], causal=causal, sliding_window=window,
                               positions=(places, places), segment_ids=ids)
        expected = windowed(places[:, :, None], places[:, None, :], window, causal=causal)
        if causal:
            expected = expected & np.tril(np.ones((8, 8), bool))
        if ids is not None:
            expected = expected & document_mask(ids)
        np.testing.assert_array_equal(np.asarray(template.dense(spans)) & real, np.asarray(expected) & real)
        if window == 2 and causal:
            assert np.asarray(template.dense(spans))[0, 3, 0]


def test_a_window_holding_no_key_keeps_its_lower_bound_against_an_image():
    """A cache call's query at place 100 under a causal window of two over keys at places 0 and 1: its
    window holds no key, so neither is seen, though its own key (its document's last, aligned) begins an
    image, which reads only within the window; a whole block reads past it."""
    ids = CrossDocuments(jnp.asarray([[1]], jnp.int32), jnp.asarray([[1, 1]], jnp.int32))
    places = (jnp.asarray([[100]], jnp.int32), jnp.asarray([[0, 1]], jnp.int32))
    groups = jnp.asarray([[-1, 0]], jnp.int32)
    images = template.spans(1, 2, 1, causal=True, sliding_window=2, positions=places, segment_ids=ids,
                            image_groups=groups)
    np.testing.assert_array_equal(np.asarray(template.dense(images)), [[[False, False]]])
    blocks = template.spans(1, 2, 1, causal=True, sliding_window=2, positions=places, segment_ids=ids,
                            block_groups=groups)
    np.testing.assert_array_equal(np.asarray(template.dense(blocks)), [[[False, True]]])


CORE_CASES = {
    "causal": ((3, 3), {"causal": True}, [[1, 0, 0], [1, 1, 0], [1, 1, 1]]),
    "a window of two either side": ((4, 4), {"sliding_window": 2},
                                    [[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1], [0, 0, 1, 1]]),
    "a causal window of two": ((4, 4), {"causal": True, "sliding_window": 2},
                               [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]),
    "documents": ((4, 4), {"segment_ids": jnp.asarray([[1, 1, 2, 2]])},
                  [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]]),
    "causal documents": ((4, 4), {"causal": True, "segment_ids": jnp.asarray([[1, 1, 2, 2]])},
                         [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]),
    "padding's id": ((4, 4), {"segment_ids": jnp.asarray([[1, 1, 0, 0]])},
                     [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
    "a cache call's document": ((2, 4), {"causal": True, "segment_ids": CrossDocuments(
        jnp.asarray([[1, 1]]), jnp.asarray([[1, 1, 1, 1]]))}, [[1, 1, 1, 0], [1, 1, 1, 1]]),
    "key lengths": ((2, 4), {"lengths": jnp.asarray([3])}, [[1, 1, 1, 0], [1, 1, 1, 0]]),
    "key starts": ((2, 4), {"starts": jnp.asarray([1])}, [[0, 1, 1, 1], [0, 1, 1, 1]]),
    "causal chunks of two": ((4, 4), {"causal": True, "chunk": 2},
                             [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]),
    "chunks over places that restart": ((4, 4), {"causal": True, "chunk": 2,
                                                 "segment_ids": jnp.asarray([[1, 1, 2, 2]]),
                                                 "positions": (jnp.asarray([[0, 1, 0, 1]]),) * 2},
                                        [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]),
    "two runs": ((1, 4), {"runs": jnp.asarray([[[[0, 1], [2, 3]]]])}, [[1, 0, 1, 0]]),
    "a cache call's document within key lengths and starts": (
        (2, 4), {"causal": True, "lengths": jnp.asarray([3]), "starts": jnp.asarray([1]),
                 "segment_ids": CrossDocuments(jnp.asarray([[1, 1]]), jnp.asarray([[1, 1, 1, 1]]))},
        [[0, 1, 1, 0], [0, 1, 1, 0]]),
    "a cache call's document in chunks": (
        (2, 4), {"causal": True, "chunk": 2,
                 "segment_ids": CrossDocuments(jnp.asarray([[1, 1]]), jnp.asarray([[1, 1, 1, 1]]))},
        [[0, 0, 1, 0], [0, 0, 1, 1]]),
    "runs in chunks over places": ((4, 4), {"chunk": 1, "positions": (jnp.asarray([[0, 1, 0, 1]]),) * 2,
                                            "runs": jnp.asarray([[[[0, 2], [2, 4]]] * 4])},
                                   [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]]),
    "causal runs": ((4, 4), {"causal": True, "runs": jnp.asarray([[[[0, 1], [2, 4]]] * 4])},
                    [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 1, 0], [1, 0, 1, 1]]),
    "runs over documents and an invalid key": (
        (4, 4), {"segment_ids": jnp.asarray([[1, 1, 2, 2]]),
                 "valid": jnp.asarray([[True, False, True, True]]),
                 "runs": jnp.asarray([[[[0, 1], [1, 4]]] * 4])},
        [[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]]),
    "runs under a window over places": (
        (4, 4), {"sliding_window": 2, "positions": (jnp.asarray([[0, 1, 2, 3]]),) * 2,
                 "runs": jnp.asarray([[[[0, 2], [2, 4]]] * 4])},
        [[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1], [0, 0, 1, 1]]),
    "a window over places beside an invalid key": (
        (4, 4), {"causal": True, "sliding_window": 2, "valid": jnp.asarray([[True, False, True, True]]),
                 "positions": (jnp.asarray([[0, 1, 1, 2]]),) * 2},
        [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 1, 0], [0, 0, 1, 1]]),
}
"""Call forms of one row and the keys each query sees, `(queries, keys)`, `template.spans`' keywords and the
keep written out by hand: causality and windows on the indices, documents of the call and of a cache call
(its queries aligned to their document's last keys, under key lengths and starts and in chunks counted from
its slots), padding's id, key lengths and starts, chunks on the indices and on places that restart at a
document, a window over places beside an invalid key, and a query's two runs."""


@pytest.mark.parametrize("case", CORE_CASES.values(), ids=CORE_CASES)
def test_each_coordinate_keeps_the_keys_written_out(case):
    """Each coordinate's spans (`template.spans`, `template.dense`) keep exactly the written-out keys."""
    (queries, keys), keywords, expected = case
    spans = template.spans(queries, keys, 1, **keywords)
    np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray([expected], bool))


@pytest.mark.parametrize(("dtype", "query", "key", "kept"), [
    (jnp.uint32, 2, 1, True), (jnp.uint32, 1, 2, True), (jnp.uint32, 2, 2, True), (jnp.uint32, 4, 1, False),
    (jnp.uint32, 1, 4, False), (jnp.int8, 127, -2, False), (jnp.int8, -2, 127, False),
    (jnp.int32, 2**31 - 1, -2, False), (jnp.int32, -2, 2**31 - 1, False), (jnp.int32, -1, 0, True)])
def test_a_two_sided_window_keeps_its_neighbours_and_no_wrapped_distance(dtype, query, key, kept):
    """A two-sided window of two (`windowed`) keeps the keys one place either side and the query's own,
    and none further, over unsigned coordinates and signed ones at their extremes alike: no distance
    wraps."""
    found = windowed(jnp.asarray(query, dtype), jnp.asarray(key, dtype), 2, causal=False)
    assert bool(found) == kept


def test_key_spans_of_no_rows_broadcast_a_single_rows_coordinates():
    """`key_spans` over coordinates of no rows beside one row's slots holds no rows: a batch broadcasts,
    one row against none being none."""
    spans = key_spans(1, 3, causal=True, sliding_window=None, key_valid=jnp.ones((0, 3), bool),
                      query_slots=jnp.asarray([[0]]))
    assert spans.start.shape == (0, 1)


SLOTS = np.asarray([[3, 4, 5], [1, 2, -1]], np.int32)
"""A cache call's queries' own keys in a 6-key cache: a row of three tokens appended at slots 3 to 5, and one
of two at slots 1 and 2 beside a padding query (-1)."""
SLOT_CASES = {
    "causal": ({"causal": True},
               [[[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]],
                [[1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]]]),
    "window of two": ({"causal": True, "sliding_window": 2},
                      [[[0, 0, 1, 1, 0, 0], [0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 1, 1]],
                       [[1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]]]),
    "chunks of two": ({"causal": True, "chunk": 2},
                      [[[0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, 1]],
                       [[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]]]),
    "a block of slots 2 to 4": ({"causal": True, "sliding_window": 1,
                                 "block_groups": np.asarray([[-1, -1, 0, 0, 0, -1]] * 2, np.int32)},
                                [[[0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 1]],
                                 [[0, 1, 0, 0, 0, 0], [0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0]]]),
}
"""Spans over `SLOTS` and the keys each query sees, written out by hand: causality ends a query's keys at its
slot, a window or a chunk counts from it, a block holding it is read whole past the window, and a padding
query sees none."""


@pytest.mark.parametrize("case", SLOT_CASES.values(), ids=SLOT_CASES)
def test_a_cache_calls_queries_see_keys_from_their_own_slots(case):
    """A cache call's queries at their own slots (`key_spans`' `query_slots`): the keys each sees are the
    case's written-out ones."""
    options, expected = case
    spans = key_spans(3, 6, query_slots=jnp.asarray(SLOTS), **{"sliding_window": None, **options})
    np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray(expected, bool))


@pytest.mark.parametrize(("query", "key"), [(jnp.int64, jnp.uint64), (jnp.int32, jnp.uint32)])
def test_places_no_integer_dtype_holds_both_of_are_refused(query, key):
    """Signed and unsigned places no enabled integer dtype holds both of (JAX would promote int64 beside
    uint64 to float64, and canonicalize int32 beside uint32 to int32 without x64) are refused for one dtype
    rather than moved in floats or a narrowed one; int32 beside uint32 widens to int64 under x64."""
    with jax.enable_x64(query == jnp.int64):
        places = (jnp.asarray([[0]], query), jnp.asarray([[0]], key))
        with pytest.raises(ValueError):
            template.spans(1, 1, 1, sliding_window=1, positions=places)
    with jax.enable_x64(new_val=True):
        mixed = template.spans(1, 2, 1, sliding_window=2, positions=(
            jnp.asarray([[0]], jnp.int32), jnp.asarray([[0, 1]], jnp.uint32)))
        signed = template.spans(1, 2, 1, sliding_window=2, positions=(
            jnp.asarray([[0]], jnp.int64), jnp.asarray([[0, 1]], jnp.int64)))
        np.testing.assert_array_equal(np.asarray(template.dense(mixed)), np.asarray(template.dense(signed)))


def test_a_window_moves_its_bound_in_a_dtype_that_holds_both_places():
    """Queries' places at the top of int8, keys' in int16 past it: a two-sided window of two around 127
    keeps the key at 128, its bound moved in the wider dtype rather than held at int8's largest."""
    places = (jnp.asarray([[127]], jnp.int8), jnp.asarray([[127, 128]], jnp.int16))
    spans = template.spans(1, 2, 1, sliding_window=2, positions=places)
    np.testing.assert_array_equal(np.asarray(template.dense(spans)), [[[True, True]]])


@pytest.mark.parametrize("window", [2 ** 31, 2 ** 32 - 1, 2 ** 32 + 7], ids=["half", "span", "past"])
def test_a_window_over_the_widest_places_neither_wraps_nor_aliases(window):
    """Places at both ends of int32, under windows as wide as their whole range and past it, keep the keys
    the window keeps counted exactly (in int64), causal and two-sided: no bound wraps around the dtype."""
    places = jnp.asarray([[-2 ** 31, -2 ** 31 + 5, -1, 0, 2 ** 31 - 6, 2 ** 31 - 1]], jnp.int32)
    wide = np.asarray(places, np.int64)
    queries, keys = wide[:, :, None], wide[:, None, :]
    for causal in (True, False):
        spans = template.spans(6, 6, 1, causal=causal, sliding_window=window, positions=(places, places))
        after = 0 if causal else window - 1
        expected = (keys >= queries - (window - 1)) & (keys <= queries + after)
        np.testing.assert_array_equal(np.asarray(template.dense(spans)), expected)


def test_hooks_are_a_pytree_whose_values_a_compiled_call_takes():
    """A compiled call takes the hooks as its argument: new parameter and state values in the same structure
    (the state's static marks its own, `Initial.valueless`) run the one program it traced, and their
    gradients flow back into a `Hooks` of the same structure."""
    queries, keys = geometry(CASES["causal-window"])
    spans = template.spans(queries, keys, ROWS, **arguments(CASES["causal-window"]))
    query, key, value = drawing(queries, keys)(0)
    traces = []

    def attend(hooks):
        traces.append(hooks)
        return template.reference(query, key, value, spans, hooks)

    compiled = jax.jit(attend)
    alibi = hooks_of(HOOKS["softcap-sinks-alibi"], queries)
    steeper = template.Hooks(score=Hook(alibi.score.fn,
                                        (Side(2 * alibi.score.sides[0].value, template.Kind.HEAD),)),
                             initial=dataclasses.replace(alibi.initial, m=alibi.initial.m + 1))
    outputs = compiled(alibi), compiled(steeper)
    assert len(traces) == 1
    assert not np.array_equal(np.asarray(outputs[0]), np.asarray(outputs[1]))
    grads = jax.grad(lambda hooks: jnp.sum(attend(hooks)))(alibi)
    assert jax.tree.structure(grads) == jax.tree.structure(alibi)
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(grads))
    assert np.abs(np.asarray(grads.score.sides[0].value)).sum() > 0


def test_a_call_of_no_keys_reads_its_initial_state_or_zero():
    """With no keys, every call form leaves each query none; the output is zero from no state or sinks,
    and a resumed partial's own `acc / total`."""
    cross = CrossDocuments(jnp.asarray([[1, 1, 0]], jnp.int32), jnp.zeros((1, 0), jnp.int32))
    for segment_ids in (None, cross):
        spans = template.spans(3, 0, 1, causal=True, sliding_window=4, chunk=2, segment_ids=segment_ids,
                               lengths=jnp.zeros((1,), jnp.int32))
        assert template.dense(spans).shape == (1, 3, 0)
        blocks = template.block_map(spans, 16, 16)
        assert not np.asarray(blocks.hi - blocks.lo).any()
        query = jnp.ones((1, 3, 2, 4), jnp.float32)
        empty = jnp.zeros((1, 0, 1, 4), jnp.float32)
        np.testing.assert_array_equal(np.asarray(template.reference(query, empty, empty, spans)), 0)
        sinks = template.Hooks(initial=template.sinks(jnp.asarray([0.5, -1.0]), 1, 3, 4))
        np.testing.assert_array_equal(np.asarray(template.reference(query, empty, empty, spans, sinks)), 0)
        state = template.Initial(jnp.zeros((1, 2, 3)), jnp.full((1, 2, 3), 2.0), jnp.full((1, 2, 3, 4), 3.0))
        resumed = template.reference(query, empty, empty, spans, template.Hooks(initial=state))
        np.testing.assert_array_equal(np.asarray(resumed), 1.5)


def test_document_ids_wider_than_int32_keep_their_documents_apart():
    """Ids past int32, under x64, keep their documents apart: `2 ** 32 + 1` is not document 1, and
    `2 ** 32` is no padding."""
    with jax.enable_x64(new_val=True):
        ids = jnp.asarray([[1, 1, 2 ** 32 + 1, 2 ** 32 + 1, 2 ** 32]], jnp.int64)
        spans = template.spans(5, 5, 1, segment_ids=ids)
        np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray(document_mask(ids)))


@pytest.mark.parametrize("ids, places, chunk", [
    ([[1, 1, 0, 1, 1]], [[0, 1, 0, 2, 3]], 2),
    ([[1, 2, 1, 2, 1, 2]], [[0, 0, 1, 1, 2, 2]], 2),
    ([[1, 2, 2]], [[0, 0, 1]], 2 ** 31 - 1),
], ids=["padding-inside", "interleaved", "widest"])
def test_chunks_keep_the_keys_dews_chunk_mask_keeps_over_any_document_layout(ids, places, chunk):
    """A call's own documents, padding inside one, two interleaved, or a chunk as wide as int32 allows:
    the spans keep exactly the keys `document_mask & chunk_mask` keeps over the call's places, causal or
    not."""
    ids, places = jnp.asarray(ids, jnp.int32), jnp.asarray(places, jnp.int32)
    tokens = ids.shape[1]
    for causal in (False, True):
        spans = template.spans(tokens, tokens, 1, causal=causal, chunk=chunk, positions=(places, places),
                               segment_ids=ids)
        expected = document_mask(ids) & chunk_mask(places, places, chunk)[:, 0]
        if causal:
            expected &= np.tril(np.ones((tokens, tokens), bool))
        np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray(expected))


def test_cross_documents_chunk_on_their_given_places():
    """Another sequence's documents with their own places: a query's chunk holds its document's keys
    whose places share it, as `cross_document_mask & chunk_mask` keeps them."""
    cross = CrossDocuments(jnp.asarray([[2, 2, 1, 1, 0]], jnp.int32),
                           jnp.asarray([[1, 1, 1, 2, 2, 2]], jnp.int32))
    query_places = jnp.asarray([[1, 2, 0, 2, 0]], jnp.int32)
    key_places = jnp.asarray([[0, 1, 2, 0, 1, 2]], jnp.int32)
    spans = template.spans(5, 6, 1, chunk=2, positions=(query_places, key_places), segment_ids=cross)
    expected = document_mask(cross) & chunk_mask(query_places, key_places, 2)[:, 0]
    np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray(expected))


def test_a_call_of_no_queries_maps_no_tiles():
    """With no queries, the block map has no query blocks and reads no key block."""
    blocks = template.block_map(template.spans(0, 40, 1, causal=True), 16, 16)
    assert blocks.lo.shape == (1, 0)
    np.testing.assert_array_equal(np.asarray(blocks.q_hi), 0)


def test_chunks_over_the_widest_places_neither_wrap_nor_alias():
    """Places at int32's least, and int64 places past int32, chunk as `chunk_mask` chunks them."""
    ids = jnp.asarray([[1, 2]], jnp.int32)
    places = jnp.asarray([[-2 ** 31, -2 ** 31 + 1]], jnp.int32)
    spans = template.spans(2, 2, 1, chunk=3, positions=(places, places), segment_ids=ids)
    expected = document_mask(ids) & chunk_mask(places, places, 3)[:, 0]
    np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray(expected))
    with jax.enable_x64(new_val=True):
        ids = jnp.asarray([[1, 1, 1]], jnp.int32)
        places = jnp.asarray([[2 ** 32, 2 ** 32 + 1, 2 ** 32 + 2]], jnp.int64)
        spans = template.spans(3, 3, 1, chunk=2, positions=(places, places), segment_ids=ids)
        expected = document_mask(ids) & chunk_mask(places, places, 2)[:, 0]
        np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray(expected))


def test_cross_documents_of_two_id_widths_align_as_one():
    """Another sequence's documents whose queries' and keys' ids differ in width: each query aligns
    within its own document, by an independent causal document mask: the int8 queries' 127 is not the
    int16 keys' 383, which narrowed to int8 would be."""
    for query_ids, key_ids in (([[127]], [[127]]), ([[127, 3]], [[3, 127, 383, 383]])):
        cross = CrossDocuments(jnp.asarray(query_ids, jnp.int8), jnp.asarray(key_ids, jnp.int16))
        spans = template.spans(len(query_ids[0]), len(key_ids[0]), 1, causal=True, segment_ids=cross)
        queries, keys = np.asarray(query_ids[0]), np.asarray(key_ids[0])
        places = [np.flatnonzero(keys == document)[-1] - (np.sum(queries[index + 1:] == document))
                  for index, document in enumerate(queries)]
        expected = (queries[:, None] == keys[None, :]) & (np.arange(len(keys))[None, :]
                                                            <= np.asarray(places)[:, None])
        np.testing.assert_array_equal(np.asarray(template.dense(spans))[0], expected)


def test_cross_documents_of_ids_wider_than_int32_align_apart():
    """Another sequence's documents with ids past int32, causal: each query aligns within its own
    document, as `cross_document_mask` aligns it."""
    with jax.enable_x64(new_val=True):
        ids = jnp.asarray([[1, 1, 2 ** 32 + 1, 2 ** 32 + 1]], jnp.int64)
        cross = CrossDocuments(ids, ids)
        spans = template.spans(4, 4, 1, causal=True, segment_ids=cross)
        expected = cross_document_mask(cross, causal=True, sliding_window=None)[:, 0]
        np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray(expected))
        np.testing.assert_array_equal(np.asarray(expected)[0],
                                      np.tril(np.ones((4, 4), bool)) & np.asarray(document_mask(ids)[0]))


def test_a_chunk_wider_than_its_places_dtype_holds_every_place_of_one_sign():
    """A chunk wider than int32 counts, over int32 places, holds the largest places together and the
    negative ones apart, as `chunk_mask` does (over int64 places, an ordinary chunk)."""
    ids = jnp.asarray([[1, 1, 1]], jnp.int32)
    places = jnp.asarray([[-1, 2 ** 31 - 2, 2 ** 31 - 1]], jnp.int32)
    spans = template.spans(3, 3, 1, chunk=2 ** 31, positions=(places, places), segment_ids=ids)
    with jax.enable_x64(new_val=True):
        wide = places.astype(jnp.int64)
        expected = document_mask(ids) & chunk_mask(wide, wide, 2 ** 31)[:, 0]
    np.testing.assert_array_equal(np.asarray(template.dense(spans)), np.asarray(expected))
    # The scalar form counts chunks by the same owner (`visibility.chunk_of`), over the int32 places as given.
    np.testing.assert_array_equal(np.asarray(document_mask(ids) & chunk_mask(places, places, 2 ** 31)[:, 0]),
                                  np.asarray(expected))


def test_a_block_of_unsigned_ids_is_whole_only_within_one_document():
    """Unsigned document ids: a block whose tokens carry two documents is tagged as none, so a block map
    over interleaved documents calls no tile whole."""
    ids = jnp.asarray([[1, 2, 1, 2, 1, 2, 1, 2]], jnp.uint32)
    blocks = template.block_map(template.spans(8, 8, 1, segment_ids=ids), 2, 2)
    np.testing.assert_array_equal(np.asarray(blocks.query_doc), uniform_documents(ids, 2))
    np.testing.assert_array_equal(np.asarray(blocks.key_doc), uniform_documents(ids, 2))
    seen = np.asarray(template.dense(template.spans(8, 8, 1, segment_ids=ids)))
    for block in range(4):
        for tile in range(int(blocks.full_lo[0, block]), int(blocks.full_hi[0, block])):
            if blocks.query_doc[0, block] == blocks.key_doc[0, tile] != 0:
                assert seen[0, 2 * block:2 * block + 2, 2 * tile:2 * tile + 2].all()


def test_a_wider_initial_state_is_read_in_its_own_dtype():
    """Under x64, a state whose denominator and numerator are float64 and maximum float32 starts a
    float32 query's softmax in float64: a call of no keys reads `acc / total` unrounded."""
    with jax.enable_x64(new_val=True):
        state = template.Initial(jnp.zeros((1, 1, 1), jnp.float32), jnp.full((1, 1, 1), 1 + 2 ** -24),
                                 jnp.ones((1, 1, 1, 1), jnp.float64))
        query = jnp.ones((1, 1, 1, 1), jnp.float32)
        empty = jnp.zeros((1, 0, 1, 1), jnp.float32)
        spans = template.spans(1, 0, 1)
        out, _, total = template.reference(query, empty, empty, spans, template.Hooks(initial=state),
                                           residuals=True)
        assert float(total[0, 0, 0]) == 1 + 2 ** -24
        assert float(out[0, 0, 0, 0]) == np.float32(1 / (1 + 2 ** -24))


def test_sinks_keep_their_own_wider_dtype():
    """Float64 sinks start the softmax in float64, unrounded."""
    with jax.enable_x64(new_val=True):
        state = template.sinks(jnp.asarray([1 + 2 ** -30], jnp.float64), 1, 1, 1)
        assert state.m.dtype == state.total.dtype == state.acc.dtype == jnp.float64
        assert float(state.m[0, 0, 0]) == 1 + 2 ** -30


@pytest.mark.parametrize("call", ["causal", "documents", "window", "dropout"])
def test_a_training_step_on_the_plain_jax_mainloop_states_its_flops(call):
    """A causal training step on the template's plain-JAX mainloop (this CPU's), over documents, under a
    window and under dropout too: its compiled program states its FLOPs
    (`dew.telemetry.instrumentation.hlo_flops`), each walk a loop of at most its call's tiles
    (`attention_algebra.tiles_walked`), where the walks' traced bounds alone stated no trip count and a CPU
    training step at 3,072 tokens on the mainloop reported no FLOPs (`Trainer.step_flops` None)."""
    from dew.nn.kernels import generation
    from dew.telemetry.instrumentation import hlo_flops

    tokens = 512
    query, key, value = (jax.random.normal(jax.random.key(seed), (2, tokens, heads, 32), jnp.float32)
                         for seed, heads in ((0, 4), (1, 2), (2, 2)))
    arguments = {
        "causal": {},
        "documents": {"segment_ids": jnp.repeat(jnp.arange(4), tokens // 4)[None].repeat(2, axis=0)},
        "window": {"sliding_window": 64},
        "dropout": {"dropout_rate": 0.25, "dropout_rng": jax.random.key(3), "deterministic": False},
    }[call]

    def loss(query, key, value):
        return scaled_dot_product_attention(query, key, value, causal=True, implementation="template",
                                            **arguments).sum()

    with generation.chosen(attention_mainloop="portable"):
        compiled = jax.jit(jax.grad(loss, argnums=(0, 1, 2))).lower(query, key, value).compile()
    flops = hlo_flops(compiled.as_text())
    assert flops is not None and flops.model > 0


def test_the_reference_arithmetic_multiplies_ieee_float32_as_an_a100_runs_it():
    """The template's reference arithmetic over fp32 operands, traced as an A100 runs it under JAX's default
    precision: the reference's training step (`template.reference` and its derivative) and the algebra's
    forward and backward declarations (`softmax_of`, `softmax_gradients`), every fp32 product IEEE float32
    (`template.REFERENCE_PRECISION`), never JAX's configured precision, whose default an A100's compiler ran
    as TF32 in a Triton fusion (post81)."""
    from reference_error import dot_precisions

    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import attention_algebra, attention_backward_algebra

    query, key, value = (jax.random.normal(jax.random.key(seed), (1, 16, heads, 8), jnp.float32)
                         for seed, heads in ((0, 4), (1, 2), (2, 2)))
    spans = template.spans(16, 16, 1, causal=True)

    def step(query, key, value):
        out, pull = jax.vjp(lambda *operands: template.reference(*operands, spans), query, key, value)
        return out, pull(jnp.ones_like(out))

    logits = jax.random.normal(jax.random.key(3), (16, 16), jnp.float32)
    rows, keys = (jax.random.normal(jax.random.key(seed), (16, 8), jnp.float32) for seed in (4, 5))
    peak, total, anchor, delta = (jnp.ones(16, jnp.float32) * value for value in (1.0, 2.0, 0.0, 0.5))

    def declared(logits, rows, keys):
        forward = attention_algebra.softmax_of(logits, keys, base2=False)
        backward = attention_backward_algebra.softmax_gradients(logits, rows, keys, keys, rows, peak, total,
                                                                anchor, delta, scale=0.5)
        return forward, backward

    with generation.assumed("sm80"):
        precisions = dot_precisions(step, query, key, value) + dot_precisions(declared, logits, rows, keys)
    highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
    narrowed = {(str(stated), shapes) for stated, dtype, shapes in precisions
                if dtype == jnp.float32 and stated != highest}
    assert precisions and not narrowed, narrowed


def _state_mean(query, key, value, spans, m, total):
    """The reference's output beside a valueless state of maximum `m` and mass `total` (`Initial`)."""
    acc = jnp.zeros((*m.shape, value.shape[-1]), value.dtype)
    hooks = template.Hooks(initial=template.Initial(m, total, acc, valueless=True))
    return template.reference(query, key, value, spans, hooks, scale=1.0)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_a_signed_attention_mean_rounds_only_the_weights_numerator_pull(dtype):
    """A signed numerator beside a carried sum (-3/4) and mass (1/2). All reference arithmetic is
    dyadic. The cotangent has bits beyond BF16; round only its pull through the values."""
    logits = jnp.asarray([0., -np.log(2.)], jnp.float32).reshape(1, 1, 1, 2)
    values = jnp.asarray([1., -2.], dtype).reshape(1, 2, 1, 1)
    anchor = jnp.zeros((1, 1, 1), jnp.float32)
    mass = jnp.full_like(anchor, 0.5)
    carried = jnp.full((1, 1, 1, 1), -0.75, jnp.float32)

    def law(scores, total, acc):
        return template._scaled_mean(scores, values, anchor, total, acc)

    out, pull = jax.vjp(jax.jit(law), logits, mass, carried)
    upstream = 513 / 512
    scores, total, acc = pull(jnp.full_like(out, upstream))
    # Numerator N = -3/4, denominator D = 2. The denominator contributes -u*N/D² to each weight.
    # u*V/D gives [513/1024, -513/512]; rounded to BF16 these are exactly [1/2, -1].
    value_pull = np.array([0.5, -1.0]) * (1.0 if dtype == jnp.bfloat16 else upstream)
    mass_pull = upstream * 3 / 16
    np.testing.assert_array_equal(out, -3 / 8)
    np.testing.assert_array_equal(scores.ravel(), (value_pull + mass_pull) * [1.0, 0.5])
    np.testing.assert_array_equal(total, mass_pull)
    np.testing.assert_array_equal(acc, upstream / 2)


def test_the_references_mean_past_the_format_differentiates_beside_any_state():
    """The reference's mean whose sums pass the format, or whose total does `2^+-63`, differentiates at
    every order as the convex mean law does (`held_mean`, `_law_mean`, rows 2654 and 12388), beside a
    valueless state at every edge of its mass: a query that sees no key beside a state of no mass passes
    back finite zeros, as does a call of no keys; two keys of zero logit over values of 2^127 beside a state
    of no mass move with that mass as `-2^126`, and beside a mass of 2^100 as `-2^28` along 2^100, its second
    derivative forward over reverse and reverse over reverse alike `2^-71`; beside a mass of 2^127 the
    output moves by -2 along it (weights of 2^-127, subnormal) and by 2 along the values; values of 2^127
    moved by 2^-100 move their mean by 2^-100; and beside a state of mass 2 at the keys' own maximum 2^24
    each key weighs 1/4, its values' direction of ones giving 1/2 (`2^24 + log 2` rounds back to `2^24`).
    Every fixed-order fp32 formula broke one of these (a quotient's derivative through `total^-2`, a
    transpose of a division summing `-2^127` cotangents, a direction taken at the values' binades)."""
    query = jnp.zeros((1, 1, 1, 8), jnp.float32)
    key = jnp.zeros((1, 2, 1, 8), jnp.float32)
    value = jnp.full((1, 2, 1, 8), 2.0 ** 127, jnp.float32)
    state = jnp.zeros((1, 1, 1), jnp.float32)

    unseen = template.spans(1, 2, 1, lengths=jnp.zeros((1,), jnp.int32))
    out, pull = jax.vjp(lambda v, t: _state_mean(query, key, v, unseen, state, t), value, state)
    grads = pull(jnp.ones_like(out))
    np.testing.assert_array_equal(np.asarray(out), 0.0)
    for grad in grads:
        np.testing.assert_array_equal(np.asarray(grad), 0.0)

    seen = template.spans(1, 2, 1)
    _, moved = jax.jvp(lambda t: _state_mean(query, key, value, seen, state, t), (state,),
                       (jnp.ones_like(state),))
    np.testing.assert_array_equal(np.asarray(moved), -(2.0 ** 126))
    massive = jnp.full_like(state, 2.0 ** 100)
    _, moved = jax.jvp(lambda t: _state_mean(query, key, value, seen, state, t), (massive,), (massive,))
    np.testing.assert_array_equal(np.asarray(moved), -(2.0 ** 28))
    # Forward over reverse at that mass: the mass's gradient of one output column, 2^128 / (2 + T) (one
    # column, so no cotangent's product with the values passes the format itself), moves as its second
    # derivative times 2^100, 2 * 2^128 * 2^100 / 2^300 = 2^-71.
    _, curved = jax.jvp(jax.grad(lambda t: jnp.sum(_state_mean(query, key, value, seen, state, t)[..., 0])),
                        (massive,), (massive,))
    np.testing.assert_array_equal(np.asarray(curved), 2.0 ** -71)
    # Reverse over reverse, the same second derivative: the keys' cotangents of their shared total summed
    # (-2^127 each) took -inf where the parts were divided by the total itself.
    column = jax.grad(lambda t: jnp.sum(_state_mean(query, key, value, seen, state, t)[..., 0]))
    np.testing.assert_array_equal(np.asarray(jax.grad(lambda t: jnp.sum(2.0 ** 100 * column(t)))(massive)),
                                  2.0 ** -71)
    # At a mass of 2^127 moved by 2^127 the output, 2^128 / (2 + T) a column, moves by -2: each key's weight
    # 2^-127 is subnormal, which a backend flushing subnormals took to 0 where the weights were formed.
    largest = jnp.full_like(state, 2.0 ** 127)
    _, moved = jax.jvp(lambda t: _state_mean(query, key, value, seen, state, t)[..., 0], (largest,),
                       (largest,))
    np.testing.assert_array_equal(np.asarray(moved), -2.0)
    # Beside that mass the values moved by themselves move the output by itself, 2: their direction's sums
    # at the values' own size passed the format where they were summed before any scale.
    _, moved = jax.jvp(lambda v: _state_mean(query, key, v, seen, state, largest)[..., 0], (value,), (value,))
    np.testing.assert_array_equal(np.asarray(moved), 2.0)
    # Values of 2^127 moved by 2^-100 beside a state of no mass move their mean by 2^-100: a direction taken
    # at the values' own binades flushed it.
    _, moved = jax.jvp(lambda v: _state_mean(query, key, v, seen, state, state), (value,),
                       (jnp.full_like(value, 2.0 ** -100),))
    np.testing.assert_array_equal(np.asarray(moved), 2.0 ** -100)
    # One key of value 2^126 beside a mass of 2^62 moved by itself: the output 2^126 / (1 + 2^62) moves by
    # -2^64, where the quotient's own derivative formed 2^126 x 2^62 first, infinite.
    single = template.spans(1, 1, 1)
    lone = jnp.full((1, 1, 1, 8), 2.0 ** 126, jnp.float32)
    reach = jnp.full_like(state, 2.0 ** 62)
    _, moved = jax.jvp(lambda t: _state_mean(query, key[:, :1], lone, single, state, t)[..., 0], (reach,),
                       (reach,))
    np.testing.assert_array_equal(np.asarray(moved), -(2.0 ** 64))
    # A state of mass 1 and zero sums at the key's own maximum beside one key of value 0: the output is half
    # the state's sums, so moving them by one moves it by 1/2.
    zero_value = jnp.zeros((1, 1, 1, 8), jnp.float32)

    def beside_sums(acc):
        hooks = template.Hooks(initial=template.Initial(state, jnp.ones_like(state), acc, valueless=True))
        return template.reference(query, key[:, :1], zero_value, single, hooks, scale=1.0)

    _, moved = jax.jvp(beside_sums, (jnp.zeros_like(zero_value),), (jnp.ones_like(zero_value),))
    np.testing.assert_array_equal(np.asarray(moved), 0.5)
    # One zero-logit key of value 2^62 beside a valueless state of mass 2^62 moved by 2^100: the output
    # 2^62 / (1 + 2^62) moves by -2^38, where the quotient's own derivative formed `-2^100 x 2^62 x 2^-124`,
    # -inf, at sums and a total within any fixed reach.
    reaching = jnp.full((1, 1, 1, 8), 2.0 ** 62, jnp.float32)
    _, moved = jax.jvp(lambda t: _state_mean(query, key[:, :1], reaching, single, state, t)[..., 0],
                       (jnp.full_like(state, 2.0 ** 62),), (jnp.full_like(state, 2.0 ** 100),))
    np.testing.assert_array_equal(np.asarray(moved), -(2.0 ** 38))
    # A call of no keys beside a state of mass 2: the output 0, its gradients finite zeros.
    none = template.spans(1, 0, 1)
    out, pull = jax.vjp(lambda t: _state_mean(query, key[:, :0], value[:, :0], none, state, t),
                        jnp.full_like(state, 2.0))
    np.testing.assert_array_equal(np.asarray(out), 0.0)
    np.testing.assert_array_equal(np.asarray(pull(jnp.ones_like(out))[0]), 0.0)

    peaked = jnp.zeros((1, 1, 1, 8), jnp.float32).at[..., 0].set(2.0 ** 12)
    keys = jnp.zeros((1, 2, 1, 8), jnp.float32).at[..., 0].set(2.0 ** 12)
    _, tangent = jax.jvp(
        lambda v: _state_mean(peaked, keys, v, seen, jnp.full((1, 1, 1), 2.0 ** 24, jnp.float32),
                              jnp.full((1, 1, 1), 2.0, jnp.float32)), (value,), (jnp.ones_like(value),))
    np.testing.assert_array_equal(np.asarray(tangent), 0.5)


def test_the_references_fp32_query_gradient_at_values_near_the_largest():
    """An fp32 query `0` over keys `[0, 1]` at scale 1 and eight channels of values `2^127` and `1.5 x 2^127`,
    a unit cotangent: its weights 1/2, `dS = [-2^127, 2^127]`, so `dQ = 2^127`, where an fp32 weight's
    identity narrowing landed the scores' part (`dP / T`, inf) apart from the total's (`-D / T`, -inf):
    NaN."""
    spans = template.spans(1, 2, 1)
    query = jnp.zeros((1, 1, 1, 1), jnp.float32)
    key = jnp.asarray([0.0, 1.0], jnp.float32).reshape(1, 2, 1, 1)
    value = jnp.stack([jnp.full(8, 2.0 ** 127), jnp.full(8, 1.5 * 2.0 ** 127)]).astype(jnp.float32)
    value = value.reshape(1, 2, 1, 8)
    out, pull = jax.vjp(lambda q: template.reference(q, key, value, spans, template.Hooks(), scale=1.0),
                        query)
    np.testing.assert_array_equal(np.asarray(pull(jnp.ones_like(out))[0]), 2.0 ** 127)
