"""dew.nn.kernels.templates.attention: the attention template's shared core. Its visibility (`KeySpans`)
keeps the keys Dew's masks keep for every call form; its block map visits every visible entry and calls
a tile whole only where every entry is visible; and its XLA arithmetic (`reference`), hooks and all, is
on par with Dew's reference attention from float64 (check 1)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.batch import coordinates
from dew.nn.attention_masks import alibi_slopes
from dew.nn.documents import CrossDocuments
from dew.nn.inputs import counted_places
from dew.nn.kernels.templates import attention as template
from dew.nn.kernels.templates.hooks import Hook, Side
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


DTYPES = [jnp.float32, jnp.bfloat16]


LAYOUTS = ("causal-documents-window", "cross-causal-lengths-starts")


def halves(spans: template.KeySpans, half: int) -> tuple[template.KeySpans, template.KeySpans]:
    """`spans` over the keys before `half` and over those from it, each in its own keys' indices."""
    ids = spans.key_ids
    return (dataclasses.replace(spans, start=jnp.minimum(spans.start, half),
                                end=jnp.minimum(spans.end, half),
                                key_ids=None if ids is None else ids[:, :half], keys=half),
            dataclasses.replace(spans, start=jnp.maximum(spans.start - half, 0),
                                end=jnp.maximum(spans.end - half, 0),
                                key_ids=None if ids is None else ids[:, half:], keys=spans.keys - half))


def test_hooks_are_a_pytree_whose_values_a_compiled_call_takes():
    """A compiled call takes the hooks as its argument: new parameter and state values in the same structure
    (the state's static marks its own, `Initial.valueless`) run the one program it traced, and their
    gradients flow back into a `Hooks` of the same structure. Traced once whatever the call first imports
    (row 6133: tokamax made its JAX user contexts as the template's first call imported it, mid-trace, so
    the second call missed the first's cache and traced again)."""
    queries, keys = geometry(CASES["causal-window"])
    spans = template.spans(queries, keys, ROWS, **arguments(CASES["causal-window"]))
    query, key, value = drawing(queries, keys)(0)
    traces = []

    def attend(hooks):
        traces.append(hooks)
        return template.reference(query, key, value, spans, hooks)

    compiled = jax.jit(attend)
    alibi = hooks_of(HOOKS["softcap-sinks-alibi"], queries)
    # Every value doubled, the structure and each leaf's type the hooks' own.
    steeper = jax.tree.map(lambda leaf: 2 * leaf, alibi)
    outputs = compiled(alibi), compiled(steeper)
    assert len(traces) == 1
    assert not np.array_equal(np.asarray(outputs[0]), np.asarray(outputs[1]))
    grads = jax.grad(lambda hooks: jnp.sum(attend(hooks)))(alibi)
    assert jax.tree.structure(grads) == jax.tree.structure(alibi)
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(grads))
    assert np.abs(np.asarray(grads.score.sides[0].value)).sum() > 0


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


def _state_mean(query, key, value, spans, m, total):
    """The reference's output beside a valueless state of maximum `m` and mass `total` (`Initial`)."""
    acc = jnp.zeros((*m.shape, value.shape[-1]), value.dtype)
    hooks = template.Hooks(initial=template.Initial(m, total, acc, valueless=True))
    return template.reference(query, key, value, spans, hooks, scale=1.0)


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


def test_document_runs_search_unrolled_on_gpu_and_sorted_on_cpu():
    """Row 15740: `_runs` uses unrolled binary search on GPU (`generation.by_trips`, avoiding CUB
    sort-pairs and scatter command-buffer splits) while keeping `method='sort'` on CPU, matching an
    independent document mask across packed, interleaved, asymmetric, and missing-document IDs."""
    from reference_error import equations

    from dew.nn import programs

    def lowered_sorts(jaxpr, platform: str) -> int:
        total = 0
        for eqn in equations(jaxpr, platform=platform):
            if eqn.primitive is jax.lax.sort_p:
                total += 1
            elif (expanded := programs.high_expansion(eqn)) is not None:
                total += lowered_sorts(expanded, platform)
        return total

    interleaved = np.asarray([[2, 1, 2, 0, 1, 3, 0, 3], [1, 1, 2, 2, 3, 3, 0, 0]], np.int32)
    traced = jax.make_jaxpr(lambda segs: template.spans(8, 8, 2, causal=True, segment_ids=segs))(
        jnp.asarray(interleaved))
    cuda_sorts = lowered_sorts(traced.jaxpr, "cuda")
    cpu_sorts = lowered_sorts(traced.jaxpr, "cpu")
    assert cuda_sorts == 1, cuda_sorts
    assert cpu_sorts > cuda_sorts, (cuda_sorts, cpu_sorts)

    cross_keys = np.asarray([[1, 1, 2, 2, 3, 3, 0, 0], [1, 2, 2, 4, 4, 4, 0, 0]], np.int32)
    cross_queries = np.asarray([[2, 9, 1, 0, 3, 2, 5, 1], [4, 0, 3, 1, 2, 9, 4, 0]], np.int32)
    causal_tri = np.arange(8)[None, None, :] <= np.arange(8)[None, :, None]
    for segs, q_arr, k_arr, is_causal in (
            (jnp.asarray(interleaved), interleaved, interleaved, True),
            (jnp.asarray(interleaved), interleaved, interleaved, False),
            (CrossDocuments(jnp.asarray(cross_queries), jnp.asarray(cross_keys)),
             cross_queries, cross_keys, False)):
        got = template.spans(8, 8, 2, causal=is_causal, segment_ids=segs)
        same_doc = (q_arr[:, :, None] == k_arr[:, None, :]) & (q_arr[:, :, None] != 0)
        any_key = same_doc.any(axis=-1)
        first_k = np.where(any_key, same_doc.argmax(axis=-1), 0)
        last_k = np.where(any_key, 8 - same_doc[:, :, ::-1].argmax(axis=-1), 0)
        expected_end = (np.where(any_key, np.minimum(np.arange(8)[None, :] + 1, last_k), 0)
                        if is_causal else last_k)
        np.testing.assert_array_equal(np.asarray(got.start), first_k)
        np.testing.assert_array_equal(np.asarray(got.end), expected_end)
        expected = same_doc & causal_tri if is_causal else same_doc
        np.testing.assert_array_equal(np.asarray(template.dense(got)), expected)
