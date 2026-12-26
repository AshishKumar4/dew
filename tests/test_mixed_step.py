"""A serving step's mixed cached call (`dew.nn.inputs.Admitted`): one forward
over the decoding rows' tokens and the admitted prompts computes what a
decode call and a separate prefill compute."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from memory_support import layer
from model_support import TINY_DECODER, attending

from dew.layout import coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.inputs import Admitted
from dew.nn.kv_cache import KVCache
from dew.nn.memory import Gate, InContextMemory, MLPMemory
from dew.nn.mixers import AttentionMixer
from dew.nn.mixers.memory import InContextMemoryMixer

VOCAB, ROWS, WIDTH = 50, 4, 6


def tiny(**overrides):
    config = {"vocab_size": VOCAB, **TINY_DECODER, "num_kv_heads": 2}
    return CausalTransformer(**{**config, **overrides})


def cache_of(model, params, rows):
    return model.apply(params, rows, method=CausalTransformer.init_cache, mutable=["cache"])[1]["cache"]


def attention_caches(model, params, cache) -> list:
    """Each layer's attention cache in `cache`: its row of the run a scanned stack's cache holds it in, as the
    scan reads and writes it (`StackView.stored_layer`, the one-stage scan's view, `stage_sites`), or its
    own entry where no scan stacks a run."""
    sites = model.stage_sites(params, 1)
    return [sites[0].view.stored_layer(cache, index, "self_attn") if sites
            else cache[f"layers_{index}"]["self_attn"] for index in range(model.num_layers)]


def tables_of(model, params, cache, rows):
    """The page-table rows of `rows` in a paged cache's first layer."""
    return attention_caches(model, params, cache)[0]["page_table"][jnp.asarray(rows)]


def prefilled(model, params):
    """Rows 0 and 1 hold prompts of 3 and 5 tokens, rows 2 and 3 nothing."""
    prompts = jnp.asarray(np.random.default_rng(0).integers(1, VOCAB, (ROWS, 5)), jnp.int32)
    valid = jnp.zeros((ROWS, 5), bool).at[0, 2:].set(True).at[1].set(True)
    _, updated = model.apply({**params, "cache": cache_of(model, params, ROWS)}, prompts,
                             attention_mask=valid, decode=True, mutable=["cache"])
    return updated["cache"]


FEATURES = {"plain": {}, "no qk norm": {"qk_norm": False}, "projection norm": {"qk_norm_scope": "projection"},
            "softcap": {"attn_logit_softcap": 5.0}, "output gate": {"output_gate": True},
            "attention scale": {"attention_scale": 0.3}, "partial rope": {"partial_rotary_factor": 0.5},
            "exclusive, no rope": {"mixer": AttentionMixer(nope=True, exclusive_self_attention=True)},
            "sinks": {"attention_sinks": True},
            "window": {"layer_types": ("local", "global"),
                       "kinds": {"local": LayerKind(window=3), "global": LayerKind()}},
            "int8 cache": {"quantized": "int8"}, "fp8 cache": {"quantized": "float8_e4m3fn"}}
"""Each attention feature the mixed call takes; a `quantized` one the cache's (`KVCache.quantized`)."""


def featured(feature: str, **layout) -> dict:
    """The tiny decoder's overrides for `feature` (`FEATURES`), its cache laid out by `layout` and the
    feature's."""
    overrides = dict(FEATURES[feature])
    quantized = overrides.pop("quantized", None)
    if layout or quantized:
        overrides["kv_cache"] = KVCache(**layout, quantized=quantized)
    return overrides


def _separate_cases() -> list:
    """Every feature once, on a dense or paged cache and continuing or not by turns, and the sinks, which went
    red on every cache and continuation at once (one event), on each (`FEATURES`)."""
    cases = [(feature, index % 2 == 0, bool(index // 2 % 2)) for index, feature in enumerate(FEATURES)
             if feature != "sinks"]
    cases += [("sinks", continuing, paged) for continuing in (True, False) for paged in (False, True)]
    return [pytest.param(continuing, feature, paged,
                         id=f"{feature}-{continuing}-{'paged' if paged else 'dense'}")
            for feature, continuing, paged in cases]


FEEDS = jnp.asarray([True, True, False, False])
"""The rows a mixed attention call decodes beside its admitted piece: rows 0 and 1."""
PROMPT_VALID = jnp.asarray([False, False, True, True, True, True])
"""Row 3's four-token prompt, left-padded to the piece's width as admission pads it."""
MIXED_WIDER = ("no qk norm", "softcap", "attention scale", "exclusive, no rope")
MIXED_SEEDS = {feature: 32 if feature in MIXED_WIDER else 8 for feature in FEATURES}
"""Each attention feature's declared draws of the mixed call against its separate calls (`seeds_for`'s,
paired, on an AMD host, the most a host asked)."""


def mixed_attention_step(model, continuing: bool, paged: bool):
    """One mixed call over rows 0 and 1's tokens and row 3's prompt, from the prompts `prefilled` left: rows 0
    and 1's logits, row 3's last, each layer's cursors and, where the cache holds its keys and values as
    floats (not paged, not quantized), rows 0, 1 and 3's written and what row 2's, which nothing feeds, moved
    by. The prompt is one piece beside a padding piece, or where a piece may go on from others (`continuing`)
    two that follow one another, the second reading the keys the call writes for the first."""
    def run(params, fed, prompt):
        cache = prefilled(model, params)
        if continuing:
            held = jnp.arange(WIDTH) >= WIDTH - 2
            pieces, real = jnp.concatenate([jnp.roll(prompt, 2), prompt]), jnp.concatenate([held, held])
            slots, cursors, last = [3, 3], [0, 2], 5
        else:
            pieces, real = (jnp.concatenate([side, jnp.zeros_like(side)]) for side in (prompt, PROMPT_VALID))
            slots, cursors, last = [3, ROWS], [0, 0], 4
        tokens = jnp.concatenate([jnp.where(FEEDS, fed, 0), jnp.where(real, pieces, 0)])[None]
        valid = jnp.concatenate([FEEDS, real])[None]
        picked = jnp.asarray([[0, 1, 2, 3, ROWS + WIDTH - 1, ROWS + 2 * WIDTH - 1]])
        (_, logits), mixed = model.apply(
            {**params, "cache": cache}, tokens, picked, coordinates=coordinates(valid.shape, valid=valid),
            decode=True, mutable=["cache"],
            admitted=Admitted(slots=jnp.asarray(slots), cursors=jnp.asarray(cursors), continuing=continuing,
                              tables=tables_of(model, params, cache, [3, 3 if continuing else 0])
                              if paged else None),
            method=CausalTransformer.states_and_logits_at)
        before, after = (attention_caches(model, params, held) for held in (cache, mixed["cache"]))
        written = [{name: (layer[name][:2], layer[name][3, :4], layer[name][2] - prior[name][2])
                    for name in ("cached_key", "cached_value")}
                   for layer, prior in zip(after, before, strict=True)]
        return {"decoded": logits[0, :2], "admitted": logits[0, last],
                "cursors": [layer["cache_index"].astype(float) for layer in after],
                "written": [] if paged or model.kv_cache.quantized else written}
    return run


def separate_attention_steps(model, paged: bool):
    """The same as a decode call over the rows and a prefill of row 3's prompt alone, as
    `mixed_attention_step` reads it, row 2 moved by nothing."""
    def run(params, fed, prompt):
        cache = prefilled(model, params)
        decoded, stepped = model.apply({**params, "cache": cache}, jnp.where(FEEDS, fed, 0)[:, None],
                                       attention_mask=FEEDS[:, None], decode=True, mutable=["cache"])
        alone, admitted = model.apply({**params, "cache": cache_of(model, params, 1)},
                                      jnp.where(PROMPT_VALID, prompt, 0)[None],
                                      attention_mask=PROMPT_VALID[None], decode=True, mutable=["cache"])
        layers = list(zip(attention_caches(model, params, stepped["cache"]),
                          attention_caches(model, params, admitted["cache"]), strict=True))
        written = [{name: (rows[name][:2], one[name][0, :4], jnp.zeros_like(rows[name][2]))
                    for name in ("cached_key", "cached_value")} for rows, one in layers]
        return {"decoded": decoded[:2, 0], "admitted": alone[0, -1],
                "cursors": [jnp.concatenate([rows["cache_index"][:3], one["cache_index"]]).astype(float)
                            for rows, one in layers],
                "written": [] if paged or model.kv_cache.quantized else written}
    return run


def attention_draw(model):
    """A draw's weights and tokens: rows 0 and 1's fed tokens (four, the idle rows' unread) and row 3's
    prompt (six, its padding's unread)."""
    initialized = jax.jit(model.init)

    def draw(seed):
        rng = np.random.default_rng([0x3A1, seed])
        return (initialized(jax.random.key(seed), jnp.zeros((1, 4), jnp.int32)),
                jnp.asarray(rng.integers(1, VOCAB, ROWS), jnp.int32),
                jnp.asarray(rng.integers(1, VOCAB, WIDTH), jnp.int32))
    return draw


@attending("reference")
@pytest.mark.parametrize(("continuing", "feature", "paged"), _separate_cases())
def test_a_mixed_call_decodes_and_prefills_as_the_separate_calls_do(continuing, feature, paged):
    """Rows 0 and 1 decode a token each while row 3 is admitted with a four-token prompt (left-padded to the
    piece's width, as admission pads), one piece that starts the row and reads its own keys, a padding piece
    beside it, or two pieces of the one call that read the row's cache, the second going on from the first,
    under each attention feature the mixed call takes, over a dense cache or a page pool (row 3 writing
    through its own pages): rows 0 and 1's logits, row 3's last and the keys and values the call writes for
    them (a float cache's) are check 1's against a decode call over the rows and a prefill of row 3 alone,
    the truth those calls in float64; each layer's cursors are theirs exactly, and row 2, which nothing
    feeds, is as the prompts left it, bit for bit."""
    from arm_forms import dew_path
    from model_support import float64_twin
    from reference_error import assert_as_exact

    model = tiny(**featured(feature, **({"page_size": 4, "pages": ROWS * 4} if paged else {})))

    def exact(outcome, _):
        for cursors in outcome["cursors"]:
            np.testing.assert_array_equal(cursors, [4, 6, 0, 4])
        for *_, moved in (kept for written in outcome["written"] for kept in written.values()):
            assert not np.any(np.asarray(moved))

    assert_as_exact(jax.jit(mixed_attention_step(model, continuing, paged)),
                    dew_path(jax.jit(separate_attention_steps(model, paged))), attention_draw(model),
                    f"a mixed call under {feature} against its separate calls",
                    seeds=MIXED_SEEDS[feature],
                    truth_fn=separate_attention_steps(float64_twin(model), paged), held=exact)


RECURRENT = {
    "gated delta net": {"class": "gated_delta_net", "fields": {
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 6,
        "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}},
    "kimi delta attention": {"class": "kimi_delta_attention", "fields": {
        "linear_num_heads": 2, "linear_head_dim": 8, "linear_conv_kernel_dim": 4}},
    "mamba": {"class": "mamba", "fields": {"intermediate_size": 32, "state_size": 4, "time_step_rank": 2,
                                           "chunk_size": 4}},
    "mamba2": {"class": "mamba2", "fields": {"num_heads": 4, "head_dim": 8, "state_size": 8, "n_groups": 1,
                                             "chunk_size": 4}},
    "mamba3": {"class": "mamba3", "fields": {"head_dim": 8, "state_size": 8, "mimo_rank": 2,
                                             "chunk_size": 4}},
    "lightning": {"class": "lightning_attention", "fields": {"num_hidden_layers": 2, "block_size": 4}},
    "short conv": {"class": "short_conv", "fields": {"conv_L_cache": 3}},
    "biased short conv": {"class": "short_conv", "fields": {"conv_L_cache": 3, "conv_bias": True,
                                                             "padding_holds_bias": True}},
    "memory": InContextMemoryMixer(InContextMemory(
        network=MLPMemory(hidden=(16,)), heads=2, head_features=8, chunk=4, normalize=True,
        learning_rate=Gate(scale=0.1), momentum=Gate(), retention=Gate(bias=-2.0))),
    "linear memory": InContextMemoryMixer(layer("delta_rule")),
}
"""Each recurrent kind a server's mixed call runs (row 5321), small: each holds a row's own state, a memory
(Mamba-3's carry its four leaves) and a convolution's history, lightning's a memory alone and the short
convolution's a history alone; a biased one also whether its row consumed a token, so a prompt's leading
padding holds its projections' bias (LFM2's); an in-context memory (Titans' MLP, its moving weights and
momentum a tree a head, and a linear one on the shared recurrence, its state and W_0's kept share) each row's
count of its document's tokens beside them."""

STATE_ROWS, PIECE = 5, 5
HISTORY = jnp.asarray([6, 5, 4, 0, 3])
"""Each row's tokens before the step: row 0 decodes its seventh, row 1 idles over five, row 2's former
occupant's four precede a fresh request, row 3 holds none and idles, row 4's first piece of three precedes
its second. Each left-padded to six."""
HISTORY_VALID = jnp.arange(6)[None, :] >= 6 - HISTORY[:, None]
FEEDING = jnp.asarray([True, False, False, False, False])
ADMITTED = Admitted(slots=jnp.asarray([4, 2, STATE_ROWS]), cursors=jnp.asarray([3, 0, 0]), continuing=True)
"""Row 4's second piece continuing its three tokens, then row 2's fresh one, then a padding piece: slots out
of order and apart, one a former occupant's."""
PIECE_VALID = jnp.asarray([[False, True, True, True, True], [False, False, True, True, True],
                           [False] * PIECE])
"""Each piece's real tokens, left-padded as admission pads them: row 4's four, row 2's three."""
FOLLOWING = jnp.asarray([True, False, True, False, True])
"""The rows the step after it feeds: row 0's next token and each admitted row's first."""
STATE_SEEDS = 8
"""Each kind's declared draws of the mixed step against its separate calls (`seeds_for`'s, sized on armada
at 0447098c95)."""


def recurrent(kind: str) -> CausalTransformer:
    """The tiny decoder every layer of which is `kind`'s (`RECURRENT`)."""
    return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, num_kv_heads=2,
                             head_dim=8, mlp_features=32, max_seq_len=32, dtype="float32",
                             mixer=RECURRENT[kind])


def rows_of(cache, rows):
    """`cache`'s rows `rows`, each leaf's on its own row axis (`row_axis`)."""
    from dew.nn.kv_cache import row_axis

    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.take(leaf, jnp.asarray(rows), axis=row_axis(path)), cache)


def seated(cache, rows: dict):
    """`cache` with each of `rows`' caches of one row set at its row (`row_axis`)."""
    from dew.nn.kv_cache import row_axis

    for row, one in rows.items():
        cache = jax.tree_util.tree_map_with_path(
            lambda path, leaf, given, row=row: leaf.at[(slice(None),) * row_axis(path) + (row,)].set(
                given[(slice(None),) * row_axis(path) + (0,)]), cache, one)
    return cache


def stepped_after(model, params, logits, cache, following):
    """A step's outcome: its logits, the cache's every leaf (a count or a flag as the float that holds it
    exactly), and the logits of the step after it feeding `following` to the rows `FOLLOWING` names, from
    that cache."""
    after, _ = model.apply({**params, "cache": cache}, following[:, None], attention_mask=FOLLOWING[:, None],
                           decode=True, mutable=["cache"])
    state = {jax.tree_util.keystr(path): leaf if jnp.issubdtype(leaf.dtype, jnp.floating)
             else leaf.astype(float) for path, leaf in jax.tree_util.tree_leaves_with_path(cache)}
    return {"logits": logits, "next": after[jnp.flatnonzero(FOLLOWING, size=3), 0], "state": state}


def history_cache(model, params, history):
    """The rows' cache holding `history`'s tokens as `HISTORY` lays them, left-padded."""
    _, held = model.apply({**params, "cache": cache_of(model, params, STATE_ROWS)}, history,
                          attention_mask=HISTORY_VALID, decode=True, mutable=["cache"])
    return held["cache"]


def idle_moved(before, after):
    """What the rows a step leaves idle (1 and 3) moved by between its caches `before` and `after`."""
    return jax.tree.map(lambda prior, leaf: leaf.astype(float) - prior.astype(float),
                        rows_of(before, [1, 3]), rows_of(after, [1, 3]))


def mixed_state_step(model):
    """The mixed call over the rows (`ADMITTED`), as `stepped_after` reads it, with what the idle rows moved
    by (`idle_moved`)."""
    def run(params, history, fed, pieces, following):
        cache = history_cache(model, params, history)
        tokens = jnp.concatenate([jnp.where(FEEDING, fed, 0), pieces.reshape(-1),
                                  jnp.zeros(PIECE, jnp.int32)])[None]
        valid = jnp.concatenate([FEEDING, PIECE_VALID.reshape(-1)])[None]
        picked = jnp.asarray([[0, STATE_ROWS + PIECE - 1, STATE_ROWS + 2 * PIECE - 1]])
        (_, logits), held = model.apply(
            {**params, "cache": cache}, tokens, picked, coordinates=coordinates(valid.shape, valid=valid),
            decode=True, mutable=["cache"], admitted=ADMITTED, method=CausalTransformer.states_and_logits_at)
        return {**stepped_after(model, params, logits[0], held["cache"], following),
                "idle": idle_moved(cache, held["cache"])}
    return run


def separate_state_steps(model):
    """The same step as its separate calls: the rows' decode call, row 2's prompt over a fresh row and row
    4's over its own, each written to its row; as `mixed_state_step` reads it, the idle rows moved by
    nothing."""
    def run(params, history, fed, pieces, following):
        cache = history_cache(model, params, history)
        decoded, stepped = model.apply({**params, "cache": cache}, fed[:, None],
                                       attention_mask=FEEDING[:, None], decode=True, mutable=["cache"])
        continued, carried = model.apply({**params, "cache": rows_of(cache, [4])}, pieces[0][None],
                                         attention_mask=PIECE_VALID[0][None], decode=True, mutable=["cache"])
        fresh, opened = model.apply({**params, "cache": cache_of(model, params, 1)}, pieces[1][None],
                                    attention_mask=PIECE_VALID[1][None], decode=True, mutable=["cache"])
        composed = seated(stepped["cache"], {4: carried["cache"], 2: opened["cache"]})
        logits = jnp.stack([decoded[0, 0], continued[0, -1], fresh[0, -1]])
        return {**stepped_after(model, params, logits, composed, following),
                "idle": jax.tree.map(jnp.zeros_like, idle_moved(cache, composed))}
    return run


BLOCK, KEPT = 3, jnp.asarray([2, 0, 0, 0, 0])
"""The tokens a speculative block's mixed call feeds a row, and how many of them each row keeps: the decoding
row (`FEEDING`) its first two."""
BLOCKS = {**RECURRENT, "attention": None, "windowed attention": None}
"""The layers a block's mixed call runs: each recurrent kind, and attention whole and under a window."""


def blocked(kind: str) -> CausalTransformer:
    """The tiny decoder of `kind` (`BLOCKS`)."""
    if kind in RECURRENT:
        return recurrent(kind)
    return tiny(max_seq_len=32, **({} if kind == "attention" else FEATURES["window"]))


def block_kept(before, after, steps, whole=None):
    """The rows' cache where each keeps its first `KEPT` tokens of a staged call from `before` to `after`
    (`staged_steps.committed`), the rows `whole` names the call's own."""
    from dew.nn.staged_steps import committed

    return committed(before, after, steps, KEPT, whole=whole)


def without_keys(outcome):
    """`stepped_after`'s outcome without the keys and values it leaves: a slot past a row's cursor holds
    whatever was written there last, a rejected token's or a former occupant's, which no call reads."""
    from dew.nn.kv_cache import POOLED

    state = {name: leaf for name, leaf in outcome["state"].items()
             if not any(f"'{pooled}'" in name for pooled in POOLED)}
    return {**outcome, "state": state}


def mixed_block_step(model):
    """The mixed call of a speculative block's verify (`BLOCK` tokens for the row that decodes) and the
    admitted pieces (`ADMITTED`), staged and committed, as `stepped_after` reads it."""
    import dataclasses

    from dew.nn.kv_cache import STAGED, staged

    drawn = STATE_ROWS * BLOCK
    picked = jnp.concatenate([jnp.arange(BLOCK), drawn + jnp.asarray([PIECE - 1, 2 * PIECE - 1])])[None]

    def run(params, history, fed, pieces, following):
        cache = history_cache(model, params, history)
        live = jnp.broadcast_to(FEEDING[:, None], fed.shape)
        tokens = jnp.concatenate([jnp.where(live, fed, 0).reshape(-1), pieces.reshape(-1),
                                  jnp.zeros(PIECE, jnp.int32)])[None]
        valid = jnp.concatenate([live.reshape(-1), PIECE_VALID.reshape(-1)])[None]
        with staged():
            (_, logits), held = model.apply(
                {**params, "cache": cache}, tokens, picked,
                coordinates=coordinates(valid.shape, valid=valid), decode=True, mutable=["cache", STAGED],
                admitted=dataclasses.replace(ADMITTED, fed=BLOCK),
                method=CausalTransformer.states_and_logits_at)
        seats = jnp.zeros(STATE_ROWS, bool).at[ADMITTED.slots].set(True, mode="drop")
        kept = block_kept(cache, held["cache"], held.get(STAGED, {}), seats)
        return without_keys(stepped_after(model, params, logits[0], kept, following))
    return run


def separate_block_steps(model):
    """The same as its separate calls: the rows' staged verify, committed, then each piece's own prefill
    written to its row."""
    from dew.nn.kv_cache import STAGED, staged

    def run(params, history, fed, pieces, following):
        cache = history_cache(model, params, history)
        with staged():
            decoded, held = model.apply({**params, "cache": cache}, fed,
                                        attention_mask=jnp.broadcast_to(FEEDING[:, None], fed.shape),
                                        decode=True, mutable=["cache", STAGED])
        continued, carried = model.apply({**params, "cache": rows_of(cache, [4])}, pieces[0][None],
                                         attention_mask=PIECE_VALID[0][None], decode=True, mutable=["cache"])
        fresh, opened = model.apply({**params, "cache": cache_of(model, params, 1)}, pieces[1][None],
                                    attention_mask=PIECE_VALID[1][None], decode=True, mutable=["cache"])
        kept = block_kept(cache, held["cache"], held.get(STAGED, {}))
        composed = seated(kept, {4: carried["cache"], 2: opened["cache"]})
        logits = jnp.concatenate([decoded[0], continued[0, -1:], fresh[0, -1:]])
        return without_keys(stepped_after(model, params, logits, composed, following))
    return run


@attending("reference")
@pytest.mark.parametrize("kind", list(BLOCKS))
def test_a_blocks_mixed_verify_and_prompts_compute_as_their_separate_calls_do(kind):
    """One staged mixed call over five rows (row 19031: a prompt admitted beside speculative blocks prefilled
    in a forward of its own): row 0 verifies a block of three tokens and keeps two, row 4's second piece
    continues its first, row 2's fresh prompt takes a slot a former occupant left, and a padding piece rides
    along. The block's three scores, the prompts' last, every state its commit leaves and the logits of the
    next step from it are check 1's against a staged verify over the rows and each prompt's own prefill, the
    truth those calls in float64."""
    from arm_forms import dew_path
    from model_support import float64_twin
    from reference_error import assert_as_exact

    model = blocked(kind)
    assert model.mixed_admission_refusal() is None
    assert_as_exact(jax.jit(mixed_block_step(model)), dew_path(jax.jit(separate_block_steps(model))),
                    state_draw(model, BLOCK), f"{kind}'s mixed verify against its separate calls",
                    seeds=STATE_SEEDS, truth_fn=separate_block_steps(float64_twin(model)))


FUSED = {
    "gated delta net": {"class": "gated_delta_net", "fields": {
        "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128}},
    "kimi delta attention": {"class": "kimi_delta_attention", "fields": {
        "linear_num_heads": 2, "linear_head_dim": 128, "linear_conv_kernel_dim": 4}},
    "mamba2": {"class": "mamba2", "fields": {"num_heads": 2, "head_dim": 64, "state_size": 128,
                                             "n_groups": 1, "chunk_size": 4}},
}
"""Each recurrent kind whose decode token one kernel takes whole, its conv, gates and update (and its gated
norm), at the heads' widths that kernel runs and as few of them as it shares a key between: interpreted, its
launches are nearly all the test's time."""


@attending("reference")
@pytest.mark.parametrize("fed", [1, BLOCK], ids=["one token", "a block"])
@pytest.mark.parametrize("kind", list(FUSED))
def test_a_mixed_calls_decoding_rows_run_the_token_kernel_their_own_decode_call_runs(kind, fed):
    """A server's mixed call (`ADMITTED`) over layers whose decode token is one launch (`delta_decode`'s
    fused kernel, Rime's staged step, at an H100 assumed off a GPU, where its launch lowers to its
    composite's meaning), the decoding row's one token or a speculative block's three of
    which it keeps two: its rows run that kernel as their own decode call does, once a layer whatever they
    feed, a block's state folded from its tokens' steps as it commits, beside the pieces' prefill; and the
    step's logits, every state it leaves and the next step's logits are check 1's against the separate
    calls, the truth those calls in float64: each kind writes its state by its own rule, its single token's
    as well as its block's (row 19836)."""
    from arm_forms import dew_path
    from delta_decode_matrix import REFERENCES
    from generation_support import interprets
    from model_support import float64_twin
    from reference_error import assert_as_exact

    from dew.nn.kernels import generation

    # One layer: the kernel and the state it writes are a layer's own.
    model = recurrent(kind).clone(mixer=FUSED[kind], num_layers=1)
    mixed, separate = ((mixed_state_step, separate_state_steps) if fed == 1
                       else (mixed_block_step, separate_block_steps))
    draw = state_draw(model, *(() if fed == 1 else (fed,)))

    def token_kernels(step) -> list[str]:
        """The kernels `step`'s decode tokens select, the next step's among them, a layer's trace each."""
        with generation.routes() as routes:
            jax.eval_shape(lambda *operands: step(model)(*operands), *draw(0))
        return [route.kernel for route in routes if route.choice == "delta_decode"]

    def truth(*operands):
        with generation.chosen(delta_decode="xla"):
            return separate(float64_twin(model))(*operands)

    # The other choices a token reaches at their references, as the decode matrix's cells run them.
    with generation.assumed("sm90" if interprets() else None), generation.chosen(delta_decode="fused",
                                                                                **REFERENCES):
        found = token_kernels(mixed)
        assert set(found) == {"fused"} and found == token_kernels(separate), found
        assert_as_exact(jax.jit(mixed(model)), dew_path(jax.jit(separate(model))), draw,
                        f"{kind}'s mixed call of {fed} tokens a row through its token kernel",
                        seeds=STATE_SEEDS, truth_fn=truth)


def state_draw(model, *block: int):
    """A draw's weights and tokens: the rows' history, the fed tokens (`block` of them a row where given), the
    two pieces and the next step's."""
    initialized = jax.jit(model.init)

    def draw(seed):
        rng = np.random.default_rng([0x5321, seed])

        def ids(*shape):
            return jnp.asarray(rng.integers(1, VOCAB, shape), jnp.int32)

        return (initialized(jax.random.key(seed), jnp.zeros((1, 4), jnp.int32)), ids(STATE_ROWS, 6),
                ids(STATE_ROWS, *block), ids(2, PIECE), ids(STATE_ROWS))
    return draw


@attending("reference")
@pytest.mark.parametrize("kind", list(RECURRENT))
def test_a_recurrent_mixed_call_continues_each_rows_state_as_its_separate_calls_do(kind):
    """One mixed call over five rows (`ADMITTED`): row 0 decoding its seventh token, row 1 idle over five,
    row 4's second piece continuing the state and convolution history its first left, row 2's fresh
    prompt in the slot a former occupant's four tokens left, and a padding piece. Its logits, every leaf of
    its cache (each row's, the idle rows' among them) and the logits of the next step from that cache are
    check 1's against the separate calls' (the rows' decode call, row 2's prompt over a fresh row and row 4's
    over its own, each written to its row: Dew's own path), the truth those calls in float64; each row's
    count is theirs exactly, and the idle rows' leaves are as the history left them, bit for bit."""
    from arm_forms import dew_path
    from model_support import float64_twin
    from reference_error import assert_as_exact

    model = recurrent(kind)
    assert model.mixed_admission_refusal() is None

    def exact(outcome, _):
        for path, moved in jax.tree_util.tree_leaves_with_path(outcome["idle"]):
            assert not np.any(np.asarray(moved)), jax.tree_util.keystr(path)

    assert_as_exact(jax.jit(mixed_state_step(model)), dew_path(jax.jit(separate_state_steps(model))),
                    state_draw(model), f"{kind}'s mixed call against its separate calls", seeds=STATE_SEEDS,
                    truth_fn=separate_state_steps(float64_twin(model)), held=exact)


