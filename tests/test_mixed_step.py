"""A serving step's mixed cached call (`dew.nn.inputs.Admitted`): one forward
over the decoding rows' tokens and the admitted prompts computes what a
decode call and a separate prefill compute."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn, traverse_util
from memory_support import layer
from model_support import TINY_DECODER, attending

from dew.batch import coordinates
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


@pytest.mark.parametrize(("continuing", "feature", "paged"), _separate_cases())
def test_a_mixed_call_decodes_and_prefills_as_the_separate_calls_do(continuing, feature, paged):
    """Rows 0 and 1 decode a token each while row 3 is admitted with a
    four-token prompt (left-padded to the piece's width, as admission pads)
    and a padding piece rides along: the logits and every cache row match a
    decode call over the rows and a prefill of row 3 alone, whether the
    piece reads its row's cache or, starting the row, its own keys, under
    each attention feature the mixed call takes, over a dense cache or a
    page pool (row 3 writing through its own pages)."""
    model = tiny(**featured(feature, **({"page_size": 4, "pages": ROWS * 4} if paged else {})))
    params = model.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    cache = prefilled(model, params)
    fed = jnp.asarray([7, 9, 0, 0], jnp.int32)
    feeding = jnp.asarray([True, True, False, False])
    prompt = jnp.asarray([0, 0, 11, 12, 13, 14], jnp.int32)
    tokens = jnp.concatenate([fed, prompt, jnp.zeros(WIDTH, jnp.int32)])[None]
    valid = jnp.concatenate([feeding, prompt > 0, jnp.zeros(WIDTH, bool)])[None]
    picked = jnp.asarray([[0, 1, 2, 3, ROWS + WIDTH - 1, ROWS + 2 * WIDTH - 1]])
    (_, logits), mixed = model.apply(
        {**params, "cache": cache}, tokens, picked, coordinates=coordinates(valid.shape, valid=valid),
        decode=True, mutable=["cache"],
        admitted=Admitted(slots=jnp.asarray([3, ROWS]), cursors=jnp.asarray([0, 0]), continuing=continuing,
                          tables=tables_of(model, params, cache, [3, 0]) if paged else None),
        method=CausalTransformer.states_and_logits_at)

    decoded, stepped = model.apply({**params, "cache": cache}, fed[:, None], attention_mask=feeding[:, None],
                                   decode=True, mutable=["cache"])
    alone, admitted = model.apply({**params, "cache": cache_of(model, params, 1)}, prompt[None],
                                  attention_mask=(prompt > 0)[None], decode=True, mutable=["cache"])
    np.testing.assert_allclose(logits[0, :2], decoded[:2, 0], atol=2e-5)
    np.testing.assert_allclose(logits[0, 4], alone[0, -1], atol=2e-5)
    layers = zip(*(attention_caches(model, params, held)
                   for held in (mixed["cache"], stepped["cache"], admitted["cache"], cache)), strict=True)
    for attention, decoded_layer, alone_layer, before in layers:
        np.testing.assert_array_equal(attention["cache_index"], [4, 6, 0, 4])
        if paged or "quantized" in FEATURES[feature]:
            continue  # the pool's pages or codes: the logits read them, and `cache_index` is checked
        for name in ("cached_key", "cached_value"):
            written = np.asarray(attention[name])
            np.testing.assert_allclose(written[:2], np.asarray(decoded_layer[name])[:2], atol=2e-6)
            np.testing.assert_allclose(written[3, :4], np.asarray(alone_layer[name])[0, :4], atol=2e-6)
            np.testing.assert_array_equal(written[2], before[name][2])


WIDE = {"head_dim": 64, "max_seq_len": 128, "dtype": jnp.bfloat16}
"""The template's decode at head width 64 over 128 slots a row, bf16: what its Mosaic mainloop takes."""


@attending("xla")
@pytest.mark.parametrize(("continuing", "paged", "feature"), [
    (True, False, "plain"), (False, True, "plain"), (True, True, "sinks"), (False, False, "window"),
    (True, True, "int8 cache")],
    ids=["True-dense-plain", "False-paged-plain", "True-paged-sinks", "False-dense-window",
         "True-paged-int8 cache"])
def test_a_mixed_call_through_one_template_work_list_is_on_par_interpreted(continuing, paged, feature):
    """On an H100 (assumed, interpreted), a mixed call's attention runs as one work list through the
    attention template (`AttentionMixer._worked`): rows 0 and 1 decoding, row 3 admitted with a
    four-token prompt and a padding piece, over a dense cache or pages of 16 slots, plain, with sinks or
    under a sliding window, its logits on par with the same call on xla's two calls (check 1), the truth
    the model in float64."""
    from model_support import float64_twin
    from reference_error import assert_as_exact

    from dew.nn.kernels import generation

    layout = {"page_size": 16, "pages": ROWS * 8} if paged else {}
    fed = jnp.asarray([7, 9, 0, 0], jnp.int32)
    prompt = jnp.asarray([0, 0, 11, 12, 13, 14], jnp.int32)
    tokens = jnp.concatenate([fed, prompt, jnp.zeros(WIDTH, jnp.int32)])[None]
    valid = jnp.concatenate([fed > 0, prompt > 0, jnp.zeros(WIDTH, bool)])[None]
    picked = jnp.asarray([[0, 1, ROWS + WIDTH - 1]])

    def mixed(model):
        def logits(params):
            cache = prefilled(model, params)
            tables = tables_of(model, params, cache, [3, 0]) if paged else None
            admitted = Admitted(slots=jnp.asarray([3, ROWS]), cursors=jnp.asarray([0, 0]),
                                continuing=continuing, tables=tables)
            # An H100's choices interpreted on this CPU (`generation.assumed`'s `interpreted`: a prompt's mask
            # takes xla, cuDNN running on no GPU this process places), its norms', feed-forwards' and decode
            # rows' Pallas kernels aside (this host interprets the attention template's alone).
            with (generation.assumed("sm90", interpreted=True),
                  generation.chosen(rms_norm="xla", swiglu="xla", decode="xla", paged_decode="gathered")):
                return model.apply({**params, "cache": cache}, tokens, picked, decode=True, mutable=["cache"],
                                   coordinates=coordinates(valid.shape, valid=valid), admitted=admitted,
                                   method=CausalTransformer.states_and_logits_at)[0][1]
        return logits

    model = tiny(**WIDE, **featured(feature, **layout))

    def draw(seed):
        return (model.init(jax.random.key(seed), jnp.zeros((1, 4), jnp.int32)),)

    assert_as_exact(jax.jit(mixed(model)), jax.jit(mixed(model.clone())), draw,
                    f"mixed call through one work list {'paged' if paged else 'dense'}", seeds=8,
                    truth_fn=mixed(float64_twin(model.clone())))



def test_a_mixed_call_stating_its_keys_validity_is_refused():
    """A serving step's mixed call reads each row's cache as a decode step does, its rows' caches its
    whole visibility, so a call that also hides keys (`AttentionMetadata.key_valid`) is refused
    (`AttentionMixer.honours`), as its pairwise mask would be, rather than run reading the keys it hides."""
    model = tiny()
    params = model.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    cache = prefilled(model, params)
    tokens = jnp.concatenate([jnp.asarray([7, 9, 0, 0, 0, 0, 11, 12, 13, 14], jnp.int32),
                              jnp.zeros(WIDTH, jnp.int32)])[None]
    valid = tokens > 0
    with pytest.raises(ValueError):
        model.apply({**params, "cache": cache}, tokens, jnp.asarray([[0, 1]]),
                    coordinates=coordinates(valid.shape, valid=valid), decode=True, mutable=["cache"],
                    attention_key_valid=valid.at[0, 6].set(False),
                    admitted=Admitted(slots=jnp.asarray([3, ROWS]), cursors=jnp.asarray([0, 0]),
                                      continuing=True),
                    method=CausalTransformer.states_and_logits_at)

REFUSALS = {"plain": {}, "alibi": {"position_embedding": "alibi"}, "shared keys": {"kv_shared_layers": (1,)},
            "grouped pool": {"kv_cache": KVCache(page_size=4, pages=ROWS * 4, groups=2)}}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_model_says_whether_its_layers_run_the_mixed_call_as_they_do(case):
    """The model answers for every layer it builds, unbound and untraced
    (`mixed_admission_refusal`): it names a reason exactly where a layer's
    mixed call refuses to run, and None where the call runs. ALiBi, shared
    keys and a pool split into groups are refused; plain attention runs."""
    model = tiny(**REFUSALS[case])
    refusal = model.mixed_admission_refusal()
    params = model.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    cache = prefilled(model, params)
    tokens = jnp.zeros((1, ROWS + WIDTH), jnp.int32)
    valid = jnp.zeros((1, ROWS + WIDTH), bool).at[0, :2].set(True)

    def mixed():
        return model.apply({**params, "cache": cache}, tokens, jnp.asarray([[0, 1]]),
                           coordinates=coordinates(valid.shape, valid=valid), decode=True, mutable=["cache"],
                           admitted=Admitted(slots=jnp.asarray([ROWS]), cursors=jnp.asarray([0])),
                           method=CausalTransformer.states_and_logits_at)

    assert (refusal is None) == (case == "plain")
    if refusal is None:
        mixed()
    else:
        with pytest.raises(ValueError):
            mixed()


def test_a_mixed_call_carrying_a_pairwise_mask_is_refused_by_name():
    """A mixed call's rows read their caches as a decode step does, which is
    its whole visibility, so a pairwise mask beside it, which a cached call
    would apply, is refused by name rather than run without it."""
    model = tiny()
    params = model.init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
    cache = prefilled(model, params)
    tokens = jnp.zeros((1, ROWS + WIDTH), jnp.int32)
    valid = jnp.zeros((1, ROWS + WIDTH), bool).at[0, :2].set(True)
    with pytest.raises(ValueError):
        model.apply({**params, "cache": cache}, tokens, jnp.asarray([[0, 1]]),
                    coordinates=coordinates(valid.shape, valid=valid),
                    attention_pairwise_mask=jnp.ones((1, ROWS + WIDTH, ROWS + WIDTH), bool), decode=True,
                    mutable=["cache"], admitted=Admitted(slots=jnp.asarray([ROWS]), cursors=jnp.asarray([0])),
                    method=CausalTransformer.states_and_logits_at)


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
    """A step's outcome: its logits, the cache's every floating leaf, and the logits of the step after it
    feeding `following` to the rows `FOLLOWING` names, from that cache."""
    after, _ = model.apply({**params, "cache": cache}, following[:, None], attention_mask=FOLLOWING[:, None],
                           decode=True, mutable=["cache"])
    state = {jax.tree_util.keystr(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(cache)
             if jnp.issubdtype(leaf.dtype, jnp.floating)}
    return {"logits": logits, "next": after[jnp.flatnonzero(FOLLOWING, size=3), 0], "state": state}


def history_cache(model, params, history):
    """The rows' cache holding `history`'s tokens as `HISTORY` lays them, left-padded."""
    _, held = model.apply({**params, "cache": cache_of(model, params, STATE_ROWS)}, history,
                          attention_mask=HISTORY_VALID, decode=True, mutable=["cache"])
    return held["cache"]


def mixed_state_step(model, *, kept: bool = False):
    """The mixed call over the rows (`ADMITTED`), as `stepped_after` reads it; with `kept`, the rows' cache
    before it and after it, one program's."""
    def run(params, history, fed, pieces, following):
        cache = history_cache(model, params, history)
        tokens = jnp.concatenate([jnp.where(FEEDING, fed, 0), pieces.reshape(-1),
                                  jnp.zeros(PIECE, jnp.int32)])[None]
        valid = jnp.concatenate([FEEDING, PIECE_VALID.reshape(-1)])[None]
        picked = jnp.asarray([[0, STATE_ROWS + PIECE - 1, STATE_ROWS + 2 * PIECE - 1]])
        (_, logits), held = model.apply(
            {**params, "cache": cache}, tokens, picked, coordinates=coordinates(valid.shape, valid=valid),
            decode=True, mutable=["cache"], admitted=ADMITTED, method=CausalTransformer.states_and_logits_at)
        return (cache, held["cache"]) if kept else stepped_after(model, params, logits[0], held["cache"],
                                                                  following)
    return run


def separate_state_steps(model, *, kept: bool = False):
    """The same step as its separate calls: the rows' decode call, row 2's prompt over a fresh row and row
    4's over its own, each written to its row; as `stepped_after` reads it, or with `kept` its cache."""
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
        return composed if kept else stepped_after(model, params, logits, composed, following)
    return run


def state_draw(model):
    """A draw's weights and tokens: the rows' history, the fed tokens, the two pieces and the next step's."""
    def draw(seed):
        rng = np.random.default_rng([0x5321, seed])

        def ids(*shape):
            return jnp.asarray(rng.integers(1, VOCAB, shape), jnp.int32)

        return (model.init(jax.random.key(seed), jnp.zeros((1, 4), jnp.int32)), ids(STATE_ROWS, 6),
                ids(STATE_ROWS), ids(2, PIECE), ids(STATE_ROWS))
    return draw


@attending("reference")
@pytest.mark.parametrize("kind", list(RECURRENT))
def test_a_recurrent_mixed_call_continues_each_rows_state_as_its_separate_calls_do(kind):
    """One mixed call over five rows (`ADMITTED`): row 0 decoding its seventh token, row 1 idle over five,
    row 4's second piece continuing the state and convolution history its first left, row 2's fresh
    prompt in the slot a former occupant's four tokens left, and a padding piece. Its logits, every
    floating leaf of its cache (each row's, the idle rows' among them) and the logits of the next step from
    that cache are check 1's against the separate calls' (the rows' decode call, row 2's prompt over a fresh
    row and row 4's over its own, each written to its row: Dew's own path), the truth those calls in
    float64; each row's count is theirs exactly, and the idle rows' cache leaves are as the history left
    them in the same program, bit for bit."""
    from arm_forms import dew_path
    from model_support import float64_twin
    from reference_error import assert_as_exact

    model = recurrent(kind)
    assert model.mixed_admission_refusal() is None
    draw = state_draw(model)
    (before, held), apart = (jax.jit(step(model, kept=True))(*draw(0)) for step in (mixed_state_step,
                                                                                    separate_state_steps))
    idle, untouched = (rows_of(cache, [1, 3]) for cache in (held, before))
    for (path, leaf), other in zip(jax.tree_util.tree_leaves_with_path(held), jax.tree.leaves(apart),
                                   strict=True):
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            np.testing.assert_array_equal(leaf, other, err_msg=jax.tree_util.keystr(path))
    for (path, leaf), prior in zip(jax.tree_util.tree_leaves_with_path(idle), jax.tree.leaves(untouched),
                                   strict=True):
        np.testing.assert_array_equal(leaf, prior, err_msg=jax.tree_util.keystr(path))
    assert_as_exact(jax.jit(mixed_state_step(model)), dew_path(jax.jit(separate_state_steps(model))), draw,
                    f"{kind}'s mixed call against its separate calls", seeds=STATE_SEEDS,
                    truth_fn=separate_state_steps(float64_twin(model)))


@pytest.mark.parametrize("kind", list(RECURRENT))
def test_a_recurrent_mixed_call_runs_each_projection_once_over_its_one_row(kind):
    """Every projection a recurrent layer's mixer holds (each of its modules with a kernel: Mamba's step
    projection, B and C among them) runs once in the mixed call, over the call's one row of every row's
    token and every piece's (`ADMITTED`), as attention's do, and so does every other module the mixer calls
    on its tokens: the rows' recurrences run apart (`dew.nn.kv_cache.AdmittedRows`), what reads a token alone
    together."""
    model = recurrent(kind)
    draw = state_draw(model)
    calls = []

    def counted(next_fun, args, kwargs, context):
        path = context.module.path
        if (context.method_name == "__call__" and "self_attn" in path[:-1] and args
                and getattr(args[0], "ndim", 0) == 3):
            calls.append((path, args[0].shape[:2]))
        return next_fun(*args, **kwargs)

    params, history, fed, pieces, _ = draw(0)
    cache = history_cache(model, params, history)
    tokens = jnp.concatenate([fed, pieces.reshape(-1), jnp.zeros(PIECE, jnp.int32)])[None]
    valid = jnp.concatenate([FEEDING, PIECE_VALID.reshape(-1)])[None]
    with nn.intercept_methods(counted):
        jax.eval_shape(lambda params, cache: model.apply(
            {**params, "cache": cache}, tokens, jnp.zeros((1, 1), jnp.int32),
            coordinates=coordinates(valid.shape, valid=valid), decode=True, mutable=["cache"],
            admitted=ADMITTED, method=CausalTransformer.states_and_logits_at), params, cache)
    # A memory's heads are the networks its state steps, a row's own, not projections of the call's tokens.
    projections = {path[-2] for path in traverse_util.flatten_dict(nn.unbox(params)["params"])
                   if path[-1] == "kernel" and "self_attn" in path
                   and not any(str(name).startswith("head_") for name in path)}
    paths = [path for path, _ in calls]
    assert projections and projections <= {path[-1] for path in paths}, (projections, paths)
    assert len(paths) == len(set(paths)), paths
    assert {shape for _, shape in calls} == {(1, STATE_ROWS + 3 * PIECE)}
