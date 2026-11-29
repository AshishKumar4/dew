"""A serving step's mixed cached call (`dew.nn.inputs.Admitted`): one forward
over the decoding rows' tokens and the admitted prompts computes what a
decode call and a separate prefill compute."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import TINY_DECODER, attending

from dew.batch import coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.inputs import Admitted
from dew.nn.kv_cache import KVCache
from dew.nn.mixers import AttentionMixer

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


@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
@pytest.mark.parametrize("continuing", [True, False])
@pytest.mark.parametrize("feature", list(FEATURES))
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
@pytest.mark.parametrize("feature", ["plain", "sinks", "window", "int8 cache"])
@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
@pytest.mark.parametrize("continuing", [True, False])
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
