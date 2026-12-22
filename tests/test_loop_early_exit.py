"""Looped decoders that compute only what they need (theme M70): a loop's exits stop its passes, a gate
on the block's output runs the coda once, rows exit whole and leave the batch a pass computes over, a
cached call keeps each row's exiting pass's cache, and a block's providers publish across the loop's parts
(Gemma 4's shared keys and values)."""

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import (
    TINY_DECODER,
    allocated_cache,
    attending,
    decode_steps,
    model_draw,
    with_logit_cotangent,
)
from reference_error import assert_as_exact, dew_path, with_gradients

from dew.interop.hf_decoders import translate_config
from dew.nn.backbones.call_metadata import call_metadata
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.embeddings import prepared_embeddings
from dew.nn.cross_attention import CrossAttention
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS

FIXTURES = Path(__file__).with_name("fixtures") / "hf"

SEEDS = {"coda": 8, "block": 8, "first pass": 8, "last pass": 8, "sharing": 8, "sharing backward": 8,
         "sharing decode": 8, "sharing parts": 8, "counted sharing": 8, "cross rows": 8}
"""Check 1's declared seeds for each site of the file."""


def _decoder(name: str) -> CausalTransformer:
    """A tiny release fixture as Dew builds it (`translate_config`), in float32."""
    config = json.loads((FIXTURES / name / "config.json").read_text())
    return CausalTransformer(**{**translate_config(config), "dtype": "float32"})


def _coda_exiting() -> CausalTransformer:
    """Qwen 3.5's tiny decoder looping its block [1, 3) three times before its coda, a gate weighing each
    pass's exit through its own coda, each token leaving at the first pass whose cumulative exit
    probability reaches 0.6."""
    return _decoder("qwen35-tiny").with_passes(3, (1, 3), exit_gate=True, exit_threshold=0.6)


def _rows_exiting(**loop) -> CausalTransformer:
    """The decoder `_coda_exiting` loops with its gate on the block's output, exiting each row whole at
    its threshold, the loop's other fields as `loop` states."""
    looped = _coda_exiting()
    return looped.clone(loop=dataclasses.replace(looped.loop, exit_at="block", exit_by="row", **loop))


def _gated(draw, width: int, salt: int, bias: float | None = None):
    """`draw`'s parameters with an exit gate drawn off its zeros (rows exiting at different passes), or its
    kernel zero and its bias `bias` (every row's hazard alike: certain to exit, or never)."""
    def drawn(seed):
        variables, *rest = draw(seed)
        gate = np.random.default_rng([salt, seed]).normal(0, 1.0, (width + 1,))
        if bias is not None:
            gate = np.concatenate([np.zeros(width), [bias]])
        params = {**variables["params"], "early_exit_gate": {
            "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}
        return {**variables, "params": params}, *rest
    return drawn


def _inputs(module, ids) -> dict:
    return {"train": False, "decode": False, "per_layer_input": None,
            "attention_metadata": call_metadata(module, ids, *(False, *(None,) * 9))}


def _tokens_exiting(**loop) -> CausalTransformer:
    """Qwen 3.5's tiny decoder looping its block [1, 3) three times before its coda, its gate on the
    block's output exiting each token at its threshold, the loop's other fields as `loop` states."""
    looped = _decoder("qwen35-tiny").with_passes(3, (1, 3), exit_gate=True, exit_threshold=0.6)
    return looped.clone(loop=dataclasses.replace(looped.loop, exit_at="block", **loop))


def _sharing(steps: int) -> CausalTransformer:
    """Gemma 4's tiny release sharing its keys and values (its layers 2 and 3 read layers 0 and 1's),
    looping its block [1, 3) `steps` times: a provider before the block every pass reads, one in it its
    coda reads."""
    return _decoder("gemma4-kvshare").with_passes(steps, (1, 3))


def _sharing_by_hand(module, ids):
    """`module`'s logits with its block's passes unrolled from the stack's own spans, each part's layers
    reading its providers' publications as their lifetimes give them: the prelude's in every pass and the
    coda, a pass's own in it, the last pass's in the coda."""
    loop, inputs = module.loop, _inputs(module, ids)
    first, end = loop.layers
    x = prepared_embeddings(module.scaled_embeddings(module.token_embeddings(ids)), None)
    prelude = {}
    h = module.stack(x, span=(0, first), kv_store=prelude, **inputs)
    for _ in range(loop.steps):
        left = dict(prelude)
        h = module.stack(h, span=(first, end), kv_store=left, **inputs)
    out = module.stack(h, span=(end, module.num_layers), kv_store=dict(left), **inputs)
    return module.logits_from_hidden(module.norm(out))


@attending("reference")
def test_a_loop_over_shared_keys_and_values_computes_its_parts_lifetimes():
    """Gemma 4 sharing its keys and values, looped over a block a provider before it feeds and one in it
    feeds the coda after it (row 12930): once, the decoder it loops; twice, its logits and every
    parameter's gradient on par with the parts unrolled here (`_sharing_by_hand`), check 1 against them in
    float64."""
    once, unlooped = _sharing(1), _decoder("gemma4-kvshare")
    # Eight rows of sixteen tokens: its head norms' scales sum their gradient over each head's tokens, which
    # at two rows of twelve left the paired ratio of its key norm's unresolved on 0.12.2.post9, and its
    # one-pass forward sized 16 seeds there.
    draw = model_draw(once, (8, 16), once.vocab_size)
    assert_as_exact(jax.jit(once.apply), dew_path(jax.jit(unlooped.apply)), draw,
                    "a sharing loop of one pass",
                    seeds=SEEDS["sharing"], truth_fn=jax.jit(unlooped.clone(dtype=jnp.float64).apply))
    twice = _sharing(2)

    def unrolled(model):
        return lambda variables, ids: model.apply(variables, ids, method=_sharing_by_hand)

    def pulled(forward):
        return jax.jit(lambda variables, ids, cotangent:
                       with_gradients(lambda v: forward(v, ids))(variables, cotangent))

    drawn = with_logit_cotangent(draw, twice.vocab_size, 0xE94)
    assert_as_exact(pulled(twice.apply), dew_path(pulled(unrolled(twice))), drawn,
                    "a sharing loop's backward",
                    seeds=SEEDS["sharing backward"],
                    truth_fn=pulled(unrolled(twice.clone(dtype=jnp.float64))))


def test_a_stopping_loop_runs_under_a_capture_of_every_method():
    """A loop under a threshold, which stops its passes where every token has exited, under a capture that
    keeps every method's output, whose helpers return no array: its passes run one by one, keeping each
    capture as Flax keeps it, no switch returning a non-array."""
    rows = _rows_exiting()
    variables, ids = _gated(model_draw(rows, (2, 12), rows.vocab_size), rows.emb_features, 0xE9C)(0)
    _, captured = rows.apply(variables, ids, capture_intermediates=lambda module, method: True,
                             mutable=["intermediates"])
    assert "looped" in captured["intermediates"], sorted(captured["intermediates"])


@attending("reference")
def test_a_row_exit_over_cross_attention_stops_its_passes_over_every_row():
    """A loop exiting by row over cross-attending layers, its call's context `[B, C, D]` and lengths `[B]`
    holding its rows but not its tokens: scoring under its threshold stops its passes over every row,
    compacting none (`loop_stopping.compactable`), its logits on par with its passes unrolled under a capture
    of every method, which stops none (check 1 against them in float64)."""
    model = CausalTransformer(**{**TINY_DECODER, "vocab_size": 64, "num_layers": 4, "dtype": "float32",
                                 "cross_attention": CrossAttention(layer_ids=(1, 2), context_length=6,
                                                                   context_features=24),
                                 "loop": Loop(3, layers=(1, 3), exit_gate=True, exit_threshold=0.6,
                                              exit_at="block", exit_by="row")})

    initialized = jax.jit(model.init)

    def plain(seed):
        rng = np.random.default_rng([0xE9D, seed])
        ids = jnp.asarray(rng.integers(1, 64, (2, 10)), jnp.int32)
        context = jnp.asarray(rng.normal(size=(2, 6, 24)), jnp.float32)
        lengths = jnp.asarray([4, 6], jnp.int32)
        conditioning = {CONTEXT: context, CONTEXT_LENGTHS: lengths}
        variables = nn.unbox(initialized(jax.random.key(seed), ids, conditioning=conditioning))
        return variables, ids, context, lengths

    def scored(module, *, captured: bool):
        def run(variables, ids, context, lengths):
            conditioning = {CONTEXT: context, CONTEXT_LENGTHS: lengths}
            if not captured:
                return module.apply(variables, ids, conditioning=conditioning)
            return module.apply(variables, ids, conditioning=conditioning, mutable=["intermediates"],
                                capture_intermediates=lambda each, method: True)[0]
        return jax.jit(run)
    assert_as_exact(scored(model, captured=False), dew_path(scored(model, captured=True)),
                    _gated(plain, model.emb_features, 0xE9E),
                    "a row exit over cross-attention", seeds=SEEDS["cross rows"],
                    truth_fn=scored(model.clone(dtype=jnp.float64), captured=True))


def test_an_exit_over_a_paged_pool_its_passes_share_generates_as_over_a_dense_cache():
    """A looped decoder exiting each token at its gate's threshold over one cache its passes share
    (`Loop.shared_cache`), its loop over Qwen 3.5's last two layers (a gated delta net, then full attention),
    its weights drawn off their initialization so its rows exit at other passes, generating over a pool of
    pages (`KVCache(page_size=...)`) draws the tokens it draws over a dense cache: each row's exiting pass's
    keys and values kept at its tokens' slots, through the pages its table names (`kv_retention.kept_rows`),
    its recurrent state by its row (row 17480: a pool of pages kept no row's own, and the exit was refused
    over one; its review: a loop over the linear layers alone kept no pool)."""
    from test_confidence_exit import _perturbed

    from dew.nn.kernels import generation
    from dew.nn.kv_cache import KVCache
    from dew.sampling import Sampling, generate

    decoder = _decoder("qwen35-tiny")
    looped = decoder.with_passes(3, _mixed_block(decoder), exit_gate=True, exit_threshold=0.5)
    model = looped.clone(loop=dataclasses.replace(looped.loop, exit_at="block", shared_cache=True))
    variables, ids = model_draw(model, (2, 4), model.vocab_size)(0)
    variables = _perturbed(variables, jax.random.key(17480))
    paged = model.with_kv_cache(KVCache(page_size=4))
    # The paged decode reads its gathered rows through the layer's attention, the dense cache's arithmetic.
    with generation.chosen(paged_decode="gathered"):
        drawn = [np.asarray(generate(held, variables, ids, 6, key=jax.random.key(0),
                                     sampling=Sampling(temperature=0.0)).tokens) for held in (model, paged)]
    np.testing.assert_array_equal(drawn[1], drawn[0])


def _mixed_block(decoder) -> tuple[int, int]:
    """The block of `decoder`'s first two adjacent layers that pair a gated delta net's recurrent state with a
    full attention's keys: the mixed loop a paged pool's retention is read over (row 17480)."""
    kinds = decoder.per_layer_types
    first = next(layer for layer in range(len(kinds) - 1)
                 if set(kinds[layer:layer + 2]) == {"linear_attention", "full_attention"})
    return first, first + 2


def test_a_cached_token_exiting_early_keeps_its_exiting_passs_keys_at_its_slot_in_a_paged_pool():
    """A cached token of a looped decoder over a pool of pages (`KVCache(page_size=...)`), its passes sharing
    one cache (`Loop.shared_cache`) over a gated delta net and full attention, exits at its gate's threshold:
    with the threshold between two rows' first-pass gates, one row exits at the first pass and the other runs
    on (`EXIT_PASSES`' chosen), whose later passes write every row's slot; the early row's keys at its token's
    slot are its first pass's, as a decode of one pass from the same cache writes them
    (`kv_retention.kept_rows`, row 17480's review: a witness whose rows exited alike read no retention)."""
    from test_confidence_exit import _perturbed

    from dew.nn.kv_cache import TABLE, KVCache
    from dew.nn.protocols import EXIT_PASSES, EXITS

    decoder = _decoder("qwen35-tiny")
    looped = decoder.with_passes(3, _mixed_block(decoder), exit_gate=True, exit_threshold=0.5)
    loop = dataclasses.replace(looped.loop, exit_at="block", shared_cache=True)
    paged = looped.clone(loop=loop).with_kv_cache(KVCache(page_size=4))
    variables, ids = model_draw(paged, (2, 5), paged.vocab_size)(0)
    variables = _perturbed(variables, jax.random.key(17480))
    _, prefilled = paged.apply({**variables, "cache": allocated_cache(paged, variables, 2)}, ids[:, :4],
                               decode=True, mutable=["cache"])
    entering = {**variables, "cache": prefilled["cache"]}

    def decoded(model, *collections, **given):
        return model.apply(entering, ids[:, 4:], decode=True, mutable=["cache", *collections], **given)[1]

    # Each row's first pass's gate, every pass run (`EXITS`): the threshold between them.
    every = decoded(paged, EXITS)
    first = np.asarray(jax.nn.sigmoid(every[EXITS]["logits"][0]), np.float64).reshape(2, -1)[:, -1]
    early, late = int(np.argmax(first)), int(np.argmin(first))
    assert first[early] > first[late], first
    stopping = paged.clone(loop=dataclasses.replace(loop, exit_threshold=float(first.mean())))
    stopped = decoded(stopping, EXIT_PASSES)
    chosen = np.asarray(stopped[EXIT_PASSES]["chosen"][0]).reshape(2, -1)[:, -1]
    assert chosen[early] == 1 and chosen[late] > 1, chosen
    once = decoded(paged.clone(loop=dataclasses.replace(loop, exit_threshold=None)), loop_passes=1)

    def keys_at(cache) -> np.ndarray:
        # The one full-attention layer's keys at the early row's fifth token's slot, its second page's first.
        named = {jax.tree_util.keystr(path): leaf
                 for path, leaf in jax.tree_util.tree_leaves_with_path(cache)}
        (keys,) = [leaf for path, leaf in named.items() if path.endswith("['cached_key']")]
        (table,) = [leaf for path, leaf in named.items() if path.endswith(f"['{TABLE}']")]
        return np.asarray(keys)[:, int(np.asarray(table)[early, 1]), 0]

    # The later passes rewrite that slot, which every pass run leaves other than its first pass's.
    assert not np.array_equal(keys_at(every["cache"]), keys_at(once["cache"]))
    np.testing.assert_array_equal(keys_at(stopped["cache"]), keys_at(once["cache"]))


def test_a_cached_block_gate_collects_exits_where_no_earlier_coda_runs():
    """A cached call collecting every pass's exit under a gate on the block's output runs where no earlier
    pass runs a coda (a loop over the stack's last layers); one capturing every method's output, which no
    switch returns, is refused where it keeps each row's exiting pass's cache."""
    looped = _decoder("qwen35-tiny")
    whole = looped.with_passes(3, (1, looped.num_layers), exit_gate=True, exit_threshold=0.6)
    whole = whole.clone(loop=dataclasses.replace(whole.loop, exit_at="block", shared_cache=True))
    variables, ids = model_draw(whole, (2, 12), whole.vocab_size)(0)
    made, _ = decode_steps(whole)
    _, sown = whole.apply({**variables, "cache": made(variables, 2)}, ids[:, :1], decode=True,
                          mutable=["cache", "exits"])
    assert sown["exits"]["logits"]
    block = _tokens_exiting(shared_cache=True)
    variables, ids = model_draw(block, (2, 12), block.vocab_size)(0)
    made, _ = decode_steps(block)
    with pytest.raises(ValueError):
        block.apply({**variables, "cache": made(variables, 2)}, ids[:, :1], decode=True,
                    mutable=["cache", "intermediates"], capture_intermediates=lambda module, method: True)
