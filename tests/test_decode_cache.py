"""Per-row cache progression through real attention, including paused rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import TINY_DECODER, allocated_cache, attending, decode_steps
from reference_error import assert_as_exact

from dew.layout import coordinates
from dew.nn import programs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.kv_cache import KVCache
from dew.nn.pass_rules import ResidualReads, TimeReads

PACKED_VOCAB = 29
"""The packed continuation's vocabulary."""

COUNTED_LOOPS = {
    "its own caches": (3, Loop(3, layers=(0, 2), step_norm=False), (3, 1, 2, (1, 3))),
    "one cache its passes share": (3, Loop(3, layers=(0, 2), step_norm=False, shared_cache=True),
                                   (3, 1, 2, (1, 3), (3, 2))),
    "a Heun walk": (4, Loop(5, layers=(1, 3), step_norm=False, sampler="heun",
                            rule=ResidualReads(1, TimeReads(3))), (5, 2, 3, (2, 5), (3, 1))),
}
"""Each looped decoder a count of passes given per call runs: its layers, its loop, and the counts it draws
at, its loop's every pass first, a tuple a prompt's own."""


LATENT = {"q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "v_head_dim": 8, "index_n_heads": 2,
          "index_head_dim": 8}
COMPRESSED = ("deepseek_v4", {"rope_head_dim": 4, "compress_rate": 4, "index_topk": 2, "index_n_heads": 2,
                              "index_head_dim": 16},
              {"kinds": {"full_attention": LayerKind(window=8)}, "num_nextn_predict_layers": 0})
SELECTING = {
    "latents": ("mla", {"q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4,
                        "v_head_dim": 8}, {}),
    "csa": (COMPRESSED[0], {**COMPRESSED[1], "compressor": "csa"}, COMPRESSED[2]),
    "csa2": (COMPRESSED[0], {**COMPRESSED[1], "compressor": "csa2"}, COMPRESSED[2]),
    "latent": ("mla", {**LATENT, "qk_rope_head_dim": 4, "index_topk": 5}, {}),
    "k-pool": ("kpool_sparse_attention", {**LATENT, "index_topk": 56, "index_kpool": 4,
                                          "index_kpool_always_select_tail": True},
               {"index_share_for_mtp_iteration": True}),
    "qsa": ("qsa_attention", {"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 16,
                              "indexer_compress_ratio": 2}, {}),
    "qsa-watched": ("qsa_attention", {"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 32,
                                      "indexer_compress_ratio": 2}, {}),
    "qsa-alibi": ("qsa_attention", {"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 16,
                                    "indexer_compress_ratio": 2, "alibi": True},
                  {"num_nextn_predict_layers": 0}),
}
"""Each mixer that selects among its cached keys by an indexer's own, or expands each latent it caches to its
heads' keys (`latents`): its fields, and its decoder's. The k-pool keeps more pools than 32 slots hold, and
six of QSA's queries more keys than a cache of 96; the watched one's budget holds every window of 32 slots,
not of 96; a biased one writes its selection out."""


@attending("reference")
@pytest.mark.parametrize("kind, page_size, block", [
    *((kind, page_size, block) for kind in SELECTING if kind not in ("qsa-alibi", "csa", "csa2")
      for page_size in (None, 4) for block in (None, 6)),
    *((kind, None, None) for kind in ("qsa-alibi", "csa", "csa2"))])
def test_a_selecting_layer_reading_to_its_rows_reach_draws_as_one_reading_every_slot(kind, page_size, block):
    """A decoder whose layers select among their cached keys by an indexer's, over a cache of 96 slots, its
    prefill, its steps and its blocks of six candidates reading its rows' first 32 (`kv_cache.reaching`, a
    server's step's reach): its greedy draws are those of the same calls reading every slot, each selection
    formed over the slots its keys are read at, whichever of the two the cache's layout cuts. A latent
    layer's formed over every slot its pages could hold had no trace, nor had a k-pool's narrower than the
    selection its cache keeps, nor a QSA layer's written out as a mask over a dense cache's every slot, as one
    is where an interceptor watches the model (an adapter's, `dew.lora`)."""
    import contextlib

    from jax.experimental import checkify

    from dew.nn.inputs import ModelInputs
    from dew.nn.kv_cache import reaching
    from dew.registry import mixers
    from dew.sampling import Sampling, Speculative, decoding
    from dew.sampling.decoding import StepState
    from dew.sampling.strategies import block_step
    from dew.sampling.text import decode_ops, drafting_depths, prefill_state

    name, fields, overrides = SELECTING[kind]
    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "max_seq_len": 96}, dtype="float32",
                              mixer=mixers.build(name, **fields), kv_cache=KVCache(page_size=page_size),
                              **{"num_nextn_predict_layers": 1, **overrides})
    params = model.init(jax.random.key(0), jnp.ones((1, 4), jnp.int32))
    policy = Sampling(temperature=0.0, strategy=None if block is None else Speculative(block=block))
    transforms, finishing, plan = policy.components()
    ops = decode_ops(model, params, 0, drafting_depths(model, plan))
    rows, width, budget = 4, 16, 8
    prompts = 1 + (7 * jnp.arange(rows * width).reshape(rows, width)) % (PACKED_VOCAB - 1)

    def walked(prompts):
        state, real = prefill_state(model, params, ModelInputs(prompts), ops)
        if block is None:
            def step(state, _):
                token = jnp.argmax(state.logits, axis=-1).astype(prompts.dtype)
                return ops.advance(state, token, real), token

            return jnp.moveaxis(jax.lax.scan(step, state, None, length=budget)[1], 0, 1)
        row = StepState(tokens=jnp.pad(prompts, ((0, 0), (0, budget))),
                        valid=jnp.pad(jnp.ones(prompts.shape, bool), ((0, 0), (0, budget))),
                        step=jnp.zeros(rows, jnp.int32), active=real,
                        keys=jax.random.split(jax.random.key(0), rows), prompt_width=width,
                        budget=jnp.full(rows, budget, jnp.int32))
        for _ in range(3):
            drawn = block_step(state, row, jnp.zeros(rows, bool), plan, ops, decoding.chain(transforms),
                               decoding.finish(finishing), budget)
            state, row = drawn.state, drawn.step
        return jnp.where(row.valid, row.tokens, -1)

    def drawn_at(slots: int | None) -> np.ndarray:
        watched = (nn.intercept_methods(lambda call, args, kwargs, _: call(*args, **kwargs))
                   if kind == "qsa-watched" else contextlib.nullcontext())
        with reaching(slots), watched:
            error, tokens = jax.jit(checkify.checkify(lambda prompts: walked(prompts),
                                                      errors=checkify.user_checks))(prompts)
        error.throw()
        return np.asarray(tokens)

    np.testing.assert_array_equal(drawn_at(32), drawn_at(None))


@attending("reference")
@pytest.mark.parametrize("kind, per", [("latents", 1), ("latent", 1), ("k-pool", 4), ("csa", 4), ("csa2", 4)])
def test_a_layer_that_works_over_each_cached_slot_works_over_its_rows_reach_alone(kind, per):
    """A cached step of a layer whose work runs over every slot it is handed, over 104 slots a row whole: the
    expansion of each cached latent to its heads' keys, an indexer's score of each key or pool of keys, each
    window of a compressor's entries, and the attention masked over them. A step whose rows hold at most 40
    slots (`kv_cache.reaching`, a server's step's) works over those alone: no product or ranking its outputs
    read is as wide as the cache's slots, its runs of `per` slots, or the two joined (row 19466: a dense
    cache's keys came back whole, so a step of a short row scored and expanded every slot)."""
    from jax._src.interpreters import partial_eval
    from jax.core import ShapedArray

    from dew.nn.kv_cache import reaching
    from dew.registry import mixers

    capacity, (name, fields, overrides) = 104, SELECTING[kind]
    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "max_seq_len": capacity},
                              mixer=mixers.build(name, **fields),
                              **{**overrides, "num_nextn_predict_layers": 0})
    ids = jnp.zeros((2, 1), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids)
    cache = jax.eval_shape(lambda params: allocated_cache(model, params, 2), params)

    def widths(slots: int | None) -> set[int]:
        def step(params, cache, ids):
            with reaching(slots):
                return model.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

        traced = jax.make_jaxpr(step)(params, cache, ids)
        live, _ = partial_eval.dce_jaxpr(traced.jaxpr, used_outputs=True, instantiate=True)
        read = [eq for eq in programs.equations(live)
                if eq.primitive.name in ("dot_general", "top_k", "sort")]
        return {width for eq in read for var in eq.invars if isinstance(var.aval, ShapedArray)
                for width in var.aval.shape}

    whole = {capacity, capacity // per, capacity + capacity // per}
    assert widths(None) & whole
    assert not widths(40) & whole


@pytest.mark.parametrize("kind", ["latents", "latent", "k-pool", "csa", "attention"])
def test_a_dense_server_steps_to_its_rows_reach_where_its_layers_work_over_each_slot(kind):
    """A server of dense rows of twice the least reach a step reads (`SHARED_PAGES_FROM`), prepared for its
    prompts: over layers that expand or score each slot they are handed (`MixerBase.works_by_slot`) every
    step stops at the slots its rows reach (row 19466: each expanded and scored the whole capacity), over
    plain attention, whose kernels stop at a row's count, it compiles no such step; and each request draws
    what it draws alone."""
    from serving_support import assert_same_draws

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.inference.serving_caches import SHARED_PAGES_FROM, DenseKV
    from dew.registry import mixers
    from dew.sampling import Sampling

    capacity, (name, fields, overrides) = 2 * SHARED_PAGES_FROM, SELECTING.get(kind, (kind, {}, {}))
    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "max_seq_len": capacity},
                              mixer=mixers.build(name, **fields),
                              **{**overrides, "num_nextn_predict_layers": 0})
    lone = TextGeneration(model, nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 4), jnp.int32))),
                          sampling=Sampling(temperature=0.0, pad_token_id=0))
    server = Server.from_task(lone, slots=2, capacity=capacity, admission=1, cache=DenseKV())
    requests = [(1 + np.arange(length, dtype=np.int32) % 7, budget) for length, budget in ((12, 8), (5, 6))]
    server.prepare([len(prompt) for prompt, _ in requests])
    tickets = [server.submit(prompt, budget, key=key) for key, (prompt, budget) in enumerate(requests)]
    server.run()
    reaches = {call.placement.reach for call in server.programs.calls.values()}
    assert reaches == {None if kind == "attention" else SHARED_PAGES_FROM}
    for key, (ticket, (prompt, budget)) in enumerate(zip(tickets, requests, strict=True)):
        assert_same_draws(ticket.result(), lone([prompt], budget, key=key))


@attending("reference")
@pytest.mark.parametrize("queries", [1, 3])
@pytest.mark.parametrize("kind, page_size, stated", [
    ("qsa", None, "bias"), ("qsa", None, "a bias every key shares"), ("qsa", 4, "bias"),
    ("qsa", 4, "valid"), ("attention", 4, "bias"), ("attention", 4, "valid"), ("attention", 4, "mask"),
    ("mla", None, "mask"), ("mla", 4, "mask")])
def test_a_call_to_its_rows_reach_reads_what_its_caller_states_of_the_slots_it_reads(kind, page_size, stated,
                                                                                    queries):
    """A cached layer's call reading its rows' first 32 slots of 96 (`kv_cache.reaching`), its caller's
    operand stated over every slot of the cache (a bias of its logits, its keys' validity, its queries'
    pairwise mask and its keys' places): on par with the same call reading every slot (check 1), the operand
    read at the slots the keys are, or one entry for every key as it is. A dense cache's selection written out
    as a mask over its reach, and a paged cache's every read, met the operand at the cache's whole width and
    had no trace (row 19465)."""
    from dew.nn.inputs import AttentionMetadata, MixerCall
    from dew.nn.kv_cache import reaching
    from dew.nn.mixer_base import MixerContext
    from dew.registry import mixers

    capacity, rows, prompt = 96, 2, 12
    name, fields, _ = SELECTING["latents"] if kind == "mla" else SELECTING.get(kind, (kind, {}, {}))
    fields = {**fields, "indexer_budget": 4} if kind == "qsa" else fields

    def layer(dtype):
        return mixers.build(name, **fields).build(MixerContext(
            emb_features=32, num_heads=4, num_kv_heads=2, head_dim=8, max_seq_len=capacity, qk_norm=False,
            dtype=dtype, kv_cache=KVCache(page_size=page_size)))(name="attn")

    params = nn.unbox(layer(jnp.float32).init(jax.random.key(0), jnp.zeros((rows, prompt, 32)), MixerCall()))
    slots, drawn = np.arange(capacity), np.random.default_rng(19465)
    metadata = AttentionMetadata(**{
        "bias": lambda: {"position_bias": drawn.standard_normal((rows, 4, queries, capacity), np.float32)},
        "a bias every key shares": lambda: {"position_bias": np.ones((rows, 4, queries, 1), np.float32)},
        "valid": lambda: {"key_valid": (slots % 5 != 2)[None].repeat(rows, 0)},
        "mask": lambda: {"pairwise_mask": (drawn.random((rows, queries, capacity)) < 0.7) & (slots < prompt),
                         "key_positions": slots[None].repeat(rows, 0).astype(np.int32)},
    }[stated]())

    def called(reach: int | None, dtype=jnp.float32):
        module, decoding = layer(dtype), MixerCall(decode=True)

        def run(x):
            _, opened = module.apply(params, x[:, :1], decoding, mutable=["cache"])
            _, wrote = module.apply({**params, **opened}, x[:, :prompt], decoding, mutable=["cache"])
            with reaching(reach):
                return module.apply({**params, **wrote}, x[:, prompt:],
                                    MixerCall(decode=True, metadata=metadata), mutable=["cache"])[0]

        return jax.jit(run)

    def draw(seed: int):
        return (jax.random.normal(jax.random.key(seed), (rows, prompt + queries, 32), jnp.float32),)

    assert_as_exact(called(32), called(None), draw, f"bounded, {kind}, {page_size}, {stated}, {queries}",
                    seeds=8, truth_fn=called(None, jnp.float64))


def packed_decoder(kind: str) -> CausalTransformer:
    """A tiny decoder of `kind`'s attention: a window of 12, QSA keeping two windows of two keys, or full."""
    kinds = {"window": {"sliding_attention": {"window": 12}},
             "qsa": {"full_attention": {"mixer": {"class": "qsa_attention", "fields": {
                 "indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 4,
                 "indexer_compress_ratio": 2}}}}}.get(kind, {"full_attention": {}})
    types = tuple(kinds) * TINY_DECODER["num_layers"]
    return CausalTransformer(vocab_size=PACKED_VOCAB, **TINY_DECODER, num_kv_heads=2, dtype="float32",
                             layer_types=types, kinds=kinds)


@attending("xla")
@pytest.mark.parametrize("kind", ["full", "window", "qsa", "full, padded", "full, padded chunk"])
def test_a_packed_prompts_continuation_reads_its_last_document_alone(kind):
    """A causal decoder prefilled with a packed prompt, documents A then B (`coordinates`' segments), then
    continued with no segments, as generation continues a prompt: two decode steps on the greedy tokens and
    a two-token call (a speculative replay) read B's keys alone, so their logits, the generated tokens'
    likelihoods among them, are the same bits whatever A holds (the cache's own document identity,
    `KVCache.documents`), under full attention, under a window the prompt fits, under QSA keeping two
    windows of two keys (B's windows from its own first slot, its steps' kept keys B's alone), with the
    prompt padded by tokens of no document (segment 0, no other mask), and with the two-token call a chunk
    of one document padded so (its bound one document, `max_segments=1`), which the cache keeps none of:
    its continuation the same bits as that of the prompt or chunk whose padding a mask states (`valid`),
    B's keys read past it."""
    decoder = packed_decoder(kind)
    b = jax.random.randint(jax.random.key(1), (1, 5), 0, PACKED_VOCAB)
    params = decoder.init(jax.random.key(0), jnp.zeros((1, 7), jnp.int32))

    def continued(a, padding=0, masked=False, chunk=False):
        segments = jnp.asarray([[1] * 4 + [2] * 3 + [0] * padding])
        _, made = decoder.apply(params, 1, method=CausalTransformer.init_cache, mutable=["cache"])
        prompt = jnp.concatenate([a, b[:, :3 + padding]], axis=1)
        laid = coordinates(segments=segments, valid=segments > 0 if masked else None)
        _, held = decoder.apply({**params, "cache": made["cache"]}, prompt, decode=True, coordinates=laid,
                                mutable=["cache"])
        cache, token, logits = held["cache"], None, []
        if chunk:
            # A chunk of one document padded by segment 0, its bound one document: it writes its two tokens
            # alone, so the steps after it continue B.
            ones = jnp.asarray([[1, 1, 0, 0]])
            laid = coordinates(segments=ones, valid=ones > 0 if masked else None, max_segments=1)
            block, held = decoder.apply({**params, "cache": cache}, jnp.asarray([[3, 5, 0, 0]]), decode=True,
                                        coordinates=laid, mutable=["cache"])
            cache = held["cache"]
            block = block[:, :2]
        else:
            block, _ = decoder.apply({**params, "cache": cache}, jnp.asarray([[3, 5]]), decode=True,
                                     mutable=["cache"])
        logits.append(block)
        token = jnp.asarray([[7]])
        for _ in range(2):
            step, held = decoder.apply({**params, "cache": cache}, token, decode=True, mutable=["cache"])
            cache, token = held["cache"], jnp.argmax(step[:, -1:], axis=-1)
            logits.append(step)
        return [np.asarray(x) for x in logits]

    padding = 2 if kind == "full, padded" else 0
    chunk = kind == "full, padded chunk"
    a = jax.random.randint(jax.random.key(2), (1, 4), 0, PACKED_VOCAB)
    first = continued(a, padding, chunk=chunk)
    other = continued(jax.random.randint(jax.random.key(3), (1, 4), 0, PACKED_VOCAB), padding, chunk=chunk)
    for ours, theirs in zip(first, other, strict=True):
        assert ours.tobytes() == theirs.tobytes()
    if padding or chunk:
        for ours, masked in zip(first, continued(a, padding, masked=True, chunk=chunk), strict=True):
            assert ours.tobytes() == masked.tobytes()


@attending("xla")
@pytest.mark.parametrize("page_size", [None, 8], ids=["dense", "paged"])
@pytest.mark.parametrize("kind", ["full", "window", "qsa"])
def test_a_cache_of_one_document_a_row_decodes_as_one_keeping_each_keys_document(kind, page_size):
    """A cache told its rows are one document each (`KVCache.documents` False, a server's), which keeps no
    key's document, gives the bits one keeping them gives, over a prompt, decode steps of one token and a
    call of two, past a window of 12 and over QSA's kept windows; and it refuses a call packing two documents
    a row, whose keys it could not tell apart."""
    decoder = packed_decoder(kind)
    ids = jax.random.randint(jax.random.key(4), (2, 16), 0, PACKED_VOCAB)
    params = decoder.init(jax.random.key(0), ids[:, :7])

    def served(documents):
        return decoder.with_kv_cache(KVCache(page_size=page_size, documents=documents))

    def decoded(model):
        made, step = decode_steps(model)
        cache, logits = made(params, 2), []
        for start, stop in ((0, 7), *((at, at + 1) for at in range(7, 14)), (14, 16)):
            out, cache = step(params, cache, ids[:, start:stop])
            logits.append(out)
        return np.concatenate(logits, axis=1), len(jax.tree.leaves(cache))

    (alone, fewer), (kept, leaves) = decoded(served(documents=False)), decoded(served(documents=True))
    np.testing.assert_array_equal(alone, kept)
    assert fewer < leaves
    model = served(documents=False)
    packed = coordinates(segments=jnp.asarray([[1] * 4 + [2] * 3] * 2))
    with pytest.raises(ValueError):
        model.apply({**params, "cache": allocated_cache(model, params, 2)}, ids[:, :7], decode=True,
                    coordinates=packed, mutable=["cache"])


@attending("xla")
def test_a_decode_step_norms_its_heads_as_its_norm_modules_do():
    """A decode step's query and key heads, normed together in one reduction, are what its norm modules'
    calls give a caller who watches them (`capture_intermediates`), to the bit."""
    decoder = packed_decoder("full").clone(qk_norm=True)
    ids = jax.random.randint(jax.random.key(5), (2, 5), 0, PACKED_VOCAB)
    params = decoder.init(jax.random.key(0), ids)
    # Each head's norm its own scale, so a query's read as a key's shows.
    rng = np.random.default_rng(6)
    params = jax.tree.map(lambda leaf: leaf + rng.normal(0.0, 0.1, leaf.shape).astype(leaf.dtype), params)
    cache = allocated_cache(decoder, params, 2)
    for at in range(ids.shape[1]):
        token = ids[:, at:at + 1]
        own, stepped = decoder.apply({**params, "cache": cache}, token, decode=True, mutable=["cache"])
        watched, seen = decoder.apply({**params, "cache": cache}, token, decode=True,
                                      capture_intermediates=True, mutable=["cache", "intermediates"])
        assert any("q_norm" in jax.tree_util.keystr(path)
                   for path, _ in jax.tree_util.tree_leaves_with_path(seen["intermediates"]))
        np.testing.assert_array_equal(own, watched)
        cache = stepped["cache"]



def test_a_decode_steps_head_norms_take_the_norm_kernel_its_run_names():
    """A decode step's query and key head norms (`qk_norm`) under a run naming the norm's kernel
    (`rms_norm="pallas"`), lowered for an H100: each takes a launch of that kernel, as the norm modules'
    calls do (row 19397: the step's joined reduction of the heads ran XLA's arithmetic whatever the run
    named)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls

    token = jax.ShapeDtypeStruct((2, 1), jnp.int32)

    def norms(qk_norm: bool) -> int:
        decoder = packed_decoder("full").clone(qk_norm=qk_norm)
        params = jax.eval_shape(decoder.init, jax.random.key(0), jnp.zeros((2, 1), jnp.int32))
        cache = jax.eval_shape(lambda params: allocated_cache(decoder, params, 2), params)

        def step(params, cache, token):
            return decoder.apply({**params, "cache": cache}, token, decode=True, mutable=["cache"])

        with generation.chosen(rms_norm="pallas"):
            calls = kernel_calls(lowered_for(step, (params, cache, token), "sm90", None), unrun=True)
        return [call.name.split("__l")[0] for call in calls].count("rms_norm_forward")

    # The query's norm and the key's, two launches more than the blocks' own norms in the layers' one body.
    assert norms(qk_norm=True) - norms(qk_norm=False) == 2

@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("explicit", [False, True], ids=["auto", "explicit data beside auto tensor"])
def test_a_decode_step_over_a_tensor_mesh_norms_each_shards_heads_where_they_lie(explicit):
    """A decode step whose heads a two-way tensor mesh splits, its rows over a data axis, Auto or Explicit,
    norms its query and key heads on their own shards: it moves what the same step with no head norms moves,
    and no more (one reduction of the token's every head joined the two along the heads, which the
    partitioner gathers whole, a layer a token; beside an Explicit data axis the heads' type names it alone,
    and the heads read as whole there were joined)."""
    import re

    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2, 2), ("data", "tensor"), devices=jax.devices()[:4],
                         axis_types=(AxisType.Explicit if explicit else AxisType.Auto, AxisType.Auto))
    rows = 4

    def typed(tree, by_rows: bool):
        # The weights whole; the cache's and the token's leaves whose first dimension is the rows' split over
        # the data axis.
        return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(
            mesh, PartitionSpec("data") if by_rows and leaf.shape[:1] == (rows,) else PartitionSpec())), tree)

    token = jnp.zeros((rows, 1), jnp.int32)

    def moved(qk_norm: bool) -> list[str]:
        decoder = packed_decoder("full").clone(qk_norm=qk_norm)
        params = jax.eval_shape(decoder.init, jax.random.key(0), token)
        cache = jax.eval_shape(lambda params: allocated_cache(decoder, params, rows), params)

        def step(params, cache, token):
            return decoder.apply({**params, "cache": cache}, token, decode=True, mutable=["cache"])

        with jax.set_mesh(mesh):
            placed = typed(params, by_rows=False), *typed((cache, token), by_rows=True)
            text = jax.jit(step).lower(*placed).compile().as_text()
        return sorted(re.findall(r"\b(all-gather|all-to-all|collective-permute|all-reduce)(?:-start)?\(",
                                 text))

    assert moved(qk_norm=True) == moved(qk_norm=False)


def test_an_unnamed_cached_continuation_takes_a_named_flash_route_on_a_hopper():
    """A bf16 decoder's two-token cached call naming no documents (a prompt's continuation, a speculative
    replay's), FlashAttention named (`generation.chosen`) on a Hopper: the call's row holds its one document
    and its earlier ones as one more (`cached_documents`, `cached_segments`), a bound Flash's packed
    sequences read, so its attention is Flash's launch, where a row's documents left unbounded refused it
    (`document_bound`)."""
    from dew.nn.kernels import generation

    decoder = CausalTransformer(vocab_size=PACKED_VOCAB, **TINY_DECODER, num_kv_heads=2, dtype="bfloat16")
    params = jax.eval_shape(decoder.init, jax.random.key(0), jnp.zeros((1, 7), jnp.int32))
    cache = jax.eval_shape(lambda params: decoder.apply(params, 1, method=CausalTransformer.init_cache,
                                                        mutable=["cache"])[1]["cache"], params)

    def continued(params, cache, ids):
        return decoder.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"])

    with generation.assumed("sm90"), generation.chosen(attention="flash"):
        traced = jax.make_jaxpr(continued)(params, cache, jnp.zeros((1, 2), jnp.int32))
    launches = [eq for eq in programs.equations(traced.jaxpr)
                if eq.primitive.name == "ffi_call" and "flash" in str(eq.params.get("target_name"))]
    assert len(launches) == TINY_DECODER["num_layers"], launches


def test_a_looped_decoders_decode_step_holds_no_buffer_of_two_passes_cache():
    """A looped decoder's decode step (`Loop(3)` over its middle layers, and a residual-read loop of five
    evaluations walked by Heun's sampler) holds no buffer of two passes' cache entries in its compiled
    program, each pass reading and writing its own entries where they lie, and traces its looped layers in
    their first pass and once for every later one, one program's calls (`looping._Passes.form`'s `once`,
    `sampled`'s walk carrying its point and slope through them), a decoder whose training drops masks alike,
    as its decode draws none (its review): the same count for each loop (row 17288:
    a scan of the passes stacked every pass's cache into one buffer and back each token, most of a decode
    step; its review: the sampled walk traced each evaluation apart)."""
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.telemetry import hlo

    for name, loop, rates in (("fixed", Loop(3, layers=(1, 3)), {}),
                              ("heun", Loop(5, layers=(1, 3), step_norm=False, sampler="heun",
                                            rule=ResidualReads(1, TimeReads(3))), {}),
                              ("dropout", Loop(3, layers=(1, 3)), {"dropout_rate": 0.1})):
        decoder = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 4},
                                    dtype="float32", tie_embeddings=False, loop=loop, **rates)
        # Three rows, so no row count reads as the two later passes a stack of them would hold.
        ids = jax.random.randint(jax.random.key(4), (3, 9), 0, PACKED_VOCAB)
        params = decoder.init(jax.random.key(0), ids)
        made, step = decode_steps(decoder)
        cache = made(params, 3)
        held = {tuple(leaf.shape) for leaf in jax.tree.leaves(cache) if leaf.ndim >= 3}
        compiled = jax.jit(step, donate_argnums=1).lower(params, cache, ids[:, :1]).compile()
        stacked = [each.name for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)
                   if len(each.proto.shape.dimensions) > 1 and each.proto.shape.dimensions[0] == 2
                   and tuple(each.proto.shape.dimensions[1:]) in held]
        assert held and not stacked, (name, stacked)


def _kernels_branched(jaxpr) -> tuple[int, int]:
    """How many native Pallas kernels (`programs.NATIVE_KERNELS`) `jaxpr` stages, at any depth outside the
    kernels' own bodies (`programs.bodies`), and how many of those sit in the branches of a `cond` the
    program takes as it runs: one whose index no `platform_index` gives (a lowering's choice of platform)."""
    produced = {var: equation for equation in jaxpr.eqns for var in equation.outvars}
    staged = branched = 0
    for equation in jaxpr.eqns:
        staged += equation.primitive in programs.NATIVE_KERNELS
        index = (produced.get(equation.invars[0])
                 if equation.invars and programs.computed(equation.invars[0]) else None)
        platform = index is not None and index.primitive.name == "platform_index"
        runs = equation.primitive.name == "cond" and not platform
        for body in programs.bodies(equation):
            found, within = _kernels_branched(body)
            staged += found
            branched += found if runs else within
    return staged, branched


@pytest.mark.parametrize("looped", COUNTED_LOOPS)
def test_a_looped_decoder_generates_at_each_count_of_its_passes_on_one_program(looped):
    """A looped decoder generating at a count of its loop's passes given per call (`generate`'s
    `loop_passes`, a traced count its prefill and every step run, each later pass switched on it and one
    past it leaving its cache as it stands, `loop_window.counted_passes`) draws at each count the greedy walk
    at that count known as it traces, every count on the one compiled program, a count a prompt's own among
    them: a block of layers before a coda over its passes' own caches, its coda reading the state of the last
    pass the count reaches; over one cache its passes share, each row's last pass's entries the ones its next
    call reads; and a residual-read loop walked by Heun's sampler, each count running its plan's first
    evaluations at their own times, its coda reading the walk where they leave it (row 17291's review: the
    shared cache and the sampled walk were refused a traced count)."""
    from steady_state import steady_state

    from dew.sampling import Sampling, generate

    layers, loop, (whole, *counts) = COUNTED_LOOPS[looped]
    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": layers},
                              dtype="float32", loop=loop)
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    # Every weight drawn away from its init (a residual read's gates zero there), so each evaluation's read of
    # the walk moves what it computes.
    leaves, tree = jax.tree.flatten(params)
    params = jax.tree.unflatten(tree, [
        leaf + 0.05 * jax.random.normal(key, leaf.shape, leaf.dtype)
        for leaf, key in zip(leaves, jax.random.split(jax.random.key(1), len(leaves)), strict=True)])

    def walk(count: int) -> np.ndarray:
        # The uncached forward's greedy walk at the count, a sampled walk's at a count it knows as it traces
        # (its plan's first evaluations, `_Passes.sampled`); over a cache its passes share, its cached calls'
        # at such a count (`run_loop`'s int `passes`, a draft's), each pass reading the keys the last pass of
        # the calls before wrote, which no uncached forward reads.
        if loop.shared_cache:
            return _cached_walk(model, params, prompts, count)
        tokens = prompts
        for _ in range(4):
            logits = model.apply(params, tokens, loop_passes=jnp.int32(count) if loop.walk.latest else count)
            tokens = jnp.concatenate([tokens, jnp.argmax(logits[:, -1], axis=-1)[:, None]], axis=1)
        return np.asarray(tokens)

    def drawn(count) -> np.ndarray:
        return np.asarray(generate(model, params, prompts, 4, key=jax.random.key(0),
                                   sampling=Sampling(temperature=0), loop_passes=count).tokens)

    np.testing.assert_array_equal(drawn(whole), walk(whole))
    with steady_state(allow=("host_to_device", "device_to_host")):
        later = [drawn(list(count) if isinstance(count, tuple) else count) for count in counts]
    for count, tokens in zip(counts, later, strict=True):
        expected = (np.stack([walk(own)[row] for row, own in enumerate(count)]) if isinstance(count, tuple)
                    else walk(count))
        np.testing.assert_array_equal(tokens, expected, err_msg=f"loop_passes={count}")


@pytest.mark.parametrize("call", ["decode", "mixed"])
def test_a_slot_held_out_of_a_cached_call_runs_no_pass_its_count_alone_reaches(call):
    """A looped decoder whose every pass exits (`Loop(exits=True)`) called through its cache at a count of its
    passes given per cache row (`DecoderState.passes`, a server's slots), a finished slot's stale count of
    every pass beside rows drawing at one: a decode step over the rows, the finished one held out
    (`coordinates`' `valid`), and a server's mixed admitting call (`Admitted`: each row's token, the
    finished one's held out, then a prompt piece admitted into a row and a padding piece, whose count is
    the last row's, the finished one's), runs no later pass (`loop_window.counted_passes`): each sows its
    exit as a pass the switch skipped, zero (`sown_switch`); and the real tokens' logits are those the call
    gives with that slot's count at one (row 17544: a finished slot's count of three ran every later request's
    step through three passes)."""
    from dew.nn.inputs import Admitted
    from dew.nn.protocols import EXITS

    loop = Loop(3, layers=(0, 2), step_norm=False, exits=True)
    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, dtype="float32",
                              loop=loop)
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    rows, width = prompts.shape
    if call == "decode":
        tokens, valid = jnp.asarray([[7], [8], [9]]), jnp.asarray([[True], [True], [False]])
        options, scored, real = {}, (), (0, 1)
    else:
        # Row 0's draw fed, rows 1 and 2 not; a piece starting row 1, then a padding piece (a slot past the
        # rows).
        fed = jnp.asarray([True, False, False])
        tokens = jnp.concatenate([jnp.asarray([7, 0, 0]), jnp.asarray([10, 11, 12]), jnp.zeros(width, int)])
        valid = jnp.concatenate([fed, jnp.ones(width, bool), jnp.zeros(width, bool)])
        tokens, valid = tokens[None].astype(jnp.int32), valid[None]
        options = {"admitted": Admitted(slots=jnp.asarray([1, rows]), cursors=jnp.asarray([0, 0]),
                                        continuing=False),
                   "method": "states_and_logits_at"}
        # Each row's token and each piece's last: the scored places a mixed step reads.
        scored = (jnp.asarray([[0, 1, 2, rows + width - 1, rows + 2 * width - 1]]),)
        real = (0, 3)

    def called(passes) -> tuple[np.ndarray, tuple]:
        counts = jnp.asarray(passes, jnp.int32)
        _, held = model.apply({**params, "cache": allocated_cache(model, params, rows)}, prompts, decode=True,
                              mutable=["cache"], loop_passes=counts)
        out, sown = model.apply({**params, "cache": held["cache"]}, tokens, *scored, decode=True,
                                mutable=["cache", EXITS], loop_passes=counts,
                                coordinates=coordinates(valid.shape, valid=valid), **options)
        logits = out if call == "decode" else out[1]
        return np.asarray(logits)[(0,) if call == "mixed" else ()], sown[EXITS]["states"]

    (stale, states), (fresh, _) = called([1, 1, loop.steps]), called([1, 1, 1])
    assert len(states) == loop.steps - 1 and not any(np.any(np.asarray(state)) for state in states)
    for index in real:
        np.testing.assert_array_equal(stale[index], fresh[index], err_msg=f"{call}: token {index}")


def _cached_walk(model, params, prompts, count: int, steps: int = 4) -> np.ndarray:
    """`prompts` and `model`'s greedy continuation of `steps` tokens through its decode cache, every call at a
    count of its loop's passes it knows as it traces (`run_loop`'s int `passes`, a draft's)."""
    cache, fed, tokens = allocated_cache(model, params, prompts.shape[0]), prompts, prompts
    for _ in range(steps):
        logits, held = model.apply({**params, "cache": cache}, fed, decode=True, mutable=["cache"],
                                   loop_passes=count)
        cache, fed = held["cache"], jnp.argmax(logits[:, -1], axis=-1)[:, None].astype(jnp.int32)
        tokens = jnp.concatenate([tokens, fed], axis=1)
    return np.asarray(tokens)


def test_a_looped_decoders_cached_call_at_a_traced_count_exits_as_at_the_count_it_knows():
    """A looped decoder whose every pass exits (`Loop(exits=True)`, the coda run on each pass's state over
    that pass's own coda cache) called through its cache at a traced count of its passes
    (`loop_window.counted_passes`) exits each pass its count reaches as the call at that count known as it
    traces does (`_Passes.unrolled`): the same tokens drawn, the same exit caches written, a prefill's and a
    step's, each reached pass's exit sown, the step's drawing the tokens its static call's draw as it reads
    the exits' caches the prefill wrote, and a pass past the count sown as not run (row 17291's review: a
    traced count ran no exit, sowing none and writing no exit's cache)."""
    from dew.nn.protocols import EXITS

    loop = Loop(3, layers=(0, 2), step_norm=False, exits=True)
    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, dtype="float32",
                              loop=loop)
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    empty = allocated_cache(model, params, prompts.shape[0])

    def called(count):
        # A prefill, then a step: each call's drawn tokens, its exits' (each sown exit's states through the
        # head) and whether each ran; and the cache entries the calls wrote.
        cache, calls = empty, []
        for fed in (prompts, prompts[:, -1:]):
            logits, held = model.apply({**params, "cache": cache}, fed, decode=True, mutable=["cache", EXITS],
                                       loop_passes=count)
            # A call at one pass exits none, and sows none.
            cache, exits = held["cache"], held.get(EXITS, {})
            heads = [np.argmax(model.apply(params, state, method="logits_from_hidden"), axis=-1)
                     for state in exits.get("states", ())]
            calls.append((np.argmax(logits, axis=-1), heads, [bool(ran) for ran in exits.get("ran", ())]))
        written = jax.tree.map(lambda leaf, before: bool(np.any(np.asarray(leaf) != np.asarray(before))),
                               cache, empty)
        return written, calls

    for count in range(1, loop.steps + 1):
        (written, known), (traced_written, traced) = called(count), called(jnp.int32(count))
        assert traced_written == written, count
        for (tokens, heads, _), (traced_tokens, traced_heads, ran) in zip(known, traced, strict=True):
            np.testing.assert_array_equal(traced_tokens, tokens)
            assert ran == [step < count for step in range(1, loop.steps)], (count, ran)
            assert len(heads) == count - 1 and len(traced_heads) == loop.steps - 1, (count, len(traced_heads))
            for drawn, expected in zip(traced_heads, heads, strict=False):
                np.testing.assert_array_equal(drawn, expected)


@pytest.mark.mesh(devices=2)
def test_a_looped_decoder_on_a_mesh_draws_each_prompt_at_its_count_over_its_padded_rows():
    """A looped decoder generating three prompts each at its own count of its passes (`generate`'s
    `loop_passes`) on a mesh of two devices, which pads the request's rows to four (`RowPlan`), draws each
    prompt as it does off the mesh: the counts checked against the prompts, then padded and placed as they
    are (row 17291's review: the counts were laid out against the padded rows, which three do not fill)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.sampling import Sampling, generate

    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, dtype="float32",
                              loop=Loop(3, layers=(0, 2), step_norm=False))
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def drawn(params) -> np.ndarray:
        # This process's real rows (`Generation.host`), the mesh's padding dropped.
        return generate(model, params, prompts, 4, key=jax.random.key(0), sampling=Sampling(temperature=0),
                        loop_passes=[1, 2, 3]).host().tokens

    np.testing.assert_array_equal(drawn(jax.device_put(params, NamedSharding(mesh, PartitionSpec()))),
                                  drawn(params))


def test_a_count_of_passes_outside_its_loops_whole_counts_is_refused_as_it_is_asked():
    """A generation asking a looped decoder for a count of its passes (`generate`'s `loop_passes`) none of its
    loop's whole counts from one to its passes (none, one past them, a fraction, a JAX float, a prompt's own
    among them) is refused as it is asked, and a server's request so; a server's request for every pass runs
    the loop as one that asks none does, over one cache its passes share in a pool of pages too; an Euler
    loop's every pass, which no count given per call runs, generates as none asked, its fewer refused (row
    17291's review: a count of none ran the first pass, one past the loop's ran every pass, a fraction was
    cut to a whole one, and a request for every pass over a paged shared cache, or of an Euler loop, was
    refused)."""
    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV
    from dew.sampling import Sampling, generate

    greedy = Sampling(temperature=0.0)
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    for shared in (False, True):
        loop = Loop(3, layers=(0, 2), step_norm=False, shared_cache=shared)
        model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3},
                                  dtype="float32", loop=loop)
        params = jax.jit(model.init)(jax.random.key(0), prompts)
        for asked in (0, 4, 2.0, jnp.float32(2.0), [1, 0], [1.5, 2]):
            with pytest.raises(ValueError):
                generate(model, params, prompts, 2, key=jax.random.key(0), sampling=greedy, loop_passes=asked)
        server = Server.from_task(TextGeneration(model, params, sampling=greedy), slots=2, capacity=16,
                                  cache=PagedKV(page_size=4, pages=16))
        tickets = [server.submit(np.asarray(prompts[0]), 4, key=0, loop_passes=count) for count in (None, 3)]
        server.run()
        whole, every = (ticket.result().host().tokens for ticket in tickets)
        np.testing.assert_array_equal(every, whole)
        for asked in (0, 4):
            with pytest.raises(ValueError):
                server.submit(np.asarray(prompts[0]), 4, key=0, loop_passes=asked)
    # An Euler loop, which no count given per call runs: every pass asked is the loop's own, fewer refused.
    damped = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, dtype="float32",
                               loop=Loop(3, layers=(0, 2), step_norm=False, euler=True))
    params = jax.jit(damped.init)(jax.random.key(0), prompts)
    drawn = [np.asarray(generate(damped, params, prompts, 3, key=jax.random.key(0), sampling=greedy,
                                 loop_passes=asked).tokens) for asked in (None, 3, [3, 3])]
    for tokens in drawn[1:]:
        np.testing.assert_array_equal(tokens, drawn[0])
    for asked in (2, [3, 1]):
        with pytest.raises(ValueError):
            generate(damped, params, prompts, 3, key=jax.random.key(0), sampling=greedy, loop_passes=asked)


@pytest.mark.parametrize("shared", [False, True], ids=["its own caches", "one cache its passes share"])
@pytest.mark.parametrize("cache", ["dense", "paged"])
def test_a_server_draws_each_request_at_its_own_count_of_a_looped_models_passes(cache, shared):
    """A server of a looped decoder draws each request at the count of its loop's passes the request gives
    (`Server.submit`'s `loop_passes`), every pass where it gives none, as `generate` draws each row at its
    own: requests at other counts side by side over a dense cache, whose admitting step runs every slot's
    token and the prompts in one row, each token at its row's count, and over a pool of pages; a later
    round at other counts on the one program its first count compiled (row 17291). Over one cache its
    passes share too, each row's last pass's entries kept at its tokens' slots, through the pages its table
    names over a pool (`kv_retention.kept_rows`; row 17480: a pool of pages kept no row's own, and a fewer
    count was refused at the request)."""
    from steady_state import steady_state

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV
    from dew.nn.backbones.decoder_stack import Loop
    from dew.sampling import Sampling, generate

    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, dtype="float32",
                              loop=Loop(3, layers=(0, 2), step_norm=False, shared_cache=shared))
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    greedy = Sampling(temperature=0.0)
    server = Server.from_task(TextGeneration(model, params, sampling=greedy), slots=2, capacity=16,
                              **({"cache": PagedKV(page_size=4, pages=16)} if cache == "paged" else {}))

    def served(counts) -> np.ndarray:
        tickets = [server.submit(np.asarray(prompt), 4, key=0, loop_passes=count)
                   for prompt, count in zip(prompts, counts, strict=True)]
        server.run()
        drawn = [ticket.result().host() for ticket in tickets]
        return np.stack([each.tokens[0, each.prompt_width:] for each in drawn])

    def generated(counts) -> np.ndarray:
        return np.asarray(generate(model, params, prompts, 4, key=jax.random.key(0), sampling=greedy,
                                   loop_passes=list(counts)).tokens)[:, prompts.shape[1]:]

    np.testing.assert_array_equal(served((1, None)), generated((1, 3)))
    with steady_state(allow=("host_to_device", "device_to_host")):
        later = served((2, 1))
    np.testing.assert_array_equal(later, generated((2, 1)))


def test_a_count_over_a_paged_qsa_pool_its_passes_share_generates_as_over_a_dense_cache():
    """A looped QSA decoder whose passes share one cache (`Loop.shared_cache`), generating each prompt at its
    own count of passes over a pool of pages, on the device or in host memory, draws the tokens it draws over
    a dense cache: each row's last pass's raw index keys kept at its tokens' slots and its compressed windows
    at the entries its tokens closed, the passes past a row's count writing none of its (`kv_cache.holding`;
    row 17480's review: a window's entry was restored at a slot's place, then a slot leaf's whole pages a
    token). A packed prompt's second document from slot 3, continued by a call of slots 4 to 6 at a count
    a row: the window its tokens close, slots 3 to 6, at entry 0 of its pool as of its dense cache, each
    row's last pass's (row 17667: a retention after the passes restored the entries a slot closing a run
    from slot 0 names, none of this window's)."""
    from dew.nn.kernels import generation
    from dew.nn.kv_cache import INDEX_WINDOWS, TABLE, KVCache
    from dew.nn.paged_entries import paged_places
    from dew.sampling import Sampling, generate

    ratio = 4
    kinds = {"full_attention": {"mixer": {"class": "qsa_attention", "fields": {
        "indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": ratio,
        "indexer_compress_ratio": ratio}}}}
    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, num_kv_heads=2,
                              dtype="float32", layer_types=("full_attention",) * 3, kinds=kinds,
                              loop=Loop(3, layers=(0, 2), step_norm=False, shared_cache=True))
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    for offloaded in (False, True):
        paged = model.with_kv_cache(KVCache(page_size=4, offloaded=offloaded))
        with generation.chosen(paged_decode="gathered", layer_scan="scanned" if offloaded else "plain"):
            for counts in ([1, 3], [3, 2]):
                drawn = [np.asarray(generate(held, params, prompts, 6, key=jax.random.key(0),
                                             sampling=Sampling(temperature=0.0), loop_passes=counts).tokens)
                         for held in (model, paged)]
                np.testing.assert_array_equal(drawn[1], drawn[0], err_msg=f"{counts}, offloaded={offloaded}")
            dense, pooled = (_continued_packed(held, params) for held in (model, paged))
            assert dense.keys() == pooled.keys() and dense, (dense.keys(), pooled.keys())
            for layer, windows in dense.items():
                pool, table = (np.asarray(jax.device_get(pooled[layer][name]))
                               for name in (INDEX_WINDOWS, TABLE))
                rows = np.asarray(jax.device_get(windows[INDEX_WINDOWS]))
                if table.ndim == 2:
                    # A layer's own leaves; a run's bank holds its layers first.
                    pool, table, rows = pool[None], table[None], rows[None]
                for run, own in enumerate(table):
                    # Entry 0's place: where the slot closing a run of slots from 0 places it.
                    page, offset = paged_places(jnp.asarray(own), jnp.arange(2), jnp.full((2,), ratio - 1), 4,
                                                per=ratio)
                    np.testing.assert_array_equal(pool[run, 0, np.asarray(page), np.asarray(offset)],
                                                  rows[run][:, 0], err_msg=f"{layer}, offloaded={offloaded}")


def _continued_packed(model, params) -> dict:
    """`model`'s cache, by its layers' attention, after a packed prompt of two rows, its second document from
    slot 3, and the call continuing it at slots 4 to 6, its first row at one pass of its loop and its second
    at three (`test_a_count_over_a_paged_qsa_pool_its_passes_share_generates_as_over_a_dense_cache`)."""
    from dew.nn.kv_cache import INDEX_WINDOWS

    ids = jax.random.randint(jax.random.key(5), (2, 7), 0, PACKED_VOCAB)
    cache = allocated_cache(model, params, 2)
    _, held = model.apply({**params, "cache": cache}, ids[:, :4], decode=True, mutable=["cache"],
                          coordinates=coordinates(segments=jnp.asarray([[1, 1, 1, 2]] * 2)))
    _, held = model.apply({**params, "cache": held["cache"]}, ids[:, 4:], decode=True, mutable=["cache"],
                          loop_passes=jnp.asarray([1, 3]))
    found = jax.tree_util.tree_leaves_with_path(
        held["cache"], is_leaf=lambda node: isinstance(node, dict) and INDEX_WINDOWS in node)
    return {jax.tree_util.keystr(path): node for path, node in found if isinstance(node, dict)}


def test_a_count_over_a_paged_pool_its_passes_share_generates_as_over_a_dense_cache():
    """A looped decoder whose passes share one cache (`Loop.shared_cache`), generating each prompt at its own
    count of passes (`generate`'s `loop_passes`) over a pool of pages (`KVCache(page_size=...)`), draws the
    tokens it draws over a dense cache: each row's last pass's keys and values kept at its tokens' slots,
    through the pages its table names, a later pass entering the cache as the first pass found it writing
    no entry of a row past its count (`kv_cache.holding`; row 17480: a pool of pages kept no row's own, and
    the count was refused over one); and so does one over a pool in host memory under a scan of its layers
    (`KVCache.offloaded`)."""
    from dew.nn.kernels import generation
    from dew.nn.kv_cache import KVCache
    from dew.sampling import Sampling, generate

    model = CausalTransformer(vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3}, dtype="float32",
                              loop=Loop(3, layers=(0, 2), step_norm=False, shared_cache=True))
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    for offloaded in (False, True):
        paged = model.with_kv_cache(KVCache(page_size=4, offloaded=offloaded))
        # The paged decode reads its gathered rows through the layer's attention, the dense cache's
        # arithmetic; the offloaded pool lies in its run's bank.
        with generation.chosen(paged_decode="gathered", layer_scan="scanned" if offloaded else "plain"):
            for counts in ([1, 3], [2, 1]):
                drawn = [np.asarray(generate(held, params, prompts, 6, key=jax.random.key(0),
                                             sampling=Sampling(temperature=0.0), loop_passes=counts).tokens)
                         for held in (model, paged)]
                np.testing.assert_array_equal(drawn[1], drawn[0], err_msg=f"{counts}, offloaded={offloaded}")


def test_dense_shared_kv_with_loop_passes_carries_positional_leaves_without_capacity_wide_select():
    """`generate(..., loop_passes=[1, 3])` over dense shared KV carries positional KV leaves as paged
    storage does (no capacity-wide `select_n` over keys/values/slot leaves after later passes) while still
    restoring per-row cursors and recurrent states so mixed-pass generation matches independent single-row
    runs."""
    from dew.nn import programs
    from dew.nn.kv_cache import POOLED, leaf_name
    from dew.sampling import Sampling, generate

    capacity = 32
    hybrid_kinds = {
        "linear_attention": {
            "mixer": {
                "class": "gated_delta_net",
                "fields": {"linear_num_key_heads": 2, "linear_num_value_heads": 2,
                           "linear_key_head_dim": 8, "linear_value_head_dim": 8,
                           "linear_conv_kernel_dim": 4},
            },
        },
        "full_attention": {"mixer": {"class": "attention", "fields": {}}},
    }
    models = [
        ("dense_attention", CausalTransformer(
            vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3, "max_seq_len": capacity},
            dtype="float32", loop=Loop(3, layers=(0, 2), step_norm=False, shared_cache=True))),
        ("dense_hybrid", CausalTransformer(
            vocab_size=PACKED_VOCAB, **{**TINY_DECODER, "num_layers": 3, "max_seq_len": capacity},
            layer_types=("linear_attention", "full_attention", "full_attention"), kinds=hybrid_kinds,
            dtype="float32", loop=Loop(3, layers=(0, 2), step_norm=False, shared_cache=True))),
    ]
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    step_tok = jnp.asarray([[7], [8]], jnp.int32)
    greedy = Sampling(temperature=0.0)

    for label, model in models:
        params = jax.jit(model.init)(jax.random.key(0), prompts)
        cache = allocated_cache(model, params, 2)
        _, prefilled = model.apply({**params, "cache": cache}, prompts, decode=True, mutable=["cache"],
                                   loop_passes=jnp.asarray([1, 3]))
        kv_shapes = {
            leaf.shape
            for path, leaf in jax.tree_util.tree_flatten_with_path(prefilled["cache"])[0]
            if leaf_name(path) in POOLED
        }
        assert kv_shapes, label
        traced = jax.make_jaxpr(
            lambda held, mod=model, par=params: mod.apply(
                {**par, "cache": held}, step_tok, decode=True, mutable=["cache"],
                loop_passes=jnp.asarray([1, 3]))
        )(prefilled["cache"])
        wide_selects = [
            (eq.primitive.name, shape)
            for eq in programs.equations(traced.jaxpr)
            if eq.primitive.name == "select_n"
            for out in eq.outvars
            if (shape := getattr(out.aval, "shape", ())) in kv_shapes
        ]
        assert not wide_selects, (label, wide_selects)

        mixed = np.asarray(generate(model, params, prompts, 6, key=jax.random.key(0), sampling=greedy,
                                    loop_passes=[1, 3]).tokens)
        solo_0 = np.asarray(generate(model, params, prompts[:1], 6, key=jax.random.key(0), sampling=greedy,
                                     loop_passes=1).tokens)[0]
        solo_1 = np.asarray(generate(model, params, prompts[1:], 6, key=jax.random.key(0), sampling=greedy,
                                     loop_passes=3).tokens)[0]
        np.testing.assert_array_equal(mixed[0], solo_0, err_msg=f"{label}:row0")
        np.testing.assert_array_equal(mixed[1], solo_1, err_msg=f"{label}:row1")
