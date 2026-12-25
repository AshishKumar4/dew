"""A model's decode through its cache: what a step reads of it, and what a loop's passes leave in it."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from jax.core import ShapedArray
from model_support import (
    TINY_DECODER,
    allocated_cache,
    attending,
    decode_steps,
    greedy_walk,
    initialized,
    moved,
)
from reference_error import assert_as_exact
from speculative_support import checked, drawn

from dew.layout import coordinates
from dew.nn import programs
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.inputs import Admitted, AttentionMetadata, MixerCall
from dew.nn.kernels import generation
from dew.nn.kv_cache import POOLED, KVCache, leaf_name, reaching
from dew.nn.mixer_base import MixerContext
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.nn.protocols import EXITS
from dew.registry import mixers
from dew.sampling import Sample, Sampling, Speculative, generate
from dew.telemetry import hlo

VOCAB = 29
GREEDY = Sampling(temperature=0.0)

LATENT = {"q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "v_head_dim": 8}
INDEXED = {**LATENT, "index_n_heads": 2, "index_head_dim": 8}
COMPRESSED = {"rope_head_dim": 4, "compress_rate": 4, "index_topk": 2, "index_n_heads": 2,
              "index_head_dim": 16}
WINDOWED = {"kinds": {"full_attention": LayerKind(window=8)}, "num_nextn_predict_layers": 0}
QSA = {"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 16, "indexer_compress_ratio": 2}
SELECTING = {
    "latents": ("mla", {**LATENT, "qk_rope_head_dim": 4}, {}),
    "latent": ("mla", {**INDEXED, "qk_rope_head_dim": 4, "index_topk": 5}, {}),
    "k-pool": ("kpool_sparse_attention",
               {**INDEXED, "index_topk": 56, "index_kpool": 4, "index_kpool_always_select_tail": True},
               {"index_share_for_mtp_iteration": True}),
    "csa": ("deepseek_v4", {**COMPRESSED, "compressor": "csa"}, WINDOWED),
    "csa2": ("deepseek_v4", {**COMPRESSED, "compressor": "csa2"}, WINDOWED),
    "qsa": ("qsa_attention", QSA, {}),
    "qsa-watched": ("qsa_attention", {**QSA, "indexer_budget": 32}, {}),
    "qsa-alibi": ("qsa_attention", {**QSA, "alibi": True}, {"num_nextn_predict_layers": 0}),
}
"""Each mixer that selects among its cached keys by an indexer's own, or expands each latent it caches to its
heads' keys (`latents`): its fields, and its decoder's. The k-pool keeps more pools than 32 slots hold,
and six of QSA's queries more keys than a cache of 96; the watched one's budget holds every window of 32
slots, not of 96; a biased one writes its selection out."""


def selecting(kind: str, capacity: int, **overrides) -> CausalTransformer:
    """A tiny decoder of `kind`'s layers (`SELECTING`, or a mixer of that name), `capacity` slots a row."""
    name, fields, own = SELECTING.get(kind, (kind, {}, {}))
    return CausalTransformer(vocab_size=VOCAB, **{**TINY_DECODER, "max_seq_len": capacity}, dtype="float32",
                             mixer=mixers.build(name, **fields),
                             **{"num_nextn_predict_layers": 1, **own, **overrides})


@attending("reference")
@pytest.mark.parametrize("kind, page_size", [
    *((kind, page_size) for kind in ("latents", "latent", "k-pool", "qsa") for page_size in (None, 4)),
    *((kind, None) for kind in ("qsa-watched", "qsa-alibi", "csa", "csa2"))])
def test_a_selecting_layer_reading_to_its_rows_reach_draws_as_one_reading_every_slot(kind, page_size):
    """A decode reading its rows' first 32 slots of a cache of 96 (`kv_cache.reaching`, a server's step's
    reach), a token a step and, where the decoder has a depth to draft with, in blocks of six: its greedy
    draws are those of the same decode reading every slot, each selection formed over the slots its keys are
    read at. A selection formed over every slot the pages could hold had no trace, nor had a k-pool's
    narrower than the one its cache keeps, nor a QSA layer's written out as a mask over a dense cache, as
    one is where an interceptor watches the model."""
    model = selecting(kind, 96, kv_cache=KVCache(page_size=page_size))
    params = initialized(model)
    prompts = 1 + (7 * jnp.arange(64).reshape(4, 16)) % (VOCAB - 1)
    plans = (Sample(), *((Speculative(block=6),) if model.num_nextn_predict_layers else ()))

    def draws(slots: int | None) -> list:
        watched = (nn.intercept_methods(lambda call, args, kwargs, _: call(*args, **kwargs))
                   if kind == "qsa-watched" else contextlib.nullcontext())
        with reaching(slots), watched:
            return checked(lambda prompts: [
                drawn(model, params, prompts, Sampling(temperature=0.0, strategy=plan), 10) for plan in plans
            ])(prompts)

    for reached, whole in zip(draws(32), draws(None), strict=True):
        np.testing.assert_array_equal(reached, whole)


@attending("reference")
@pytest.mark.parametrize("kind, per", [("latents", 1), ("latent", 1), ("k-pool", 4), ("csa", 4), ("csa2", 4),
                                       ("attention", 1)])
def test_a_layer_that_works_over_each_cached_slot_works_over_its_rows_reach_alone(kind, per):
    """A step whose rows hold at most 40 of 104 slots (`kv_cache.reaching`): a layer whose work runs over
    every slot it is handed (an expansion of each latent, an indexer's score of each key or run of `per`, a
    mask) works over those alone, no product or ranking its outputs read as wide as the cache (row 19466).
    So does no other layer, and each says which it is (`works_by_slot`), which a server compiles its steps
    by."""
    from jax._src.interpreters import partial_eval

    capacity = 104
    model = selecting(kind, capacity, num_nextn_predict_layers=0)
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
    assert model.works_by_slot(drafting=False) == (not widths(40) & whole)


@pytest.mark.parametrize("kind", ["latents", "attention"])
def test_a_dense_server_steps_to_its_rows_reach_where_its_layers_work_over_each_slot(kind):
    """A server of dense rows twice as long as the least reach a step reads, prepared for its prompts: over
    layers that work over each slot they are handed every step stops at the slots its rows reach, once those
    have compiled (row 19466), over plain attention it compiles no such step; each request draws what it
    draws alone."""
    from serving_support import assert_drawn_alone, narrowing, stepped, submitted

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.inference.serving_caches import SHARED_PAGES_FROM, DenseKV

    model = selecting(kind, 2 * SHARED_PAGES_FROM, num_nextn_predict_layers=0)
    lone = TextGeneration(model, initialized(model), sampling=GREEDY)
    server = narrowing(Server.from_task(lone, slots=2, capacity=model.max_seq_len, admission=1,
                                        cache=DenseKV()))
    requests = [(1 + np.arange(length, dtype=np.int32) % 7, budget) for length, budget in ((12, 8), (5, 6))]
    server.prepare([len(prompt) for prompt, _ in requests])
    for _ in range(2):
        server.programs.calls.clear()
        tickets = submitted(server, requests)
        while server.busy:
            stepped(server)
        assert_drawn_alone(tickets, lone, requests)
    reaches = {call.placement.reach for call in server.programs.calls.values()}
    assert reaches == {None if kind == "attention" else SHARED_PAGES_FROM}


@attending("reference")
@pytest.mark.parametrize("kind, page_size, stated", [
    ("qsa", None, ("bias", "valid")), ("qsa", None, ("shared bias",)), ("qsa", 4, ("bias", "valid")),
    ("attention", 4, ("bias", "valid", "mask")), ("latents", None, ("mask",)), ("latents", 4, ("mask",))])
def test_a_call_to_its_rows_reach_reads_what_its_caller_states_of_the_slots_it_reads(kind, page_size, stated):
    """A cached layer reading its rows' first 32 slots of 96, one query a row and then three, its caller's
    operands stated over every slot of the cache (a bias of its logits, its keys' validity, its queries'
    mask and its keys' places): on par with the same calls reading every slot (check 1), each operand read
    at the slots the keys are, or its one entry for every key as it is (row 19465)."""
    capacity, rows, prompt = 96, 2, 12
    name, fields, _ = SELECTING.get(kind, (kind, {}, {}))
    fields = {**fields, "indexer_budget": 4} if kind == "qsa" else fields

    def layer(dtype):
        return mixers.build(name, **fields).build(MixerContext(
            emb_features=32, num_heads=4, num_kv_heads=2, head_dim=8, max_seq_len=capacity, qk_norm=False,
            dtype=dtype, kv_cache=KVCache(page_size=page_size)))(name="attn")

    params = nn.unbox(layer(jnp.float32).init(jax.random.key(0), jnp.zeros((rows, prompt, 32)), MixerCall()))
    slots, noise = np.arange(capacity), np.random.default_rng(19465)

    def metadata(queries: int) -> AttentionMetadata:
        operands = {
            "bias": {"position_bias": noise.standard_normal((rows, 4, queries, capacity), np.float32)},
            "shared bias": {"position_bias": np.ones((rows, 4, queries, 1), np.float32)},
            "valid": {"key_valid": (slots % 5 != 2)[None].repeat(rows, 0)},
            "mask": {"pairwise_mask": (noise.random((rows, queries, capacity)) < 0.7) & (slots < prompt),
                     "key_positions": slots[None].repeat(rows, 0).astype(np.int32)}}
        return AttentionMetadata(**{field: held for each in stated for field, held in operands[each].items()})

    calls = [MixerCall(decode=True, metadata=metadata(queries)) for queries in (1, 3)]

    def called(reach: int | None, dtype=jnp.float32):
        module, writing = layer(dtype), MixerCall(decode=True)

        def run(x):
            _, opened = module.apply(params, x[:, :1], writing, mutable=["cache"])
            _, wrote = module.apply({**params, **opened}, x[:, :prompt], writing, mutable=["cache"])
            with reaching(reach):
                return [module.apply({**params, **wrote}, x[:, prompt:prompt + queries], call,
                                     mutable=["cache"])[0]
                        for queries, call in zip((1, 3), calls, strict=True)]

        return jax.jit(run)

    def draw(seed: int):
        return (jax.random.normal(jax.random.key(seed), (rows, prompt + 3, 32), jnp.float32),)

    assert_as_exact(called(32), called(None), draw, f"bounded, {kind}, {page_size}, {stated}", seeds=8,
                    truth_fn=called(None, jnp.float64))


def packed_decoder(kind: str) -> CausalTransformer:
    """A tiny decoder of `kind`'s attention: a window of 12, QSA keeping two windows of two keys, or full."""
    kinds = {"window": {"sliding_attention": {"window": 12}},
             "qsa": {"full_attention": {"mixer": {"class": "qsa_attention", "fields": {
                 **QSA, "indexer_budget": 4}}}}}.get(kind, {"full_attention": {}})
    return CausalTransformer(vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2, dtype="float32",
                             layer_types=tuple(kinds) * TINY_DECODER["num_layers"], kinds=kinds)


@attending("xla")
@pytest.mark.parametrize("kind", ["window", "qsa", "padded", "padded chunk"])
def test_a_packed_prompts_continuation_reads_its_last_document_alone(kind):
    """A prompt packing document A then B (`coordinates`' segments), continued with no segments, as
    generation continues one, by a call of two tokens and two steps: their logits are the same bits whatever
    A holds, under a window, under QSA (its windows B's from B's own first slot), and with the prompt, or
    the continuing call, padded by tokens of no document (segment 0), where they are also those of the
    padding stated as a mask."""
    decoder = packed_decoder(kind)
    b = jax.random.randint(jax.random.key(1), (1, 5), 0, VOCAB)
    params = initialized(decoder)
    padding = 2 if kind == "padded" else 0

    @functools.partial(jax.jit, static_argnames="masked")
    def continued(a, masked):
        def held(segments, **bound):
            segments = jnp.asarray([segments])
            return coordinates(segments=segments, valid=segments > 0 if masked else None, **bound)

        def called(cache, ids, **given):
            logits, left = decoder.apply({**params, "cache": cache}, ids, decode=True, mutable=["cache"],
                                         **given)
            return logits, left["cache"]

        _, cache = called(allocated_cache(decoder, params, 1),
                          jnp.concatenate([a, b[:, :3 + padding]], axis=1),
                          coordinates=held([1] * 4 + [2] * 3 + [0] * padding))
        # A chunk of one document padded so, its bound one document, writes its two tokens alone.
        chunk = {"coordinates": held([1, 1, 0, 0], max_segments=1)} if kind == "padded chunk" else {}
        block, cache = called(cache, jnp.asarray([[3, 5, 0, 0] if chunk else [3, 5]]), **chunk)
        first, cache = called(cache, jnp.asarray([[7]]))
        second, _ = called(cache, jnp.argmax(first, axis=-1))
        return block[:, :2], first, second

    first, other = (jax.random.randint(jax.random.key(seed), (1, 4), 0, VOCAB) for seed in (2, 3))
    ours = continued(first, masked=False)
    jax.tree.map(np.testing.assert_array_equal, ours, continued(other, masked=False))
    if "padded" in kind:
        jax.tree.map(np.testing.assert_array_equal, ours, continued(first, masked=True))


@attending("xla")
@pytest.mark.parametrize("kind, page_size", [("full", 8), ("window", None), ("qsa", 8)])
def test_a_cache_of_one_document_a_row_decodes_as_one_keeping_each_keys_document(kind, page_size):
    """A cache told its rows are one document each (`KVCache.documents` False, a server's) keeps no key's
    document and gives the bits one keeping them gives, past a window of 12 and over QSA's kept windows;
    and it refuses a call packing two documents a row, whose keys it could not tell apart."""
    ids = jax.random.randint(jax.random.key(4), (2, 16), 0, VOCAB)
    models = [packed_decoder(kind).with_kv_cache(KVCache(page_size=page_size, documents=documents))
              for documents in (False, True)]
    params = initialized(models[0])

    def decoded(model):
        made, step = decode_steps(model)
        cache, logits = made(params, 2), []
        for start, stop in ((0, 7), *((at, at + 1) for at in range(7, 14)), (14, 16)):
            out, cache = step(params, cache, ids[:, start:stop])
            logits.append(out)
        return np.concatenate(logits, axis=1), len(jax.tree.leaves(cache))

    (alone, fewer), (kept, leaves) = map(decoded, models)
    np.testing.assert_array_equal(alone, kept)
    assert fewer < leaves
    with pytest.raises(ValueError):
        models[0].apply({**params, "cache": allocated_cache(models[0], params, 2)}, ids[:, :7], decode=True,
                        coordinates=coordinates(segments=jnp.asarray([[1] * 4 + [2] * 3] * 2)),
                        mutable=["cache"])


def step_shapes(decoder, rows: int):
    """`decoder`'s one-token step, and its weights, its cache of `rows` rows and their tokens as shapes."""
    token = jax.ShapeDtypeStruct((rows, 1), jnp.int32)
    params = jax.eval_shape(decoder.init, jax.random.key(0), jnp.zeros((rows, 1), jnp.int32))
    cache = jax.eval_shape(lambda params: allocated_cache(decoder, params, rows), params)

    def step(params, cache, token):
        return decoder.apply({**params, "cache": cache}, token, decode=True, mutable=["cache"])

    return step, params, cache, token


@attending("xla")
def test_a_decode_step_norms_its_heads_as_its_norm_modules_do():
    """A decode step's query and key heads, normed together in one reduction, are what its norm modules'
    calls give a caller who watches them (`capture_intermediates`), to the bit. Under a run naming the
    norm's kernel, lowered for an H100, the two take two launches of it (row 19397: the joined reduction ran
    XLA's arithmetic whatever the run named)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    decoder = packed_decoder("full").clone(qk_norm=True)
    # Each head's norm its own scale, so a query's read as a key's shows.
    params = moved(initialized(decoder), jax.random.key(6), 0.1)
    cache = allocated_cache(decoder, params, 2)
    for token in jnp.asarray([[3, 5, 8, 2], [7, 1, 4, 9]]).T[..., None]:
        own, stepped = decoder.apply({**params, "cache": cache}, token, decode=True, mutable=["cache"])
        watched, seen = decoder.apply({**params, "cache": cache}, token, decode=True,
                                      capture_intermediates=True, mutable=["cache", "intermediates"])
        assert any("q_norm" in jax.tree_util.keystr(path)
                   for path, _ in jax.tree_util.tree_leaves_with_path(seen["intermediates"]))
        np.testing.assert_array_equal(own, watched)
        cache = stepped["cache"]

    def norms(qk_norm: bool) -> int:
        step, *shapes = step_shapes(decoder.clone(qk_norm=qk_norm), 2)
        with generation.chosen(rms_norm="pallas"):
            calls = kernel_calls(lowered_for(step, tuple(shapes), "sm90", None), unrun=True)
        return [call.name.split("__l")[0] for call in calls].count("rms_norm_forward")

    assert norms(qk_norm=True) - norms(qk_norm=False) == 2


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("explicit", [False, True], ids=["auto", "explicit data beside auto tensor"])
def test_a_decode_step_over_a_tensor_mesh_norms_each_shards_heads_where_they_lie(explicit):
    """A decode step whose heads a two-way tensor mesh splits, its rows over a data axis, Auto or Explicit,
    norms its query and key heads on their own shards: it moves what the same step with no head norms moves
    (one reduction of the token's every head joined the two along the heads, which the partitioner gathers
    whole; beside an Explicit data axis the heads' type names that axis alone, and they read as whole)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2, 2), ("data", "tensor"), devices=jax.devices()[:4],
                         axis_types=(AxisType.Explicit if explicit else AxisType.Auto, AxisType.Auto))
    rows = 4

    def typed(leaf, split: bool):
        spec = PartitionSpec("data") if split and leaf.shape[:1] == (rows,) else PartitionSpec()
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(mesh, spec))

    def moves(qk_norm: bool) -> list[str]:
        step, params, *held = step_shapes(packed_decoder("full").clone(qk_norm=qk_norm), rows)
        with jax.set_mesh(mesh):
            compiled = jax.jit(step).lower(
                jax.tree.map(functools.partial(typed, split=False), params),
                *jax.tree.map(functools.partial(typed, split=True), held)).compile()
        ran = [each.opcode for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)]
        return sorted(name for name in ran if name.startswith(("all-", "collective-permute"))
                      and not name.endswith("done"))

    assert moves(qk_norm=True) == moves(qk_norm=False)


def test_an_unnamed_cached_continuation_takes_a_named_flash_route_on_a_hopper():
    """A bf16 decoder's two-token cached call naming no documents (a prompt's continuation, a speculative
    replay's), FlashAttention named on a Hopper: the call's row holds its one document and its earlier ones
    as one more, a bound Flash's packed sequences read, so each layer's attention is Flash's launch, where a
    row's documents left unbounded refused it."""
    step, params, cache, _ = step_shapes(packed_decoder("full").clone(dtype="bfloat16"), 1)
    with generation.assumed("sm90"), generation.chosen(attention="flash"):
        traced = jax.make_jaxpr(step)(params, cache, jnp.zeros((1, 2), jnp.int32))
    launches = [eq for eq in programs.equations(traced.jaxpr)
                if eq.primitive.name == "ffi_call" and "flash" in str(eq.params.get("target_name"))]
    assert len(launches) == TINY_DECODER["num_layers"], launches


# --- a loop's passes ----------------------------------------------------------------------------------------

HEUN = {"step_norm": False, "sampler": "heun", "rule": ResidualReads(1, TimeReads(3))}
RECURRENT = {"linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8,
             "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}
MIXED = {"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": RECURRENT}},
         "full_attention": {"mixer": {"class": "attention", "fields": {}}}}
INDEXERS = {"full_attention": {"mixer": {"class": "qsa_attention", "fields": {
    **QSA, "indexer_budget": 4, "indexer_compress_ratio": 4}}}}
SHARING = Loop(3, layers=(0, 2), step_norm=False, shared_cache=True)
LOOPED = {
    "own": {"loop": Loop(3, layers=(0, 2), step_norm=False)},
    "own hybrid": {"num_layers": 4, "kinds": MIXED, "loop": Loop(3, step_norm=False),
                   "layer_types": ("linear_attention",) * 3 + ("full_attention",)},
    "heun": {"num_layers": 4, "loop": Loop(5, layers=(1, 3), **HEUN)},
    "shared": {"loop": SHARING},
    "shared hybrid": {"loop": SHARING, "kinds": MIXED,
                      "layer_types": ("linear_attention", "full_attention", "full_attention")},
    "shared qsa": {"loop": SHARING, "kinds": INDEXERS, "layer_types": ("full_attention",) * 3,
                   "num_kv_heads": 2},
    "exits": {"loop": Loop(3, layers=(0, 2), step_norm=False, exits=True)},
    "euler": {"loop": Loop(3, layers=(0, 2), step_norm=False, euler=True)},
}
"""A looped decoder of each kind: a block of layers before a coda, over its passes' own caches or one they
share (a recurrence's state and an indexer's windows among it), its passes a sampler's evaluations, each
exiting, or an Euler walk's."""
PROMPTS = np.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.int32)


def looped(kind: str) -> tuple[CausalTransformer, dict]:
    """`kind`'s decoder (`LOOPED`) and its weights, each away from its init, where a residual read's gates
    are zero and its passes would compute alike."""
    model = CausalTransformer(vocab_size=VOCAB, dtype="float32", **{**TINY_DECODER, "num_layers": 3,
                                                                    **LOOPED[kind]})
    return model, moved(initialized(model), jax.random.key(1), 0.05)


@functools.cache
def walked(kind: str, count: int, steps: int = 4) -> np.ndarray:
    """`kind`'s greedy walk of `PROMPTS` at `count` passes known as it traces: a full forward's a token; or,
    where its passes share a cache, a dense cached call's, each pass reading the keys the last pass of the
    calls before it wrote, which no uncached forward reads."""
    model, params = looped(kind)
    if not model.loop.shared_cache:
        passes = jnp.int32(count) if kind == "heun" else count
        return greedy_walk(model, params, PROMPTS, steps, loop_passes=passes)[:, 3:]

    @jax.jit
    def called(cache, fed):
        logits, held = model.apply({**params, "cache": cache}, fed, decode=True, mutable=["cache"],
                                   loop_passes=count)
        return held["cache"], jnp.argmax(logits[:, -1], axis=-1)[:, None].astype(jnp.int32)

    cache, fed, tokens = allocated_cache(model, params, len(PROMPTS)), PROMPTS, []
    for _ in range(steps):
        cache, fed = called(cache, fed)
        tokens.append(np.asarray(fed))
    return np.concatenate(tokens, axis=1)


def own_walks(kind: str, counts) -> np.ndarray:
    """Each prompt's walk at its own of `counts` (`walked`)."""
    return np.stack([walked(kind, count)[row] for row, count in enumerate(counts)])


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("kind, cache", [
    ("own", None), ("own", "mesh"), ("heun", None), ("shared", None), ("shared", "paged"),
    ("shared", "offloaded"), ("shared hybrid", None), ("shared qsa", "paged"), ("shared qsa", "offloaded")])
def test_a_looped_decoder_draws_each_row_at_its_own_count_of_passes_on_one_program(kind, cache):
    """`generate` at a count of its loop's passes given per call, for every prompt or a prompt's own
    (`loop_passes`), draws each prompt's greedy walk at that count, every count on the first one's program:
    over its passes' own caches, over a sampler's evaluations, and over one cache its passes share, each
    row's last pass's keys, state and index windows the ones its next call reads (row 17291), in a pool of
    pages, resident or in host memory, as in a dense cache (row 17480), and on a mesh that pads its three
    rows to four (row 17291's review)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec
    from steady_state import steady_state

    model, params = looped(kind)
    if cache == "mesh":
        mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
        params = jax.device_put(params, NamedSharding(mesh, PartitionSpec()))
    elif cache is not None:
        model = model.with_kv_cache(KVCache(page_size=4, offloaded=cache == "offloaded"))
    whole = model.loop.steps

    def draws(passes) -> np.ndarray:
        return np.asarray(generate(model, params, PROMPTS, 4, key=jax.random.key(0), sampling=GREEDY,
                                   loop_passes=passes).host().tokens)[:, 3:]

    # The dense cache's arithmetic over gathered rows, the offloaded pool in its run's bank.
    scan = "scanned" if cache == "offloaded" else "plain"
    with generation.chosen(paged_decode="gathered", layer_scan=scan):
        np.testing.assert_array_equal(draws(whole), walked(kind, whole))
        with steady_state(allow=("host_to_device", "device_to_host")):
            later = [(counts, draws(counts)) for counts in ([1, 2, whole], [whole, 1, 2])]
    for counts, tokens in later:
        np.testing.assert_array_equal(tokens, own_walks(kind, counts), err_msg=str(counts))


def test_a_shared_caches_index_windows_after_a_packed_prompt_are_each_rows_own_passes():
    """A looped QSA decoder over one cache its passes share, a packed prompt's second document from slot 3
    continued by slots 4 to 6 at a count a row, which close a window of that document's own: the steps after
    it, whose budget is one window, give each row the logits it has where every row runs its count, over a
    dense cache, a pool of pages and one in host memory (row 17667: the entries kept after the passes were
    those of a slot closing a run from slot 0, none of this window's)."""
    model, params = looped("shared qsa")
    ids = jax.random.randint(jax.random.key(5), (2, 12), 0, VOCAB)

    def stepped(held):
        @jax.jit
        def run(ids, passes):
            cache, logits = allocated_cache(held, params, 2), []
            for start, stop in ((0, 4), (4, 7), *((at, at + 1) for at in range(7, 12))):
                packed = ({"coordinates": coordinates(segments=jnp.asarray([[1, 1, 1, 2]] * 2))} if start == 0
                          else {"loop_passes": passes})
                out, left = held.apply({**params, "cache": cache}, ids[:, start:stop], decode=True,
                                       mutable=["cache"], **packed)
                cache = left["cache"]
                logits.append(out)
            return jnp.concatenate(logits[2:], axis=1)

        return lambda *passes: np.asarray(run(ids, jnp.asarray(passes)))

    dense = stepped(model)
    own = np.stack([dense(1, 1)[0], dense(3, 3)[1]])
    np.testing.assert_array_equal(dense(1, 3), own)
    for offloaded in (False, True):
        with generation.chosen(paged_decode="gathered", layer_scan="scanned" if offloaded else "plain"):
            paged = stepped(model.with_kv_cache(KVCache(page_size=4, offloaded=offloaded)))
            np.testing.assert_array_equal(paged(1, 3), own)


def test_a_looped_decoders_step_copies_no_cache_between_its_passes():
    """A looped decoder's step holds no buffer of two passes' cache entries, each pass reading and writing
    its own where they lie, over a loop of passes, one whose training drops masks, and a sampler's (row
    17288: a scan of the passes stacked every pass's cache into one buffer and back each token); and where
    its rows run passes of their own count over one dense cache, selects no entry as wide as the cache, a
    recurrence's state beside it or not."""
    for kind, rates in (("own", {}), ("own", {"dropout_rate": 0.1}), ("heun", {})):
        model, params = looped(kind)
        # Three rows, so no row count reads as the two later passes a stack of them would hold.
        made, step = decode_steps(model.clone(**rates))
        cache = made(params, 3)
        held = {leaf.shape for leaf in jax.tree.leaves(cache) if leaf.ndim >= 3}
        compiled = jax.jit(step, donate_argnums=1).lower(params, cache, PROMPTS[:, :1]).compile()
        shapes = [tuple(each.proto.shape.dimensions) for module in hlo.compiled_modules(compiled)
                  for each in hlo.instructions(module)]
        stacked = [shape for shape in shapes if shape[:1] == (2,) and shape[1:] in held]
        assert held and not stacked, (kind, rates, stacked)
    for kind in ("shared", "shared hybrid"):
        model, params = looped(kind)
        cache = allocated_cache(model, params, 3)
        wide = {leaf.shape for path, leaf in jax.tree_util.tree_leaves_with_path(cache)
                if leaf_name(path) in POOLED}
        traced = jax.make_jaxpr(lambda cache, model=model, params=params: model.apply(
            {**params, "cache": cache}, PROMPTS[:, :1], decode=True, mutable=["cache"],
            loop_passes=jnp.asarray([1, 3, 2])))(cache)
        selected = [out.aval.shape for eq in programs.equations(traced.jaxpr)
                    if eq.primitive.name == "select_n" for out in eq.outvars
                    if isinstance(out.aval, ShapedArray) and out.aval.shape in wide]
        assert wide and not selected, (kind, selected)


@pytest.mark.parametrize("call", ["decode", "mixed"])
def test_a_slot_held_out_of_a_cached_call_runs_no_pass_its_count_alone_reaches(call):
    """A looped decoder's cached call at a count a cache row, a finished slot's stale count of every pass
    beside rows drawing at one: a decode step with that slot held out (`valid`), and a server's mixed
    admitting call (`Admitted`: each row's token, a prompt piece admitted into a row, and a padding piece,
    whose count is the finished slot's), run no later pass, each sowing its exit as a pass skipped, zero; and
    the real tokens' logits are those of that slot's count at one (row 17544)."""
    model, params = looped("exits")
    (rows, width), steps = PROMPTS.shape, model.loop.steps
    if call == "decode":
        tokens, valid = jnp.asarray([[7], [8], [9]]), jnp.asarray([[True], [True], [False]])
        options, scored, real = {}, (), (0, 1)
    else:
        # Row 0's draw fed, rows 1 and 2 not; a piece starting row 1, then a padding piece (a slot past the
        # rows). Scored at each row's token and each piece's last.
        tokens = jnp.asarray([[7, 0, 0, 10, 11, 12, 0, 0, 0]], jnp.int32)
        valid = jnp.asarray([[True, False, False, True, True, True, False, False, False]])
        options = {"admitted": Admitted(slots=jnp.asarray([1, rows]), cursors=jnp.asarray([0, 0]),
                                        continuing=False), "method": "states_and_logits_at"}
        scored, real = (jnp.asarray([[0, 1, 2, rows + width - 1, rows + 2 * width - 1]]),), (0, 3)

    @jax.jit
    def called(counts):
        _, held = model.apply({**params, "cache": allocated_cache(model, params, rows)}, PROMPTS, decode=True,
                              mutable=["cache"], loop_passes=counts)
        out, sown = model.apply({**params, "cache": held["cache"]}, tokens, *scored, decode=True,
                                mutable=["cache", EXITS], loop_passes=counts,
                                coordinates=coordinates(valid.shape, valid=valid), **options)
        return out if call == "decode" else out[1][0], sown[EXITS]["states"]

    (stale, states), (fresh, _) = (called(jnp.asarray([1, 1, count])) for count in (steps, 1))
    assert len(states) == steps - 1 and not any(np.any(state) for state in states)
    np.testing.assert_array_equal(stale[jnp.asarray(real)], fresh[jnp.asarray(real)])


def test_a_looped_decoders_cached_call_at_a_traced_count_exits_as_at_the_count_it_knows():
    """A looped decoder whose every pass exits (the coda run on each pass's state over that pass's own coda
    cache), a prefill then a step at a traced count of its passes: the tokens and each reached pass's exit
    are those of the count known as it traces, the step's reading the exit caches the prefill wrote, the
    same entries written, and a pass past the count sown as not run (row 17291's review: a traced count ran
    no exit, sowing none and writing no exit's cache)."""
    model, params = looped("exits")

    def called(count):
        # Each call's drawn tokens, its exits' through the head and whether each ran; the entries written.
        cache, calls = empty, []
        for fed in (PROMPTS, PROMPTS[:, -1:]):
            logits, held = model.apply({**params, "cache": cache}, fed, decode=True, mutable=["cache", EXITS],
                                       loop_passes=count)
            # A call at one pass exits none, and sows none.
            cache, exits = held["cache"], held.get(EXITS, {})
            calls.append((jnp.argmax(logits, axis=-1),
                          [jnp.argmax(model.apply(params, state, method="logits_from_hidden"), axis=-1)
                           for state in exits.get("states", ())], exits.get("ran", ())))
        return jax.tree.map(lambda leaf, before: jnp.any(leaf != before), cache, empty), calls

    empty, traced = allocated_cache(model, params, len(PROMPTS)), jax.jit(called)
    for count in range(1, model.loop.steps + 1):
        (written, known), (traced_written, calls) = (
            jax.jit(functools.partial(called, count))(), traced(jnp.int32(count)))
        assert jax.tree.map(bool, traced_written) == jax.tree.map(bool, written), count
        for (tokens, exits, _), (traced_tokens, traced_exits, ran) in zip(known, calls, strict=True):
            assert [bool(each) for each in ran] == [step < count for step in range(1, model.loop.steps)]
            jax.tree.map(np.testing.assert_array_equal, [traced_tokens, *traced_exits[:count - 1]],
                         [tokens, *exits])


@pytest.mark.parametrize("kind, cache", [("own", None), ("own hybrid", None), ("own hybrid", "paged"),
                                         ("shared", "paged")])
def test_a_server_draws_each_request_at_its_own_count_of_a_looped_models_passes(kind, cache):
    """A server of a looped decoder draws each request at the count of passes it asks for
    (`Server.submit`'s `loop_passes`), every pass where it asks none, requests at other counts side by side,
    over a dense cache, whose admitting step runs every slot's token and the prompts in one row, and over
    one cache its passes share in a pool of pages; a later round at other counts on the programs of the
    first (rows 17291, 17480). A hybrid's one attention layer counts a row's tokens for every pass, though
    the passes past the row's count stand still (row 20125). Steps of such rows compile before them, never
    behind, so each takes as many as wait, whatever steps have taken: the later round compiles none. A count
    that is none of its loop's is refused at the request."""
    from serving_support import clocked
    from steady_state import steady_state

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV

    model, params = looped(kind)
    server = Server.from_task(TextGeneration(model, params, sampling=GREEDY), slots=3, capacity=16,
                              **({"cache": PagedKV(page_size=4, pages=16)} if cache else {}))

    def served(counts) -> np.ndarray:
        tickets = [server.submit(prompt, 4, key=0, loop_passes=count)
                   for prompt, count in zip(PROMPTS, counts, strict=True)]
        server.run()
        return np.concatenate([ticket.result().host().tokens[:, 3:] for ticket in tickets])

    np.testing.assert_array_equal(served((1, None, 3)), own_walks(kind, (1, 3, 3)))
    # Steps judged by seconds at which one prompt a step would have them all wait least.
    clocked(server, drawing=1, prompt=64)
    with steady_state(allow=("host_to_device", "device_to_host")):
        later = served((2, 1, 3))
    np.testing.assert_array_equal(later, own_walks(kind, (2, 1, 3)))
    # Prompts that ask no count wait behind rows drawing at theirs, on this process or another of its pool,
    # whose steps read them at counts too: what a larger pool is compiled for, one prompt and all that wait.
    for asked in (2, 1, 3):
        server.submit(PROMPTS[0], 4, key=0, loop_passes=asked)
    server.step()
    for prompt in PROMPTS[:2]:
        server.submit(prompt, 4, key=0)
    here, elsewhere = server._waiting_sizes(), {"sizes": [], "whole": True, "counted": True}
    for said in ([{**here, "counted": True}], [{**here, "counted": False}, elsewhere]):
        assert {size.rows for size in server._sizes_said(said) if size.counted} == {1, 2}
    server.run()
    for asked in (0, 4):
        with pytest.raises(ValueError):
            server.submit(PROMPTS[0], 4, key=0, loop_passes=asked)


@pytest.mark.parametrize("kind, refused", [("own", (0, 4, 2.0, jnp.float32(2.0), [1, 0, 1], [1.5, 2, 2])),
                                           ("euler", (2, [3, 1, 3]))])
def test_a_count_of_passes_a_loop_does_not_run_is_refused_as_it_is_asked(kind, refused):
    """A generation asking a looped decoder for a count none of its loop's whole counts from one to its
    passes is refused as it is asked, a fraction and a prompt's own among them; every pass asked of a loop
    that no count given per call runs, an Euler loop, generates as none asked, and fewer are refused (row
    17291's review)."""
    model, params = looped(kind)

    def draws(passes):
        return generate(model, params, PROMPTS, 3, key=jax.random.key(0), sampling=GREEDY,
                        loop_passes=passes).tokens

    for asked in refused:
        with pytest.raises(ValueError):
            draws(asked)
    if kind == "euler":
        for asked in (3, [3, 3, 3]):
            np.testing.assert_array_equal(draws(asked), draws(None))
