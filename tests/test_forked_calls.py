"""A shared-prefix fork in the backbone call (`dew.layout.Forks`): documents that continue another, each
reading its ancestors as its own beginning, so a prefix several rows share is computed once. Rows packed
over their shared prefixes (`dew.data.forked_rows.ForkedRows`) score and train as the rows laid out whole
on every mixer that reads forks; a cached call over a tree of candidates (tree speculative decoding's
verify) reads each token as its path decoded alone; a model that would compute forks otherwise lays the
rows whole.
"""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from forks_support import LAYOUTS, assert_forks_as_own_rows
from model_support import TINY_DECODER, float64_twin
from reference_error import assert_as_exact, dew_path

from dew.data.forked_rows import ForkedRows
from dew.layout import Forks, coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.engram import Engram, PLELayer
from dew.nn.hyper_connections import HyperConnections
from dew.nn.inputs import MixerCall
from dew.nn.memory import Gate, InContextMemory, LinearMemory, MLPMemory, Objective
from dew.objectives.lm.objective import LMObjective

VOCAB = 37
WIDTH = 24
"""The windows' slots: one holds a group of the shared rows."""

ROWS = [[3, 4, 5, 6, 7, 8, 9, 10, 11], [3, 4, 5, 6, 7, 8, 9, 12], [3, 4, 5, 6, 7, 8, 9, 13, 14, 15],
        [3, 4, 5, 6, 7, 8, 9, 10, 16], [20, 21, 22, 23, 24]]
"""Four rows over one prompt of seven tokens, two of them sharing an eighth, and a row of its own."""

FORK_SEEDS = 64
"""Check 1's declared seeds for rows over forks against the rows laid out whole: `seeds_for`, paired, sized
the Mamba-2 hybrid's site, its A_log gradient a sum over every token of each head's, at 64 with sixteen
heads (at four it resolves within no count up to MOST_SEEDS, at thirty-two at 256; armada, 11-09)."""

KIND_SEEDS = {"engram": 512}
"""The sites `seeds_for` sizes past `FORK_SEEDS`, paired from it: engram's, whose hyper-connection head's
gradients read the final norm's input cotangent, rounded to its dtype where its reverse mode returns it only
with the norm's weight formed (row 6027: the forks' error over the rows' laid out whole 1.17 to 1.22 in
`hc_head.hc_scale`, 160 seeds), at 512 (armada, 11-15)."""

RECURRENT = {
    "gated_delta_net": {"linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 6,
                        "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4},
    "kimi_delta_attention": {"linear_num_heads": 2, "linear_head_dim": 8, "linear_conv_kernel_dim": 4},
    "mamba": {"intermediate_size": 32, "state_size": 4, "time_step_rank": 2},
    "mamba2": {"num_heads": 16, "head_dim": 8, "state_size": 8, "n_groups": 1, "chunk_size": 4},
    "short_conv": {"conv_L_cache": 3},
    "lightning_attention": {"block_size": 4},
    "mamba3": {"head_dim": 8, "state_size": 8, "chunk_size": 4},
    "memory": {"memory": InContextMemory(network=LinearMemory(), objective=Objective("dot"),
                                         retention=Gate(bias=-2.0), heads=2, head_features=8, chunk=4,
                                         normalize=True, learning_rate=Gate(scale=0.1))}}
"""The mixers holding row state that read forks, at toy size: Qwen3.5's gated delta net, Kimi's delta
attention, Mamba-1, -2 and -3, LFM2's gated short convolution, MiniMax's lightning attention and an
in-context memory on the shared recurrence, gated linear attention's (a linear memory on the dot objective
with a retention gate: its state and the share of W_0 it keeps, each carried over a fork)."""

MLA = {"q_lora_rank": 8, "kv_lora_rank": 8, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 8}
"""DeepSeek's latent attention at toy size, dense (no indexer), as Kimi Linear's full-attention layers
hold it."""


UNFOLDED = {"memory": InContextMemory(network=MLPMemory(hidden=(16,)), heads=2, head_features=8, chunk=4,
                                     normalize=True, learning_rate=Gate(scale=0.1), momentum=Gate(),
                                     retention=Gate(bias=-2.0))}
"""Titans' deep memory, an in-context memory off the shared recurrence, which computes a call over forks by
unfolding each document's chain into a row of its own (`InContextMemory._unfolded`): each document as its
own row computes it, at its row's documents' times the layer's work, so its decoder's rows are laid whole
where they are packed (`prefix_sharing_refusal`)."""


def hybrid_model(mixer: str, attention: dict | None = None, *, unfolded: bool = False) -> CausalTransformer:
    """A hybrid stack at toy size: a recurrent `mixer`, whose memory and conv tail are each row's own
    state (`RECURRENT`'s, or with `unfolded` the memory `UNFOLDED` holds), then full attention, the standard
    layer's or the `attention` mixer's."""
    fields = {"memory": UNFOLDED[mixer]} if unfolded else RECURRENT[mixer]
    return CausalTransformer(
        vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, head_dim=8, mlp_features=32,
        max_seq_len=WIDTH, dtype="float32", layer_types=("linear_attention", "full_attention"),
        kinds={"linear_attention": {"mixer": {"class": mixer, "fields": fields}},
               **({} if attention is None else {"full_attention": {"mixer": attention}})})


def attention_model(**fields) -> CausalTransformer:
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "max_seq_len": WIDTH, "dtype": "float32",
                                **fields})


def engram_model() -> CausalTransformer:
    """An attention decoder with an engram lookup at its first layer, its n-grams three ids long, over two
    residual streams."""
    lookup = Engram(layer_ids=(0,), num_embeddings=(168,), max_ngram_size=3, vocab_size=VOCAB, n_heads=2,
                    head_dim=4, compressed_vocab_size=VOCAB)
    return attention_model(engram=lookup, hyper_connections=HyperConnections(hc_mult=2, head="weighted"))


MODELS = {
    "attention": lambda: attention_model(),
    "windowed attention": lambda: attention_model(layer_types=("windowed", "windowed"),
                                                  kinds={"windowed": LayerKind(window=4)}),
    **{f"{mixer} hybrid": lambda mixer=mixer: hybrid_model(mixer) for mixer in RECURRENT},
    "kimi linear": lambda: hybrid_model("kimi_delta_attention", {"class": "mla", "fields": MLA}),
    "indexed mla": lambda: attention_model(
        mixer={"class": "mla", "fields": {**MLA, "index_n_heads": 2, "index_head_dim": 12,
                                          "index_topk": 4}}),
    "mixture": lambda: attention_model(mixture=Mixture(experts=4, top_k=2, expert_features=16)),
    "looped": lambda: attention_model(loop=Loop(2, exit_gate=True)),
    "engram": engram_model,
    "unfolded memory hybrid": lambda: hybrid_model("memory", unfolded=True),
}
"""The decoders whose every layer reads forks: attention, windowed attention, each recurrent mixer beside
attention, a latent attention beside Kimi's delta attention, a routed feed-forward, a looped stack whose
every pass reads the forks, engram's n-gram lookups, each token's n-grams its chain's, and a memory that
unfolds them (`UNFOLDED`), whose rows are laid whole where they are packed (`UNSHARED`)."""

UNSHARED = frozenset({"unfolded memory hybrid"})
"""The decoders of `MODELS` whose rows an objective lays whole (`prefix_sharing_refusal`), each computing a
call over forks all the same."""


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_rows_over_forks_score_and_train_as_the_rows_laid_out_whole(kind):
    """Rows packed over their shared prefixes (`ForkedRows`, a prompt computed once) give each row's
    next-token losses, and the gradient of their weighted sum in every parameter, what the rows laid out
    alone give (check 1, over drawn weights, float64 truth): each document over its ancestors, each token
    scored from its predecessor, a document's first from its parent's last (`Forks.predecessors`), and the
    gradient of a shared token summed over the rows that read it. A decoder whose rows an objective lays
    whole (`UNSHARED`) computes them so all the same."""
    model = MODELS[kind]()
    objective = LMObjective(model, WIDTH - 1)
    assert model.fork_refusal(train=True) is None
    assert objective.shares_prefixes(train=True) is (kind not in UNSHARED)
    shared = ForkedRows.pack(ROWS, WIDTH)
    whole = ForkedRows.pack(ROWS, WIDTH, share=False, documents=1)
    assert shared.coordinates.forks is not None and whole.coordinates.forks is None
    assert shared.tokens.shape[0] < whole.tokens.shape[0]
    weights = jnp.asarray(np.random.default_rng(7).uniform(0.5, 1.5, (len(ROWS), max(map(len, ROWS)) - 1)),
                          jnp.float32)
    initialized = jax.jit(objective.init)

    def scored(objective, forks):
        def run(variables):
            def loss(params):
                losses = forks.targets(objective.token_scores({**variables, "params": params}, forks.tokens,
                                                              coordinates=forks.coordinates).losses)
                return jnp.sum(losses * weights), losses

            grads, losses = jax.grad(loss, has_aux=True)(variables["params"])
            return {"losses": losses, "grads": grads}
        return jax.jit(run)

    assert_as_exact(scored(objective, shared), dew_path(scored(objective, whole)),
                    lambda seed: (nn.unbox(initialized(jax.random.key(seed))),), f"{kind} over forks",
                    seeds=KIND_SEEDS.get(kind, FORK_SEEDS),
                    truth_fn=scored(LMObjective(float64_twin(model), WIDTH - 1), whole))


# ---------------------------------------------------------------- a cached call over a tree of candidates


def cached(decoder, params, prompt, segments=None):
    """`decoder`'s cache after `prompt` `[B, P]`, prefilled in one cached call, packed by `segments`."""
    _, made = decoder.apply(params, prompt.shape[0], method=CausalTransformer.init_cache, mutable=["cache"])
    laid = {} if segments is None else {"segment_ids": segments}
    _, state = decoder.apply({**params, "cache": made["cache"]}, prompt, decode=True, mutable=["cache"],
                             **laid)
    return state["cache"]


FORKED_ROWS, FORKED_LENGTH = 8, 2048
"""The forked recurrence's cost check's call: a decision window's rows at their length."""


def _summed_gradient(function):
    """The gradient of `function`'s summed output in every operand but its documents' layout, its first
    argument, which a run supplies as an operand of the program too: a cost no constant layout
    specializes."""
    def gradient(layout, *operands):
        return jax.grad(lambda *operands: function(layout, *operands).astype(jnp.float32).sum(),
                        argnums=tuple(range(len(operands))))(*operands)
    return gradient


def _compiled_cost(function, layout, shapes, counter: str) -> tuple[int, float]:
    """The temporaries and FLOPs of `function`'s summed gradient (`_summed_gradient`, its documents' `layout`
    an operand) as `counter` counts them where its count is whole: 'cpu', XLA's cost analysis of the program
    compiled for this cpu, which counts every operation it runs; a CUDA generation ('sm80'), the program
    compiled for that GPU with no device (`kernel_compile.lowered_for`), every matrix product and each
    kernel launch at the work it states (`instrumentation.step_flops`), refused where a launch states none,
    whose work a count would leave out."""
    gradient = _summed_gradient(function)
    if counter == "cpu":
        compiled = jax.jit(gradient).lower(layout, *shapes).compile()
        cost = compiled.cost_analysis()
        flops = float((cost[0] if isinstance(cost, list) else cost)["flops"])
    else:
        from kernel_compile import lowered_for

        from dew.telemetry.instrumentation import step_flops

        compiled = lowered_for(gradient, (layout, *shapes), counter).compile()
        counted = step_flops(compiled)
        assert counted is not None, "a loop of no stated trips: the program's count is its body's"
        assert counted.unsized == 0, (f"{counted.unsized:.0f} launches state no work, which no count may "
                                      "leave out")
        flops = counted.hardware
    return int(compiled.memory_analysis().temp_size_in_bytes), flops


def _recurrence_call(layer: str, length: int, documents: int, depth: int = 0, bound: int | None = None):
    """`layer`'s chunked recurrence over `FORKED_ROWS` rows of `length` tokens, `documents` a row of about
    equal lengths (three where zero), its layout's documents bound `bound` (its documents where None), and
    with `depth` past zero a forked call through `forked_scan`, its first `depth` documents a chain and every
    later one continuing the chain's last (a state and questions over it, `depth` one): the function of its
    layout (its coordinates) and operands, the layout as the call supplies it, its operands' shapes, its chunk
    and its table's stored elements a row (`Forks.held` memories)."""
    from dew.nn.kernels.recurrence import CHUNK_SIZE
    from dew.nn.kernels.recurrence_chunk import chunk_gated_delta_rule
    from dew.nn.linear import fork_start, forked_scan
    from dew.nn.mixers.mamba2 import CHUNK_SIZE as SSD_CHUNK, _chunked

    def shaped(*dims):
        return jax.ShapeDtypeStruct((FORKED_ROWS, *dims), jnp.float32)

    count = documents or 3
    bound = count if bound is None else bound
    numbers = np.minimum(np.arange(length) * count // length + 1, count).astype(np.int32)
    segments = jnp.asarray(np.broadcast_to(numbers, (FORKED_ROWS, length)))
    layout = coordinates(segments=segments, valid=segments > 0, max_segments=bound)
    if depth:
        # A document past the row's last continues none.
        parents = np.asarray([0, *range(1, depth), *([depth] * (count - depth)), *([0] * (bound - count))],
                             np.int32)
        held = np.broadcast_to(parents, (FORKED_ROWS, bound))
        layout = dataclasses.replace(layout, forks=Forks(jnp.asarray(held), depth=Forks.depth_of(held),
                                                         held=Forks.held_of(held)))
    if layer == "gated delta net":
        memory, chunk = (3, 8, 8), CHUNK_SIZE
        operands = [shaped(length, 1, 8), shaped(length, 1, 8), shaped(length, 3, 8), shaped(length, 3),
                    shaped(length, 3)]

        def run(query, key, value, gate, beta, *, valid, starts, state=None, **table):
            kept = valid[:, :, None]
            return chunk_gated_delta_rule(query, key, value, jnp.where(kept, gate, 0.0),
                                          jnp.where(kept, beta, 0.0), state, starts=starts,
                                          max_segments=bound, write_bound=1.0, **table)
    elif layer == "Mamba-1":
        from functools import partial

        from dew.nn.kernels.recurrence_selective import selective_scan
        from dew.nn.mixers.mamba import CHUNK_SIZE as MAMBA_CHUNK, selective_scan as portable

        memory, chunk = (8, 4), MAMBA_CHUNK
        operands = [shaped(length, 8), shaped(length, 8), shaped(length, 4), shaped(length, 4)]
        rate, skip = -jnp.ones((8, 4)), jnp.ones((8,))

        def run(x, dt, keys, queries, *, valid, starts, state=None, **table):
            step = jnp.where(valid[:, :, None], jax.nn.softplus(dt), 0.0)
            return selective_scan(x, step, rate, keys, queries, skip, state, starts,
                                  portable=partial(portable, chunk_size=MAMBA_CHUNK), **table)
    else:
        memory, chunk = (4, 8, 8), SSD_CHUNK
        operands = [shaped(length, 4, 8), shaped(length, 4), shaped(length, 1, 8), shaped(length, 1, 8)]
        rate, skip = -jnp.ones((4,)), jnp.ones((4,))

        def run(x, dt, keys, queries, *, valid, starts, state=None, **table):
            step = jnp.where(valid[:, :, None], jax.nn.softplus(dt), 0.0)
            forked = None if not table else (table['loads'], table['stores'], table['held'])
            return _chunked(x, step, rate, keys, queries, skip, state, SSD_CHUNK, starts=starts,
                            forked=forked)

    def call(laid, *operands):
        if not depth:
            return run(*operands, valid=laid.valid, starts=laid.starts)[0]

        def rule(convolved, *, valid, starts, state, loads, stores, held):
            return run(*convolved, valid=valid, starts=starts, state=state, loads=loads, stores=stores,
                       held=held)

        return forked_scan(operands, rule, laid, fork_start(None, (FORKED_ROWS, *memory), jnp.float32))

    stored = 0 if not depth else layout.forks.held * math.prod(memory)
    return call, layout, operands, chunk, FORKED_ROWS * stored


@pytest.mark.parametrize("depth", [1, 3], ids=["a state and its questions", "a chain three deep"])
@pytest.mark.parametrize("layer", ["gated delta net", "SSD"])
def test_a_forked_recurrence_holds_its_documents_not_their_bound(layer, depth):
    """A forked call's recurrence (`forked_scan`) on the portable walk holds, in its gradient's temporaries,
    what its documents take, not the bound its layout states of them: the same row of six documents laid at
    their own bound and at four times it compiles to temporaries of one size, each document taken up at its
    first token wherever it falls in a chunk and stored at its last, its table the memories a row stores
    (`Forks.held`), where the documents walked from chunks' edges laid a grid a chunk longer a document of
    the bound, and the table, the load and store tables and their cotangents grew with it (row 5353)."""
    own = _recurrence_call(layer, FORKED_LENGTH, 6, depth)
    loose = _recurrence_call(layer, FORKED_LENGTH, 6, depth, bound=24)
    temporaries = [_compiled_cost(call, layout, operands, "cpu")[0]
                   for call, layout, operands, _, _ in (own, loose)]
    assert temporaries[0] == temporaries[1], temporaries


@pytest.mark.parametrize(("layer", "documents", "counter"), [
    ("gated delta net", 6, "sm90"), ("SSD", 173, "sm80"), ("gated delta net", 173, "sm80"),
    ("SSD", 6, "sm90")],
    ids=["gated delta net-the windows' own-an H100's routes", "SSD-a loose bound-an A100's routes",
         "gated delta net-a loose bound-an A100's routes", "SSD-the windows' own-an H100's routes"])
def test_a_forked_recurrence_on_a_gpu_costs_its_packed_row(layer, documents, counter):
    """A forked call's recurrence (`forked_scan`) on a GPU's routes (the template's documents laid as its
    packed row, varlen) costs, in its gradient's temporaries and FLOPs, at most twice what its packed row
    costs laid one chunk longer a document, beside its table of stored finals and their cotangents, fp32, an
    operation an element, whatever its depth (a state and its questions, a chain three deep): compiled with
    no device, every launch at the work it states (`_compiled_cost`), the packed row's compiled once for
    both. The GPU's walk in place, each document taken up mid-chunk as the portable walk takes it, is row
    5353's remaining half."""
    bound = work = None
    for depth in (1, 3):
        call, layout, operands, chunk, stored = _recurrence_call(layer, FORKED_LENGTH, documents, depth)
        temporaries, flops = _compiled_cost(call, layout, operands, counter)
        if bound is None:
            packed, packed_layout, packed_operands, _, _ = _recurrence_call(
                layer, FORKED_LENGTH + documents * chunk, documents)
            bound, work = _compiled_cost(packed, packed_layout, packed_operands, counter)
        assert temporaries <= 2 * bound + 4 * 4 * stored, (depth, temporaries, bound, flops, work, stored)
        assert flops <= 2 * work + 4 * stored, (depth, temporaries, bound, flops, work, stored)


class _PerLayerOverHidden(nn.Module):
    """A per-layer embedding (`dew.nn.engram.PLELayer`) over a layer's `[B, S, 2W]` input as two streams of
    `W`, each token's bucket ids its own input's (the same token's in a forked call and its own row), giving
    what it adds to the streams: zero on padding."""

    layer: PLELayer

    @nn.compact
    def __call__(self, hidden, call):
        batch, length, width = hidden.shape
        streams = hidden.reshape(batch, length, 2, width // 2)
        ids = (jnp.floor(jnp.abs(hidden[..., :2]) * 13).astype(jnp.int32) % self.layer.rows)
        return (self.layer(streams, ids, call) - streams).reshape(batch, length, width)


FORKED_GRADIENT_SEEDS = {"permuted": 128, "one token each": 128, "tree": 64}
"""Check 1's declared seeds for the per-layer embedding's gradients over forks by layout (`forks_support`),
sized by `seeds_for` on armada."""


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_the_per_layer_embedding_reads_each_documents_chain_over_forks(layout):
    """Qwen4-Exp's per-layer embedding over documents that continue another (`dew.layout.Forks`) gives each
    document's tokens, and the gradients through them, what its own row of its chain and itself gives (check
    1): its dilated conv reads its chain's last gated values (`forked_conv`), across a short parent into its
    grandparent."""
    module = _PerLayerOverHidden(PLELayer(rows=23, head_dim=4, hc_mult=2, emb_features=8, norm_eps=1e-6,
                                          kernel_size=3, dilation=2, use_bias=True))
    hidden = jnp.ones((1, 4, 16), jnp.float32)
    variables = module.init(jax.random.key(0), hidden, MixerCall())
    assert_forks_as_own_rows(module, variables, 16, layout, "the per-layer embedding",
                             gradient_seeds=FORKED_GRADIENT_SEEDS[layout])


def _cached_fork_block():
    """A windowed layer's cached call over forks reading a block (row 5437): a row's cache holds three keys,
    the call a block of three tokens continuing it, a padding token, and two tokens of a fork of the block's
    document, stored from slot three (`fork_anchor`'s `first`) past the padding (`fork_slots`). Its spans'
    arguments under a window of one, and the keys the dense rule gives each query: a block's token its
    block's every key (`(window and causal) or block`), the fork's tokens their own key alone, the padding
    none."""
    from dew.nn.inputs import AttentionMetadata, fork_runs, fork_slots
    from dew.nn.mixers.attention import fork_key_places

    segments = jnp.asarray([[1, 1, 1, 0, 2, 2]], jnp.int32)
    valid = segments > 0
    parents = np.asarray([[0, 1]], np.int32)
    forks = Forks(jnp.asarray(parents), depth=Forks.depth_of(parents), held=Forks.held_of(parents))
    first, start, keys = jnp.asarray([3]), jnp.asarray([0]), 8
    positions = forks.positions(segments, jnp.asarray([3], jnp.int32), valid)
    laid = dataclasses.replace(
        coordinates(segments=segments, valid=valid, max_segments=2, positions=positions), forks=forks)
    metadata = AttentionMetadata(coordinates=laid,
                                 block_groups=jnp.asarray([[1, 1, 1, -1, -1, -1]], jnp.int32))
    spanned = {"key_runs": fork_runs(metadata, 1, 6, (first, start), groups=("block_groups",)),
               "query_slots": fork_slots(metadata, 1, 6, first),
               "places": (positions, fork_key_places(metadata, positions, first, 1, 6, keys)),
               "block_groups": jnp.asarray([[-1, -1, -1, 1, 1, 1, -1, -1]], jnp.int32)}
    seen = np.zeros((6, keys), bool)
    seen[:3, 3:6] = True
    seen[4, 6] = seen[5, 7] = True
    return spanned, seen


def test_a_cached_windowed_block_over_forks_reads_its_block_whole_and_its_window_else():
    """The spans of a cached call over forks reading a block (`_cached_fork_block`) are the dense rule's:
    each of the block's tokens sees its block's every key past its window, from the slots its queries are
    stored at."""
    from dew.nn.attention_masks import visibility_mask

    spanned, seen = _cached_fork_block()
    np.testing.assert_array_equal(np.asarray(spanned["query_slots"]), [[3, 4, 5, -1, 6, 7]])
    found = np.asarray(visibility_mask(6, 8, causal=False, sliding_window=1, **spanned))[0, 0]
    np.testing.assert_array_equal(found, seen)


def test_a_cached_windowed_block_over_forks_attends_as_its_dense_rule():
    """A cached call over forks reading a block (`_cached_fork_block`) through the public entry, its runs,
    groups, places and slots, attends exactly as the same call under its dense rule's mask, the reference
    path computing both: its groups kept past the call's own causality, which its runs hold."""
    from dew.nn.attention import scaled_dot_product_attention

    spanned, seen = _cached_fork_block()
    query, key, value = (jax.random.normal(jax.random.key(index), (1, length, 2, 16), jnp.float32)
                         for index, length in enumerate((6, 8, 8)))
    spans = scaled_dot_product_attention(query, key, value, sliding_window=1, implementation="reference",
                                         **spanned)
    dense = scaled_dot_product_attention(query, key, value, mask=jnp.asarray(seen)[None, None],
                                         implementation="reference")
    np.testing.assert_array_equal(np.asarray(spans), np.asarray(dense))


