"""A shared-prefix fork in the backbone call (`dew.layout.Forks`): documents that continue another, each
reading its ancestors as its own beginning, so a prefix several rows share is computed once. Rows packed
over their shared prefixes (`dew.data.forked_rows.ForkedRows`) score and train as the rows laid out whole
on every mixer that reads forks; a cached call over a tree of candidates (tree speculative decoding's
verify) reads each token as its path decoded alone; a model that would compute forks otherwise lays the
rows whole.
"""

import contextlib
import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from forks_support import LAYOUTS, assert_forks_as_own_rows
from model_support import TINY_DECODER, float64_twin
from test_qsa_decode import QSA_FIELDS
from reference_error import assert_as_exact, assert_rows_near, dew_path

from dew.batch import BLOCKS_FIELD, COORDINATES_FIELD
from dew.data.forked_rows import ForkedRows
from dew.layout import Forks, coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.engram import Engram, PLELayer
from dew.nn.hyper_connections import HyperConnections
from dew.nn.inputs import MixerCall, ModelInputs
from dew.nn.memory import Gate, InContextMemory, LinearMemory, MLPMemory, Objective
from dew.nn.mixers import AttentionMixer
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.objectives.lm.objective import LMObjective

VOCAB = 37
WIDTH = 24
"""The windows' slots: one holds a group of the shared rows."""

ROWS = [[3, 4, 5, 6, 7, 8, 9, 10, 11], [3, 4, 5, 6, 7, 8, 9, 12], [3, 4, 5, 6, 7, 8, 9, 13, 14, 15],
        [3, 4, 5, 6, 7, 8, 9, 10, 16], [20, 21, 22, 23, 24]]
"""Four rows over one prompt of seven tokens, two of them sharing an eighth, and a row of its own."""

ROW_BLOCKS = [np.asarray(blocks, np.int32) for blocks in (
    [0, 0, 0, 0, 1, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1, 1, 2], [0, 0, 0, 0, 1, 1, 1, 2, 2, 2],
    [0, 0, 0, 0, 1, 1, 1, 2, 2], [0, 0, 1, 1, 1])]
"""`ROWS`' blocks: the prompt's two and each row's own, which a prefix cut inside would read in part."""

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


IN_BLOCKS = LayerKind(mixer=AttentionMixer(bidirectional_blocks=True))
"""Causal attention that reads each block whole (`block_bidirectional`)."""
BLOCKED = {
    "attention in blocks": lambda: attention_model(layer_types=("blocks",) * 2, kinds={"blocks": IN_BLOCKS}),
    "windowed attention in blocks": lambda: attention_model(
        layer_types=("blocks",) * 2, kinds={"blocks": dataclasses.replace(IN_BLOCKS, window=2)}),
    "mla in blocks": lambda: attention_model(
        mixer={"class": "mla", "fields": {**MLA, "bidirectional_blocks": True}}),
    "qsa in blocks": lambda: attention_model(
        mixer={"class": "qsa_attention", "fields": {**QSA_FIELDS, "bidirectional_blocks": True}}),
    "looped hybrid in blocks": lambda: hybrid_model(
        "gated_delta_net", {"class": "attention", "fields": {"bidirectional_blocks": True}}).clone(
            loop=Loop(3, step_norm=False, rule=ResidualReads(1, TimeReads(knots=2, anchor_shift=True)))),
}
"""The decoders whose rows lie in blocks (`ROW_BLOCKS`), each token reading its own block whole and the
earlier ones, over forks too: attention, attention past a window of two, latent attention, QSA, whose
selection reads the forks' visibility, and a gated delta
net beside attention, its every pass over the forks reading the earlier passes' residuals."""

MODELS = {
    **BLOCKED,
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
    whole (`UNSHARED`) computes them so all the same, and one whose rows lie in blocks (`BLOCKED`) reads each
    block whole within its document."""
    model = MODELS[kind]()
    objective = LMObjective(model, WIDTH - 1)
    assert model.fork_refusal(train=True) is None
    assert objective.shares_prefixes(train=True) is (kind not in UNSHARED)
    fields = {BLOCKS_FIELD: ROW_BLOCKS} if kind in BLOCKED else None
    shared = ForkedRows.pack(ROWS, WIDTH, fields=fields)
    whole = ForkedRows.pack(ROWS, WIDTH, share=False, documents=1, fields=fields)
    assert shared.coordinates.forks is not None and whole.coordinates.forks is None
    assert shared.tokens.shape[0] < whole.tokens.shape[0]
    weights = jnp.asarray(np.random.default_rng(7).uniform(0.5, 1.5, (len(ROWS), max(map(len, ROWS)) - 1)),
                          jnp.float32)
    initialized = jax.jit(objective.init)

    def scored(objective, forks):
        rows = ModelInputs(jnp.asarray(forks.tokens), token_fields={
            COORDINATES_FIELD: forks.coordinates,
            **{name: jnp.asarray(field) for name, field in forks.fields.items()}})

        def run(variables):
            def loss(params):
                losses = forks.targets(objective.token_scores({**variables, "params": params}, rows).losses)
                return jnp.sum(losses * weights), losses

            grads, losses = jax.grad(loss, has_aux=True)(variables["params"])
            return {"losses": losses, "grads": grads}
        return jax.jit(run)

    assert_as_exact(scored(objective, shared), dew_path(scored(objective, whole)),
                    lambda seed: (nn.unbox(initialized(jax.random.key(seed))),), f"{kind} over forks",
                    seeds=KIND_SEEDS.get(kind, FORK_SEEDS),
                    truth_fn=scored(LMObjective(float64_twin(model), WIDTH - 1), whole))


# ---------------------------------------------------------------- a cached call over a tree of candidates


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


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("mixer", ["lightning_attention", "gated_delta_net", "memory"])
def test_forked_rows_over_an_explicit_sequence_split_match_separate_rows(mixer):
    """Shared-prefix rows (`ForkedRows.pack`, each block's prefix continued by multiple branches) scored and
    differentiated through recurrent mixers (`forked_scan`, `held_scan`, `_forked_shares`) on an Explicit
    data-and-sequence mesh (`MeshSpec(data=2, sequence=2, explicit=('data', 'sequence'))`) match separate
    unsplit rows in forward logits and every parameter gradient while preserving Explicit output placement."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.training import MeshSpec

    rows = [
        *ROWS[:4],
        [17, 18, 19, 20, 21, 22, 23, 24],
        [17, 18, 19, 20, 21, 22, 25, 26],
        [17, 18, 19, 20, 21, 22, 27, 28, 29],
        [17, 18, 19, 20, 21, 22, 23, 30],
    ]
    shared = ForkedRows.pack(rows, WIDTH, blocks=2)
    whole = ForkedRows.pack(rows, WIDTH, share=False, documents=1)
    assert shared.tokens.shape == (2, WIDTH) and shared.coordinates.forks is not None
    model = hybrid_model(mixer)
    assert model.fork_refusal(train=True) is None
    variables = nn.unbox(model.init(jax.random.key(0), jnp.asarray(whole.tokens),
                                    coordinates=whole.coordinates))
    mask = np.asarray(shared.index >= 0)
    row_weights = np.where(
        mask[..., None],
        np.random.default_rng(0x17966).normal(size=(*mask.shape, VOCAB)).astype(np.float32),
        0.0,
    )
    shared_weights = np.zeros((shared.tokens.shape[0], WIDTH, VOCAB), np.float32)
    per_block = len(rows) // 2
    for row_idx in range(len(rows)):
        block_idx = row_idx // per_block
        for pos, slot in enumerate(np.asarray(shared.index[row_idx])):
            if slot >= 0:
                shared_weights[block_idx, int(slot)] += row_weights[row_idx, pos]

    def ref_step(params):
        def loss(p):
            logits = model.apply({**variables, "params": p}, jnp.asarray(whole.tokens),
                                 coordinates=whole.coordinates)
            return jnp.sum(whole.gathered(logits) * jnp.asarray(row_weights)), logits

        grads, logits = jax.grad(loss, has_aux=True)(params)
        return logits, grads

    whole_logits, whole_grads = jax.jit(ref_step)(variables["params"])

    mesh = MeshSpec(sequence=2, explicit=("data", "sequence")).build(jax.devices()[:4])
    split_2d = NamedSharding(mesh, PartitionSpec("data", "sequence"))
    split_rows = NamedSharding(mesh, PartitionSpec("data", None))
    split_3d = NamedSharding(mesh, PartitionSpec("data", "sequence", None))

    def place_leaf(leaf):
        if jnp.shape(leaf) == shared.tokens.shape:
            return jax.device_put(jnp.asarray(leaf), split_2d)
        if jnp.ndim(leaf) == 2 and leaf.shape[0] == shared.tokens.shape[0]:
            return jax.device_put(jnp.asarray(leaf), split_rows)
        return leaf

    def explicit_step(params, tokens, coords, weights, base):
        def loss(p):
            logits = model.apply({**variables, "params": p}, tokens, coordinates=coords)
            return jnp.sum(logits * weights), logits

        grads, logits = jax.grad(loss, has_aux=True)(params)
        assert coords.forks is not None and coords.segments is not None
        kw_positions = coords.forks.positions(coords.segments, valid=coords.valid, base=base)
        return logits, grads, coords.predecessors(), kw_positions

    base_host = np.asarray([3, 5], np.int32)
    replicated_params = NamedSharding(mesh, PartitionSpec())
    placed_params = jax.tree.map(lambda leaf: jax.device_put(leaf, replicated_params), variables["params"])
    placed_tokens = jax.device_put(jnp.asarray(shared.tokens), split_2d)
    placed_coords = jax.tree.map(place_leaf, shared.coordinates)
    placed_weights = jax.device_put(jnp.asarray(shared_weights), split_3d)
    placed_base = jax.device_put(jnp.asarray(base_host), NamedSharding(mesh, PartitionSpec("data")))
    expected_preds = shared.coordinates.predecessors(xp=np)
    assert shared.coordinates.forks is not None and shared.coordinates.segments is not None
    expected_kw_pos = shared.coordinates.forks.positions(
        shared.coordinates.segments, valid=shared.coordinates.valid, base=base_host, xp=np)
    # Exercise both with ambient `jax.set_mesh(mesh)` and meshless (Explicit types only, no `set_mesh`).
    for with_mesh in (True, False):
        scope = jax.set_mesh(mesh) if with_mesh else contextlib.nullcontext()
        with scope, nn.logical_axis_rules(DEFAULT_RULES):
            logits, grads, preds, kw_positions = jax.jit(explicit_step)(
                placed_params, placed_tokens, placed_coords, placed_weights, placed_base)
        assert logits.sharding.is_equivalent_to(split_3d, 3), (with_mesh, logits.sharding, split_3d)
        assert kw_positions.sharding.is_equivalent_to(split_2d, 2), (with_mesh, kw_positions.sharding)
        np.testing.assert_array_equal(np.asarray(preds), expected_preds)
        np.testing.assert_array_equal(np.asarray(kw_positions), expected_kw_pos)
        assert_rows_near(np.asarray(shared.gathered(jnp.asarray(logits)))[mask],
                         np.asarray(whole.gathered(jnp.asarray(whole_logits)))[mask],
                         f"{mixer} explicit forked logits (mesh={with_mesh})", scaled=1e-4)
        if with_mesh:
            _check_forked_gathered_and_targets_placement(mixer, rows, mesh, split_2d, split_rows,
                                                         split_3d, logits)
        grad_leaves = jax.tree.leaves(grads)
        assert any(float(np.max(np.abs(np.asarray(leaf)))) > 0.0 for leaf in grad_leaves)
        for index, (got, want) in enumerate(zip(grad_leaves, jax.tree.leaves(whole_grads), strict=True)):
            got_arr, want_arr = np.asarray(got), np.asarray(want)
            assert np.isfinite(got_arr).all()
            assert_rows_near(got_arr.reshape(1, -1), want_arr.reshape(1, -1),
                             f"{mixer} explicit forked grad[{index}] (mesh={with_mesh})", scaled=1e-4)
    if mixer in ("lightning_attention", "gated_delta_net"):
        _check_forked_recurrence_sm103_hlo(mixer, rows)


def _check_forked_gathered_and_targets_placement(
    mixer: str, rows: list[list[int]], mesh, split_2d, split_rows, split_3d, logits,
) -> None:
    """Row 18807: `ForkedRows.gathered` preserves explicit `sequence` placement and reduction metadata
    when original token slots divide `sequence`, and `targets` slices shortened width via `slice_sequence`."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.sharding import sums_taken

    even_pack = ForkedRows.pack([row[:8] for row in rows], WIDTH, length=8, blocks=2)
    even_placed = dataclasses.replace(even_pack,
                                      index=jax.device_put(jnp.asarray(even_pack.index), split_2d))
    with jax.set_mesh(mesh):
        gathered_sh = jax.jit(even_placed.gathered)(logits)
        assert gathered_sh.sharding.is_equivalent_to(split_3d, 3), gathered_sh.sharding
        red_vals = jax.device_put(np.asarray(logits),
                                  NamedSharding(mesh, PartitionSpec("data", None, None,
                                                                    reduced={"sequence"})))
        placed_rows = jax.device_put(jnp.asarray(even_pack.index), split_rows)

        def _reduced_gather(v):
            gath = dataclasses.replace(even_pack, index=placed_rows).gathered(v)
            assert jax.typeof(gath).sharding.spec == PartitionSpec(
                "data", None, None, reduced={"sequence"}), jax.typeof(gath).sharding
            return jax.sharding.reshard(gath, PartitionSpec("data", None, None))

        red_gath = jax.jit(_reduced_gather)(red_vals)
        assert_rows_near(np.asarray(red_gath).reshape(-1, VOCAB),
                         np.asarray(gathered_sh).reshape(-1, VOCAB),
                         f"{mixer} explicit reduced forked gather", scaled=1e-5)

        # Unreduced partial contributions across `sequence=2` resolve once without double-adding.
        logits_np = np.asarray(logits)
        half0 = logits_np * 0.35
        half1 = logits_np * 0.65
        pair = jax.device_put(np.stack([half0, half1], axis=0),
                              NamedSharding(mesh, PartitionSpec("sequence", "data", None, None)))

        def _unreduced_gather(stacked):
            partial = jax.shard_map(
                lambda x: x[0], mesh=mesh,
                in_specs=(PartitionSpec("sequence", "data", None, None),),
                out_specs=PartitionSpec("data", None, None, unreduced={"sequence"}),
                check_vma=False,
            )(stacked)
            gath = dataclasses.replace(even_pack, index=placed_rows).gathered(partial)
            assert not jax.typeof(gath).sharding.spec.unreduced, jax.typeof(gath).sharding
            return sums_taken(gath)

        unred_gath = jax.jit(_unreduced_gather)(pair)
        assert_rows_near(np.asarray(unred_gath).reshape(-1, VOCAB),
                         np.asarray(gathered_sh).reshape(-1, VOCAB),
                         f"{mixer} explicit unreduced forked gather", scaled=1e-5)

        # Row 19012: odd pack width `W=9` needs multiple windows per block; supply distinct finite scores for
        # EVERY packed window `[P, 8, V]` and verify against an independent numpy oracle beside `split_3d`.
        odd_pack = ForkedRows.pack([row[:9] for row in rows], 9, length=9, blocks=2)
        odd_windows = odd_pack.tokens.shape[0]
        assert odd_windows > np.asarray(logits).shape[0]
        odd_vals_np = np.random.default_rng(19012).standard_normal(
            (odd_windows, 8, VOCAB)).astype(np.float32)
        odd_placed = dataclasses.replace(
            odd_pack, index=jax.device_put(jnp.asarray(odd_pack.index), split_rows))
        odd_sh = jax.device_put(odd_vals_np, split_3d)
        targets_sh = jax.jit(odd_placed.targets)(odd_sh)
        assert isinstance(targets_sh.sharding, NamedSharding)
        assert targets_sh.sharding.spec == split_3d.spec, targets_sh.sharding
        _check_empty_and_replicated_unreduced_fork_targets(
            mesh, even_pack, logits_np, gathered_sh, rows, mixer)
    targets_np = np.asarray(targets_sh)
    assert np.all(np.isfinite(targets_np)), "odd-width forked targets must be finite"
    # Independent slot oracle: map each real token slot directly from `odd_pack.index` (per block) into
    # `odd_vals_np`.
    idx_np = np.asarray(odd_pack.index)
    odd_rows, odd_len = idx_np.shape
    odd_width = odd_pack.tokens.shape[1]
    rows_per_block = odd_rows // odd_pack.blocks
    wins_per_block = odd_windows // odd_pack.blocks
    oracle = np.zeros((odd_rows, odd_len - 1, VOCAB), dtype=np.float32)
    for r in range(odd_rows):
        block_win = (r // rows_per_block) * wins_per_block
        for c in range(odd_len - 1):
            flat = int(idx_np[r, c + 1])
            if flat >= 0:
                local_win, pos = divmod(flat, odd_width)
                if pos > 0:
                    oracle[r, c] = odd_vals_np[block_win + local_win, pos - 1]
    targets_ref = np.asarray(odd_pack.targets(jnp.asarray(odd_vals_np)))
    assert np.all(np.isfinite(targets_ref))
    assert_rows_near(targets_np.reshape(-1, VOCAB), oracle.reshape(-1, VOCAB),
                     f"{mixer} explicit odd-width forked targets vs slot oracle", scaled=1e-5)
    assert_rows_near(targets_np.reshape(-1, VOCAB), targets_ref.reshape(-1, VOCAB),
                     f"{mixer} explicit sequence-sharded odd-width forked targets", scaled=1e-5)


def _check_empty_and_replicated_unreduced_fork_targets(mesh, even_pack, logits_np, gathered_sh, rows,
                                                       mixer: str) -> None:
    """Rows 18977, 18979: single-token / zero-width next-token targets and replicated `unreduced` gathers."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.data.forked_rows import ForkedRows

    # Row 18977: single-token rows (`length=1`) and empty next-token values (`width=0`) preserve shape and
    # placement without crashing on `reshape(blocks, -1, 0)`.
    one_tok = ForkedRows.pack([row[:1] for row in rows], 4, length=1, blocks=2)
    vals_3 = jnp.zeros((one_tok.tokens.shape[0], 3, VOCAB), jnp.float32)
    out_empty = one_tok.targets(vals_3)
    assert out_empty.shape == (one_tok.rows, 0, VOCAB), out_empty.shape
    split_data = NamedSharding(mesh, PartitionSpec("data", None))
    one_placed = dataclasses.replace(one_tok, index=jax.device_put(jnp.asarray(one_tok.index), split_data))

    def _check_one_tok(v):
        out = one_placed.targets(v)
        assert jax.typeof(out).sharding.spec == PartitionSpec("data", None, None), jax.typeof(out).sharding
        return out

    out_empty_sh = jax.jit(_check_one_tok)(
        jax.device_put(vals_3, NamedSharding(mesh, PartitionSpec("data", None, None))))
    assert out_empty_sh.shape == (one_tok.rows, 0, VOCAB), out_empty_sh.shape

    zero_win = ForkedRows.pack([row[:1] for row in rows], 1, length=2, blocks=2)
    vals_0 = jnp.zeros((zero_win.tokens.shape[0], 0, VOCAB), jnp.float32)
    out_zero = zero_win.targets(vals_0)
    assert out_zero.shape == (zero_win.rows, 1, VOCAB) and not np.any(np.asarray(out_zero))
    zero_placed = dataclasses.replace(
        zero_win, index=jax.device_put(jnp.asarray(zero_win.index), split_data))
    out_zero_sh = jax.jit(zero_placed.targets)(
        jax.device_put(vals_0, NamedSharding(mesh, PartitionSpec("data", None, None))))
    assert out_zero_sh.shape == (zero_win.rows, 1, VOCAB) and not np.any(np.asarray(out_zero_sh))
    assert isinstance(out_zero_sh.sharding, NamedSharding)
    assert out_zero_sh.sharding.spec == PartitionSpec("data", None, None), out_zero_sh.sharding

    # Row 18979: replicated operand with Explicit `unreduced={"sequence"}` (zero split dims) resolves before
    # gather rather than bypassing `inferred_like`.
    rep_pair = jax.device_put(np.stack([logits_np * 0.4, logits_np * 0.6], axis=0),
                              NamedSharding(mesh, PartitionSpec("sequence", None, None, None)))
    rep_index = jax.device_put(jnp.asarray(even_pack.index), NamedSharding(mesh, PartitionSpec(None, None)))

    def _rep_unreduced_gather(stacked):
        partial = jax.shard_map(
            lambda x: x[0], mesh=mesh,
            in_specs=(PartitionSpec("sequence", None, None, None),),
            out_specs=PartitionSpec(None, None, None, unreduced={"sequence"}),
            check_vma=False,
        )(stacked)
        return dataclasses.replace(even_pack, index=rep_index).gathered(partial)

    rep_gath = jax.jit(_rep_unreduced_gather)(rep_pair)
    assert isinstance(rep_gath.sharding, NamedSharding)
    assert not rep_gath.sharding.spec.unreduced, rep_gath.sharding
    assert_rows_near(np.asarray(rep_gath).reshape(-1, VOCAB),
                     np.asarray(gathered_sh).reshape(-1, VOCAB),
                     f"{mixer} replicated unreduced forked gather", scaled=1e-5)


def _check_forked_recurrence_sm103_hlo(mixer: str, rows: list[list[int]]) -> None:
    """Compile the Explicit sequence-split forked recurrent mixer on `sm103` (`MeshSpec(sequence=2,
    explicit=('data', 'sequence'))`) with gradients and verify the recurrent route matches the unsplit
    baseline (`GATED_DELTA_RULE`), emits matching recurrence kernels with zero spills, and bounds sequence
    `all-gather` communication."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.distributed.placement import unboxed
    from dew.mesh import DEFAULT_RULES
    from dew.nn.inputs import AttentionMetadata, MixerCall
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import assembled, refusals
    from dew.nn.linear import GatedDeltaNet
    from dew.nn.mixers.lightning import LightningAttention, lightning_slopes
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    b300_mesh = MeshSpec(sequence=2, explicit=("data", "sequence")).build(
        compile_only_gpus("sm103", 4))
    split_2d = NamedSharding(b300_mesh, PartitionSpec("data", "sequence"))
    split_rows = NamedSharding(b300_mesh, PartitionSpec("data", None))
    split_3d = NamedSharding(b300_mesh, PartitionSpec("data", "sequence", None))
    unsplit_3d = NamedSharding(b300_mesh, PartitionSpec("data", None, None))
    replicated = NamedSharding(b300_mesh, PartitionSpec())

    b300_width = 256
    b300_shared = ForkedRows.pack(rows, b300_width, blocks=2)
    b300_mixer = (
        GatedDeltaNet(emb_features=128, num_k_heads=2, num_v_heads=2, head_k_dim=64, head_v_dim=64,
                      conv_kernel=4, chunk_size=64, dtype=jnp.bfloat16)
        if mixer == "gated_delta_net" else
        LightningAttention(emb_features=128, num_heads=2, head_dim=64, slopes=lightning_slopes(2),
                           layers=2, chunk_size=64, dtype=jnp.bfloat16)
    )

    def compile_placed(*, seq_split: bool):
        tok_sharding = split_2d if seq_split else split_rows
        act_sharding = split_3d if seq_split else unsplit_3d
        x_spec = jax.ShapeDtypeStruct((*b300_shared.tokens.shape, 128), jnp.bfloat16, sharding=act_sharding)

        def spec_leaf(leaf):
            arr = np.asarray(leaf)
            if arr.shape == b300_shared.tokens.shape:
                return jax.ShapeDtypeStruct(arr.shape, arr.dtype, sharding=tok_sharding)
            if arr.ndim == 2 and arr.shape[0] == b300_shared.tokens.shape[0]:
                return jax.ShapeDtypeStruct(arr.shape, arr.dtype, sharding=split_rows)
            return leaf

        coords_spec = jax.tree.map(spec_leaf, b300_shared.coordinates)
        weights_spec = jax.ShapeDtypeStruct((*b300_shared.tokens.shape, 128), jnp.bfloat16,
                                            sharding=act_sharding)
        with compiling_for("sm103", b300_mesh), jax.set_mesh(b300_mesh), nn.logical_axis_rules(DEFAULT_RULES):
            raw_vars = unboxed(jax.eval_shape(
                lambda key, x, c: b300_mixer.init(
                    key, x, MixerCall(metadata=AttentionMetadata(coordinates=c),
                                      depth=jnp.zeros((1, 1), jnp.int32))),
                jax.eval_shape(jax.random.key, 0), x_spec, coords_spec))
            param_specs = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=replicated),
                                       raw_vars["params"])

            def step(params, x, coords, weights):
                call = MixerCall(metadata=AttentionMetadata(coordinates=coords),
                                 depth=jnp.zeros((1, 1), jnp.int32))

                def loss(p):
                    out = jnp.asarray(b300_mixer.apply({"params": p}, x, call))
                    return jnp.sum(out.astype(jnp.float32) * weights.astype(jnp.float32)), out

                grads, out = jax.grad(loss, has_aux=True)(params)
                return out, grads

            with refusals.scope(), generation.routes() as routes:
                lowered = jax.jit(step).lower(param_specs, x_spec, coords_spec, weights_spec)
                exe = lowered.compile()
                assert not refusals.misses()
        recur_routes = [(r.kernel, r.refusal) for r in routes
                        if r.choice == generation.Choice.GATED_DELTA_RULE.value]
        calls = sorted(call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True))
        insts = hlo_instructions(exe)
        all_gathers = [name for name, inst in insts.items() if inst.op == "all-gather"]
        reduce_scatters = [name for name, inst in insts.items() if inst.op == "reduce-scatter"]
        return (exe.output_shardings[0], recur_routes, calls, all_gathers, reduce_scatters,
                assembled.binaries(exe))

    unsplit_sharding, unsplit_routes, unsplit_calls, unsplit_ag, unsplit_rs, _ = compile_placed(
        seq_split=False)
    split_sharding, split_routes, split_calls, split_ag, split_rs, binaries = compile_placed(seq_split=True)
    assert unsplit_sharding.is_equivalent_to(unsplit_3d, 3), unsplit_sharding
    assert split_sharding.is_equivalent_to(split_3d, 3), split_sharding
    assert split_routes and split_routes == unsplit_routes, (split_routes, unsplit_routes)
    assert all(refusal is None and kernel != "xla" for kernel, refusal in split_routes), split_routes
    assert split_calls and split_calls == unsplit_calls, (split_calls, unsplit_calls)
    assert binaries and not any(binary.spills or binary.frame for binary in binaries), binaries
    assert not unsplit_ag and not unsplit_rs, (unsplit_ag, unsplit_rs)
    # Isolated forked mixer gathers only its sequence-split recurrence/conv inputs at the fork boundary.
    assert 0 < len(split_ag) <= 10, split_ag
    assert len(split_rs) <= 4, split_rs

    if mixer == "gated_delta_net":
        _check_forked_scan_preserves_trailing_shard(b300_shared)


def _check_forked_scan_preserves_trailing_shard(b300_shared) -> None:
    """Real forked gated-delta recurrence (`forked_scan` -> `chunk_gated_delta_rule` -> `_rows_local`) on a
    3-axis Explicit mesh `P('data', 'sequence', 'tensor', None)` preserves `'tensor'` head sharding across
    forward and backward without gathering across `'tensor'`, and matches replicated forward+backward values
    on a live `('data', 'tensor')` CPU mesh (rows 17966, 18743)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.recurrence_chunk import chunk_gated_delta_rule
    from dew.nn.linear import forked_scan
    from dew.telemetry.instrumentation import hlo_instructions

    def forked_rule(convolved, **kw):
        q, k, v, g, beta = convolved
        return chunk_gated_delta_rule(q, k, v, g, beta, **kw, chunk_size=4)

    def run_forked(q, k, v, g, beta, coords, start):
        return forked_scan((q, k, v, g, beta), forked_rule, coords, start, named=False)

    # 1. 8-device 3-axis Explicit sm103 compile: forward + backward keep P('data', 'sequence', 'tensor', None)
    # and never emit an all-gather across the 'tensor' head axis (replica pairs {0,1}, {2,3}, {4,5}, {6,7}).
    mesh3 = Mesh(np.asarray(compile_only_gpus("sm103", 8)).reshape(2, 2, 2),
                 ("data", "sequence", "tensor"),
                 axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit))
    sh4 = NamedSharding(mesh3, P("data", "sequence", "tensor", None))
    sh3 = NamedSharding(mesh3, P("data", "sequence", "tensor"))
    sh_state = NamedSharding(mesh3, P("data", "tensor", None, None))
    sh_2d = NamedSharding(mesh3, P("data", "sequence"))
    sh_row = NamedSharding(mesh3, P("data", None))
    tok_shape = b300_shared.tokens.shape
    coords_spec = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(
            np.asarray(leaf).shape, np.asarray(leaf).dtype,
            sharding=sh_2d if np.asarray(leaf).shape == tok_shape else sh_row)
        if isinstance(leaf, (np.ndarray, jax.Array)) else leaf,
        b300_shared.coordinates)
    q_s = jax.ShapeDtypeStruct((*tok_shape, 4, 8), jnp.bfloat16, sharding=sh4)
    k_s = jax.ShapeDtypeStruct((*tok_shape, 4, 8), jnp.bfloat16, sharding=sh4)
    v_s = jax.ShapeDtypeStruct((*tok_shape, 4, 8), jnp.bfloat16, sharding=sh4)
    g_s = jax.ShapeDtypeStruct((*tok_shape, 4), jnp.float32, sharding=sh3)
    b_s = jax.ShapeDtypeStruct((*tok_shape, 4), jnp.float32, sharding=sh3)
    st_s = jax.ShapeDtypeStruct((tok_shape[0], 4, 8, 8), jnp.float32, sharding=sh_state)

    def fwd_bwd(q, k, v, g, beta, coords, start):
        def loss(q, k, v, g, beta, start):
            out = run_forked(q, k, v, g, beta, coords, start)
            return jnp.sum(out.astype(jnp.float32) ** 2), out
        (_, out), grads = jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
            q, k, v, g, beta, start)
        return out, grads

    with compiling_for("sm103", mesh3), jax.set_mesh(mesh3):
        exe = jax.jit(fwd_bwd).lower(q_s, k_s, v_s, g_s, b_s, coords_spec, st_s).compile()
    out_sh = [sh.spec for sh in jax.tree.leaves(exe.output_shardings)]
    assert out_sh[0] == P("data", "sequence", "tensor", None), out_sh
    assert out_sh[1:4] == [P("data", "sequence", "tensor", None)] * 3, out_sh
    assert out_sh[4:6] == [P("data", "sequence", "tensor")] * 2, out_sh
    assert out_sh[6] == P("data", "tensor", None, None), out_sh
    ag_groups = [inst.groups for inst in hlo_instructions(exe).values() if inst.op == "all-gather"]
    assert ag_groups
    # Mesh shape (2, 2, 2) = (data, sequence, tensor): sequence-only all-gathers pair stride-2 devices
    # {(0,2),(1,3),(4,6),(5,7)}, never adjacent tensor-axis pairs or wider device groups.
    seq_groups = ((0, 2), (1, 3), (4, 6), (5, 7))
    assert all(groups == seq_groups for groups in ag_groups), ag_groups

    # 2. Live 4-device CPU Explicit ('data', 'tensor') forward + backward parity against replicated.
    mesh2 = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"),
                 axis_types=(AxisType.Explicit, AxisType.Explicit))
    rng = np.random.default_rng(18743)
    q = jnp.asarray(rng.normal(size=(*tok_shape, 4, 8)) * 0.2, jnp.float32)
    k = jnp.asarray(rng.normal(size=(*tok_shape, 4, 8)) * 0.2, jnp.float32)
    v = jnp.asarray(rng.normal(size=(*tok_shape, 4, 8)) * 0.2, jnp.float32)
    g = jnp.asarray(-np.abs(rng.normal(size=(*tok_shape, 4))) * 0.1, jnp.float32)
    beta = jnp.asarray(rng.uniform(0.1, 0.5, size=(*tok_shape, 4)), jnp.float32)
    start = jnp.asarray(rng.normal(size=(tok_shape[0], 4, 8, 8)) * 0.1, jnp.float32)
    coords = jax.tree.map(
        lambda leaf: jnp.asarray(leaf) if isinstance(leaf, (np.ndarray, jax.Array)) else leaf,
        b300_shared.coordinates)
    ref_out, ref_grads = jax.jit(fwd_bwd)(q, k, v, g, beta, coords, start)
    d4 = NamedSharding(mesh2, P("data", None, "tensor", None))
    d3 = NamedSharding(mesh2, P("data", None, "tensor"))
    ds = NamedSharding(mesh2, P("data", "tensor", None, None))
    dc = NamedSharding(mesh2, P("data", None))
    with jax.set_mesh(mesh2):
        sh_out, sh_grads = jax.jit(fwd_bwd)(
            jax.device_put(q, d4), jax.device_put(k, d4), jax.device_put(v, d4),
            jax.device_put(g, d3), jax.device_put(beta, d3),
            jax.tree.map(lambda leaf: jax.device_put(leaf, dc) if isinstance(leaf, jax.Array) else leaf,
                         coords),
            jax.device_put(start, ds))
    assert sh_out.sharding.spec == P("data", None, "tensor", None), sh_out.sharding
    assert_rows_near(np.asarray(sh_out).reshape(-1, 8), np.asarray(ref_out).reshape(-1, 8),
                     "forked gated_delta_net explicit (data, tensor) out", scaled=1e-4)
    for idx, (got, want) in enumerate(zip(sh_grads, ref_grads, strict=True)):
        assert_rows_near(np.asarray(got).reshape(1, -1), np.asarray(want).reshape(1, -1),
                         f"forked gated_delta_net explicit (data, tensor) grad[{idx}]", scaled=1e-4)
