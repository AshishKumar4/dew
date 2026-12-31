"""A looped block's later pass reading its first pass's keys beside its own (the Loop-Pass Transformer's,
arXiv 2610.02383): `MixerContext.pass_kv`, `PassKV`, `CausalSelfAttention._sourced`."""

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from jax.core import ShapedArray
from model_support import attending, model_draw, refined_estimate, refined_query, with_logit_cotangent
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, dew_path, with_gradients
from test_loop import VOCAB, tiny

from dew.layout import coordinates
from dew.nn import attention
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.flops import attention_flops
from dew.nn.inputs import PLAIN_CALL, AttentionMetadata, MixerCall
from dew.nn.kernels import generation
from dew.nn.mixer_base import MixerContext, PassKV
from dew.nn.mixers import pass_keys
from dew.nn.mixers.attention import CausalSelfAttention
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.nn.programs import equations
from dew.registry import mixers

ROWS, LENGTH, FEATURES = 2, 12, 64
SEGMENTS = np.array([[1] * 5 + [2] * 7, [1] * 9 + [0] * 3])
"""Two rows of packed documents, the second's last tokens padding."""
NAME = "pass_kv_0"


def _places(segments: np.ndarray) -> np.ndarray:
    """Each token's place within its document, counted from 0."""
    places = np.zeros_like(segments)
    for row in range(segments.shape[0]):
        for at in range(1, segments.shape[1]):
            same = segments[row, at] == segments[row, at - 1]
            places[row, at] = places[row, at - 1] + 1 if same else 0
    return places


def _visible(window: int | None) -> np.ndarray:
    """`[B, S, S]` which of a row's tokens each query reads within its document, causally, and within
    `window` tokens back where given; padding reads and is read by nothing."""
    index = np.arange(LENGTH)
    near = index[:, None] >= index[None, :]
    if window is not None:
        near &= index[:, None] - index[None, :] <= window
    same = (SEGMENTS[:, :, None] == SEGMENTS[:, None, :]) & (SEGMENTS[:, :, None] != 0)
    return near[None] & same


def _layer(window: int, **fields) -> CausalSelfAttention:
    return CausalSelfAttention(ctx=MixerContext(
        emb_features=FEATURES, num_heads=4, num_kv_heads=2, head_dim=16, max_seq_len=2 * LENGTH,
        pass_kv=NAME, pass_kv_window=window, **fields))


def _passes(layer: CausalSelfAttention, *, pairwise: bool, attention: str | None = None,
            train: bool = False, position_bias: jax.Array | None = None):
    """The output of a later pass over `later` after the first pass ran over `first`, its documents its
    rows' packing's, or stated as a caller's pairwise mask (`pairwise`), on the `attention` named where
    given, its logits taking the caller's `position_bias` over its tokens where given; a training call's
    dropout drawn from one key."""
    tokens = coordinates(segments=jnp.asarray(SEGMENTS), positions=jnp.asarray(_places(SEGMENTS)))
    metadata = (AttentionMetadata(coordinates=coordinates(positions=jnp.asarray(_places(SEGMENTS))),
                                  pairwise_mask=jnp.asarray(_visible(None)), position_bias=position_bias)
                if pairwise else AttentionMetadata(coordinates=tokens, position_bias=position_bias))

    def run(variables, first, later):
        store, drawn = {}, {"train": train, "rngs": {"dropout": jax.random.key(7)}}
        with generation.chosen(attention=attention) if attention else contextlib.nullcontext():
            layer.apply(variables, first, MixerCall(metadata=metadata, kv_store=store), **drawn)
            assert isinstance(store[NAME], PassKV)
            return layer.apply(variables, later, MixerCall(metadata=metadata, kv_store=store), **drawn)

    return run


def _joined(layer: CausalSelfAttention, shift: int = 0, position_bias: jax.Array | None = None,
            documents: bool = False):
    """The dense two-source oracle: one call over both passes' tokens laid one after the other, each half at
    its own tokens' places (the second's rotated `shift` places on), whose second half's queries read the
    first half's keys of their causal prefix and the second half's of the last `pass_kv_window + 1` tokens
    within their document (a pairwise mask), each half's keys taking the caller's `position_bias` over its
    tokens where given, and, where `documents`, each half its rows' documents, so each counts its tokens'
    places from its own documents' starts (`counted_places`, what a relative bias reads); its second half's
    output."""
    plain = layer.clone(ctx=dataclasses.replace(layer.ctx, pass_kv=None, pass_kv_window=None))
    causal, near = _visible(None), _visible(layer.ctx.pass_kv_window)
    mask = np.concatenate([np.concatenate([causal, np.zeros_like(causal)], axis=-1),
                           np.concatenate([causal, near], axis=-1)], axis=1)
    places = _places(SEGMENTS)
    # Its own ids the second half's, which its pairwise mask lets read the first's: counted apart.
    later = np.where(SEGMENTS != 0, SEGMENTS + SEGMENTS.max(), 0)
    laid = coordinates(positions=jnp.asarray(np.concatenate([places] * 2, 1)),
                       segments=jnp.asarray(np.concatenate([SEGMENTS, later], 1)) if documents else None)
    metadata = AttentionMetadata(coordinates=laid, pairwise_mask=jnp.asarray(mask),
                                 rotary_positions=jnp.asarray(np.concatenate([places, places + shift], 1)),
                                 position_bias=None if position_bias is None else jnp.tile(
                                     position_bias, (1, 1, 2, 2 if position_bias.shape[-1] > 1 else 1)))

    def run(variables, first, later):
        both = jnp.concatenate([first, later], axis=1)
        return plain.apply(variables, both, MixerCall(metadata=metadata))[:, LENGTH:]

    return run


@pytest.mark.parametrize(("window", "fields", "pairwise"), [
    (0, {}, False), (2, {}, False), (2, {"attention_sinks": True, "output_gate": True}, False),
    (2, {}, True)], ids=["a window of its own token", "a window of three", "sinks and a gate",
                         "documents a caller's mask states"])
def test_a_later_pass_attends_one_softmax_over_its_first_passs_prefix_and_its_own_window(window, fields,
                                                                                       pairwise):
    """A later pass's query reads one softmax over two sources of keys (`pass_keys.sourced`): the first
    pass's at its document's tokens up to its own, and its own pass's at its last `pass_kv_window + 1`
    tokens of its document, its own among them at a window of 0. It computes, as exactly, and
    differentiates (the layer's parameters, both passes' inputs) as the dense oracle laying both passes'
    keys one after the other under a pairwise mask; its sinks and its output gate taken once."""
    layer = _layer(window, **fields)
    variables = layer.init(jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    assert_as_exact(jax.jit(with_gradients(_passes(layer, pairwise=pairwise))),
                    jax.jit(with_gradients(_joined(layer))), _drawn(variables),
                    f"a later pass over its first pass's keys, {window} back", seeds=FEWEST_SEEDS)


@pytest.mark.parametrize(("pairwise", "attention"), [(False, None), (False, "rime"), (True, None)],
                         ids=["packed documents", "packed documents on Rime", "a caller's mask"])
@pytest.mark.parametrize("term", ["position bias", "a query's position bias", "relative bias"])
def test_a_later_pass_takes_its_bias_over_both_sources_as_the_joined_call_does(term, pairwise, attention):
    """A later pass's logits take the caller's position bias over its tokens
    (`AttentionMetadata.position_bias`; one of each query alone, its key axis of one, every key's) or the
    layer's relative bias (`RelativeBias`, by each key's place, the first pass's keys at the places it
    stored) over both sources, the first pass's keys at their own tokens (`pass_keys.both`), where the two
    sources' 24 keys are not the call's 12 tokens, on Rime's launches each source's own: it computes, as
    exactly, and differentiates as the dense oracle over both passes' tokens."""
    from dew.nn.attention_terms import RelativeBias

    layer, bias = _layer(2), None
    if term == "relative bias":
        layer = layer.clone(relative_bias=RelativeBias(rank=3, extent=5))
    else:
        bias = jax.random.normal(jax.random.key(1), (1, 4, LENGTH, LENGTH if term == "position bias" else 1),
                                 jnp.float32)
    variables = layer.init(jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    assert_as_exact(jax.jit(with_gradients(_passes(layer, pairwise=pairwise, attention=attention,
                                                   position_bias=bias))),
                    jax.jit(with_gradients(_joined(layer, position_bias=bias, documents=True))),
                    _drawn(variables),
                    f"a later pass's {term} over both sources", seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("case", ["its documents", "a caller's mask", "a caller's mask over its documents",
                                  "a hidden key", "a hidden key under a caller's mask", "a caller's places"])
def test_a_later_passs_windows_count_real_tokens_across_a_padding_hole(case):
    """A row whose middle slot is padding (`valid` [True, False, True]), its one document running on across
    it ([1, 0, 1]), a later pass of window 1 in a layer of window 2: its last query reads its first pass's
    prefix (the layer's window: its own token and the real one before; all a caller's mask shows) and its
    own pass's last two real tokens, slot
    0 among them, the padding opening no document and widening no window (`pass_keys.counted`,
    `document_begins`, `windowed`). Where the middle slot is a real token whose key the call hides
    (`key_valid` [True, False, True]), its windows count it still, its last query reading its own pass's
    last key alone (the tokens' validity, `pass_keys.real_tokens`, never the keys'), its runs and a caller's
    mask of its ancestry beside that validity alike (`pass_keys.windowed`'s `reached`). Under a caller's mask
    the windows count the tokens as the runs do: the padding its documents state where no validity is given
    (`pass_keys.real_tokens`), and three real tokens at a caller's key places [0, 4, 5] (its
    `key_positions`, in a layer of no window) by their tokens, never those places. It computes, as
    exactly, and differentiates as the dense oracle over both passes whose mask counts real tokens."""
    hidden, placed = case.startswith("a hidden key"), case == "a caller's places"
    by_ids = case.endswith("documents")
    pairwise = placed or "a caller's mask" in case
    segments = np.array([[1, 1, 1]] if hidden or placed else [[1, 0, 1]])
    valid, length = segments != 0, segments.shape[1]
    shown = np.array([[True, False, True]]) if hidden else valid
    counts = np.cumsum(valid, axis=1)
    places = np.maximum(counts - 1, 0)
    layer = CausalSelfAttention(ctx=MixerContext(
        emb_features=FEATURES, num_heads=4, num_kv_heads=2, head_dim=16, max_seq_len=2 * length,
        sliding_window=None if placed else 2, pass_kv=NAME, pass_kv_window=1))
    index = np.arange(length)
    near = (index[:, None] >= index[None, :]) & shown[:, None, :] & valid[:, :, None]
    back = counts[:, :, None] - counts[:, None, :]
    held = coordinates(segments=jnp.asarray(segments), valid=jnp.asarray(valid),
                       positions=jnp.asarray(places))
    own = (coordinates(segments=jnp.asarray(segments), positions=jnp.asarray(places)) if by_ids
           else coordinates(valid=jnp.asarray(valid), positions=jnp.asarray(places)))
    # A hidden key under a caller's mask: the mask its ancestry, the call's key validity beside it.
    ancestry = (index[:, None] >= index[None, :]) & valid[:, :, None]
    metadata = (AttentionMetadata(coordinates=held if hidden else own,
                                  pairwise_mask=jnp.asarray(ancestry if hidden else near),
                                  key_positions=jnp.asarray([[0, 4, 5]]) if placed else None,
                                  key_valid=jnp.asarray(shown) if hidden else None)
                if pairwise else AttentionMetadata(coordinates=held,
                                                   key_valid=jnp.asarray(shown) if hidden else None))

    def passes(variables, first, later):
        store = {}
        layer.apply(variables, first, MixerCall(metadata=metadata, kv_store=store))
        return layer.apply(variables, later, MixerCall(metadata=metadata, kv_store=store))[:, valid[0]]

    plain = layer.clone(ctx=dataclasses.replace(layer.ctx, pass_kv=None, pass_kv_window=None,
                                                sliding_window=None))
    # A caller's mask states what a query reads of its first pass's prefix, past the layer's own window.
    prefixed = near if pairwise else near & (back < 2)
    mask = np.concatenate([np.concatenate([near, np.zeros_like(near)], -1),
                           np.concatenate([prefixed, near & (back <= 1)], -1)], axis=1)
    laid = AttentionMetadata(coordinates=coordinates(positions=jnp.asarray(np.concatenate([places] * 2, 1))),
                             pairwise_mask=jnp.asarray(mask),
                             rotary_positions=jnp.asarray(np.concatenate([places] * 2, 1)))

    def joined(variables, first, later):
        both = jnp.concatenate([first, later], axis=1)
        return plain.apply(variables, both, MixerCall(metadata=laid))[:, length:][:, valid[0]]

    variables = layer.init(jax.random.key(0), jnp.zeros((1, length, FEATURES)))

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        drawn = jax.tree.map(lambda leaf, at: jax.random.normal(at, leaf.shape, leaf.dtype) * 0.2,
                             variables, _keyed(variables, keys[0]))
        first, later = (jax.random.normal(at, (1, length, FEATURES)) for at in keys[1:3])
        return drawn, first, later, jax.random.normal(keys[3], (1, int(valid.sum()), FEATURES))

    assert_as_exact(jax.jit(with_gradients(passes)), jax.jit(with_gradients(joined)), draw,
                    "a later pass's windows across a padding hole", seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("pairwise", [False, True], ids=["its runs", "a caller's mask"])
def test_a_later_pass_reads_none_of_the_keys_its_first_pass_hid(pairwise):
    """A first pass whose call hides its middle key (`key_valid` [True, False, True]) publishes that
    validity with its keys (`PassKV.valid`): a later pass of window 0 whose call hides none reads its first
    pass's prefix but that key, on its runs or under a caller's mask (`pass_keys.sources`, `windowed`),
    computing, as exactly, and differentiating, the hidden key's value taking no gradient, as the dense
    oracle over both passes whose mask hides it from the second half's queries."""
    length = 3
    index, places = np.arange(length), np.arange(length)[None]
    hidden = np.array([[True, False, True]])
    causal = np.broadcast_to(index[:, None] >= index[None, :], (1, length, length))
    layer = CausalSelfAttention(ctx=MixerContext(
        emb_features=FEATURES, num_heads=4, num_kv_heads=2, head_dim=16, max_seq_len=2 * length,
        pass_kv=NAME, pass_kv_window=0))
    held = coordinates(segments=jnp.ones((1, length), jnp.int32), positions=jnp.asarray(places))
    first_call = AttentionMetadata(coordinates=held, key_valid=jnp.asarray(hidden))
    later_call = (AttentionMetadata(coordinates=coordinates(positions=jnp.asarray(places)),
                                    pairwise_mask=jnp.asarray(causal))
                  if pairwise else AttentionMetadata(coordinates=held))

    def passes(variables, first, later):
        store = {}
        layer.apply(variables, first, MixerCall(metadata=first_call, kv_store=store))
        return layer.apply(variables, later, MixerCall(metadata=later_call, kv_store=store))

    plain = layer.clone(ctx=dataclasses.replace(layer.ctx, pass_kv=None, pass_kv_window=None))
    own = causal & (index[:, None] == index[None, :])
    mask = np.concatenate([np.concatenate([causal, np.zeros_like(causal)], -1),
                           np.concatenate([causal & hidden[:, None, :], own], -1)], axis=1)
    laid = AttentionMetadata(coordinates=coordinates(positions=jnp.asarray(np.concatenate([places] * 2, 1))),
                             pairwise_mask=jnp.asarray(mask),
                             rotary_positions=jnp.asarray(np.concatenate([places] * 2, 1)))

    joined = _joined_under(plain, laid, length)

    variables = layer.init(jax.random.key(0), jnp.zeros((1, length, FEATURES)))

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        drawn = jax.tree.map(lambda leaf, at: jax.random.normal(at, leaf.shape, leaf.dtype) * 0.2,
                             variables, _keyed(variables, keys[0]))
        first, later = (jax.random.normal(at, (1, length, FEATURES)) for at in keys[1:3])
        return drawn, first, later, jax.random.normal(keys[3], (1, length, FEATURES))

    assert_as_exact(jax.jit(with_gradients(passes)), jax.jit(with_gradients(joined)), draw,
                    "a later pass past the keys its first pass hid", seeds=FEWEST_SEEDS)


def _routed(call) -> list:
    """The kernels `call()`'s attention routes to, or the one the host cannot lower it on (`Unlowerable`:
    cuDNN's on a host with no GPU, which its route named), alike on a host with cuDNN and one without."""
    from dew.nn.kernels.selection import Unlowerable

    with generation.routes() as routes:
        try:
            call()
        except Unlowerable as refused:
            return [refused.kernel]
    return [route.kernel for route in routes if route.choice == generation.Choice.ATTENTION]


class _TwoPasses(nn.Module):
    """Two passes of one attention layer over a row (`layer`, its `pass_kv` set): the first's over `x`,
    publishing its keys and values, then a later one's over `x` and the first's output, reading them beside
    its own of its window; each under a caller's causal pairwise mask beside its call's visibility where
    `pairwise`."""

    layer: CausalSelfAttention
    pairwise: bool = False

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL):
        if self.pairwise and call.metadata is not None:
            rows, length = x.shape[:2]
            causal = jnp.broadcast_to(jnp.tril(jnp.ones((length, length), bool)), (rows, length, length))
            metadata = dataclasses.replace(call.metadata, pairwise_mask=causal)
            call = dataclasses.replace(call, metadata=metadata)
        store = {}
        first = self.layer(x, dataclasses.replace(call, kv_store=store))
        return self.layer(x + first, dataclasses.replace(call, kv_store=store))


@attending("reference")
@pytest.mark.parametrize("pairwise", [False, True], ids=["its forks' runs", "beside a pairwise mask"])
def test_a_later_pass_over_forks_reads_each_documents_window_as_its_own_row_does(pairwise):
    """A later pass over a row of forks (`dew.layout.Forks`: documents continuing another's) reads its own
    keys of the last `pass_kv_window + 1` tokens its query sees, its ancestry's (`pass_keys._run_backs` over
    its forks' runs, `pass_keys.windowed` over a caller's pairwise mask beside them), and its first pass's
    keys of its causal prefix, as each document's own row of its ancestors and itself reads them: outputs
    and gradients on par (check 1, `forks_support`), a document laid after a sibling of its parent counting
    none of that sibling's tokens in its window."""
    from forks_support import assert_forks_as_own_rows

    module = _TwoPasses(_layer(2), pairwise=pairwise)
    variables = jax.jit(module.init)(jax.random.key(0), jnp.ones((1, 4, FEATURES)))
    assert_forks_as_own_rows(module, variables, FEATURES, "permuted", "a later pass's windows over forks",
                             gradient_seeds=FEWEST_SEEDS, positioned=True)


def _later_under_cudnn(later: AttentionMetadata | None):
    """An uncached two-pass layer of a later window of two in bf16, its first pass run as its run chooses,
    its later pass (under `later`) within a run naming cuDNN (`generation.chosen`), traced for an H100: the
    later pass's attention routes (`_routed`)."""
    layer = _layer(2, dtype=jnp.bfloat16)
    inputs = jax.ShapeDtypeStruct((ROWS, LENGTH, FEATURES), jnp.bfloat16)
    variables = jax.eval_shape(layer.init, jax.random.key(0), inputs)

    def run(variables, first, second):
        store = {}
        layer.apply(variables, first, MixerCall(kv_store=store))
        with generation.chosen(attention="cudnn"):
            return _routed(lambda: layer.apply(variables, second, MixerCall(metadata=later, kv_store=store)))

    with generation.assumed("sm90"):
        taken: list = []
        jax.eval_shape(lambda *arguments: taken.extend(run(*arguments)), variables, inputs, inputs)
    return taken


def test_a_call_naming_cudnn_over_runs_of_keys_runs_them_on_cudnn_as_the_mask_they_mean():
    """A later pass over its two sources' runs within a run naming cuDNN keeps the request
    (`pass_keys.sourced`), as a bf16 call naming cuDNN over runs of its keys does: cuDNN, reading no runs,
    takes them as the mask they mean, its dense bias (`attention._attention_kernel`), as it takes a caller's
    mask, so each is routed to cuDNN on an H100, never refused (`key_runs`: a preference an automatic route
    keeps) nor handed to another kernel; on the GPU, `test_cudnn_runs_named_runs_of_keys_as_its_bias`."""
    taken = _later_under_cudnn(None)
    assert taken and set(taken) == {"cudnn"}, taken
    query, key, value, runs, documents, _ = _sourced(0, rows=1)
    typed = [jax.ShapeDtypeStruct(each.shape, jnp.bfloat16) for each in (query, key, value)]
    named: list = []
    with generation.assumed("sm90"):
        jax.eval_shape(lambda q, k, v: named.extend(_routed(lambda: attention.scaled_dot_product_attention(
            q, k, v, key_runs=runs, segment_ids=documents, implementation="cudnn"))), *typed)
    assert named and set(named) == {"cudnn"}, named


@pytest.mark.gpu(reason="cuDNN's fused attention on the GPU")
def test_cudnn_runs_named_runs_of_keys_as_its_bias():
    """A bf16 call naming cuDNN over a later pass's two sources' runs, on the GPU: its program runs cuDNN's
    fused attention with the mask the runs mean as its bias, forward and back (`__cudnn$fmha` calls of a
    bias), and computes and differentiates as xla's kernel over the same mask, from float64."""
    from dew.telemetry import hlo

    def draw(seed):
        query, key, value, runs, documents, cotangent = _sourced(seed, rows=1)
        return (*(each.astype(jnp.bfloat16) for each in (query, key, value)), runs, documents,
                cotangent.astype(jnp.bfloat16))

    named = jax.jit(_pulled("cudnn", apart=False))
    (module,) = hlo.compiled_modules(named.lower(*draw(0)).compile())
    emitted = [target for op in hlo.instructions(module)
               if (target := op.custom_call_target) is not None and target.startswith("__cudnn$fmha")]
    assert any("Bias" in each and "Backward" not in each for each in emitted), emitted
    assert any("Bias" in each and "Backward" in each for each in emitted), emitted
    assert_as_exact(named, jax.jit(_pulled("xla", apart=False)), draw, "cuDNN named over runs of keys",
                    seeds=FEWEST_SEEDS, truth_fn=_pulled("reference", apart=False))


def test_a_later_pass_under_a_callers_mask_naming_cudnn_runs_its_mask_on_cudnn():
    """A later pass whose call states its visibility as a caller's pairwise mask, within a run naming cuDNN:
    it reads both sources under the mask built over them (`pass_keys.windowed`), which the named cuDNN runs
    as its dense bias (`attention.kernel_for_materialized_mask`), its attention routed to cuDNN, never xla
    in its place."""
    places = jnp.asarray(_places(SEGMENTS))
    later = AttentionMetadata(coordinates=coordinates(positions=places),
                              pairwise_mask=jnp.asarray(_visible(None)))
    taken = _later_under_cudnn(later)
    assert taken and set(taken) == {"cudnn"}, taken


def test_a_later_pass_under_bidirectional_blocks_reads_no_later_key_of_either_source():
    """A later pass of a layer reading bidirectional blocks (`block_groups`, a block's tokens each seeing
    the block whole): its first pass's keys are those of its causal prefix and its own pass's those of its
    window up to its own, no later key of its block in either source (`pass_keys.windowed`), so it computes
    and differentiates as the dense oracle over both sources without the blocks."""
    layer = CausalSelfAttention(ctx=_layer(0).ctx, bidirectional_blocks=True)
    variables = layer.init(jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    blocks = jnp.asarray(np.arange(LENGTH)[None, :] // 4 + 1).repeat(ROWS, axis=0)
    tokens = coordinates(segments=jnp.asarray(SEGMENTS), positions=jnp.asarray(_places(SEGMENTS)))
    call = MixerCall(metadata=AttentionMetadata(coordinates=tokens, block_groups=blocks))

    passes = _passes_under(layer, call)

    assert_as_exact(jax.jit(with_gradients(passes)), jax.jit(with_gradients(_joined(_layer(0)))),
                    _drawn(variables), "a later pass under bidirectional blocks", seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("blocks", [False, True], ids=["its runs", "bidirectional blocks"])
def test_a_later_pass_reads_its_first_passs_keys_within_the_documents_each_pass_packed(blocks):
    """A later pass whose first pass packed its row otherwise (documents [1, 2, 2, 2] beside its own
    [1, 1, 2, 2]): a first-pass key is read within its query's document as each pass packed it, the call's
    documents and the key's own (`PassKV.documents`), on the later pass's runs (`pass_keys.sources`) and
    under bidirectional blocks (`pass_keys.windowed`) alike, so its second query reads none of its first
    pass's second document, computing and differentiating as the dense oracle over both passes."""
    first_ids, later_ids = np.array([[1, 2, 2, 2]]), np.array([[1, 1, 2, 2]])
    length = first_ids.shape[1]
    ctx = MixerContext(emb_features=FEATURES, num_heads=4, num_kv_heads=2, head_dim=16,
                       max_seq_len=2 * length, pass_kv=NAME, pass_kv_window=1)
    layer = CausalSelfAttention(ctx=ctx, bidirectional_blocks=blocks)
    plain = CausalSelfAttention(ctx=dataclasses.replace(ctx, pass_kv=None, pass_kv_window=None))
    variables = layer.init(jax.random.key(0), jnp.zeros((1, length, FEATURES)))

    def call(ids, store):
        tokens = coordinates(segments=jnp.asarray(ids), positions=jnp.asarray(_places(ids)))
        return MixerCall(metadata=AttentionMetadata(
            coordinates=tokens, block_groups=jnp.asarray([[1, 1, 2, 2]]) if blocks else None), kv_store=store)

    def passes(variables, first, later):
        store = {}
        layer.apply(variables, first, call(first_ids, store))
        return layer.apply(variables, later, call(later_ids, store))

    def within(queries, keys):
        return (queries[:, :, None] == keys[:, None, :]) & (queries[:, :, None] != 0)

    index = np.arange(length)
    prefix = index[:, None] >= index[None, :]
    own = prefix & within(later_ids, later_ids)
    early, near = own & within(later_ids, first_ids), own & (index[:, None] - index[None, :] <= 1)
    alone = prefix & within(first_ids, first_ids)
    mask = np.concatenate([np.concatenate([alone, np.zeros_like(alone)], -1),
                           np.concatenate([early, near], -1)], axis=1)
    places = np.concatenate([_places(first_ids), _places(later_ids)], 1)
    laid = AttentionMetadata(coordinates=coordinates(positions=jnp.asarray(places)),
                             pairwise_mask=jnp.asarray(mask), rotary_positions=jnp.asarray(places))

    joined = _joined_under(plain, laid, length)

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        drawn = jax.tree.map(lambda leaf, at: jax.random.normal(at, leaf.shape, leaf.dtype) * 0.2,
                             variables, _keyed(variables, keys[0]))
        first, later, cotangent = (jax.random.normal(at, (1, length, FEATURES)) for at in keys[1:])
        return drawn, first, later, cotangent

    assert_as_exact(jax.jit(with_gradients(passes)), jax.jit(with_gradients(joined)), draw,
                    "a later pass over a first pass packed otherwise", seeds=FEWEST_SEEDS)


FORKED = np.array([[1] * 4 + [2] * 4 + [3] * 4, [1] * 5 + [2] * 4 + [0] * 3])
"""Two rows of forks (`dew.layout.Forks`): the first's documents 2 and 3 each continuing its document 1, the
second's document 2 its document 1, then padding."""
FORKED_PARENTS = np.array([[0, 1, 1], [0, 1, 0]], np.int32)
FORKED_PLACES = np.array([[*range(4), *range(4, 8), *range(4, 8)], [*range(9), 0, 0, 0]])
"""Each forked token's place along its chain of ancestors and itself."""


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("laid", ["its runs", "bidirectional blocks", "forks"])
def test_a_later_pass_runs_on_an_explicit_sequence_mesh_as_on_one_device(laid):
    """A later pass of a window of two over packed rows, the second ending in padding (`SEGMENTS`; forks,
    `FORKED`), its tokens and their coordinates (and its bidirectional blocks) split over an Explicit sequence
    axis of two as a step lays them: on its runs, its windows count each row's real tokens back along the
    whole row (`layout.counted_back`: the row whole on each device, the result placed back as the counts
    lay), where JAX refused a search of the split counts; over forks, each run's window reads those counts
    whole too (`layout.counted_whole`, `pass_keys._run_backs`); under bidirectional blocks, its pairwise
    visibility of either source and the counts' differences read their operands whole beside the queries'
    sequence (`attention_masks.whole_beside`), where both sides split placed them on the axis twice. Each
    computes and differentiates as on one device."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.layout import Forks
    from dew.mesh import MESH_AXES
    from dew.training import MeshSpec

    blocks, forked = laid == "bidirectional blocks", laid == "forks"
    layer = CausalSelfAttention(ctx=_layer(2).ctx, bidirectional_blocks=blocks)
    variables = layer.init(jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    mesh = MeshSpec(sequence=2, explicit=MESH_AXES).build(jax.devices()[:2])
    segments, places = ((jnp.asarray(FORKED), jnp.asarray(FORKED_PLACES)) if forked
                        else (jnp.asarray(SEGMENTS), jnp.asarray(_places(SEGMENTS))))
    groups = jnp.asarray(np.arange(LENGTH)[None, :] // 4 + 1).repeat(ROWS, axis=0) if blocks else None
    forks = (Forks(jnp.asarray(FORKED_PARENTS), depth=Forks.depth_of(FORKED_PARENTS),
                   held=Forks.held_of(FORKED_PARENTS)) if forked else None)

    @jax.jit
    def pulled(variables, first, later, segments, places, groups, cotangent):
        tokens = coordinates(segments=segments, positions=places,
                             max_segments=FORKED_PARENTS.shape[1] if forked else None)
        call = MixerCall(metadata=AttentionMetadata(
            coordinates=dataclasses.replace(tokens, forks=forks), block_groups=groups))

        return with_gradients(_passes_under(layer, call))(variables, first, later, cotangent)

    def on_the_mesh(variables, first, later, cotangent):
        # The mesh set around the jitted call, never inside a trace (JAX's `set_mesh` refuses one).
        with jax.set_mesh(mesh):
            tokens = NamedSharding(mesh, PartitionSpec(None, "sequence", None))
            rows = NamedSharding(mesh, PartitionSpec(None, "sequence"))
            first, later, cotangent = (jax.device_put(each, tokens) for each in (first, later, cotangent))
            return pulled(variables, first, later, *(None if each is None else jax.device_put(each, rows)
                                                     for each in (segments, places, groups)), cotangent)

    def alone(variables, first, later, cotangent):
        return pulled(variables, first, later, segments, places, groups, cotangent)

    assert_as_exact(as_given(on_the_mesh), alone, _drawn(variables),
                    f"a later pass on {laid} on an Explicit sequence mesh", seeds=FEWEST_SEEDS)


def test_a_later_passs_bidirectional_blocks_on_a_sequence_axis_of_one_h100_compile_forward_and_back():
    """A later pass of a window of two over packed rows under bidirectional blocks, its tokens, coordinates
    and blocks split over an Explicit sequence axis of one compile-only H100 as a step lays them, compiled
    forward and back: its call reads whole sequences, its queries' and keys' prologues' sides among them
    (`attention_parallel.whole_sequence_operands`), which the masked route applies beside them, where their
    sides left on the axis split the queries and keys again, whose logits XLA refused as split twice."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn.kernels.generation import compile_only_gpus

    layer = CausalSelfAttention(ctx=_layer(2).ctx, bidirectional_blocks=True)
    variables = jax.eval_shape(layer.init, jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    mesh = Mesh(np.asarray(compile_only_gpus("sm90", 1)), ("sequence",), axis_types=(AxisType.Explicit,))

    def pulled(variables, first, later, segments, places, groups, cotangent):
        call = MixerCall(metadata=AttentionMetadata(
            coordinates=coordinates(segments=segments, positions=places), block_groups=groups))
        out, pull = jax.vjp(_passes_under(layer, call), variables, first, later)
        # The cotangent as the output lies: a call of whole sequences returns its tokens whole.
        return out, pull(jax.sharding.reshard(cotangent, jax.typeof(out).sharding.spec))

    def typed(shape, dtype, spec):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))

    tokens, rows = PartitionSpec(None, "sequence", None), PartitionSpec(None, "sequence")
    arguments = (jax.tree.map(lambda leaf: typed(leaf.shape, jnp.bfloat16, PartitionSpec()), variables),
                 *(typed((ROWS, LENGTH, FEATURES), jnp.bfloat16, tokens) for _ in range(2)),
                 *(typed((ROWS, LENGTH), jnp.int32, rows) for _ in range(3)),
                 typed((ROWS, LENGTH, FEATURES), jnp.bfloat16, tokens))
    with compiling_for("sm90", mesh), generation.chosen(grouped_matmul="xla", rms_norm="xla"):
        jax.jit(pulled).trace(*arguments).lower().compile()


def test_a_later_pass_over_forks_on_rows_and_sequences_of_h100s_keeps_its_rows_and_its_kernel():
    """A later pass of a window of two over forks (`FORKED`), its tokens and coordinates split over Explicit
    data and sequence axes of two compile-only H100s each as a step lays them, compiled forward and back:
    each run's window reads its row's counts whole along the sequence alone (`layout.counted_whole`), so
    nothing moves between the devices of a data axis (`sharded.collective_axes`, the counts' and their
    bounds' integers as the values: the rows stay split), and its attention runs the kernel its route
    prefers, never a generic one in its place."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for
    from sharded import MOVES, collective_axes

    from dew._devices import cuda_lowering
    from dew.layout import Forks
    from dew.nn.kernels.generation import compile_only_gpus

    layer = _layer(2)
    variables = jax.eval_shape(layer.init, jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    mesh = Mesh(np.asarray(compile_only_gpus("sm90", 4)).reshape(2, 2), ("data", "sequence"),
                axis_types=(AxisType.Explicit,) * 2)
    depth, held = Forks.depth_of(FORKED_PARENTS), Forks.held_of(FORKED_PARENTS)

    def pulled(variables, first, later, segments, places, parents, cotangent):
        tokens = coordinates(segments=segments, positions=places, max_segments=FORKED_PARENTS.shape[1])
        forks = Forks(parents, depth=depth, held=held)
        call = MixerCall(metadata=AttentionMetadata(coordinates=dataclasses.replace(tokens, forks=forks)))
        out, pull = jax.vjp(_passes_under(layer, call), variables, first, later)
        return out, pull(jax.sharding.reshard(cotangent, jax.typeof(out).sharding.spec))

    def typed(shape, dtype, spec):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))

    tokens, rows = PartitionSpec("data", "sequence", None), PartitionSpec("data", "sequence")
    arguments = (jax.tree.map(lambda leaf: typed(leaf.shape, jnp.bfloat16, PartitionSpec()), variables),
                 *(typed((ROWS, LENGTH, FEATURES), jnp.bfloat16, tokens) for _ in range(2)),
                 *(typed((ROWS, LENGTH), jnp.int32, rows) for _ in range(2)),
                 typed(FORKED_PARENTS.shape, jnp.int32, PartitionSpec("data", None)),
                 typed((ROWS, LENGTH, FEATURES), jnp.bfloat16, tokens))
    with compiling_for("sm90", mesh), generation.chosen(grouped_matmul="xla", rms_norm="xla"), \
            generation.routes() as routes:
        # Lowered for CUDA by name: a host without a GPU picks no platform for a mesh of several of them.
        compiled = jax.jit(pulled).trace(*arguments).lower(lowering_platforms=(cuda_lowering(),)).compile()
    attended = [route for route in routes if route.choice == generation.Choice.ATTENTION]
    assert attended and all(route.kernel == route.preferred for route in attended), attended
    moved = {(kind, axes) for kind, axes in collective_axes(compiled, mesh)
             if kind in MOVES and "data" in axes}
    assert not moved, moved


def _passes_under(layer: CausalSelfAttention, call: MixerCall):
    """`layer`'s first pass and then its later one under `call`, each call over one store of its own: the
    later pass's output."""
    def passes(variables, first, later):
        store = {}
        layer.apply(variables, first, dataclasses.replace(call, kv_store=store))
        return layer.apply(variables, later, dataclasses.replace(call, kv_store=store))

    return passes


def _joined_under(plain: CausalSelfAttention, laid: AttentionMetadata, length: int):
    """`plain`, a layer reading no first pass, over both passes' tokens laid one after the other under
    `laid`: its second half's output, the dense oracle of a later pass."""
    def joined(variables, first, later):
        both = jnp.concatenate([first, later], axis=1)
        return plain.apply(variables, both, MixerCall(metadata=laid))[:, length:]

    return joined


def _keyed(tree, key):
    """A key for each leaf of `tree`, laid as it."""
    leaves, laid = jax.tree.flatten(tree)
    return jax.tree.unflatten(laid, list(jax.random.split(key, len(leaves))))



def _drawn(variables):
    """A seed's draw of the layer's parameters, both passes' inputs and the output's cotangent."""
    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        drawn = jax.tree.map(lambda leaf, at: jax.random.normal(at, leaf.shape, leaf.dtype) * 0.2,
                             variables, _keyed(variables, keys[0]))
        first, later, cotangent = (jax.random.normal(at, (ROWS, LENGTH, FEATURES)) for at in keys[1:])
        return drawn, first, later, cotangent

    return draw


@pytest.mark.parametrize(("fields", "train"), [
    ({}, False), ({"attention_sinks": True, "output_gate": True}, False),
    ({"attention_dropout_rate": 0.25}, True)], ids=["plain", "sinks and a gate", "dropout"])
def test_rime_reads_a_later_passs_two_sources_apart_as_the_reference_reads_them_joined(fields, train):
    """On Rime's launches a later pass reads its two sources of keys each in a launch of its own, as many
    keys as the source holds, their finished states merged (`attention_rime.attend_apart`,
    `scaled_dot_product_attention`'s `key_sources`): it computes and differentiates, as exactly, what the
    reference computes over the keys laid one after the other, its sinks, output gate and dropout's draw at
    each key's place among both taken once."""
    layer = _layer(2, **fields)
    variables = layer.init(jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    draw = _drawn(variables)
    apart = _passes(layer, pairwise=False, attention="rime", train=train)
    # Each pass's launches read as many keys as one source holds: the first pass's own, the later pass's two.
    read = [aval.shape[1] for each in equations(jax.make_jaxpr(apart)(*draw(0)[:3]).jaxpr)
            if each.primitive.name == "composite" and each.params["name"] == "rime.attention"
            and isinstance(aval := each.invars[1].aval, ShapedArray)]
    assert read == [LENGTH] * 3, read
    joined = _passes(layer, pairwise=False, attention="reference", train=train)
    assert_as_exact(jax.jit(with_gradients(apart)), jax.jit(with_gradients(joined)), draw,
                    f"a later pass's two sources on Rime's launches, {fields}", seeds=FEWEST_SEEDS)


def test_a_decode_step_carried_from_another_caches_keys_reads_both_as_one():
    """A decode step over a second cache's keys carried from its step over a first's (`rime_attention.Carried`
    of the first's log-sum-exp, a total of one and its output; `attention_decode_direct`'s and
    `attention_decode_split`'s `carried`, the split's merge folding it): one launch or several merged, it
    computes, as exactly, the step over both caches' keys as one, its sinks the first's alone."""
    from dew._rime.composites import attention as rime_attention
    from dew._rime.composites.attention import LOG2E

    scale, lengths = 32 ** -0.5, (16, 8)

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 6)
        query = jax.random.normal(keys[0], (2, 1, 4, 32))
        caches = [tuple(jax.random.normal(keys[1 + 2 * at + side], (2, length, 2, 32)) for side in (0, 1))
                  for at, length in enumerate(lengths)]
        return query, caches, jax.random.normal(keys[5], (4,))

    def full(length):
        return jnp.full((2,), length, jnp.int32)

    def apart(query, caches, sinks):
        (first_keys, first_values), (keys, values) = caches
        first = rime_attention.DecodeCache(first_keys, first_values)
        out, lse = rime_attention.attention_decode_direct(query, first, full(lengths[0]), scale=scale,
                                                          sinks=sinks)
        carried = rime_attention.Carried(lse / LOG2E, jnp.ones_like(lse), out)
        cache = rime_attention.DecodeCache(keys, values)
        return (rime_attention.attention_decode_direct(query, cache, full(lengths[1]), scale=scale,
                                                       carried=carried)[0],
                rime_attention.attention_decode_split(query, cache, full(lengths[1]), scale=scale, splits=2,
                                                      carried=carried))

    def joined(query, caches, sinks):
        (first_keys, first_values), (keys, values) = caches
        cache = rime_attention.DecodeCache(jnp.concatenate([first_keys, keys], axis=1),
                                           jnp.concatenate([first_values, values], axis=1))
        out, _ = rime_attention.attention_decode_direct(query, cache, full(sum(lengths)), scale=scale,
                                                        sinks=sinks)
        return out, out

    def truth(query, caches, sinks):
        # Both caches' keys as one softmax beside the sinks, each key head read by its group of query heads.
        keys, values = (jnp.repeat(jnp.concatenate([cache[side] for cache in caches], axis=1), 2, axis=2)
                        for side in (0, 1))
        logits = jnp.einsum("bthd,bshd->bhts", query, keys) * scale
        sink = jnp.broadcast_to(sinks[None, :, None, None], (*logits.shape[:-1], 1))
        weights = jax.nn.softmax(jnp.concatenate([logits, sink], axis=-1), axis=-1)[..., :-1]
        out = jnp.einsum("bhts,bshd->bthd", weights, values)
        return out, out

    assert_as_exact(jax.jit(apart), jax.jit(joined), draw, "a decode step carried across two caches",
                    seeds=FEWEST_SEEDS, truth_fn=truth)


def _sourced(seed, rows: int = 2, heads: int = 4, gated: bool = False):
    """A draw of a later pass's call over its two sources laid one after the other (`pass_keys.sources`):
    its queries, keys, values, runs and documents, its output gate's logits where `gated` (each slot's
    own), and its output's cotangent."""
    keys = jax.random.split(jax.random.key(seed), 7)
    query = jax.random.normal(keys[0], (rows, LENGTH, heads, 32))
    first, first_values, own, own_values = (jax.random.normal(at, (rows, LENGTH, 2, 32)) for at in keys[1:5])
    documents = jnp.asarray(np.resize(SEGMENTS, (rows, LENGTH)))
    places = jnp.asarray(np.resize(_places(SEGMENTS), (rows, LENGTH)))
    laid = pass_keys.sources(PassKV(first, first_values, places, documents), own, own_values, places,
                             documents=documents, valid=None, real=documents != 0, runs=None, window=None,
                             width=2)
    assert laid.runs is not None and laid.documents is not None and laid.sources == LENGTH
    gate = (jax.random.normal(keys[6], (*query.shape[:-1], 32)),) if gated else ()
    return query, laid.key, laid.value, laid.runs, laid.documents, *gate, jax.random.normal(keys[5],
                                                                                            query.shape)


def _pulled(implementation: str, *, apart: bool, gated: bool = False, **call):
    """The call over both sources on `implementation`, each on a launch of its own where `apart`, its
    output gated by a sigmoid of its draw's gate logits where `gated`, with its gradients, the gate's
    among them."""
    from dew.nn.kernels.hooks import Hook, Kind, Side
    from dew.nn.mixers.attention import _gate_of

    def attended(q, k, v, runs, documents, *gate):
        hook = Hook(_gate_of("sigmoid"), (Side(gate[0], Kind.OUTPUT),)) if gate else None
        return attention.scaled_dot_product_attention(
            q, k, v, key_runs=runs, segment_ids=documents, implementation=implementation,
            key_sources=LENGTH if apart else None, output_hook=hook, **call)

    def run(query, key, value, runs, documents, *rest):
        *gate, cotangent = rest
        assert len(gate) == int(gated)
        return with_gradients(lambda q, k, v, *g: attended(q, k, v, runs, documents, *g))(
            query, key, value, *gate, cotangent)
    return run


def test_rimes_two_sources_take_a_fill_as_their_joined_call_does():
    """A call over two sources with a hidden key's logit stated (`mask_fill`): each source's launch fills
    its hidden keys, so its keys apart weigh what the joined call's do, forward and back."""
    assert_as_exact(jax.jit(_pulled("rime", apart=True, mask_fill=-2.0)),
                    jax.jit(_pulled("rime", apart=False, mask_fill=-2.0)), _sourced,
                    "two sources apart under a fill", seeds=FEWEST_SEEDS,
                    truth_fn=_pulled("reference", apart=False, mask_fill=-2.0))


def test_rimes_two_sources_leave_a_massless_row_of_an_unmasked_call_nan_as_its_joined_call_does():
    """An unmasked call over two sources whose bias hides every key of one head's row (`-inf`): Rime's
    sources apart, each neutral where it holds no mass, take the call's own policy past their merge, so the
    row reads NaN, forward and back, where the joined call and jax.nn's softmax read it, and every other row
    computes, as exactly, as the joined call's."""
    bias = jnp.zeros((2, 4, LENGTH, 2 * LENGTH)).at[0, 1, 3, :].set(-jnp.inf)

    def pulled(implementation: str, *, apart: bool):
        def run(query, key, value, cotangent):
            return with_gradients(lambda q, k, v: attention.scaled_dot_product_attention(
                q, k, v, bias=bias, implementation=implementation, key_sources=LENGTH if apart else None))(
                    query, key, value, cotangent)
        return run

    def finite(implementation: str, *, apart: bool):
        return lambda *drawn: jax.tree.map(jnp.nan_to_num, pulled(implementation, apart=apart)(*drawn))

    def draw(seed):
        query, key, value, *_, cotangent = _sourced(seed)
        return query, key, value, cotangent

    held = draw(0)
    apart, joined = (jax.tree.map(np.isnan, pulled("rime", apart=each)(*held)) for each in (True, False))
    assert jax.tree.all(jax.tree.map(np.array_equal, apart, joined)) and joined[0][0, 3, 1].all()
    assert_as_exact(jax.jit(finite("rime", apart=True)), jax.jit(finite("rime", apart=False)), draw,
                    "two sources apart past a massless row", seeds=FEWEST_SEEDS,
                    truth_fn=finite("reference", apart=False))


@pytest.mark.parametrize("form", ["key", "dense"])
def test_rimes_two_sources_take_a_bias_each_its_own_keys(form):
    """A call over two sources with a logit bias of each key (ALiBi's form) or of each query and key: each
    source's launch reads its own keys' columns of it (`attention_rime.bias_apart`), weighing what the joined
    call's do, forward and back."""
    rows, heads = 2, 4
    shape = (1, heads, 1, 2 * LENGTH) if form == "key" else (rows, heads, LENGTH, 2 * LENGTH)
    bias = jnp.asarray(np.linspace(-1.0, 1.0, int(np.prod(shape)), dtype=np.float32).reshape(shape))
    assert_as_exact(jax.jit(_pulled("rime", apart=True, bias=bias)),
                    jax.jit(_pulled("rime", apart=False, bias=bias)), _sourced,
                    f"two sources apart under a {form} bias", seeds=FEWEST_SEEDS,
                    truth_fn=_pulled("reference", apart=False, bias=bias))


def test_rimes_two_sources_rotate_each_ones_keys_at_its_own_angles():
    """A call over two sources whose queries and keys arrive to be rotated in the launch (`query_prologue`,
    `key_prologue`, each source's keys at its own tokens' places, the second's apart from the first's): each
    source's launch rotates its own keys at its own angles and its queries as the joined launch does, so it
    computes and differentiates as the joined call."""
    from dew.nn.rope import rotary_freqs, rotation_prologue

    # The second source's tokens at places of their own, apart from the first's.
    first, second = jnp.arange(LENGTH), jnp.arange(LENGTH) + 5
    query_hook = rotation_prologue(*rotary_freqs(second, 32, 10000.0, dtype=jnp.float32), LENGTH)
    key_hook = rotation_prologue(*rotary_freqs(jnp.concatenate([first, second]), 32, 10000.0,
                                               dtype=jnp.float32), 2 * LENGTH)
    hooks = {"query_prologue": query_hook, "key_prologue": key_hook}
    assert_as_exact(jax.jit(_pulled("rime", apart=True, **hooks)),
                    jax.jit(_pulled("rime", apart=False, **hooks)), _sourced,
                    "two sources apart, rotated in their launches", seeds=FEWEST_SEEDS,
                    truth_fn=_pulled("reference", apart=False, **hooks))


def test_rimes_two_sources_of_a_causal_window_read_each_querys_own_key():
    """Two sources whose call states its visibility statically, a causal window of one key over queries as
    many as both sources' keys (each query its own key, in one source or the other): each source's launch
    reads the bounds the call's form states, rebased to its keys, so it computes and differentiates as the
    joined call."""
    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        query = jax.random.normal(keys[0], (2, 2 * LENGTH, 4, 32))
        key, value = (jax.random.normal(at, (2, 2 * LENGTH, 2, 32)) for at in keys[1:3])
        return query, key, value, jax.random.normal(keys[3], query.shape)

    def pulled(implementation: str, *, apart: bool):
        def run(query, key, value, cotangent):
            return with_gradients(lambda q, k, v: attention.scaled_dot_product_attention(
                q, k, v, causal=True, sliding_window=1, implementation=implementation,
                key_sources=LENGTH if apart else None))(query, key, value, cotangent)
        return run

    assert_as_exact(jax.jit(pulled("rime", apart=True)), jax.jit(pulled("rime", apart=False)), draw,
                    "two sources apart under a causal window of one", seeds=FEWEST_SEEDS,
                    truth_fn=pulled("reference", apart=False))


@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "a nonconstant gate"])
@pytest.mark.parametrize("exchange", [pytest.param("all-to-all", marks=pytest.mark.mesh(devices=2)),
                                      pytest.param("gather", marks=pytest.mark.mesh(devices=8))])
def test_rimes_two_sources_run_apart_through_a_sequence_exchange(exchange, gated):
    """A packed call over two sources on a mesh splitting its sequence (either exchange): each shard's
    kernel holds every key in its order and its queries' own runs and documents (the gather's, whose
    queries read nothing at a slot among the keys, `attention_parallel.visibility_refused`), so it still
    reads each source on a launch of its own, as many keys as the source holds, and computes and
    differentiates as the call on one device does, and as the reference over both joined; its output gated
    by each slot's own gate logits where given, applied past the exchange, the gate's pullback among
    them."""
    from dew.training import MeshSpec

    axes, heads = ({"sequence": 2}, 4) if exchange == "all-to-all" else (
        {"fsdp": 2, "tensor": 2, "sequence": 2}, 6)
    rows = axes.get("fsdp", 1)
    mesh = MeshSpec(**axes).build(jax.devices()[:int(np.prod(list(axes.values())))])
    traced = jax.jit(_pulled("rime", apart=True, gated=gated))

    def on_the_mesh(*arguments):
        # The mesh set around the jitted call, never inside a trace (JAX's `set_mesh` refuses one).
        with jax.set_mesh(mesh):
            return traced(*arguments)

    def draw(seed):
        return _sourced(seed, rows=rows, heads=heads, gated=gated)

    with jax.set_mesh(mesh):
        read = [aval.shape[1] for each in equations(jax.make_jaxpr(traced)(*draw(0)).jaxpr)
                if each.primitive.name == "composite" and each.params["name"] == "rime.attention"
                and isinstance(aval := each.invars[1].aval, ShapedArray)]
    assert read and set(read) == {LENGTH}, read
    assert_as_exact(as_given(on_the_mesh), jax.jit(_pulled("rime", apart=True, gated=gated)), draw,
                    f"two sources apart through the {exchange}", seeds=FEWEST_SEEDS,
                    truth_fn=_pulled("reference", apart=False, gated=gated))


def test_a_later_pass_reads_its_first_passs_keys_at_the_first_passs_angles():
    """Passes rotated at places of their own (`AttentionMetadata.rotary_positions`, a call's each): a later
    pass's key prologue rotates its first pass's keys at the angles that pass published (`PassKV.prologue`)
    and its own at its own, so it computes and differentiates as the dense oracle whose first half runs at
    the first pass's places and second at the later's."""
    layer = _layer(2)
    variables = layer.init(jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    places = _places(SEGMENTS)
    tokens = coordinates(segments=jnp.asarray(SEGMENTS), positions=jnp.asarray(places))

    def passes(variables, first, later):
        store = {}

        def call(shift: int) -> MixerCall:
            return MixerCall(metadata=AttentionMetadata(coordinates=tokens,
                                                        rotary_positions=jnp.asarray(places + shift)),
                             kv_store=store)

        layer.apply(variables, first, call(0))
        return layer.apply(variables, later, call(7))

    assert_as_exact(jax.jit(with_gradients(passes)), jax.jit(with_gradients(_joined(layer, 7))),
                    _drawn(variables), "a later pass at angles apart from its first's", seeds=FEWEST_SEEDS)


@pytest.mark.parametrize(("axes", "heads"), [((("data", 1),), 4), ((("sequence", 2),), 4),
                                             ((("fsdp", 2), ("tensor", 2), ("sequence", 2)), 6)],
                         ids=["one device", "all-to-all", "gather"])
def test_a_gated_packed_call_over_two_sources_compiles_apart_through_a_sequence_exchange(axes, heads):
    """A packed, gated call over two sources and its pullback compiled for an sm103, on one device or a mesh
    splitting its sequence (either exchange): each source runs on Rime launches of its own (one device's
    each gating its own output, `attention_rime.attend_apart`; an exchange's output gated past it, as any
    call's it exchanges); after partitioning the step's native attention calls, forward and back, each read
    one source's keys and values, and none both sources' joined."""
    from kernel_compile import Expected, lowered_for

    from dew.nn.kernels.hooks import Hook, Kind, Side
    from dew.nn.mixers.attention import _gate_of
    from dew.telemetry import hlo

    rows = dict(axes).get("fsdp", 1)
    query, key, value, runs, documents, cotangent = _sourced(0, rows=rows, heads=heads)
    gate = jnp.ones((*query.shape[:-1], 32))

    def call(query, key, value, runs, documents, gate):
        return attention.scaled_dot_product_attention(
            query, key, value, key_runs=runs, segment_ids=documents, implementation="rime",
            key_sources=LENGTH, output_hook=Hook(_gate_of("sigmoid"), (Side(gate, Kind.OUTPUT),)))

    def pulled(query, key, value, runs, documents, gate, cotangent):
        return with_gradients(lambda q, k, v: call(q, k, v, runs, documents, gate))(query, key, value,
                                                                                  cotangent)

    def abstract(leaf):
        return jax.ShapeDtypeStruct(leaf.shape, jnp.bfloat16 if leaf.dtype == jnp.float32 else leaf.dtype)

    arguments = tuple(jax.tree.map(abstract, each)
                      for each in (query, key, value, runs, documents, gate, cotangent))
    kept: list = []
    lowered = lowered_for(pulled, arguments, "sm103", Expected(axes, (None,) * 7, frozenset()), kept=kept)
    stated = [{name: leaves[0] for name, leaves, _ in each.params["attributes"]}
              for each in equations(kept[0].jaxpr.jaxpr)
              if each.primitive.name == "composite" and each.params["name"] == "rime.attention"]
    gates = [each.get("gate") for each in stated if each.get("direction") == "forward"]
    assert len(gates) == 2 and ("sequence" in dict(axes) or gates == ["sigmoid"] * 2), gates

    def native(compiled) -> tuple[list, list]:
        """The partitioned Rime calls reading a source's keys and values (each `[B, 12, heads, 32]`), and
        those reading both sources' joined."""
        (module,) = hlo.compiled_modules(compiled)
        found = list(hlo.instructions(module))
        shapes = {(op.computation, op.name): tuple(op.proto.shape.dimensions) for op in found}
        read = [[shapes[op.computation, name] for name in op.operands] for op in found
                if op.custom_call_target == "__rime$kernel"]
        return ([operands for operands in read
                 if sum(len(dims) == 4 and dims[1] == LENGTH and dims[3] == 32 for dims in operands) >= 2],
                [operands for operands in read if any(len(dims) == 4 and dims[1] == 2 * LENGTH
                                                      for dims in operands)])

    # The forward alone: one native launch a source. With its pullback: each source's delta and backward.
    forward_sourced, forward_joined = native(lowered_for(call, arguments[:-1], "sm103", Expected(
        axes, (None,) * 6, frozenset())).compile())
    sourced, joined = native(lowered.compile())
    assert len(forward_sourced) == 2 and not forward_joined, (forward_sourced, forward_joined)
    assert len(sourced) >= 4 and not joined, (sourced, joined)


@pytest.mark.parametrize("masked", ["first", "later"])
def test_a_later_pass_reads_its_first_passs_keys_however_either_pass_rotated_them(masked):
    """A windowed layer's passes routed apart, the pass a caller's pairwise mask takes on the general route
    (its keys rotated in the launch) and the other on the local route (its keys rotated before it): each
    source's keys take their own prologue (`pass_keys.passed`), so the later pass computes and
    differentiates as the dense oracle whichever pass rotated its keys where."""
    layer = _layer(2, sliding_window=2 * LENGTH)
    variables = layer.init(jax.random.key(0), jnp.zeros((ROWS, LENGTH, FEATURES)))
    tokens = coordinates(segments=jnp.asarray(SEGMENTS), positions=jnp.asarray(_places(SEGMENTS)))
    plain, mask = AttentionMetadata(coordinates=tokens), AttentionMetadata(
        coordinates=tokens, pairwise_mask=jnp.asarray(_visible(None)))
    metadata = (mask, plain) if masked == "first" else (plain, mask)

    def passes(variables, first, later):
        store = {}
        layer.apply(variables, first, MixerCall(metadata=metadata[0], kv_store=store))
        return layer.apply(variables, later, MixerCall(metadata=metadata[1], kv_store=store))

    assert_as_exact(jax.jit(with_gradients(passes)), jax.jit(with_gradients(_joined(layer))),
                    _drawn(variables), f"a later pass whose {masked} pass a mask routes apart",
                    seeds=FEWEST_SEEDS)


def _looped(window: int | None, *, layers: int = 2, causal: bool = True, **loop) -> nn.Module:
    """A decoder of `layers` like layers looping them over three passes, each later pass's attention reading
    its first pass's keys beside its own of the last `window + 1` tokens (`Loop.pass_kv_window`)."""
    return tiny(num_layers=layers, dtype="float32", causal=causal,
                loop=Loop(3, pass_kv_window=window, **{"step_norm": False, **loop}))


def _first_passs_keys_joined(window: int, *, cut: bool):
    """Intercept every attention call of the decoder but each layer's first with the dense two-source oracle
    (`_joined`'s), chosen by what the call is, not by the field under test: the layer's first pass's input and
    the later pass's laid one after the other, each at its own places, under one pairwise mask, the first
    half's keys read by the second half's queries over their causal prefix and the second half's over the last
    `window + 1` tokens, the layer's own weights, its own parameters' plain attention; the second half's
    output. Where `cut`, the first pass's input carries no gradient. Its layers run unrolled, each holding its
    first pass's input by its path."""
    first, inside = {}, []

    def joined(call, args, kwargs, context):
        layer = context.module
        if inside or not isinstance(layer, CausalSelfAttention) or context.method_name != "__call__":
            return call(*args, **kwargs)
        x = args[0]
        if layer.path not in first:
            first[layer.path] = jax.lax.stop_gradient(x) if cut else x
            return call(*args, **kwargs)
        rows, length = x.shape[:2]
        index = np.arange(length)
        causal = index[:, None] >= index[None, :]
        near = causal & (index[:, None] - index[None, :] <= window)
        mask = np.block([[causal, np.zeros_like(causal)], [causal, near]])
        # Each half its own document, so each token's place is its own (`counted_places`), its mask the
        # caller's alone (a call's pairwise mask reads no documents).
        places = jnp.broadcast_to(jnp.asarray(np.concatenate([index, index])), (rows, 2 * length))
        halves = jnp.broadcast_to(jnp.asarray(np.repeat([1, 2], length)), (rows, 2 * length))
        metadata = AttentionMetadata(coordinates=coordinates(segments=halves, positions=places),
                                     pairwise_mask=jnp.broadcast_to(jnp.asarray(mask), (rows, *mask.shape)))
        own = dataclasses.replace(layer.ctx, pass_kv=None, pass_kv_window=None)
        laid = jnp.concatenate([first[layer.path], x], axis=1)
        inside.append(layer)
        out = layer.clone(parent=None, ctx=own).apply({"params": layer.variables["params"]}, laid,
                                                      MixerCall(metadata=metadata), *args[2:], **kwargs)
        inside.pop()
        return out[:, length:]

    return joined


def _scored(model: nn.Module, *, scan: str = "plain", oracle: int | None = None, cut: bool = False,
            embedding: bool = False, train: bool = False):
    """`model`'s logits and gradients under a cotangent of them, its stack scanned as `scan` names, each
    later pass's attention the dense oracle's (`_first_passs_keys_joined`) where `oracle` gives its window:
    the gradients of every parameter, or of the token embedding alone where `embedding`; a training call's
    where `train`."""
    def forward(variables, ids):
        joined = nn.intercept_methods(_first_passs_keys_joined(oracle, cut=cut)) if oracle is not None \
            else contextlib.nullcontext()
        with generation.chosen(layer_scan=scan), joined:
            return model.apply(variables, ids, train=train)

    def run(variables, ids, cotangent):
        if not embedding:
            logits, gradients = with_gradients(lambda held: forward(held, ids))(variables, cotangent)
            return {"logits": logits, "gradients": gradients}
        params = variables["params"]

        def tabled(table):
            embedded = {**params["embed_tokens"], "embedding": table}
            return forward({**variables, "params": {**params, "embed_tokens": embedded}}, ids)

        logits, gradient = with_gradients(tabled)(params["embed_tokens"]["embedding"], cotangent)
        return {"logits": logits, "embedding": gradient}

    return jax.jit(run)


@attending("reference")
@pytest.mark.parametrize(("window", "loop", "embedding"), [
    (0, {}, False), (3, {}, False), (2, {"backprop_steps": 1, "reinject": True, "step_norm": True}, True)],
    ids=["a window of its own token", "a window of four", "the first pass before a backprop cut"])
def test_a_loops_later_passes_attend_their_first_passs_keys_beside_their_own(window, loop, embedding):
    """`Loop.pass_kv_window`: each attention layer of a looped block publishes its first pass's keys and
    values, and each later pass, the third as the second, attends them over its causal prefix beside its
    own pass's of its window in one softmax: the decoder computes and differentiates what it does with each
    later pass's attention the dense oracle over the first pass's input and its own (its first pass's
    keys, not the pass's before it). Where the first pass lies before a backprop cut, its keys reach the
    token embedding along no path (reinjected, normed each pass, the embedding's gradient is its later
    passes' alone), as the oracle's first pass's input reaches it along none."""
    looped = _looped(window, **loop)
    draw = with_logit_cotangent(model_draw(looped, (ROWS, LENGTH), VOCAB), VOCAB, 0x20862)
    cut = "backprop_steps" in loop
    wide = looped.clone(dtype=jnp.float64)
    assert_as_exact(_scored(looped, embedding=embedding),
                    dew_path(_scored(looped, oracle=window, cut=cut, embedding=embedding)), draw,
                    f"a loop's later passes over its first pass's keys, {window} back, {loop}",
                    seeds=FEWEST_SEEDS, truth_fn=_scored(wide, oracle=window, cut=cut, embedding=embedding))


@attending("reference")
def test_a_parallel_layers_attention_branches_each_attend_their_own_first_passs_keys():
    """A looped block of parallel layers (`ParallelMixer`, Falcon-H1's form) of two attention branches, each
    publishing its first pass's keys apart (`ParallelMixer.pass_kv_names`) and each later pass reading its
    own beside its own window's: the decoder computes and differentiates what it does with each branch's
    later pass's attention the dense oracle over that branch's first pass's input and its own (check 1)."""
    from dew.nn.mixers.attention import AttentionMixer
    from dew.nn.mixers.parallel import ParallelBranch, ParallelMixer

    parallel = ParallelMixer(branches=(ParallelBranch("attention", AttentionMixer(), 1.0, 1.0),
                                       ParallelBranch("second", AttentionMixer(), 0.5, 1.0)))
    looped = tiny(num_layers=2, dtype="float32", mixer=parallel,
                  loop=Loop(3, pass_kv_window=1, step_norm=False))
    draw = with_logit_cotangent(model_draw(looped, (ROWS, LENGTH), VOCAB), VOCAB, 0x20863)
    assert_as_exact(_scored(looped), dew_path(_scored(looped, oracle=1)), draw,
                    "a parallel layer's attention branches over their first pass's keys", seeds=FEWEST_SEEDS,
                    truth_fn=_scored(looped.clone(dtype=jnp.float64), oracle=1))


@attending("reference")
def test_a_later_passs_relative_bias_scores_its_first_passs_keys_at_their_places():
    """A later pass's relative bias (`RelativeBias`) scores its first pass's keys at their tokens' places
    beside its own pass's: the decoder computes and differentiates what the dense oracle does over the first
    pass's input and its own laid at their places, its bank drawn nonzero (at its zeros no bias is any)."""
    from dew.nn.attention_terms import RelativeBias
    from dew.nn.mixers import AttentionMixer

    mixer = AttentionMixer(relative_bias=RelativeBias(rank=2, extent=6))
    looped = tiny(num_layers=2, dtype="float32", mixer=mixer, loop=Loop(3, step_norm=False, pass_kv_window=3))
    drawn = with_logit_cotangent(model_draw(looped, (ROWS, LENGTH), VOCAB), VOCAB, 0x20865)

    def draw(seed):
        variables, ids, cotangent = drawn(seed)
        leaves, tree = jax.tree_util.tree_flatten_with_path(variables["params"])
        key = jax.random.key(seed)
        params = jax.tree_util.tree_unflatten(tree, [
            jax.random.normal(jax.random.fold_in(key, at), leaf.shape, leaf.dtype)
            if jax.tree_util.keystr(path).endswith("['relative_bank']") else leaf
            for at, (path, leaf) in enumerate(leaves)])
        return {**variables, "params": params}, ids, cotangent

    assert_as_exact(_scored(looped), dew_path(_scored(looped, oracle=3)), draw,
                    "a later pass's relative bias over its first pass's keys", seeds=FEWEST_SEEDS,
                    truth_fn=_scored(looped.clone(dtype=jnp.float64), oracle=3))


@attending("reference")
def test_a_loops_like_layers_reading_their_first_passs_keys_stay_one_scan():
    """Like layers reading their first pass's keys keep one scanned run (each layer's row of one
    publication, `PassPublished`), and each defers its rotation to its kernel's prologue, its keys no store's
    entry another layer reads (`MixerContext.kv_store_key`): a loop of four like layers scans them together
    in each pass, and computes and differentiates what it does unrolled."""
    looped = _looped(3, layers=4)
    draw = with_logit_cotangent(model_draw(looped, (ROWS, LENGTH), VOCAB), VOCAB, 0x20863)
    variables, ids, _ = draw(0)
    with generation.chosen(layer_scan="scanned"):
        program = jax.make_jaxpr(looped.apply)(variables, ids)
    assert 4 in {eqn.params["length"] for eqn in equations(program.jaxpr) if eqn.primitive is jax.lax.scan_p}
    # Each layer's rotation deferred to its kernel's prologue: Rime's attention launches (named), as an H100's
    # run of the decoder in bf16 traces them, each rotating its queries itself, never handed them rotated.
    with generation.chosen(layer_scan="scanned", attention="rime"), generation.assumed("sm90", rime=True):
        launched = jax.make_jaxpr(looped.clone(dtype=jnp.bfloat16).apply)(variables, ids)
    attends = [{key: leaves[0] for key, leaves, _ in eqn.params["attributes"]}
               for eqn in equations(launched.jaxpr)
               if eqn.primitive.name == "composite" and eqn.params["name"] == "rime.attention"]
    assert attends and all(each.get("query_rope") for each in attends), attends
    assert_as_exact(_scored(looped, scan="scanned"), dew_path(_scored(looped)), draw,
                    "a loop's like layers over their first pass's keys, scanned", seeds=FEWEST_SEEDS,
                    truth_fn=_scored(looped.clone(dtype=jnp.float64)))


def _kinded(**loop) -> nn.Module:
    """A loop of four layers of two kinds alternating, each its own count of key heads, every later pass's
    attention reading its first pass's keys beside its own of its last four tokens."""
    from dew.nn.backbones.layer_plan import LayerKind

    return tiny(num_layers=4, dtype="float32", layer_types=("a", "b") * 2,
                kinds={"a": LayerKind(num_kv_heads=1), "b": LayerKind(num_kv_heads=2)},
                loop=Loop(3, step_norm=False, pass_kv_window=3, **loop))


@attending("reference")
@pytest.mark.parametrize("path", ["like layers recomputed", "two kinds recomputed",
                                  "two kinds recomputed a chunk at a time",
                                  "two kinds reading their residuals"])
def test_a_loop_reading_its_first_passs_keys_trains_alike_on_every_path(path):
    """A loop's later passes read their first pass's keys alike on every path a training call takes
    through its spans (`spanned.spanned_run`, each sub-block publishing its keys and reading its rows of
    them as its operands, their cotangents its own): its passes recomputed (`Loop.remat`) over like layers,
    a sub-block a layer, and over a period of two layers of their own key heads, each position's keys its
    own, the period whole and a chunk at a time (`RematPolicy(spanned_local=True, spanned_chunk=1)`); and a
    residual-read loop's sub-blocks of that period (`ResidualReads`): each computes and differentiates what
    the loop computes unrolled."""
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.backbones.spanned import SPANNED_ENDPOINTS

    looped = {"like layers recomputed": lambda: _looped(3, layers=4, remat=True),
              "two kinds recomputed": lambda: _kinded(remat=True),
              "two kinds recomputed a chunk at a time": lambda: _kinded(remat=True).clone(
                  remat=RematPolicy(spanned_local=True, spanned_chunk=1)),
              "two kinds reading their residuals": lambda: _kinded(
                  rule=ResidualReads(2, TimeReads(3)))}[path]()
    plain = looped.clone(loop=dataclasses.replace(looped.loop, remat=False), remat=None)
    draw = with_logit_cotangent(model_draw(looped, (ROWS, LENGTH), VOCAB), VOCAB, 0x20864)
    trained = _scored(looped, scan="scanned", train=True)
    traced = jax.make_jaxpr(trained)(*draw(0)).jaxpr
    assert SPANNED_ENDPOINTS in {eqn.params["name"] for eqn in equations(traced)
                                 if eqn.primitive.name == "name"}
    assert_as_exact(trained, dew_path(_scored(plain, train=True)), draw,
                    f"a loop over its first pass's keys, trained: {path}", seeds=FEWEST_SEEDS,
                    truth_fn=_scored(plain.clone(dtype=jnp.float64), train=True))


@pytest.mark.parametrize(("causal", "window"), [(True, None), (False, None), (True, 2), (False, 2)],
                         ids=["causal", "bidirectional", "causal window", "bidirectional window"])
def test_a_loops_count_holds_each_later_passs_two_sources(causal, window):
    """A loop's count (`model_flops`) holds each later pass's products with its two sources: its first
    pass's keys of each query's causal prefix and its own pass's of its window, in place of its own keys
    as each call reads them, each within the window its layer's masking reads (a causal layer's, a
    bidirectional one's none: `LayerKind.bidirectional_window`): three passes of two layers over a window
    of four count four times the difference from the loop reading its own keys alone."""
    from dew.nn.backbones.layer_plan import LayerKind

    kinds = {} if window is None else {"layer_types": ("windowed",) * 2,
                                       "kinds": {"windowed": LayerKind(window=window)}}
    lengths = np.array([LENGTH, LENGTH])
    plain, looped = (tiny(num_layers=2, dtype="float32", causal=causal, loop=Loop(3, step_norm=False, **loop),
                          **kinds) for loop in ({}, {"pass_kv_window": 3}))
    read = window if causal else None
    own = 4 if read is None else min(4, read)
    products = functools.partial(attention_flops, lengths, 4, 8, 8)
    later = (products(causal=True, window=read) + products(causal=True, window=own)
             - products(causal=causal, window=read))
    assert looped.model_flops(lengths) - plain.model_flops(lengths) == 2 * 2 * later


@attending("reference")
def test_a_loop_reading_its_first_passs_keys_answers_its_refined_query_as_its_walk_does():
    """A residual-read loop by time whose later passes read their first pass's keys (`Loop.pass_kv_window`)
    answers its forward's refined query at a time (`loop_refining`, its block's one more evaluation reading
    the publications its later passes read) as its separate query (`refined`, the field a refinement term
    regresses) answers it from the point between its walk's ends, reading the publications the walk sowed
    (`REFINEMENT`'s `store`): on par (check 1)."""
    looped = _looped(1, rule=ResidualReads(1, TimeReads(2)))
    wide = looped.clone(dtype=jnp.float64)
    assert_as_exact(jax.jit(refined_estimate(looped, 0.25)), dew_path(jax.jit(refined_query(looped, 0.25))),
                    model_draw(looped, (ROWS, LENGTH), VOCAB),
                    "a refined query over a loop's first pass's keys", seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(refined_query(wide, 0.25)))


def test_a_loop_reading_its_first_passs_keys_is_refused_where_it_cannot():
    """A window before a query's own key, a shared cache's one entry a layer for every pass, and a block
    without attention are each refused."""
    with pytest.raises(ValueError):
        Loop(3, pass_kv_window=-1)
    with pytest.raises(ValueError):
        Loop(3, pass_kv_window=0, shared_cache=True)
    delta = mixers.build("gated_delta_net", linear_num_key_heads=2, linear_num_value_heads=2,
                         linear_key_head_dim=8, linear_value_head_dim=8)
    model = tiny(num_layers=2, loop=Loop(3, pass_kv_window=0), mixer=delta)
    with pytest.raises(ValueError):
        model.init(jax.random.key(0), jnp.zeros((1, LENGTH), jnp.int32))
