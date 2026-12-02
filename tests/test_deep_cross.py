"""DeepCrossAttention's residual (arXiv 2502.06785v2) on Dew's depth state (`AttentionResiduals.deep_cross`):
its rectified read is its Fig. 3's GRN-v3, a decoder gaining it computes what its source computes and trains
every query from its first step, and its stack scanned, pipelined or in a vision transformer reads as the
same stack a layer at a time does."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from model_support import (
    decode_steps,
    decode_with,
    draft_taps,
    float64_twin,
    ids_beside,
    prefixes_forward,
    scanning,
    unrolled,
    variables_vjp,
)
from reference_error import as_given, assert_as_exact, dew_path, widened, with_gradients
from speculative_support import assert_replay_drafts_as_a_prefill, block_draw, greedy_walk

from dew.batch import merge
from dew.nn.attention_residuals import AttentionResiduals, DepthAttention
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.block_draft import MarkovBlockDraft

READ_SEEDS = 16
"""The rectified read's check-1 seeds, sized by `seeds_for` on armada (as written alike)."""
RETROFIT_SEEDS = 8
"""A gained decoder's logits' check-1 seeds, sized by `seeds_for` on armada (as written alike)."""
GRADIENT_SEEDS = 64
"""A gained decoder's loaded weights' gradients' check-1 seeds, sized by `seeds_for` on armada (as written
alike)."""
FIGURE_SEEDS = {1: 32, 2: 128, None: 16}
"""A drawn DCA stack's check-1 seeds against the paper's forward written apart, by its window, sized by
`seeds_for` on armada (as written alike)."""
SCANNED_SEEDS = 8
"""The scanned stack's check-1 seeds, sized by `seeds_for` paired on armada (windows of one and two)."""
DECODE_SEEDS = 64
"""A 2-DCA stack's cached decode's check-1 seeds, sized by `seeds_for` on armada (as written alike)."""
PIPELINED_SEEDS = 8
"""The pipelined stack's layer states' check-1 seeds, sized by `seeds_for` paired on armada."""
DIT_SEEDS = {"retrofit": 8, 1: 8, 2: 8, None: 8, ("routed", 2): 8, ("routed", None): 8}
"""A DiT's check-1 seeds: gaining the residual, against the written forward by window, and routed by window,
sized by `seeds_for` on armada (as written alike)."""
PACKED_SEEDS = {"outputs": 8, "gradients": 128}
"""A DCA decoder over a tree packed for its base's check-1 seeds, sized by `seeds_for` on armada."""

TAPS_SEEDS = {2: 32, None: 16}
"""A DCA target's drafter taps' check-1 seeds, by its window, sized by `seeds_for` on armada."""

REPLAY_SEEDS = 64
"""A windowed DCA target's replayed draft's check-1 seeds, sized by `seeds_for` on armada."""

SPLIT_SEEDS = 8
"""Values read apart over a split sequence's check-1 seeds, sized by `seeds_for` on armada."""
VISION_SEEDS = 8
"""The gained vision transformer's check-1 seeds, sized by `seeds_for` on armada (as written alike)."""

READS = ("attention_res", "output_res")
"""The module names a rectified read's parameters sit under: a layer's sites' and the stack's last."""


def _reads(path: tuple[str, ...]) -> bool:
    """Whether the parameter at `path` is a depth read's."""
    return any(part.startswith(READS) for part in path)


def _drawn(params, seed: int, chosen) -> dict:
    """`params` with each leaf `chosen` takes drawn anew (`chosen(path)` its scale, None keeps the leaf): a
    norm's scale or a read's kernel and bias away from where a fresh draw puts them, so every one is read."""
    rng = np.random.default_rng(seed)
    flat = flatten_dict(dict(params))
    for path, leaf in flat.items():
        if (spread := chosen(path)) is not None:
            flat[path] = jnp.asarray(np.asarray(leaf) + spread * rng.normal(size=np.shape(leaf)), jnp.float32)
    return unflatten_dict(flat)


def _norms_and_reads(path: tuple[str, ...]) -> float | None:
    """A norm's scale drawn about it, a read's kernel and bias about theirs, each by its spread."""
    if "norm" in "/".join(path) and path[-1] == "scale":
        return 0.5
    if _reads(path):
        return 0.5 if path[-1] == "bias" else 0.25
    return None


def test_a_rectified_read_weighs_each_source_feature_by_feature_by_its_rectified_score_and_bias():
    """A rectified site (`DepthAttention(rectified=True)`) reads `[B, S, n, D]` sources as Fig. 3 draws
    GRN-v3, written here apart: each source at unit RMS scored against the kernel, each feature weighed by the
    rectified sum of the score and its source's bias row, the weighted sources summed. Its output and the
    sources', kernel's and bias's gradients are on par with that formula's (check 1), the drawn biases leaving
    some weights rectified to zero."""
    read = DepthAttention(emb_features=16, rectified=True, sources=4, gained=False)

    def dew(values, kernel, bias):
        return read.apply({"params": {"kernel": kernel, "bias": bias}}, values)

    def written(values, kernel, bias):
        keys = values / jnp.sqrt(jnp.mean(values ** 2, axis=-1, keepdims=True) + 1e-5)
        scores = jnp.einsum("bsnd,d->bsn", keys, kernel[:, 0])
        return jnp.sum(values * jnp.maximum(scores[..., None] + bias, 0), axis=2)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(jnp.asarray(rng.normal(size=shape) * scale, jnp.float32) for shape, scale in (
            ((2, 6, 4, 16), 1.0), ((16, 1), 0.25), ((4, 16), 1.0), ((2, 6, 16), 1.0)))

    assert_as_exact(with_gradients(dew), with_gradients(written), draw, "a rectified depth read",
                    seeds=READ_SEEDS)


def gained_llama(window: int | None = 2):
    """The tiny Llama source, its norms drawn away from one, and the source gaining DeepCrossAttention's
    residual of `window` (`Pretrained.with_model`)."""
    from test_decision_context import LLAMA

    from dew.interop import Pretrained

    loaded = Pretrained.load(LLAMA, dtype="float32")
    norms = _drawn(loaded.variables["params"], 1, lambda path: 0.5 if "norm" in "/".join(path)
                   and path[-1] == "scale" else None)
    source = dataclasses.replace(loaded, variables={**loaded.variables, "params": norms})
    return source, source.with_model(
        source.model.clone(attention_residuals=AttentionResiduals.deep_cross(window=window)), key=3)


@pytest.mark.parametrize("window", [2, None], ids=["2-DCA", "every layer"])
def test_a_decoder_gaining_deep_cross_attention_computes_its_source_and_keeps_its_weights(window):
    """A loaded decoder that gains DeepCrossAttention's residual (`Pretrained.with_model`) keeps every loaded
    weight bit for bit, draws its reads fresh, a zero kernel and a unit bias, and starts each key's and
    value's own input norm as its layer's (`site_norms_started`, the retrofit's choice): at that draw its
    logits are its source's (check 1 against the source in float64), each site's norm read at its drawn
    scale. It exports to no family's format."""
    source, gained = gained_llama(window)
    held = flatten_dict(dict(source.variables["params"]))
    kept = flatten_dict(dict(gained.variables["params"]))
    for path, leaf in held.items():
        np.testing.assert_array_equal(np.asarray(kept[path]), np.asarray(leaf), err_msg="/".join(path))
    sites = {path: leaf for path, leaf in kept.items()
             if any(part.startswith("input_layernorm_") for part in path)}
    assert sites and all(_reads(path) or path in sites for path in kept.keys() - held.keys())
    for path, leaf in sites.items():
        at = next(index for index, part in enumerate(path) if part.startswith("input_layernorm_"))
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(held[(*path[:at], "input_layernorm",
                                                                         *path[at + 1:])]))

    def plain(dtype):
        return jax.jit(lambda _, ids: source.model.clone(dtype=dtype).apply(source.variables, ids))

    draw = ids_beside(gained.variables, source.model.vocab_size)
    assert_as_exact(jax.jit(gained.model.apply), plain(jnp.float32), draw, "a decoder gaining DCA",
                    seeds=RETROFIT_SEEDS, truth_fn=plain(jnp.float64))
    with pytest.raises(ValueError):
        gained.export()


def test_a_decoder_gaining_deep_cross_attention_takes_its_sources_gradients_and_trains_every_query_at_once():
    """A gained decoder's gradients of its loaded weights at its gain's draw are its source's (check 1
    against the source in float64), each key's and value's own norm's added into its layer's input norm,
    whose share of the source's gradient they took; and its first step trains every read's kernel and bias:
    Fig. 3's
    rectifier sits after the unit bias, so a zero kernel's gradient is the sources' rectified share,
    nonzero on a nondegenerate draw (the section 3.1 equation's `b + relu(w^T G)` would leave it zero for
    good)."""
    source, gained = gained_llama()
    loaded = flatten_dict(dict(source.variables["params"])).keys()

    def gradients(model, params, ids, cotangent):
        return jax.grad(lambda params: jnp.sum(model.apply({"params": params}, ids) * cotangent))(params)

    def drawn_cotangent(seed):
        ids = jax.random.randint(jax.random.key(seed), (2, 8), 0, source.model.vocab_size)
        return ids, jax.random.normal(jax.random.key(seed + 1), (2, 8, source.model.vocab_size))

    def gained_loaded(_, ids, cotangent):
        every = flatten_dict(dict(gradients(gained.model, gained.variables["params"], ids, cotangent)))
        folded = {path: leaf for path, leaf in every.items() if path in loaded}
        for path, leaf in every.items():
            at = next((index for index, part in enumerate(path) if part.startswith("input_layernorm_")), None)
            if at is not None:
                layer_norm = (*path[:at], "input_layernorm", *path[at + 1:])
                folded[layer_norm] = folded[layer_norm] + leaf
        return unflatten_dict(folded)

    def plain(dtype):
        # The truth's gradients are of the weights widened, as it computes in float64.
        params = source.variables["params"]
        model, params = source.model.clone(dtype=dtype), widened(params) if dtype == jnp.float64 else params
        return jax.jit(lambda _, ids, cotangent: gradients(model, params, ids, cotangent))

    def draw(seed):
        return (gained.variables, *drawn_cotangent(seed))

    assert_as_exact(jax.jit(gained_loaded), plain(jnp.float32), draw, "a gained decoder's loaded gradients",
                    seeds=GRADIENT_SEEDS, truth_fn=plain(jnp.float64))
    def every_gradient(ids, cotangent):
        return gradients(gained.model, gained.variables["params"], ids, cotangent)

    first = flatten_dict(dict(jax.jit(every_gradient)(*drawn_cotangent(0))))
    expected = {(f"layers_{index}", f"attention_res{site}", leaf) for index in range(source.model.num_layers)
                for site in ("", "_k", "_v") for leaf in ("kernel", "bias")}
    expected |= {("output_res", leaf) for leaf in ("kernel", "bias")}
    assert expected <= first.keys(), sorted("/".join(path) for path in expected - first.keys())
    untrained = sorted("/".join(path) for path in expected
                       if not (np.all(np.isfinite(first[path])) and np.any(first[path])))
    assert not untrained, f"a first step leaves {untrained} where they were, or not finite"


def crossed_decoder(window: int | None, num_layers: int = 5, **fields) -> tuple[CausalTransformer, dict]:
    """A tiny decoder under DeepCrossAttention's residual of `window` (and `fields`), its norms and reads
    drawn away from a fresh draw's, so every read weighs its sources."""
    model = CausalTransformer(vocab_size=64, emb_features=16, num_layers=num_layers, num_heads=2,
                              num_kv_heads=2, head_dim=8, mlp_features=32, max_seq_len=16,
                              attention_residuals=AttentionResiduals.deep_cross(window=window), **fields)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 8), jnp.int32)))
    return model, {**variables, "params": _drawn(variables["params"], 2, _norms_and_reads)}


def figure_logits(model: CausalTransformer, variables, ids):
    """DCA's forward as its paper draws it (`figure_states`), its final states scored by the model's head."""
    final, _ = figure_states(model, variables, ids)
    return model.apply(variables, final, method=model.logits_from_hidden)


def figure_states(model: CausalTransformer, variables, ids):
    """DCA's forward as its paper draws it (Fig. 3's GRN-v3 read, Fig. 4's block, sec. 3.1's first and last
    k), written apart over `model`'s weights: the stack a list of entries (the first, the sum of those past
    the window, the window's, the newest), each read the rectified sum over them, and the attention and
    feed-forward Dew's own modules. A source's bias row is its slot in the model's state: under a window
    the input first from the first layer on and the older ones' sum second, the newest last; every entry
    at its own place else. Its final normed states, and the entry each layer appends, in order."""
    from dew.nn.inputs import MixerCall

    params, depth, eps = variables["params"], model.attention_residuals, model.norm_eps
    window, rows = depth.window, depth.blocks(model.num_layers) + 1

    def norm(x, scale):
        return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps) * scale

    def grn(entries, read):
        total = 0
        for row, entry in entries:
            score = norm(entry, 1) @ read["kernel"][:, 0]
            total = total + entry * jnp.maximum(score[..., None] + read["bias"][row], 0)
        return total

    embedded = model.apply(variables, model.apply(variables, ids, method=model.token_embeddings),
                           method=model.scaled_embeddings)
    # A window's input is its first entry from the first layer on, the newest none yet; else the newest.
    older, held, appended = None, [], []
    first, partial = (None, embedded) if window is None else (embedded, None)

    def entries(partial):
        if window is None:
            stack = [*([first] if first is not None else []), *held, partial]
            return list(enumerate(stack))
        kept = [(0, first)] + ([(1, older)] if older is not None else [])
        kept += [(rows - 1 - len(held) + index, entry) for index, entry in enumerate(held)]
        return [*kept, *([(rows - 1, partial)] if partial is not None else [])]

    for index, block in enumerate(model.counted_blocks()):
        layer = params[f"layers_{index}"]
        query, key, value = (grn(entries(partial), layer[name])
                             for name in ("attention_res", "attention_res_k", "attention_res_v"))
        attended = block.mixer(parent=None).apply(
            {"params": layer["self_attn"]}, norm(query, layer["input_layernorm"]["scale"]),
            MixerCall(site_inputs={"k": norm(key, layer["input_layernorm_k"]["scale"]),
                                   "v": norm(value, layer["input_layernorm_v"]["scale"])}))
        if first is None:
            first = partial
        elif partial is not None:
            held.append(partial)
            if window is not None and len(held) > window - 1:
                older = held.pop(0) if older is None else older + held.pop(0)
        fed = block.feedforward(parent=None).apply(
            {"params": layer["mlp"]}, norm(query + attended, layer["post_attention_layernorm"]["scale"]))
        partial = attended + fed
        appended.append(partial)
    final = norm(grn(entries(partial), params["output_res"]), params["norm"]["scale"])
    return final, appended


@pytest.mark.parametrize("window", [1, 2, None], ids=["1-DCA", "2-DCA", "every layer"])
def test_a_deep_cross_stack_computes_its_papers_forward(window):
    """A stack of five layers under DeepCrossAttention's residual, its norms and reads drawn to weigh their
    sources, computes the paper's forward written apart (`figure_logits`): each site's rectified read, the
    feed-forward reading the query's read plus the attention output, normed, each block appending both
    outputs as one entry, and under a window the older entries summed into one; a window of two empties and
    rolls over within the five (check 1, both against the written forward in float64)."""
    model, variables = crossed_decoder(window)
    wide = float64_twin(model)
    stack = "a DCA stack of every layer" if window is None else f"a {window}-DCA stack"
    assert_as_exact(jax.jit(model.apply), jax.jit(functools.partial(figure_logits, model)),
                    ids_beside(variables, model.vocab_size), f"{stack} against its paper",
                    seeds=FIGURE_SEEDS[window], truth_fn=jax.jit(functools.partial(figure_logits, wide)))


@pytest.mark.parametrize("window", [1, 2])
def test_a_scanned_deep_cross_stack_reads_as_its_layers_one_at_a_time(window):
    """A k-DCA stack's layers past its first read and roll the whole state alike, so they scan as one run: the
    scanned stack's logits are its layers' one at a time (check 1, both against the stack in float64), its
    reads drawn to weigh their sources, a window of one summing every older layer at once."""
    model, variables = crossed_decoder(window)
    wide, held = float64_twin(model), widened(variables)

    assert_as_exact(scanning(jax.jit(model.apply)), dew_path(unrolled(jax.jit(model.apply))),
                    ids_beside(variables, model.vocab_size),
                    f"a scanned {window}-DCA stack", seeds=SCANNED_SEEDS,
                    truth_fn=unrolled(jax.jit(lambda _, ids: wide.apply(held, ids))))


def test_a_deep_cross_stack_decodes_token_by_token_what_its_whole_calls_compute():
    """A 2-DCA stack of five layers, its norms and reads drawn, decodes token by token (a prefill of four,
    then one at a time, the depth state each token's own) what its whole forward over each prefix computes,
    its logits on par with those in float64 (check 1)."""
    model, variables = crossed_decoder(2)
    steps = decode_steps(model)

    def decoded(variables, ids):
        return decode_with(steps, variables, ids[:, :4], ids[:, 4:], prefilled=True)

    assert_as_exact(decoded, prefixes_forward(model, 4), ids_beside(variables, model.vocab_size),
                    "a 2-DCA stack decoding", seeds=DECODE_SEEDS,
                    truth_fn=prefixes_forward(float64_twin(model), 4))


@pytest.mark.mesh
def test_a_pipelined_deep_cross_stack_holds_its_layer_states_as_one_device_does():
    """A 2-DCA stack of five layers runs its four rolling layers as two stages over four microbatches beside
    its first: every layer's state comes back in the batch's rows, on par with the same stack on an fsdp mesh
    a layer at a time (check 1, both against it in float64)."""
    from test_layer_stack import PIPELINED_ROWS, float64_layer_states, layer_states_on, tiny, token_draw

    from dew.training import MeshSpec

    model = tiny(num_layers=5, attention_residuals=AttentionResiduals.deep_cross(window=2))
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 15), jnp.int32)))
    variables = {**variables, "params": _drawn(variables["params"], 3, _norms_and_reads)}
    assert_as_exact(layer_states_on(MeshSpec(fsdp=2, stage=2), model, variables, microbatches=4),
                    unrolled(layer_states_on(MeshSpec(fsdp=4), model, variables)), token_draw(PIPELINED_ROWS),
                    "a pipelined 2-DCA stack's layer states", seeds=PIPELINED_SEEDS,
                    truth_fn=unrolled(float64_layer_states(model, variables)))


def test_a_vision_transformer_gaining_deep_cross_attention_reads_as_before_and_trains_its_queries():
    """A vision transformer (CLIP's tower, the paper's second consumer) gaining DeepCrossAttention's residual,
    its reads drawn fresh and each key's and value's norm started as its layer's (`site_norms_started`),
    returns its source tower's sequence (check 1 against the source in float64), each norm at a drawn scale;
    and its first step trains every read's kernel."""
    from dew.interop.pretrained import site_norms_started
    from dew.nn.text_encoders import CLIPVisionTransformer
    from dew.nn.vision.vit import VisionTransformer

    layout = CLIPVisionTransformer(hidden_size=32, intermediate_size=64, num_layers=3, num_heads=4,
                                   image_size=32, patch_size=8).layout()
    source = VisionTransformer(layout)
    crossed = VisionTransformer(dataclasses.replace(layout,
                                                    attention_residuals=AttentionResiduals.deep_cross()))
    images = jnp.zeros((1, 3, 32, 32), jnp.float32)
    held = nn.unbox(source.init(jax.random.key(0), images))
    held = {**held, "params": _drawn(held["params"], 4, lambda path: 0.5 if "norm" in "/".join(path)
                                     and path[-1] == "scale" else None)}
    drawn = flatten_dict(dict(nn.unbox(crossed.init(jax.random.key(1), images))["params"]))
    known = flatten_dict(dict(held["params"])).keys()
    added = {"params": unflatten_dict({path: leaf for path, leaf in drawn.items() if path not in known})}
    variables = merge(held, site_norms_started(added, held))

    def draw(seed):
        return variables, jax.random.normal(jax.random.key(seed), (2, 3, 32, 32), jnp.float32)

    def plain(dtype):
        tower = source.clone(dtype=dtype)
        return jax.jit(lambda _, pixels: tower.apply(widened(held) if dtype == jnp.float64 else held, pixels))

    assert_as_exact(jax.jit(crossed.apply), plain(jnp.float32), draw, "a vision transformer gaining DCA",
                    seeds=VISION_SEEDS, truth_fn=plain(jnp.float64))
    _, pixels = draw(0)
    cotangent = jax.random.normal(jax.random.key(9), jnp.shape(crossed.apply(variables, pixels)))
    grads = flatten_dict(dict(jax.grad(lambda params: jnp.sum(
        crossed.apply({**variables, "params": params}, pixels) * cotangent))(variables["params"])))
    expected = {(f"blocks_{index}", f"attention_res{site}", "kernel") for index in range(layout.depth)
                for site in ("", "_k", "_v")} | {("output_res", "kernel")}
    assert expected <= grads.keys(), sorted("/".join(path) for path in expected - grads.keys())
    untrained = sorted("/".join(path) for path in expected
                       if not (np.all(np.isfinite(grads[path])) and np.any(grads[path])))
    assert not untrained, f"a first step leaves {untrained} where they were, or not finite"


DIT = {"emb_features": 16, "num_heads": 2, "num_layers": 4, "patch_size": 2}
"""A tiny SimpleDiT over 8x8 images: sixteen tokens, four blocks."""


def dit_draw(variables):
    """A check-1 draw of a DiT's arms: seed `seed`'s `variables`, images and times."""
    def draw(seed):
        rng = np.random.default_rng(seed)
        return (variables, jnp.asarray(rng.normal(size=(2, 8, 8, 3)), jnp.float32),
                jnp.asarray(rng.uniform(size=(2,)), jnp.float32))
    return draw


def dit_drawn(params, seed: int):
    """A DiT's `params` drawn off where adaLN-Zero and a fresh read put them: every all-zero leaf (the
    modulations, the output layer, a read's kernel) from a normal, a read's kernel and bias about theirs,
    so every block's output reaches the denoiser's and every read weighs its sources."""
    rng = np.random.default_rng(seed)
    flat = flatten_dict(dict(params))
    for path, leaf in flat.items():
        value = np.asarray(leaf)
        spread = (0.5 if path[-1] == "bias" else 0.25) if _reads(path) else 0.1 if not np.any(value) else None
        if spread is not None:
            flat[path] = jnp.asarray(value + spread * rng.normal(size=value.shape), jnp.float32)
    return unflatten_dict(flat)


def attended_apart(attention, query, key, value, rotation, heads: int):
    """A DiT block's attention written apart over its parameters (`NormalAttention`'s `to_q`, `to_k`, `to_v`,
    `to_out_0`): the query, keys and values each projected from its own input, the query and keys rotated,
    Dew's attention product (`scaled_dot_product_attention`) over the heads, the output projected."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.rope import rotate

    def projected(tokens, name):
        kernel, bias = attention[name]["kernel"], attention[name]["bias"]
        out = tokens @ jnp.reshape(kernel, (tokens.shape[-1], -1)) + jnp.reshape(bias, (-1,))
        return out.reshape(*tokens.shape[:2], heads, -1)

    q, k, v = projected(query, "to_q"), projected(key, "to_k"), projected(value, "to_v")
    if rotation is not None:
        q, k = (rotate(part, *rotation, pairs="half") for part in (q, k))
    hidden = scaled_dot_product_attention(q, k, v)
    out = attention["to_out_0"]
    kernel = jnp.reshape(out["kernel"], (-1, out["kernel"].shape[-1]))
    return hidden.reshape(*hidden.shape[:2], -1) @ kernel + out["bias"]


def dit_figure(model, variables, images, times, routed=None):
    """A DiT under DeepCrossAttention's residual written apart, adaLN as the plain block applies it
    (`ModulatedBlock`): each block's query, key and value the rectified read (Fig. 3) of its stack (every
    entry apart, or under a window the input, the older outputs' sum, the window's and the newest), each
    layer-normed without affine and modulated by the attention's shift and scale, the attention written apart
    (`attended_apart`); the feed-forward reading the query plus the gated attention output, normed and
    modulated by its own; each block appending both gated outputs as one entry; the last read before the
    output layer. `routed` (`{start: (end, kept)}`) takes TREAD's kept tokens' stacks through blocks `start`
    to `end`, every other token's appending an empty entry at each. The embedding, conditioning, rotary,
    modulation, MLP and output layer are Dew's own."""
    from dew.nn.dit import ROPE_THETA, rope_for_scan
    from dew.nn.precision import at_least_fp32
    from dew.nn.rope import rotary_freqs

    params, depth, eps = variables["params"], model.attention_residuals, model.norm_epsilon
    window = depth.window
    bound = model.bind(variables)
    tokens, inverse = bound.embed(images)
    conditioning = bound.conditioning(times, None, None)
    head_dim = model.emb_features // model.num_heads
    every = rope_for_scan(tokens, head_dim, model.scan_order)
    zero = jnp.zeros_like(tokens)
    slots = [tokens] if window is None else [tokens, zero, *([zero] * (window - 1)), zero]

    def appended(slots, entry):
        if window is None:
            return [*slots, entry]
        first, older, *held, newest = slots
        rolled = [*held, newest]
        return [first, older + rolled[0], *rolled[1:], entry]

    def grn(slots, read):
        total = 0
        for row, entry in enumerate(slots):
            keys = entry * jax.lax.rsqrt(jnp.mean(entry * entry, axis=-1, keepdims=True) + eps)
            score = (keys @ read["kernel"][:, 0])[..., None]
            total = total + entry * jnp.maximum(score + read["bias"][row], 0)
        return total

    def normed(x):
        centered = x - jnp.mean(x, axis=-1, keepdims=True)
        return centered * jax.lax.rsqrt(jnp.mean(centered * centered, axis=-1, keepdims=True) + eps)

    rotation, entered, kept, start, end = every, None, None, None, None
    for index, block in enumerate(model.counted_blocks()):
        if routed and index in routed:
            (end, kept), start = routed[index], index
            entered = slots
            slots = [jnp.take_along_axis(entry, kept[..., None], axis=1) for entry in slots]
            rotation = rotary_freqs(kept, head_dim, ROPE_THETA, dtype=at_least_fp32(tokens.dtype))
        layer = params[f"dit_block_{index}"]
        held = block.bind({"params": layer})
        scale_mlp, shift_mlp, gate_mlp, scale_attn, shift_attn, gate_attn = jnp.split(
            held.ada_params_module(conditioning), 6, axis=-1)
        query, key, value = (normed(grn(slots, layer[name])) * (1 + scale_attn) + shift_attn
                             for name in ("attention_res", "attention_res_k", "attention_res_v"))
        attended = gate_attn * attended_apart(layer["attention"], query, key, value, rotation,
                                              model.num_heads)
        fed = held.mlp(normed(grn(slots, layer["attention_res"]) + attended) * (1 + scale_mlp) + shift_mlp)
        slots = appended(slots, attended + gate_mlp * fed)
        if index == end:
            passed = entered
            for _ in range(start, end + 1):
                passed = appended(passed, jnp.zeros_like(tokens))
            rows = jnp.arange(kept.shape[0])[:, None]
            slots = [whole.at[rows, kept].set(part) for whole, part in zip(passed, slots, strict=True)]
            rotation, entered, kept, start, end = every, None, None, None, None
    return bound.output(grn(slots, params["output_res"]), inverse, *images.shape[1:3])


def test_a_dit_gaining_deep_cross_attention_denoises_as_before_and_trains_its_queries():
    """A DiT (`SimpleDiT`, Dew's extension: the paper reads a decoder and a ViT) gaining a 2-DCA residual, its
    modulations and output layer drawn off adaLN-Zero's zeros so every block reaches its output, and its
    reads drawn fresh (a zero kernel, a unit bias; its norms modulated, no scale to start), denoises as it did
    (check 1 against the plain DiT in float64), and its first step moves every read's kernel."""
    from dew.nn.backbones.dit import SimpleDiT

    plain = SimpleDiT(**DIT)
    crossed = plain.clone(attention_residuals=AttentionResiduals.deep_cross(window=2))
    _, images, times = dit_draw(None)(0)
    # The gained DiT keeps the source's every collection (its conditioning's frequencies among them).
    source_variables = nn.unbox(plain.init(jax.random.key(0), images, times))
    held = {**source_variables, "params": dit_drawn(source_variables["params"], 5)}
    drawn = flatten_dict(dict(nn.unbox(crossed.init(jax.random.key(1), images, times))["params"]))
    known = flatten_dict(dict(held["params"])).keys()
    variables = merge(held, {"params": unflatten_dict({path: leaf for path, leaf in drawn.items()
                                                       if path not in known})})

    def source(dtype):
        model = plain.clone(dtype=dtype)
        weights = widened(held) if dtype == jnp.float64 else held
        return jax.jit(lambda _, images, times: model.apply(weights, images, times))

    assert_as_exact(jax.jit(crossed.apply), source(jnp.float32), dit_draw(variables), "a DiT gaining DCA",
                    seeds=DIT_SEEDS["retrofit"], truth_fn=source(jnp.float64))
    cotangent = jax.random.normal(jax.random.key(9), jnp.shape(crossed.apply(variables, images, times)))
    grads = flatten_dict(dict(jax.grad(lambda params: jnp.sum(
        crossed.apply({**variables, "params": params}, images, times) * cotangent))(variables["params"])))
    expected = {(f"dit_block_{index}", f"attention_res{site}", "kernel") for index in range(DIT["num_layers"])
                for site in ("", "_k", "_v")} | {("output_res", "kernel")}
    assert expected <= grads.keys(), sorted("/".join(path) for path in expected - grads.keys())
    untrained = sorted("/".join(path) for path in expected
                       if not (np.all(np.isfinite(grads[path])) and np.any(grads[path])))
    assert not untrained, f"a first step leaves {untrained} where they were, or not finite"


def crossed_dit(window: int | None, **fields):
    """A tiny DiT under a k-DCA residual of `window`, every leaf drawn (`dit_drawn`)."""
    from dew.nn.backbones.dit import SimpleDiT

    model = SimpleDiT(**DIT, attention_residuals=AttentionResiduals.deep_cross(window=window), **fields)
    _, images, times = dit_draw(None)(0)
    variables = nn.unbox(model.init(jax.random.key(0), images, times))
    return model, {**variables, "params": dit_drawn(variables["params"], 6)}


@pytest.mark.parametrize("window", [1, 2, None], ids=["1-DCA", "2-DCA", "every layer"])
def test_a_deep_cross_dit_computes_its_written_forward(window):
    """A DCA DiT, every leaf drawn, computes its forward written apart (`dit_figure`): adaLN modulating each
    read as the plain block modulates its input, the query, key and value read and projected apart, the
    feed-forward reading the query plus the gated attention output, a window rolling into the sum (check 1,
    both against the written forward in float64)."""
    model, variables = crossed_dit(window)
    wide = model.clone(dtype=jnp.float64)
    stack = "a DCA DiT of every layer" if window is None else f"a {window}-DCA DiT"
    assert_as_exact(jax.jit(model.apply), jax.jit(functools.partial(dit_figure, model)), dit_draw(variables),
                    f"{stack} against its written forward", seeds=DIT_SEEDS[window],
                    truth_fn=jax.jit(functools.partial(dit_figure, wide)))


@pytest.mark.parametrize("window", [2, None], ids=["2-DCA", "every layer"])
def test_a_routed_deep_cross_dit_keeps_every_left_out_tokens_entries_in_their_layers_slots(window):
    """A DCA DiT training with a TREAD route over blocks 1 to 2 takes the kept tokens' whole stacks through
    the route, every other token's appending an empty entry at each block it skips, so the block after the
    route reads each entry at its own layer's bias row: its output is the written forward's over the same
    kept tokens (`dit_figure`, the route's own draw of them; check 1, both against it in float64)."""
    model, variables = crossed_dit(window, routes=((0.5, 1, 2),))
    key = jax.random.key(7)

    def trained(model):
        return jax.jit(lambda variables, images, times: model.apply(variables, images, times, train=True,
                                                                     rngs={"dropout": key}))

    def written(model):
        def run(variables, images, times):
            _, sown = model.apply(variables, images, times, train=True, rngs={"dropout": key},
                                  mutable=["intermediates"])
            (kept,) = sown["intermediates"]["route_1"]
            return dit_figure(model, variables, images, times, routed={1: (2, kept)})
        return jax.jit(run)

    stack = "a routed DCA DiT of every layer" if window is None else f"a routed {window}-DCA DiT"
    assert_as_exact(trained(model), written(model), dit_draw(variables), stack,
                    seeds=DIT_SEEDS[("routed", window)], truth_fn=written(model.clone(dtype=jnp.float64)))


@pytest.mark.mesh
def test_values_read_apart_pad_and_trim_as_their_context_over_a_split_sequence():
    """`split_positions` over a sequence split two ways whose stated link pays for it (`measured_links`: a
    CPU's devices measure none) pads a context and the values read apart from it (a depth site's, DCA's) of
    an odd length alike, projects each and trims: the keys are the context's and the values their own
    input's, on par with each projected whole (check 1, against float64), the link recording the spread and
    the projection taking both at the padded length."""
    from dew.mesh import SEQUENCE_AXIS
    from dew.nn import sharding
    from dew.training import MeshSpec

    def projected(context, values, keys_kernel, values_kernel):
        return (jnp.einsum("bsd,dhk->bshk", context, keys_kernel),
                jnp.einsum("bsd,dhk->bshk", values, values_kernel))

    extents = []

    def split(context, values, keys_kernel, values_kernel):
        def project(keyed, valued):
            extents.append((keyed.shape[1], valued.shape[1]))
            return projected(keyed, valued, keys_kernel, values_kernel)
        return sharding.split_positions(context, (2, 4), project, values)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(jnp.asarray(rng.normal(size=shape), jnp.float32)
                     for shape in ((4, 7, 8), (4, 7, 8), (8, 2, 4), (8, 2, 4)))

    with (jax.set_mesh(MeshSpec(fsdp=4, sequence=2).build()),
          sharding.measured_links({SEQUENCE_AXIS: sharding.Link(1e15, 1e12)}) as links):
        assert_as_exact(jax.jit(split), jax.jit(projected), draw, "values read apart over a split sequence",
                        seeds=SPLIT_SEEDS, truth_fn=jax.jit(projected))
    assert links[SEQUENCE_AXIS].spread
    # Each projection took the context and the values padded alike to a length the two shards divide.
    assert extents and all(keyed == valued == 8 for keyed, valued in extents), extents


def test_a_dit_reading_its_depth_takes_a_positive_epsilon():
    """A DiT under DeepCrossAttention's residual, its window none, is refused a zero norm epsilon:
    adaLN-Zero's draw gates each block's output to zero, which the next read takes at unit RMS, NaN without
    one."""
    from dew.nn.backbones.dit import SimpleDiT

    _, images, times = dit_draw(None)(0)
    for eps, refused in ((1e-6, False), (0.0, True)):
        model = SimpleDiT(**DIT, norm_epsilon=eps, attention_residuals=AttentionResiduals.deep_cross())
        if refused:
            with pytest.raises(ValueError):
                model.init(jax.random.key(0), images, times)
        else:
            out = model.apply(model.init(jax.random.key(0), images, times), images, times)
            assert np.all(np.isfinite(np.asarray(out)))


def _base_params(params) -> dict:
    """`params` without the depth reads and site norms DeepCrossAttention adds: the tree of the decoder
    without its residual."""
    def kept(path: tuple[str, ...]) -> bool:
        return not any(part.startswith(("attention_res", "input_layernorm_")) or part == "output_res"
                       for part in path)

    return unflatten_dict({path: leaf for path, leaf in flatten_dict(dict(params)).items() if kept(path)})


def test_a_deep_cross_decoder_over_a_tree_packed_for_its_base_projects_each_site_by_its_own_columns():
    """A 2-DCA decoder whose attention takes biases, handed, as stored, a tree a server packed as the decoder
    without the residual packs (every layer's `qkv_proj`: `pending`), projects its query's, keys' and
    values' inputs, each its own read of the state, by their own members' columns of the kernel and bias
    alone (`joined.members_apart`): the products it traces are its own projections' (`forward_products`),
    its logits are theirs, and the packed kernel's and bias's gradients, split back to their members, are
    theirs (check 1 against them in float64). A packed tree without the bias its call declares is refused,
    as the packed layer's own call refuses it."""
    from flax.errors import ScopeParamNotFoundError
    from test_model_flops import forward_products

    from dew.nn.projections import pack_projections, pending, unpacked

    model, variables = crossed_decoder(2, attention_bias=True)
    groups = pending(model.clone(attention_residuals=None), {"params": _base_params(variables["params"])})
    assert {group.path[0] for group in groups if group.packed == "qkv_proj"} == {
        f"layers_{index}" for index in range(model.num_layers)}
    unbiased = flatten_dict(dict(pack_projections(variables, groups)["params"]))
    unbiased = {path: leaf for path, leaf in unbiased.items() if path[-2:] != ("qkv_proj", "bias")}
    with pytest.raises(ScopeParamNotFoundError):
        model.apply({**variables, "params": unflatten_dict(unbiased)}, jnp.ones((1, 8), jnp.int32))
    ids = jax.random.randint(jax.random.key(3), (2, 8), 0, model.vocab_size)
    assert forward_products(model.apply, pack_projections(variables, groups), ids) == forward_products(
        model.apply, variables, ids)
    apply, wide = jax.jit(model.apply), float64_twin(model)

    @as_given
    def packed(variables, ids):
        return apply(pack_projections(variables, groups), ids)

    # Its own projections are Dew's own path (`dew_path`): the packed tree's invariance.
    assert_as_exact(packed, dew_path(apply), ids_beside(variables, model.vocab_size),
                    "a DCA decoder over a packed tree", seeds=PACKED_SEEDS["outputs"],
                    truth_fn=jax.jit(wide.apply))
    run = variables_vjp(model.apply)

    @as_given
    def packed_gradients(variables, ids, cotangent):
        out, gradients = run(pack_projections(variables, groups), ids, cotangent)
        return out, unpacked(model, gradients)

    def with_cotangent(seed):
        held, ids = ids_beside(variables, model.vocab_size)(seed)
        cotangent = np.random.default_rng([0x1504, seed]).normal(size=(*ids.shape, model.vocab_size))
        return held, ids, cotangent.astype(np.float32)

    assert_as_exact(packed_gradients, dew_path(run), with_cotangent,
                    "a DCA decoder over a packed tree's gradients",
                    seeds=PACKED_SEEDS["gradients"], truth_fn=variables_vjp(wide.apply))


DRAFT = MarkovBlockDraft(layers=1, num_heads=2, num_kv_heads=1, head_dim=8, mlp_features=16, block_size=3,
                         taps=(1, 3, 5), markov_rank=2, rope_theta=10000.0, norm_eps=1e-6)
"""A drafter over a five-layer DCA target: visits 1 and 3 tapped past the first, and its final states."""


def drafted_decoder(window: int | None) -> tuple[CausalTransformer, dict]:
    """`crossed_decoder(window)` with `DRAFT` drafting from it, its trunk's weights the same."""
    model, variables = crossed_decoder(window)
    drafted = model.clone(block_draft=DRAFT)
    drawn = nn.unbox(drafted.init(jax.random.key(1), jnp.ones((1, 8), jnp.int32)))
    return drafted, {**drawn, "params": {**drawn["params"], **variables["params"]}}


def figure_taps(model: CausalTransformer, variables, ids):
    """The drafter's context as the paper's forward written apart gives it (`figure_states`): each tapped
    visit past the first handed the entry the layer before it appended, as the state's partial, then the
    final normed states."""
    final, appended = figure_states(model, variables, ids)
    assert model.block_draft is not None
    return jnp.concatenate([*(appended[visit - 1] for visit in model.block_draft.visits), final], axis=-1)


@pytest.mark.parametrize("window", [2, None], ids=["2-DCA", "every layer"])
def test_a_drafter_over_a_deep_cross_target_reads_the_entries_its_layers_append(window):
    """A Markov block drafter tapping a DCA target's visits past the first reads, at each, the entry the layer
    before appended, the partial its state hands the visit, windowed or kept whole, and the final normed
    states last: the paper's forward written apart (`figure_taps`; check 1, both against it in float64)."""
    model, variables = drafted_decoder(window)
    wide = float64_twin(model)
    stack = "every layer's" if window is None else f"a {window}-DCA"
    assert_as_exact(jax.jit(functools.partial(draft_taps, model)),
                    jax.jit(functools.partial(figure_taps, model)),
                    ids_beside(variables, model.vocab_size), f"a drafter's taps of {stack} target",
                    seeds=TAPS_SEEDS[window], truth_fn=jax.jit(functools.partial(figure_taps, wide)))


def test_a_windowed_deep_cross_target_refuses_a_drafter_tapping_an_empty_partial():
    """A windowed DCA target's first visit is handed an empty partial (its input entered the first slot), and
    a pass passing messages enters at the stack's saved input, so a drafter tapping visit 0, or any over a
    loop (the second pass's first visit, 5), is refused as it is built, where the same loop alone builds;
    one tapping past visit 0 over a stack visited once builds, and a state kept whole hands its first visit
    its input, so a drafter there taps it."""
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.cross_pass import CrossPass

    ids = jnp.ones((1, 8), jnp.int32)

    def built(window: int | None, taps: tuple[int, ...] | None, loop: Loop | None = None):
        model, _ = crossed_decoder(window)
        draft = None if taps is None else dataclasses.replace(DRAFT, taps=taps)
        drafted = model.clone(block_draft=draft, loop=loop)
        return jax.eval_shape(lambda: drafted.init(jax.random.key(0), ids))

    # Passes passing messages, each entering the stack at its input: visit 5 starts the second.
    looped = Loop(2, step_norm=False, messages=CrossPass(block_size=1))
    with pytest.raises(ValueError):
        built(2, (0, 3, 5))
    built(2, None, looped)
    with pytest.raises(ValueError):
        built(2, (5, 10), looped)
    built(2, (1, 3, 5))
    built(None, (0, 3, 5))


@pytest.mark.check1_shards(seeds=64, per_task=8)
def test_a_windowed_deep_cross_targets_replayed_block_drafts_as_a_prefill_of_its_history():
    """Over a 2-DCA target, a speculative block's verified stretch replayed into the cache saved before it,
    its rows keeping three tokens and fewer, drafts its next block as a fresh prefill of each row's history
    does, and emits the target's greedy walk (`speculative_support`, check 1 from the prefill's float64
    run): the drafter's cached taps over a windowed state are its prefill's."""
    model, variables = drafted_decoder(2)
    walk = greedy_walk(model, variables)

    def drawn(seed):
        rng = np.random.default_rng([0x1504, seed])
        rows = rng.integers(0, model.vocab_size, (2, 12)).astype(np.int32)
        return block_draw(walk, rows, 6, DRAFT.block_size, rng)

    assert_replay_drafts_as_a_prefill(model, variables, drawn, "a 2-DCA target's replayed block's draft",
                                      seeds=REPLAY_SEEDS)
