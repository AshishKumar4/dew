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
from reference_error import assert_as_exact, widened

from dew.nn.attention_residuals import AttentionResiduals

GRADIENT_SEEDS = 64
"""A gained decoder's loaded weights' gradients' check-1 seeds, sized by `seeds_for` on armada (as written
alike)."""
DIT_SEEDS = {"retrofit": 8, 1: 8, 2: 8, None: 8, ("routed", 2): 8, ("routed", None): 8}
"""A DiT's check-1 seeds: gaining the residual, against the written forward by window, and routed by window,
sized by `seeds_for` on armada (as written alike)."""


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
