"""Decode step attention: grouped-query routing onto Rime's attention, reference arithmetic fallbacks,
tensor-axis sharding, and GPU-tier decode/flash/cuDNN parity cells."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from arm_store import ShapedAlike
from attention_oracle import attention_on_par
from contract_support import normal_drawn
from flax import linen as nn
from reference_error import assert_as_exact

from dew.nn.attention import resolve_implementation, scaled_dot_product_attention
from dew.nn.kernels.generation import assumed, chosen
from dew.nn.kv_cache import KVCache, KVSpec, KVStore

BLOCK = 32
"""The keys a dense cache's lengths are drawn about: one, a block, a block and one, past it."""

pytestmark = pytest.mark.kernel

SINKS = (0.5, -1.0, 2.0, -3.0)
SINK_SEEDS = 256
CUDNN_DECODE_SEEDS = 8


def dense_operands(dtype, windowed=False, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    capacity = 32 * BLOCK
    lengths = jnp.asarray([1, BLOCK, BLOCK + 1, 77, capacity], jnp.int32)
    rows = lengths.shape[0]
    query = jnp.asarray(rng.normal(size=(rows, 4, 2, 256)), dtype)
    key = jnp.asarray(rng.normal(size=(rows, capacity, 2, 256)) * 0.3, dtype)
    value = jnp.asarray(rng.normal(size=(rows, capacity, 2, 256)), dtype)
    starts = jnp.asarray([0, 3, 1, 40, capacity - 300] if windowed else [0] * rows, jnp.int32)
    return query, key, value, lengths, *((starts,) if windowed else ())


def grouped_case(dtype):
    _, key, value, lengths = dense_operands(dtype)
    query = jnp.asarray(np.random.default_rng(1).normal(size=(key.shape[0], 2, 4, key.shape[-1])), dtype)
    return query, key, value, lengths


def a_decode_call_naming_cudnn_differentiates_under_deterministic_ops():
    lengths = np.asarray([512, 300], np.int32)

    def gradients(implementation):
        def attend(query, key, value):
            out = scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths,
                                               implementation=implementation)
            return out.astype(jnp.float32).sum()

        return jax.jit(jax.grad(attend, argnums=(0, 1, 2)))

    @ShapedAlike
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(stream, shape, jnp.bfloat16)
                     for stream, shape in zip(streams, ((2, 1, 8, 64), (2, 512, 8, 64), (2, 512, 8, 64)),
                                              strict=True))

    assert_as_exact(gradients("cudnn"), gradients("reference"), draw, "cuDNN decode under deterministic ops",
                    seeds=CUDNN_DECODE_SEEDS)


def a_decode_steps_sinks_take_their_gradient_and_tangent_through_the_dispatch(softcap):
    """GPU cell (`test_gpu_attention_kernels.py`): grouped decode sink gradient & tangent hold Check 1, an
    fp32 call declaring IEEE fp32 products (`float32`) as its reference does: its launches' products and
    their meaning's, whose derivative the sinks' is, at the highest (`attention_rime.decode`). At the
    default a decode on the forward's tiles takes TF32's, which no fp32 reference holds."""
    with ahead_on_the_host(wherever=True):
        query, key, value, lengths = grouped_case(jnp.float32)
        sinks = jnp.asarray(SINKS, jnp.float32)

    def derivatives(implementation, precision):
        def attend(q, k, v, s):
            return scaled_dot_product_attention(q, k, v, sinks=s, softcap=softcap,
                                                key_value_seq_lengths=lengths, implementation=implementation)

        def both(q, k, v, s):
            with jax.default_matmul_precision(precision):
                grad = jax.grad(lambda s_: jnp.sum(attend(q, k, v, s_) ** 2))(s)
                tangent = jax.jvp(lambda s_: attend(q, k, v, s_), (s,), (jnp.ones_like(s),))[1]
            return grad, tangent

        return both

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 4)
        return (jax.random.normal(streams[0], query.shape, jnp.float32),
                jax.random.normal(streams[1], key.shape, jnp.float32) * 0.3,
                jax.random.normal(streams[2], value.shape, jnp.float32),
                jax.random.normal(streams[3], sinks.shape, jnp.float32) * 2.0)

    assert_as_exact(jax.jit(derivatives("auto", "float32")), jax.jit(derivatives("reference", "float32")),
                    draw, f"the sinks' derivatives through the decode kernel, softcap {softcap}",
                    seeds=SINK_SEEDS)


def flash_reads_a_cache_calls_documents_as_exactly_as_jax_nn_reads_its_mask(
        without_deterministic_ops, window):
    from dew.nn.attention_masks import causal_attention_mask
    from dew.nn.documents import CrossDocuments

    with jax.default_device(jax.devices("cpu")[0]):
        held = np.array([0, 3, 7, 5])
        valid = np.array([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0],
                          [1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0]], bool)
        positions = jnp.asarray(np.where(valid, held[:, None] + np.cumsum(valid, axis=1) - 1, -1), jnp.int32)
        filled = jnp.asarray(np.arange(16)[None, :] < (held + valid.sum(axis=1))[:, None])
        mask = causal_attention_mask(positions, 16, window, key_valid=filled)
        documents = CrossDocuments(jnp.asarray(positions >= 0, jnp.int32), jnp.asarray(filled, jnp.int32))
        real = jnp.asarray(positions >= 0)[:, :, None, None]
    keep = np.asarray(mask) & (np.asarray(positions) >= 0)[:, None, :, None]

    def draw(seed):
        rng = np.random.default_rng([8, seed])
        q, k, v = (jnp.asarray(rng.normal(size=(4, length, 2, 64)), jnp.bfloat16) for length in (6, 16, 16))
        return q, k, v, jnp.where(real, jnp.asarray(rng.normal(size=(4, 6, 2, 64)), jnp.bfloat16), 0)

    def flash(query, key, value):
        with chosen(attention="flash"):
            return scaled_dot_product_attention(query, key, value, implementation="flash", causal=True,
                                                sliding_window=window, segment_ids=documents, max_segments=1)

    def plain(query, key, value):
        return jnp.where(real, jax.nn.dot_product_attention(
            query, key, value, mask=mask, implementation="xla"), 0)

    attention_on_par(flash, plain, draw, f"flash over a cache call's documents, window {window}", keep=keep)


def test_a_decode_step_holding_each_querys_own_sinks_takes_rimes_decode():
    """Check the H100 decode launch and its per-query sinks against the reference."""
    from dew.nn.kernels.lowered import kernel_calls

    lengths = jnp.asarray([3, 40, 64], jnp.int32)
    draw = normal_drawn(19, (3, 1, 4, 64), (3, 64, 2, 64), (3, 64, 2, 64), (3, 1, 4), dtype=jnp.bfloat16)

    def decoded(query, key, value, sinks, **named):
        with assumed("sm90"):
            return scaled_dot_product_attention(query, key, value, sinks=sinks, key_value_seq_lengths=lengths,
                                                **named)

    query, key, value, sinks = draw(0)
    with assumed("sm90"):
        route = resolve_implementation("auto", query, key, value=value, sinks=sinks,
                                       key_value_seq_lengths=lengths)
        lowered = jax.jit(decoded).trace(query, key, value, sinks).lower(lowering_platforms=("cuda",))
    assert route.kernel == "rime", route
    launched = {call.name for call in kernel_calls(lowered) if call.kind == "rime"}
    assert any("decode" in name for name in launched), launched
    assert_as_exact(decoded, functools.partial(decoded, implementation="reference"), draw,
                    "a decode of each query's own sinks", seeds=8)


def _gated_decode(lengths):
    """A decode step on a B300 reading each row's first `lengths` keys, whose model gates its output
    (`activations.Gated` sigmoid of a gate's values, as `mixers.attention` hooks it)."""
    from dew.nn.kernels.hooks import Hook, Kind, Side
    from dew.nn.mixers.attention import _gate_of

    def gated(query, key, value, gate, **named):
        hook = Hook(_gate_of("sigmoid"), (Side(gate, Kind.OUTPUT),))
        with assumed("sm103"):
            return scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths,
                                                output_hook=hook, **named)

    return gated


@pytest.mark.parametrize("rows", [1, 2], ids=["a row's gate", "a gate its rows share"])
def test_a_gated_split_decode_gates_its_merge_in_f32_and_rounds_once(rows):
    """A bf16 decode step (one query of 16 heads over 4, a row's 1024 keys, 128 wide, by its key length)
    whose model gates its output (`activations.Gated` sigmoid of each head's values, as
    `mixers.attention` hooks it; one row's, or one two rows share), on a B300, whose plan splits the step:
    its merge carries the gate laid out to its rows (`rime.attention_decode_merge`'s `gate` attribute and
    `[B, T, H, Dv]` operand, `attention._rime_gate`), gating in f32 before it rounds once, never a bf16
    product past a bf16 merge; its span holds a statement of what it reads, shared, never traced afresh at
    each call (`derivations.spans`); on par with the reference's gated call, forward and back."""
    from reference_error import with_gradients
    from test_contracts_attention import _composites

    from dew.telemetry import derivations

    draw = normal_drawn(21402, (rows, 1, 16, 128), (rows, 1024, 4, 128), (rows, 1024, 4, 128),
                        (1, 1, 16, 128), (rows, 1, 16, 128), dtype=jnp.bfloat16)
    gated = _gated_decode(jnp.full((rows,), 1024, jnp.int32))

    with derivations.scope():
        program = jax.make_jaxpr(gated)(*draw(0)[:4])
        assert derivations.spans() == {}
    merged = [call for call in _composites(program, include_decode=True)
              if call["name"] == "rime.attention_decode_merge"]
    stated = [(call["gate"], call["inputs"][-1].shape) for call in merged]
    assert stated == [("sigmoid", (rows, 1, 16, 128))], merged
    reference = functools.partial(gated, implementation="reference")
    assert_as_exact(with_gradients(gated), with_gradients(reference), draw, "a gated split decode step",
                    seeds=8)


class WindowedStep(nn.Module):
    """A decode step over a paged store of `key` and `value` `[B, S, H, D]`, each row's query reading the last
    `window` slots before its length, every one where None, by the device's paged kernel."""

    window: int | None

    @nn.compact
    def __call__(self, query, key, value, lengths):
        rows, capacity, kv_heads, width = key.shape
        store = KVStore.open(self, KVSpec(KVCache(page_size=64), rows, capacity, kv_heads, width, key.dtype))
        if not self.has_variable("cache", "written"):
            self.variable("cache", "written", lambda: True)
            return None
        store.write(key, value, jnp.broadcast_to(jnp.arange(capacity), (rows, capacity)))
        starts = None if self.window is None else jnp.maximum(lengths - self.window, 0)
        kernel = store.paged_kernel(query, softcap=None, arithmetic=False, named="auto", sinks=None,
                                    windowed=starts is not None, window=self.window)
        assert kernel == "rime"
        return store.decode(query, lengths, kernel, None, starts, window=self.window)


def test_a_windowed_decode_step_splits_the_keys_its_window_holds():
    """A windowed layer's decode step over a long cache on a B300 takes its keys in as many splits as one over
    a cache no longer than its window, fewer than one that walks every slot takes: planned over the slots
    its cache lends it, each split walked a sliver of the window and left a part to merge. What it attends
    is the reference's over the window's keys, on par in float64 (check 1)."""
    from test_contracts_attention import _composites

    slots, window = 4096, 256
    draw = normal_drawn(29, (1, 4, 64), (1, slots, 2, 64), (1, slots, 2, 64), dtype=jnp.bfloat16)

    def attended(query, key, value, *, window=window):
        step, lengths = WindowedStep(window), jnp.full((1,), key.shape[1], jnp.int32)
        with assumed("sm103"):
            cache = step.init(jax.random.key(0), query, key, value, lengths)["cache"]
            return step.apply({"cache": cache}, query, key, value, lengths, mutable=["cache"])[0]

    def splits(window, slots):
        query, key, value = draw(0)
        call, = [call for call in _composites(jax.make_jaxpr(functools.partial(attended, window=window))(
            query, key[:, :slots], value[:, :slots]), include_decode=True)
                 if call["name"] == "rime.attention_decode_split_kv"]
        return call["requested_splits"]

    assert 1 < splits(window, slots) == splits(None, window) < splits(None, slots)
    assert_as_exact(attended, lambda query, key, value: scaled_dot_product_attention(
        query[:, None], key[:, -window:], value[:, -window:], implementation="reference")[:, 0], draw,
                    "a windowed decode step", seeds=8)
