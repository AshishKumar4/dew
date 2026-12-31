"""TPU Splash and Flash attention, derivative and placement contracts, and paged decode."""

import attention_kernels_matrix as kernels_matrix
import decode_matrix
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import float64_weights, kept, packed_ids, qkv, value_and_grads
from gpu_flow import cells_of, run_cells
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, with_gradients

from dew.nn.attention import SeparableBias, dense_bias, forward_mode_attention, scaled_dot_product_attention
from dew.nn.documents import document_mask

on_tpu = pytest.mark.tpu(reason="needs a TPU; the interpreter covers the rest here")

ORACLE_CASES = {
    "full": ((2, 256, 4, 64), None, {}),
    "causal": ((2, 256, 4, 64), None, {"causal": True}),
    "window": ((2, 256, 4, 64), None, {"causal": True, "sliding_window": 64}),
    "bidirectional-window": ((2, 256, 4, 64), None, {"sliding_window": 64}),
    "grouped": ((2, 256, 8, 64), (2, 256, 2, 64), {"causal": True}),
    "cross": ((2, 256, 4, 64), (2, 512, 4, 64), {}),
    "softcap": ((2, 256, 8, 64), (2, 256, 2, 64), {"causal": True, "softcap": 1.0}),
    "sinks": ((2, 256, 8, 64), (2, 256, 2, 64), {"causal": True, "sinks": True}),
    "sinks-window": ((2, 256, 8, 64), (2, 256, 2, 64),
                     {"causal": True, "sliding_window": 128, "sinks": True}),
    "long": ((2, 2048, 8, 128), (2, 2048, 2, 128), {"causal": True}),
    "long softcap": ((2, 2048, 8, 128), (2, 2048, 2, 128), {"causal": True, "softcap": 1.0}),
    "long sinks": ((2, 2048, 8, 128), (2, 2048, 2, 128), {"causal": True, "sinks": True}),
    "long packed": ((2, 2048, 8, 128), (2, 2048, 2, 128),
                    {"causal": True, "sliding_window": 256, "segment_ids": True}),
    "mask": ((2, 256, 4, 64), None, {"causal": True, "mask": True}),
    "packed-window": ((2, 256, 4, 64), None, {"causal": True, "sliding_window": 64, "segment_ids": True}),
}


def _on_par_on_a_tpu(q_shape, kv_shape, dtype, structure, label: str, *, sunk: bool | str = False, bias=None):
    structure = dict(structure)
    live = structure.pop("live", None)
    softcap = structure.pop("softcap", None)
    kv_shape = kv_shape or q_shape
    keep = kept(q_shape[1], kv_shape[1], **structure)
    group = np.arange(q_shape[2]) // (q_shape[2] // kv_shape[2])

    def draw(seed):
        operands = qkv(q_shape, dtype, seed=10 * seed, kv_shape=kv_shape)
        if sunk:
            shape = q_shape[:3] if sunk == "query" else (q_shape[2],)
            operands += (2.0 + jax.random.normal(jax.random.key(10 * seed + 2), shape, jnp.float32),)
        cotangent = jax.random.normal(jax.random.key(10 * seed + 3), q_shape, dtype)
        return tuple(map(np.asarray, (*operands, cotangent)))

    def read(out):
        return out if live is None else jnp.where(live[:, :, None, None], out, 0)

    def attend(implementation, **options):
        def run(query, key, value, sinks=None):
            return read(scaled_dot_product_attention(query, key, value, implementation=implementation,
                                                      sinks=sinks, softcap=softcap, bias=bias,
                                                      **structure, **options))
        return with_gradients(run)

    @as_given
    def truth(*inputs):
        with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
            wide_bias = None if bias is None else np.asarray(dense_bias(bias, kv_shape[1]), np.float64)

            def exact(query, key, value, sinks=None):
                weights, _ = float64_weights(query, key, keep, sinks, softcap, anchored=True, bias=wide_bias)
                return read(jnp.einsum("bhqk,bkhd->bqhd", weights, value[:, :, group]))

            wide = [jnp.asarray(np.asarray(x, np.float64)) for x in inputs]
            return [np.asarray(x) for x in jax.jit(with_gradients(exact))(*wide)]

    assert_as_exact(attend("tpu"), attend("reference", precision=jax.lax.Precision.DEFAULT), draw,
                    f"{label}, {jnp.dtype(dtype).name}", seeds=FEWEST_SEEDS, truth_fn=truth)


@on_tpu
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("call", ["documents", "separable", "key validity", "query sinks"])
def test_the_flash_fallback_keeps_packed_documents_apart_by_their_segment_ids(dtype, call):
    length = 1024 if call == "documents" else 1000
    draw = jax.random.split(jax.random.PRNGKey(5), 3)
    segment_ids = packed_ids((300, 500, 100), (900,), length=length)
    structure: dict = {"causal": True, "segment_ids": segment_ids, "live": segment_ids != 0}
    bias = None
    if call == "documents":
        bias = (0.5 * jax.random.normal(draw[0], (1, 4, length, length), jnp.float32)).astype(dtype)
    elif call == "separable":
        bias = SeparableBias(*(0.5 * jax.random.normal(each, (2, 4, length), jnp.float32)
                               for each in draw[:2]))
    elif call == "key validity":
        valid = np.asarray(jax.random.bernoulli(draw[2], 0.8, (2, length)))
        structure = {"causal": True, "key_valid": valid, "live": np.cumsum(valid, axis=1) > 0}
    _on_par_on_a_tpu((2, length, 4, 128), None, dtype, structure, f"the flash fallback, {call}", bias=bias,
                     sunk="query" if call == "query sinks" else False)


def _hidden_twice(dtype, length):
    """Keys a left padding hides twice (the first 160, a whole first flash block: invalid, and their bias the
    dtype's least), under causality: the queries before them see nothing."""
    valid = np.broadcast_to(np.arange(length) >= 160, (1, length))
    columns = jnp.where(jnp.asarray(valid)[:, None], 0.0, float(jnp.finfo(dtype).min)).astype(dtype)
    bias = SeparableBias(jnp.zeros((1, 4, length), dtype), jnp.broadcast_to(columns, (1, 4, length)))
    return {"causal": True, "key_valid": valid}, bias, 160


def _hidden_by_bias(dtype, length, empty, *, by_row: bool):
    """A bias alone hiding (-inf) the first `empty` queries' rows (`by_row`), or the first `empty` keys."""
    hide = jnp.where(jnp.arange(length) < empty, -jnp.inf, 0.0).astype(dtype)
    hide = jnp.broadcast_to(hide, (1, 4, length))
    zeros = jnp.zeros((1, 4, length), dtype)
    return SeparableBias(hide, zeros) if by_row else SeparableBias(zeros, hide)


def _packed_beside_a_bias(dtype, length):
    """Packed documents beside a separable bias, the queries padded past the call's to the kernel's blocks:
    a padded query's first key block hidden whole, by the kernel's documents and the wrapper's padding."""
    draw = jax.random.split(jax.random.key(5), 2)
    bias = SeparableBias(*(0.5 * jax.random.normal(each, (1, 4, length), jnp.float32) for each in draw))
    return {"causal": True, "segment_ids": packed_ids((100, 150), length=length)}, bias, 0


HIDDEN_CALLS = {
    "packed documents beside a bias": _packed_beside_a_bias,
    "a left padding hidden twice": _hidden_twice,
    "keys padded on the left by an additive mask": lambda dtype, length: (
        {}, _hidden_by_bias(dtype, length, 160, by_row=False), 0),
    "rows hidden by an additive mask": lambda dtype, length: (
        {}, _hidden_by_bias(dtype, length, 10, by_row=True), 10),
    "a causal query whose one key an additive mask hides": lambda dtype, length: (
        {"causal": True}, _hidden_by_bias(dtype, length, 1, by_row=False), 1),
}


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("call", HIDDEN_CALLS)
def test_the_flash_fallback_hides_what_its_mask_or_bias_hides_and_stays_finite(call, dtype):
    """Rows 20942/20943: the flash fallback, interpreted off a TPU, where a whole first key block is hidden
    (by the kernel's documents and the wrapper's padding, by a mask and a bias at the dtype's least together,
    or by a bias at -inf alone) is finite through every gradient, taken outside a jit given the call's ids and
    validity; a query left no key reads zeros, and its cotangent reaches no key's gradient."""
    length = 300
    structure, bias, empty = HIDDEN_CALLS[call](dtype, length)
    operands = qkv((1, length, 4, 128), dtype, seed=3)
    cotangent = jax.random.normal(jax.random.key(4), (1, length, 4, 128), dtype)

    # The call jitted with its ids and validity as its arguments, its gradient taken outside the jit: the
    # flash fallback's forward is staged past the jit's trace.
    flags = {name: given for name, given in structure.items() if isinstance(given, bool)}
    jitted = jax.jit(lambda query, key, value, arrays: scaled_dot_product_attention(
        query, key, value, implementation="tpu", bias=bias, **flags, **arrays))
    arrays = {name: jnp.asarray(given) for name, given in structure.items() if name not in flags}

    def run(query, key, value):
        return jitted(query, key, value, arrays)

    out, pull = jax.vjp(run, *operands)
    grads, alone = pull(cotangent), pull(cotangent.at[:, :empty].set(0))
    for each in (out, *grads):
        assert np.isfinite(np.asarray(each, np.float32)).all()
    assert not np.asarray(out[:, :empty], np.float32).any()
    for each, live in zip(grads, alone, strict=True):
        np.testing.assert_array_equal(np.asarray(each, np.float32), np.asarray(live, np.float32))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("level", [0.0, -1.0e4])
def test_the_flash_fallback_reads_the_one_key_its_mask_leaves_under_a_constant_bias(level, dtype):
    """A query whose mask leaves it its own key alone, its bias constant along its keys (`level`, no change
    to its weights), reads that key's value exactly: the mask's hidden keys stay below every visible one."""
    length = 128
    value = jax.random.normal(jax.random.key(7), (1, length, 4, 128), dtype)
    zeros = jnp.zeros((1, length, 4, 128), dtype)
    bias = SeparableBias(jnp.full((1, 4, length), level, dtype), jnp.zeros((1, 4, length), dtype))
    out = scaled_dot_product_attention(zeros, zeros, value, implementation="tpu", bias=bias,
                                       mask=jnp.eye(length, dtype=bool)[None, None])
    np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(value, np.float32))


@pytest.mark.parametrize("call", ["flash beside a bias", "flash beside a bias in forward mode",
                                  "flash over aligned cross documents", "splash", "splash under a pair mask",
                                  "splash over head-valid keys"])
def test_a_tpu_call_reads_nothing_of_document_zero_and_lends_it_nothing(call):
    """Rows 21531 and 21580: document 0 is padding, read by nothing and reading nothing, on either of the
    TPU's kernels (`attention_tpu.tpu_attention`, interpreted off a TPU), whatever ids the kernel reads:
    the flash fallback beside a bias, over its packed ids or over causal cross documents its mask holds
    (`attention._attention_kernel`'s aligned documents), and Splash over lane-aligned bf16 packed ids, under
    a pair mask that folds them into its own (`splash_inputs`), or beside key validity each head holds its
    own of (its key ids `[B, H, K]`). A public call whose padding tokens hold NaN in their queries, keys and
    values gives a padding query zeros and every other token the value and gradients it gives finite
    padding, all finite; and in forward mode (`forward_mode_attention`, flash's portable tangent) the value
    and tangent, every token's queries, keys and values moving."""
    from dew.nn.documents import CrossDocuments
    from dew.nn.programs import equations

    splash = call.startswith("splash")
    length, dtype = (384, jnp.bfloat16) if splash else (300, jnp.float32)
    ids = jnp.asarray(packed_ids((100, 150), length=length))
    padding = (ids == 0)[:, :, None, None]
    drawn = jax.random.split(jax.random.key(21580), 3)
    named = {"causal": True, "segment_ids": ids}
    if not splash:
        named["bias"] = SeparableBias(*(0.5 * jax.random.normal(key, (1, 4, length), jnp.float32)
                                        for key in drawn[:2]))
    if call == "flash over aligned cross documents":
        named["segment_ids"] = CrossDocuments(ids, ids)
    elif call == "splash under a pair mask":
        kept = jax.random.bernoulli(drawn[2], 0.8, (1, 1, length, length))
        named["mask"] = kept | jnp.eye(length, dtype=bool)
    elif call == "splash over head-valid keys":
        named["key_valid"] = jax.random.bernoulli(drawn[2], 0.8, (1, 4, length))
    operands = qkv((1, length, 4, 128), dtype, seed=5)
    cotangent = jax.random.normal(jax.random.key(4), (1, length, 4, 128), dtype)

    def run(query, key, value):
        return scaled_dot_product_attention(query, key, value, implementation="tpu", **named)

    program = jax.make_jaxpr(run)(*operands)
    launched = {str(each.params.get("name_and_src_info", each.params.get("name")))
                for each in equations(program.jaxpr) if each.primitive.name == "pallas_call"}
    assert any(name.startswith("splash_mha_fwd") for name in launched) == splash, launched

    def pulled(*given):
        if call.endswith("in forward mode"):
            with forward_mode_attention():
                return list(jax.jvp(run, given, tuple(jnp.roll(x, 1, axis=-1) for x in operands)))
        out, pull = jax.vjp(run, *given)
        return [out, *pull(cotangent)]

    finite = pulled(*operands)
    spoiled = pulled(*(jnp.where(padding, jnp.nan, x) for x in operands))
    live = np.asarray(ids[0] != 0)
    assert not np.asarray(spoiled[0])[:, ~live].any()
    for clean, nan in zip(finite, spoiled, strict=True):
        assert np.isfinite(np.asarray(nan)[:, live]).all()
        np.testing.assert_array_equal(np.asarray(nan)[:, live], np.asarray(clean)[:, live])


@on_tpu
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("case", ORACLE_CASES)
def test_splash_is_on_par_on_a_tpu(case, dtype):
    q_shape, kv_shape, given = ORACLE_CASES[case]
    structure = dict(given)
    sunk = structure.pop("sinks", False)
    if structure.pop("mask", False):
        structure["mask"] = np.asarray(document_mask(packed_ids((100, 84, 72))[:1]))[:, None]
    if structure.pop("segment_ids", False):
        structure["segment_ids"] = (packed_ids((100, 84, 50), (30, 190, 10)) if q_shape[1] == 256
                                    else packed_ids((700, 600, 500), (1000, 1000), length=q_shape[1]))
        structure["live"] = structure["segment_ids"] != 0
    _on_par_on_a_tpu(q_shape, kv_shape, dtype, structure, f"splash on a tpu, {case}", sunk=sunk)


def test_forward_mode_preserves_splash_products_and_uses_flashs_portable_tangent():
    inputs, direction = (qkv((1, 128, 2, 64), seed=seed) for seed in (3, 5))

    def tangent(implementation, **given):
        def call(q, k, v):
            return scaled_dot_product_attention(q, k, v, implementation=implementation, causal=True, **given)
        return jax.jit(lambda *x: jax.jvp(call, x, direction)[1])(*inputs)

    splash = tangent("tpu")
    bias = inputs[0].swapaxes(1, 2).repeat(2, -1)
    flash = tangent("reference", bias=bias)
    with forward_mode_attention():
        np.testing.assert_array_equal(tangent("tpu"), splash, strict=True)
        np.testing.assert_array_equal(tangent("tpu", bias=bias), flash, strict=True)


def test_splash_broadcasts_the_callers_mask_over_long_sequences():
    from dew.nn.attention_tpu import splash_mask_descriptor

    mask = np.arange(4096) % 3 != 1
    expanded = np.broadcast_to(mask, (1, 4, 4096, 4096))
    descriptor = splash_mask_descriptor(4096, 4096, 4, causal=True, sliding_window=None, mask=mask)
    assert descriptor == splash_mask_descriptor(
        4096, 4096, 4, causal=True, sliding_window=None, mask=expanded)
    block = np.arange(2040, 2056)
    expected = (block[:, None] >= block) & mask[block]
    np.testing.assert_array_equal(descriptor[2, 2040:2056, 2040:2056], expected)


def test_splash_softcap_accepts_static_visibility():
    from dew.nn.attention_masks import KeyBits

    qkvs, mask = qkv((1, 512, 4, 64)), np.arange(512) < 256

    def run(**given):
        def attend(*qkv):
            return scaled_dot_product_attention(*qkv, implementation="tpu", softcap=1.0, causal=True, **given)
        return jax.jit(attend)(*qkvs)

    expected = run(mask=mask[None])
    words = np.broadcast_to(np.where(mask[::32], -1, 0).astype(np.int32)[None, :, None], (1, 16, 512))
    for given in ({"key_runs": KeyBits(words)}, {"key_runs": np.array([[0, 256]], np.int32)},
                  {"mask": mask}, {"key_valid": mask.astype(np.int32)[None]},
                  {"key_value_seq_lengths": np.array([256]), "key_value_seq_starts": np.array([0])}):
        np.testing.assert_array_equal(run(**given), expected, strict=True)


@pytest.mark.parametrize("held", ["each head's", "a row's", "every row's"])
def test_splash_meets_a_column_mask_with_a_key_validity_of_any_rank(held):
    """A column mask `[1, 1, 1, K]` meets a key validity, each query head's own `[B, H, K]`, a row's
    `[B, K]` or every row's `[K]`, head by head (`attention_tpu.tpu_visibility`), as the call is planned and
    as it runs: head h of four over uniform weights sees its keys h and h + 64 within the mask's columns,
    not h + 96 past them (h zero where every head holds one validity), so its output is their values'
    mean, h + 32, on the TPU kernel as on the reference."""
    at = jnp.arange(128)
    query, key = jnp.zeros((1, 128, 4, 64)), jnp.zeros((1, 128, 2, 64))
    value = jnp.broadcast_to(at[None, :, None, None], key.shape).astype(jnp.float32)
    heads = jnp.arange(4)[:, None] if held == "each head's" else jnp.zeros((1, 1), jnp.int32)
    seen = (at == heads) | (at == heads + 64) | (at == heads + 96)
    valid = {"each head's": seen[None], "a row's": seen, "every row's": seen[0]}[held]
    mask = (at < 96)[None, None, None]
    expected = jnp.broadcast_to((heads[:, 0] + 32.0)[None, None, :, None], query.shape)
    for implementation in ("tpu", "reference"):
        out = jax.jit(lambda q, k, v, implementation=implementation: scaled_dot_product_attention(
            q, k, v, implementation=implementation, key_valid=valid, mask=mask))(query, key, value)
        np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("mask_heads, valid_heads", [(4, 1), (1, 4), (4, 4)])
def test_a_splash_grid_holds_the_rows_and_heads_its_mask_and_validity_broadcast_to(mask_heads, valid_heads):
    """A dynamic mask `[1, h, Q, K]` beside a key validity `[2, h', K]`, either a single head: the grid
    Splash plans its mask over (`attention_tpu.splash_grid`) holds the rows and heads both broadcast to,
    those of the mask the call runs (`visibility_mask`)."""
    from dew.nn.attention_masks import visibility_mask
    from dew.nn.attention_tpu import splash_grid

    mask, valid = jnp.ones((1, mask_heads, 128, 128), bool), jnp.ones((2, valid_heads, 128), bool)
    planned = splash_grid(4, causal=False, sliding_window=None, mask=jax.ShapeDtypeStruct(mask.shape, bool),
                          segment_ids=None, key_valid=jax.ShapeDtypeStruct(valid.shape, bool))
    ran = visibility_mask(128, 128, causal=False, sliding_window=None, mask=mask, key_valid=valid)
    assert planned == ran.shape[:2] == (2, 4)


def test_splash_counts_packed_windows_in_each_document():
    q = jnp.zeros((1, 128, 2, 64))
    slots = np.arange(128, dtype=np.int32)[None]
    values = jnp.broadcast_to(slots[..., None, None], q.shape).astype(q.dtype)

    def attend(implementation):
        return jax.jit(lambda: scaled_dot_product_attention(
            q, q, values, implementation=implementation, segment_ids=slots // 64 + 1, places=slots % 64,
            causal=True, sliding_window=2, softcap=1.0))()

    np.testing.assert_array_equal(attend("tpu"), attend("reference"))


def test_splash_reads_device_visibility_as_operands():
    from test_lowering import _operations

    from dew.nn.attention_masks import KeyBits
    from dew.nn.kernels import generation

    q = jnp.zeros((2, 128, 2, 64))
    valid = jax.device_put(np.arange(128) < 2)
    values = jnp.broadcast_to(jnp.arange(128, dtype=q.dtype)[None, :, None, None], q.shape)
    words = jnp.broadcast_to(jnp.array([-3, -2], jnp.int32)[:, None, None], (2, 4, 128))

    def attend(query, value, keys=valid, bits=None, *, implementation="tpu"):
        out = scaled_dot_product_attention(query, query, value, implementation=implementation,
                                           key_valid=keys, key_runs=bits, causal=True, softcap=1.0)
        return out.sum(), out

    derivative = jax.value_and_grad(attend, argnums=1, has_aux=True)
    with jax.transfer_guard_device_to_host("disallow"):
        # The closed array must survive tracing. Pass it as an operand at lowering too.
        jax.make_jaxpr(attend)(q, values)
        (_, actual), grad = jax.jit(derivative)(q, values, valid, KeyBits(words))
    (_, expected), pull = derivative(q, values, valid, KeyBits(words), implementation="reference")
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(grad, pull)

    def bounded(q, k, v, keys, lo, hi, docs, gate, *, implementation="tpu", query_slots=None):
        y = scaled_dot_product_attention(q, k, v, causal=True, sliding_window=32, softcap=1., mask=gate,
                                         implementation=implementation, segment_ids=docs, key_valid=keys,
                                         key_value_seq_starts=lo, key_value_seq_lengths=hi,
                                         query_slots=query_slots)
        return y.sum(), y

    # Each document can see at most two distinct values here. Empty rows and gaps are exact.
    at = jnp.arange(128)
    ids = jnp.broadcast_to(1 + at // 64, (2, 128))
    keys = (at[None, :] % 64 == jnp.array([[2], [5]])) | (at[None, :] % 64 == 8)
    bounds = keys, jnp.array([4, 0]), jnp.array([128, 64]), ids
    step = jax.value_and_grad(bounded, argnums=(0, 1, 2), has_aux=True)
    # Four grouped heads read distinct columns of the same keys, the last one none.
    columns = (at % 64 == jnp.array([2, 5, 8, 9])[:, None])[None, :, None]
    grouped = jnp.ones((2, 128, 4, 64)), q, values.at[:, :, 1].multiply(2), *bounds, columns

    for operands in ((q, q, values, *bounds, (at % 3 != 1)[None, None, :, None]), grouped):
        jax.tree.map(np.testing.assert_array_equal, jax.jit(step)(*operands),
                     step(*operands, implementation="reference"))

    # Query slots force a dynamic mask. Exercise the bounded walk where a
    # complete mask would exceed device memory.
    slots = jnp.broadcast_to(at, ids.shape)
    with generation.assumed(generation.gpu_target("v5e").replace(memory=64 << 10)):
        walk = jax.jit(lambda *args: step(*args, implementation="auto", query_slots=slots))
        actual = walk(*grouped)
    jax.tree.map(np.testing.assert_array_equal, actual, step(*grouped, implementation="reference",
                                                             query_slots=slots))

    # A per-row key vector must not grow into a score matrix, in either direction.
    length = 4096
    rows = jax.ShapeDtypeStruct((2, length, 2, 64), jnp.bfloat16)
    vector = jax.ShapeDtypeStruct((2, length), bool)
    packed = KeyBits(np.full((1, length // 32, length), -1, np.int32))

    columns = (2, 2, 1, length)
    for shape, runs in (((1, 1, length, 1), None), (columns, None), (columns, packed)):
        def loss(x, valid, gate, runs=runs):
            return scaled_dot_product_attention(x, x, x, key_valid=valid, mask=gate, causal=True,
                                                key_runs=runs, softcap=1.0, implementation="tpu").sum()
        lowered = jax.jit(jax.grad(loss)).lower(rows, vector, jax.ShapeDtypeStruct(shape, bool))
        assert not [op for op, _, _, written in _operations(lowered)
                    if any(shape[-2:] == (length, length) for shape, _ in written)]


@pytest.mark.mesh(devices=2)
def test_splash_sums_grouped_head_gradients_before_rounding_on_each_shard():
    from jax.sharding import PartitionSpec as P
    from sharded import MOVES, collective_axes, layer_scope, placed_on, tpu_mesh

    def pull(q, kv, columns, dy):
        def read(v):
            return scaled_dot_product_attention(q, kv, v, causal=True, mask=columns, implementation="tpu")
        return jax.vjp(read, kv)[1](dy)[0]

    q = np.zeros((1, 128, 4, 64), jnp.bfloat16)
    kv = q[:, :, ::2]
    # Both heads of each group contribute to its first value. Rounding either
    # contribution to bf16 before adding the other would lose their sum's low bit.
    dy = q.copy()
    dy[:, 0, ::2] = 1
    dy[:, 1, ::2] = dy[:, 0, 1::2] = 3 / 1024
    columns = np.zeros((1, 4, 1, 128), bool)
    columns[..., 0] = columns[:, 1::2, :, 2] = True
    mesh = tpu_mesh(tensor=2)
    split = P(None, None, "tensor")
    with layer_scope(), jax.set_mesh(mesh):
        args = placed_on((q, kv, columns, dy), (split, split, P(None, "tensor"), split), mesh)
        compiled = jax.jit(pull).lower(*args).compile()
        grad = compiled(*args)
    assert not {op for op, _ in collective_axes(compiled, mesh, values=True)}.intersection(MOVES)
    expected = np.zeros_like(kv)
    expected[:, 0] = 1 + 6 / 1024
    np.testing.assert_array_equal(grad, expected)


@on_tpu
@pytest.mark.parametrize("dtype, width, softcap", [
    (jnp.bfloat16, 128, True), (jnp.float32, 128, True), (jnp.float32, 256, False),
    (jnp.bfloat16, 256, True)], ids=["bf16-softcap", "fp32-softcap", "fp32-256", "bf16-256-softcap"])
def test_splash_compiles_within_a_tpus_scoped_vmem(dtype, width, softcap):
    found = value_and_grads("tpu", *qkv((1, 2048, 2, width), dtype), causal=True,
                            softcap=30.0 if softcap else None)
    assert all(np.isfinite(array).all() for array in found)


@on_tpu
def test_the_attention_kernels_matrix_holds_on_this_tpu():
    run_cells(cells_of(kernels_matrix.a_kernels_training_step_is_on_par))


@on_tpu
def test_the_decode_matrix_holds_on_this_tpu():
    run_cells(cells_of(decode_matrix.a_decode_step_is_on_par))


@on_tpu
@pytest.mark.parametrize(("width", "precision"), [(64, None), (128, "highest")],
                         ids=["default-64", "highest-128"])
def test_a_paged_decode_step_on_this_tpu_falls_back_where_jaxs_kernel_refuses(width, precision):
    from decode_matrix import assert_paged_decode_on_par

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation

    def model(layout, dtype):
        return CausalTransformer(vocab_size=64, emb_features=width * 2, num_layers=1, num_heads=4,
                                 num_kv_heads=2, head_dim=width, mlp_features=width * 2, max_seq_len=32,
                                 dtype=dtype, kv_cache=layout)

    served = width % 128 == 0 and (precision is None or generation.gpu_target().fp32_by_bf16_precise)
    with jax.default_matmul_precision(precision), generation.routes() as routes:
        assert_paged_decode_on_par(model, f"a paged decode step {width} wide at {precision}",
                                   steps=6, seeds=8, ref_impl="reference")
    assert (("paged_decode", "tpu") in {(found.choice, found.kernel) for found in routes}) == served
