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
