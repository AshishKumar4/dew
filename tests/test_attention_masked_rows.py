"""Rows that see no key read zero (and zero query gradient) on every attention implementation, the template's
in its launch alone; unmasked rows of zero softmax mass match `reference` NaNs while masked ones read zero."""

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tier_wire
from arm_arithmetic import drawn_on_the_host
from attention_oracle import attention_on_par, kept, packed_ids, qkv
from reference_error import FEWEST_SEEDS, equations, with_gradients

from dew.nn import programs
from dew.nn.attention import reference_attention, scaled_dot_product_attention
from dew.nn.precision import FP32_SUMS

SHAPE = (2, 256, 4, 64)
GPU = [("cudnn", "mask"), ("cudnn", "padding"), ("flash", "padding")]


def _structure(case):
    if case == "padding":
        ids = packed_ids((100, 84, 50), (30, 190, 10))
        return {"causal": True, "segment_ids": ids}, ids == 0
    mask = np.ones((1, 1, 256, 256), bool)
    mask[..., 130:, 128:] = False
    mask[..., 10:20, :] = mask[..., 200:210, :] = False
    return {"mask": mask}, np.broadcast_to(~mask[0, 0].any(axis=-1), SHAPE[:2])


def _zero_rows(implementation, structure, rows, dtype, **extra):
    def read(query, key, value):
        return scaled_dot_product_attention(query, key, value, implementation=implementation,
                                            **structure, **extra)

    operands = (*qkv(SHAPE, dtype), jnp.ones(SHAPE, dtype))
    traced = jax.jit(with_gradients(read)).trace(*operands)
    output, dq, *_ = traced.lower().compile()(*operands)
    assert rows.any() and not any(np.any(np.asarray(x)[rows]) for x in (output, dq)), implementation
    return traced.jaxpr


def _on_par(implementation, case, dtype, seeds):
    structure, rows = _structure(case)
    extra = {"max_segments": 4} if implementation == "flash" else {}

    def drawn(seed):
        cotangent = jax.random.normal(jax.random.fold_in(jax.random.key(93), seed), SHAPE, dtype)
        return (*qkv(SHAPE, dtype, seed=seed), cotangent)

    def attended(impl, **options):
        return lambda q, k, v: scaled_dot_product_attention(
            q, k, v, implementation=impl, **structure, **options)

    def reference(*inputs):
        ctx = jax.default_matmul_precision(FP32_SUMS) if implementation == "tpu" else contextlib.nullcontext()
        with ctx:
            return attended("reference", precision=jax.lax.Precision.HIGHEST)(*inputs)

    attention_on_par(attended(implementation, **extra), reference,
                     lambda seed: drawn_on_the_host(drawn, seed),
                     f"{implementation} {case}", keep=kept(256, 256, **structure), seeds=seeds)
    if not tier_wire.preparing():
        _zero_rows(implementation, structure, rows, dtype, **extra)


@pytest.mark.parametrize("impl, limits", [
    ("tpu", {"key_runs": np.empty((0, 2), np.int32)}), ("tpu", {"key_valid": np.zeros(128, bool)}),
    ("reference", {"query_slots": np.array([[-1]]), "key_value_seq_lengths": np.array([128])})])
def test_an_empty_selection_has_no_output_or_gradient(impl, limits):
    def attend(q, k, v):
        return scaled_dot_product_attention(q, k, v, implementation=impl, **limits)

    query = (1, 128 if impl == "tpu" else 1, 4, 64)
    inputs = qkv(query, kv_shape=(1, 128, 2, 64))
    for array in jax.jit(with_gradients(attend))(*inputs, jnp.ones_like(inputs[0])):
        assert not np.any(np.asarray(array))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("packed", [True, False])
def test_a_replicated_document_reads_only_keys_visible_on_its_own_shard(packed):
    from jax.sharding import PartitionSpec as P
    from sharded import placed_on

    from dew.nn.attention_masks import KeyBits

    mesh = jax.make_mesh((2,), ("data",), devices=jax.devices()[:2])

    def attend(x, ids, bounds):
        return scaled_dot_product_attention(
            x, x, x, implementation="reference", segment_ids=ids,
            key_runs=KeyBits(bounds) if packed else None,
            key_value_seq_lengths=None if packed else bounds)

    # Both shards use the same documents. Only one document has any keys on the second shard.
    x = jnp.ones((2, 128, 4, 64), jnp.bfloat16)
    ids = 1 + (jnp.arange(128)[None] >= 32).astype(jnp.int32)
    lengths = jnp.array([64, 32], jnp.int32)
    words = jnp.broadcast_to(jnp.where(jnp.arange(4)[None, :] * 32 < lengths[:, None], -1, 0)
                             [:, :, None], (2, 4, 128))
    specs = P("data"), P(), P("data")
    read = jax.shard_map(attend, mesh=mesh, in_specs=specs, out_specs=P("data"))
    with jax.set_mesh(mesh):
        found = jax.jit(read)(*placed_on((x, ids, words if packed else lengths), specs, mesh))
    expected = x.at[1, 32:].set(0)
    np.testing.assert_array_equal(found, expected)


@pytest.mark.parametrize(("queries", "keys"), [(128, 0), (0, 128)])
def test_empty_splash_axes_have_no_output_or_gradient(queries, keys):
    q = jnp.ones((1, queries, 4, 64))
    k = jnp.ones((1, keys, 2, 64))
    v = k[..., :32]

    def bounded(q, k, v, lengths):
        def attend(*args):
            return scaled_dot_product_attention(*args, implementation="tpu", causal=True,
                                                key_value_seq_lengths=lengths)
        return with_gradients(attend)(q, k, v, jnp.ones((*q.shape[:-1], v.shape[-1])))

    out, *grads = jax.jit(bounded)(q, k, v, jnp.asarray([keys], jnp.int32))
    assert out.shape == (1, queries, 4, 32) and not np.any(out)
    for grad, operand in zip(grads, (q, k, v), strict=True):
        assert grad.shape == operand.shape and not np.any(grad)


@pytest.mark.parametrize("case", ["mask", "padding"])
def test_a_row_that_sees_no_key_reads_nothing(case):
    for implementation in ("reference", "xla", "tpu"):
        _on_par(implementation, case, jnp.float32, 8)


@pytest.mark.parametrize("implementation, case", GPU, ids=[f"{i}-{c}" for i, c in GPU])
def a_row_that_sees_no_key_reads_nothing_on_the_fused_gpu_kernels(implementation, case,
                                                                  without_deterministic_ops):
    _on_par(implementation, case, jnp.bfloat16, FEWEST_SEEDS)


def test_a_rime_call_zeros_a_row_that_sees_no_key_in_its_launch_alone():
    """Rime zeros padded outputs and query gradients in its launch, without a later select."""
    structure, rows = _structure("padding")
    with jax.default_matmul_precision("tensorfloat32"):
        traced = _zero_rows("rime", structure, rows, jnp.float32)
    selects = [eq for eq in equations(traced, prune=programs.opaque)
               if eq.primitive is jax.lax.select_n_p and eq.outvars[0].aval.shape == SHAPE]
    assert not selects, selects


def test_a_template_call_reads_a_row_of_no_mass_as_the_reference_path():
    """Unmasked zero-mass rows produce NaN like `reference`; masked zero-mass rows produce zero."""
    batch, queries, heads, kv_heads, width, keys = 1, 40, 4, 2, 64, 64
    half = jnp.asarray([keys // 2], jnp.int32)
    bias = np.zeros((batch, heads, queries, keys), np.float32)
    bias[0, 1, 3] = -np.inf
    bias[0, 2, 5, ::2] = -np.inf
    operands = (jnp.zeros((batch, queries, heads, width), jnp.bfloat16),
                jnp.zeros((batch, keys, kv_heads, width), jnp.bfloat16),
                jnp.ones((batch, keys, kv_heads, width), jnp.bfloat16), jnp.asarray(bias))
    for masked in (False, True):
        def attended(implementation, masked=masked):
            def run(q, k, v, bias):
                return scaled_dot_product_attention(q, k, v, bias=bias, implementation=implementation,
                                                    key_value_seq_lengths=half if masked else None)
            return jax.jit(with_gradients(run))(*operands, jnp.ones_like(operands[0]))

        found, expected = attended("rime"), attended("reference")
        row = np.asarray(found[0], np.float32)[0, 3, 1]
        assert (row == 0).all() if masked else np.isnan(row).all()
        for name, mine, theirs in zip(("output", "query", "key", "value", "bias"),
                                      found, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(mine, np.float32), np.asarray(theirs, np.float32),
                                          err_msg=f"{masked}:{name}")


def test_reference_attention_mask_fill_preserves_scalar_and_array_promotion():
    q = k = jnp.zeros((1, 2, 1, 4), jnp.float16)
    v = jnp.asarray([[[[1.0, 0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0, 0.0]]]], jnp.float16)
    mask = jnp.asarray([[[[True, False], [True, True]]]])
    fill = -(1.0 + 2.0 ** -11 + 2.0 ** -25)

    def plain(fill_value):
        weights = jax.nn.softmax(jnp.where(mask, jnp.zeros((1, 1, 2, 2), jnp.float16), fill_value)).astype(
            jnp.float16)
        return jnp.einsum("bhqk,bkhd->bqhd", weights, v)

    for fill_value in (fill, jnp.asarray(fill, jnp.float32)):
        got = jax.jit(lambda fv=fill_value: reference_attention(
            q, k, v, mask=mask, mask_fill=fv, force_fp32_for_softmax=False))()
        expected = jax.jit(lambda fv=fill_value: plain(fv))()
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(expected, np.float32))
