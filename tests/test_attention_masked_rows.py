"""Rows that see no key read zero (and zero query gradient) on every attention implementation, the template's
in its launch alone; unmasked rows of zero softmax mass match `reference` NaNs while masked ones read zero."""

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tier_wire
from arm_arithmetic import drawn_on_the_host
from attention_oracle import attention_on_par, kept, packed_ids, qkv, value_and_grads
from reference_error import FEWEST_SEEDS

from dew.nn.attention import reference_attention, scaled_dot_product_attention
from dew.nn.precision import FP32_SUMS


def _masked():
    mask = np.ones((1, 1, 256, 256), bool)
    mask[..., 130:, 128:] = False
    mask[..., 10:20, :] = False
    mask[..., 200:210, :] = False
    return {"mask": mask}, np.r_[10:20, 200:210]


def _padded():
    return {"causal": True, "segment_ids": packed_ids((100, 84, 50), (30, 190, 10))}, None


CASES = {"mask": _masked, "padding": _padded}
GPU = [("cudnn", "mask"), ("cudnn", "padding"), ("flash", "padding")]


def _dead_rows(structure, dead):
    if dead is not None:
        rows = np.zeros((2, 256), bool)
        rows[:, dead] = True
        return rows
    return np.asarray(structure["segment_ids"]) == 0


def _run(implementation, case, dtype):
    structure, dead = CASES[case]()
    query, key, value = qkv((2, 256, 4, 64), dtype)
    extra = {"max_segments": 4} if implementation == "flash" else {}
    found = value_and_grads(implementation, query, key, value, **structure, **extra)
    rows = _dead_rows(structure, dead)
    assert rows.any()
    for name, array in zip(("output", "query gradient"), found[:2], strict=True):
        assert not np.any(array[rows]), f"{implementation} {case}: dead row has nonzero {name}"
    return structure


def _on_par(implementation: str, case: str, structure: dict, dtype, seeds: int) -> None:
    shape = (2, 256, 4, 64)
    extra = {"max_segments": 4} if implementation == "flash" else {}

    def drawn(seed):
        cotangent = jax.random.normal(jax.random.fold_in(jax.random.key(93), seed), shape, dtype)
        return (*qkv(shape, dtype, seed=seed), cotangent)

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


@pytest.mark.parametrize("case", ["mask", "padding"])
def test_a_row_that_sees_no_key_reads_nothing(case):
    """Every CPU implementation (`reference`, `xla`, `tpu`) zeros dead rows and holds Check 1."""
    for implementation in ("reference", "xla", "tpu"):
        structure = _run(implementation, case, jnp.float32)
        _on_par(implementation, case, structure, jnp.float32, 8)


@pytest.mark.parametrize("implementation, case", GPU, ids=[f"{i}-{c}" for i, c in GPU])
def a_row_that_sees_no_key_reads_nothing_on_the_fused_gpu_kernels(implementation, case,
                                                                  without_deterministic_ops):
    """GPU cell (`test_gpu_attention.py`): fused GPU kernels zero dead rows and hold Check 1 in bf16."""
    _on_par(implementation, case, CASES[case]()[0], jnp.bfloat16, FEWEST_SEEDS)
    if not tier_wire.preparing():
        _run(implementation, case, jnp.bfloat16)


def test_a_rime_call_zeros_a_row_that_sees_no_key_in_its_launch_alone():
    """Rime's spans exclude a padded row (`KeySpans.excluded`): its launch writes that row's output and query
    gradient zero, with no select over the output or its cotangent beside the launch. Its fp32 products are
    declared TF32's, as Rime's attention computes them (`attention_kernels.TF32_PRODUCTS`, the suite's run
    declaring IEEE fp32's)."""
    with jax.default_matmul_precision("tensorfloat32"):
        structure = _run("rime", "padding", jnp.float32)
    shape = (2, 256, 4, 64)

    def step(query, key, value, cotangent):
        out, pull = jax.vjp(lambda q, k, v: scaled_dot_product_attention(
            q, k, v, implementation="rime", **structure), query, key, value)
        return out, pull(cotangent)

    def selects(jaxpr) -> list[str]:
        found = []
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "select_n" and eqn.outvars[0].aval.shape == shape:
                found.append(str(eqn))
            if eqn.primitive.name in ("jit", "pjit"):
                found += selects(eqn.params["jaxpr"].jaxpr)
        return found

    operands = qkv(shape, jnp.float32)
    with jax.default_matmul_precision("tensorfloat32"):
        traced = jax.make_jaxpr(step)(*operands, operands[0])
    assert not selects(traced.jaxpr)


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
            @jax.jit
            def run_vjp(q, k, v, b):
                out, pull = jax.vjp(lambda q_, k_, v_, b_: scaled_dot_product_attention(
                    q_, k_, v_, bias=b_, key_value_seq_lengths=half if masked else None,
                    implementation=implementation), q, k, v, b)
                return out, *pull(jnp.ones_like(out))

            return run_vjp(*operands)

        found, expected = attended("rime"), attended("reference")
        row = np.asarray(found[0], np.float32)[0, 3, 1]
        assert (row == 0).all() if masked else np.isnan(row).all()
        for name, mine, theirs in zip(("output", "query", "key", "value", "bias"),
                                      found, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(mine, np.float32), np.asarray(theirs, np.float32),
                                          err_msg=f"{masked}:{name}")


def test_reference_attention_mask_fill_preserves_scalar_and_array_promotion():
    """Explicit `mask_fill` preserves weak-float fp32 rounding for Python floats and array promotion."""
    q = jnp.zeros((1, 2, 1, 4), jnp.float16)
    k = jnp.zeros((1, 2, 1, 4), jnp.float16)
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
