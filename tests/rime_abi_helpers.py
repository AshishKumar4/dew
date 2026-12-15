"""Shared ABI verification helpers for `tests/test_rime_stage1_abi.py` and `tests/test_rime_gpu_abi.py`."""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew import _rime
from dew.training import ahead


def make_repeated_gemm_chain(
    n_sites: int,
    *,
    target_sm: str,
    platform: str,
    compiled_image: _rime.CompiledKernelImage,
):
    """Build a `@jax.jit` chain of `n_sites` Rime GEMM leaf calls sharing one compiled image."""

    @jax.jit
    def _chain(a: jax.Array, b: jax.Array) -> jax.Array:
        acc = _rime.gemm_bf16_leaf(
            a, b, target_sm=target_sm, platform=platform, compiled_image=compiled_image
        )
        for _ in range(n_sites - 1):
            acc = _rime.gemm_bf16_leaf(
                a, b, c_init=acc, target_sm=target_sm, platform=platform, compiled_image=compiled_image
            )
        return acc

    return _chain


def compile_and_verify_single_bundle(
    lowered,
    expected_digest: str,
    monkeypatch: pytest.MonkeyPatch,
    uncached_ctx,
):
    """Compile `lowered` uncached, hide `compiled.as_text()`, and verify multiplicity-1 bundling."""
    with uncached_ctx():
        compiled = lowered.compile()
    monkeypatch.setattr(compiled, "as_text", lambda *_a, **_kw: None)
    exec_pkg = ahead.Executable.of(compiled)
    assert exec_pkg.kernel_bundle is not None
    schema_ver, bundle_digests = _rime.inspect_kernel_bundle(exec_pkg.kernel_bundle)
    assert schema_ver == _rime.BUNDLE_SCHEMA_VERSION
    assert bundle_digests == [expected_digest]
    return compiled, exec_pkg, bundle_digests


def assert_gemm_leaf_check1(
    m: int,
    k: int,
    n: int,
    *,
    target_sm: str,
    platform: str,
    compiled_image: _rime.CompiledKernelImage,
    label_prefix: str,
    seeds: int = 16,
) -> None:
    """Verify Check-1 numerical accuracy across all 4 transpose pairs plus donated accumulation."""
    ramp_a = np.linspace(-0.4, 0.6, m * k, dtype=np.float32).reshape(m, k)
    ramp_b = np.linspace(0.5, -0.3, k * n, dtype=np.float32).reshape(k, n)
    ramp_c = np.linspace(-0.2, 0.3, m * n, dtype=np.float32).reshape(m, n)

    def _ref_don(a: jax.Array, b: jax.Array, c0: jax.Array) -> jax.Array:
        acc_dtype = jnp.result_type(a.dtype, jnp.float32)
        return (jnp.matmul(a, b, preferred_element_type=acc_dtype) + c0.astype(acc_dtype)).astype(a.dtype)

    def _ref_plain(a: jax.Array, b: jax.Array) -> jax.Array:
        acc_dtype = jnp.result_type(a.dtype, jnp.float32)
        return jnp.matmul(a, b, preferred_element_type=acc_dtype).astype(a.dtype)

    def _draw_inputs(seed: int, *, include_c: bool):
        r = np.random.default_rng(seed)
        a = jnp.asarray(r.standard_normal((m, k)) + ramp_a, dtype=jnp.bfloat16)
        b = jnp.asarray(r.standard_normal((k, n)) + ramp_b, dtype=jnp.bfloat16)
        if not include_c:
            return (a, b)
        c = jnp.asarray(r.standard_normal((m, n)) + ramp_c, dtype=jnp.bfloat16)
        return (a, b, c)

    for trans_a, trans_b, donate in (
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
        (True, True, True),
    ):
        dew_fn: Callable[..., jax.Array]
        ref_fn: Callable[..., jax.Array]
        if donate:
            def _dew_don(a, b, c0, ta=trans_a, tb=trans_b):
                return _rime.gemm_bf16_leaf(
                    a, b, c_init=c0, transpose_a=ta, transpose_b=tb,
                    target_sm=target_sm, platform=platform, compiled_image=compiled_image,
                )
            dew_fn = _dew_don
            ref_fn = _ref_don
            draw_fn = functools.partial(_draw_inputs, include_c=True)
        else:
            def _dew_plain(a, b, ta=trans_a, tb=trans_b):
                return _rime.gemm_bf16_leaf(
                    a, b, transpose_a=ta, transpose_b=tb,
                    target_sm=target_sm, platform=platform, compiled_image=compiled_image,
                )
            dew_fn = _dew_plain
            ref_fn = _ref_plain
            draw_fn = functools.partial(_draw_inputs, include_c=False)

        assert_as_exact(
            dew_fn,
            ref_fn,
            draw_fn,
            f"{label_prefix}_ta{int(trans_a)}_tb{int(trans_b)}_don{int(donate)}",
            seeds=seeds,
        )


def save_ab_inputs(
    tmp_path: Path, m: int, k: int, n: int, seed: int
) -> tuple[Path, Path, np.ndarray, np.ndarray]:
    """Generate and persist nonsymmetric rectangular `(A, B)` float32 test inputs."""
    rng = np.random.default_rng(seed)
    a_file = tmp_path / "a.npy"
    b_file = tmp_path / "b.npy"
    a_np = rng.standard_normal((m, k), dtype=np.float32) + np.linspace(-0.3, 0.7, m * k).reshape(m, k)
    b_np = rng.standard_normal((k, n), dtype=np.float32) + np.linspace(0.4, -0.5, k * n).reshape(k, n)
    np.save(a_file, a_np)
    np.save(b_file, b_np)
    return a_file, b_file, a_np, b_np


def run_raw_export_sidecar_roundtrip(
    tmp_path: Path,
    *,
    prefix: str,
    fresh_runner,
    consumer_script: str,
    exported_bytes: bytes,
    export_bundle: bytes,
    a_file: Path,
    b_file: Path,
    platforms: str,
):
    """Write a raw `jax.export` + atomic `KernelBundle` sidecar and execute it in a fresh process."""
    exp_file = tmp_path / f"{prefix}.jaxexport"
    exp_bundle_file = tmp_path / f"{prefix}.rimekb"
    exp_out_file = tmp_path / f"{prefix}_out.npy"
    exp_file.write_bytes(exported_bytes)
    exp_bundle_file.write_bytes(export_bundle)
    res = fresh_runner(
        consumer_script,
        str(exp_file),
        str(exp_bundle_file),
        str(a_file),
        str(b_file),
        str(exp_out_file),
        platforms=platforms,
        cache_dir=tmp_path / f"xla_{prefix}_export",
    )
    return res, exp_out_file
