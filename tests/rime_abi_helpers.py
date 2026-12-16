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


def persistent_cache_producer_script(*, platform: str, include_schedule_key: bool = False) -> str:
    """Subprocess script that compiles and runs `gemm_bf16_leaf` once to populate the XLA/Rime cache."""
    if platform == "cpu":
        run_block = (
            "compiled = fn.lower(\n"
            "    jax.ShapeDtypeStruct((48, 64), jnp.bfloat16),\n"
            "    jax.ShapeDtypeStruct((64, 32), jnp.bfloat16),\n"
            ").compile()\n"
            "a = jnp.asarray(np.load(a_npy), dtype=jnp.bfloat16)\n"
            "b = jnp.asarray(np.load(b_npy), dtype=jnp.bfloat16)\n"
            "res = np.asarray(compiled(a, b), dtype=np.float32)\n"
        )
    else:
        run_block = (
            "a = jnp.asarray(np.load(a_npy), dtype=jnp.bfloat16)\n"
            "b = jnp.asarray(np.load(b_npy), dtype=jnp.bfloat16)\n"
            "res = np.asarray(jax.block_until_ready(fn(a, b)), dtype=np.float32)\n"
        )
    extra_key = '    "schedule_key": sched_key,\n' if include_schedule_key else ""
    return (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import jax, jax.numpy as jnp, numpy as np\n"
        "from dew import _rime\n"
        'jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)\n'
        'jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)\n'
        "target_sm = sys.argv[1]\n"
        "out_npy, a_npy, b_npy = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])\n"
        "scratch = sys.argv[5]\n"
        "@jax.jit\n"
        "def fn(a, b):\n"
        "    return _rime.gemm_bf16_leaf(\n"
        f"        a, b, target_sm=target_sm, platform={platform!r}, scratch_dir=scratch\n"
        "    )\n"
        f"{run_block}"
        "np.save(out_npy, res)\n"
        "sched_key = _rime.gemm_bf16_leaf_schedule_key(target_sm)\n"
        "entry = _rime.lookup_schedule_ref_verified(sched_key)\n"
        "assert entry is not None\n"
        "print(json.dumps({\n"
        '    "digest": entry["image_digest"],\n'
        f"{extra_key}"
        '    "shape": list(res.shape),\n'
        "}))\n"
    )


def persistent_cache_consumer_script(
    *,
    platform: str,
    hidden_dists: tuple[str, ...],
    check_ahead_bundle: bool = False,
) -> str:
    """Subprocess script that proves truly compiler-free persistent-cache reload for `gemm_bf16_leaf`."""
    ahead_import = "from dew.training import ahead\n" if check_ahead_bundle else ""
    if check_ahead_bundle:
        finish_block = (
            "compiled.as_text = lambda *_a, **_kw: None\n"
            "exec_pkg = ahead.Executable.of(compiled)\n"
            "assert exec_pkg.kernel_bundle is not None\n"
            "schema_ver, digests = _rime.inspect_kernel_bundle(exec_pkg.kernel_bundle)\n"
            "assert schema_ver == _rime.BUNDLE_SCHEMA_VERSION and len(digests) == 1\n"
            "res = np.asarray(compiled(a, b), dtype=np.float32)\n"
            "np.save(out_npy, res)\n"
            "print(json.dumps({\n"
            '    "cache_hits": compile_hits,\n'
            '    "digest": digests[0],\n'
            '    "registry": _rime.image_registry_count(),\n'
            '    "toolchain": _rime.resolve_cuda_toolchain(require_compiler=False).identity,\n'
            '    "shape": list(res.shape),\n'
            "}))\n"
        )
    else:
        finish_block = (
            "res = np.asarray(jax.block_until_ready(compiled(a, b)), dtype=np.float32)\n"
            "np.save(out_npy, res)\n"
            "entry = _rime.lookup_schedule_ref_verified(_rime.gemm_bf16_leaf_schedule_key(target_sm))\n"
            "assert entry is not None\n"
            "print(json.dumps({\n"
            '    "cache_hits": compile_hits,\n'
            '    "digest": entry["image_digest"],\n'
            '    "registry": _rime.image_registry_count(),\n'
            '    "shape": list(res.shape),\n'
            "}))\n"
        )
    return (
        "import importlib.metadata, importlib.util, json, os, sys\n"
        "from pathlib import Path\n"
        "import jax, jax.numpy as jnp, numpy as np\n"
        "from dew import _rime\n"
        f"{ahead_import}"
        'jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)\n'
        'jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)\n'
        'os.environ.pop("DEW_PTXAS", None)\n'
        "_orig_version = importlib.metadata.version\n"
        "_orig_find_spec = importlib.util.find_spec\n"
        f"_HIDDEN_DISTS = set({list(hidden_dists)!r})\n"
        '_HIDDEN_PKGS = {"nvidia.cu13", "nvidia.cuda_nvcc"}\n'
        "def _runtime_only_version(name):\n"
        "    if name in _HIDDEN_DISTS:\n"
        "        raise importlib.metadata.PackageNotFoundError(name)\n"
        "    return _orig_version(name)\n"
        "def _runtime_only_find_spec(name, *args, **kwargs):\n"
        "    if name in _HIDDEN_PKGS:\n"
        "        return None\n"
        "    return _orig_find_spec(name, *args, **kwargs)\n"
        "importlib.metadata.version = _runtime_only_version\n"
        "importlib.util.find_spec = _runtime_only_find_spec\n"
        "assert _rime.image_registry_count() == 0\n"
        "target_sm = sys.argv[1]\n"
        "a_npy, b_npy, out_npy = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])\n"
        "a = jax.block_until_ready(jnp.asarray(np.load(a_npy), dtype=jnp.bfloat16))\n"
        "b = jax.block_until_ready(jnp.asarray(np.load(b_npy), dtype=jnp.bfloat16))\n"
        "@jax.jit\n"
        "def fn(x, y):\n"
        f"    return _rime.gemm_bf16_leaf(x, y, target_sm=target_sm, platform={platform!r})\n"
        "hits = [0]\n"
        "def _on_event(name):\n"
        '    if name == "/jax/compilation_cache/cache_hits":\n'
        "        hits[0] += 1\n"
        "jax.monitoring.register_event_listener(_on_event)\n"
        "compiled = fn.lower(a, b).compile()\n"
        "compile_hits = hits[0]\n"
        f"{finish_block}"
    )
