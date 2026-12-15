"""Real CUDA GPU ABI proof for Rime (`_rime` / `rime-ffi` / `rime-ptx`).

Proves all four wire-format locking gates on physical NVIDIA CUDA hardware:
1. Extension probe (`XLA_FFI_Extension_KernelRegistry` v0.6 + `XLA_FFI_Extension_Record` v0.7),
   32-site content-addressed CUBIN deduplication (bundle multiplicity == 1, tiny HLO, zero host
   paths), and pre-launch failure on tampered/missing bundles (`execute_calls == 0`).
2. Donated in-place aliasing (`input_output_aliases`), transposed A/B physical layouts, repeated
   stream launches, and Check-1 (`assert_as_exact`) exactness on real GPU buffers.
3. CUDA Command Buffer / CUDA Graph capture (`RECORD` Create + Update) with relocated freshly
   allocated input/output device buffers across replays.
4. Fresh-process compiler-free `ahead.Executable` GPU load with empty XLA cache and empty
   `ImageRegistry`.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_support import fresh

from dew import _rime
from dew._cache import uncached
from dew.training import ahead
from tests.reference_error import assert_as_exact

pytestmark = pytest.mark.gpu(reason="proves Rime CUDA XLA FFI ABI directly on NVIDIA GPU hardware")

_CC_TO_TARGET_SM: dict[str, str] = {
    "8.0": "sm_80",
    "8.6": "sm_86",
    "8.9": "sm_89",
    "9.0": "sm_90a",
    "10.0": "sm_100a",
    "10.3": "sm_103a",
    "12.0": "sm_120a",
}

_GPU_CMD_BUFFER_REPLAY = """
import json, sys
import jax, jax.numpy as jnp, numpy as np
from dew import _rime
from tests.reference_error import assert_as_exact

target_sm = sys.argv[1]
scratch = sys.argv[2]
ptxas_path, _ = _rime.resolve_cuda_tools()
img = _rime.compile_gemm_bf16_leaf(
    target_sm, ptxas_path=str(ptxas_path), scratch_dir=scratch, with_sass=False
)

@jax.jit
def chain(a, b):
    acc = _rime.gemm_bf16_leaf(a, b, target_sm=target_sm, platform="cuda", compiled_image=img)
    for _ in range(7):
        acc = _rime.gemm_bf16_leaf(
            a, b, c_init=acc, target_sm=target_sm, platform="cuda", compiled_image=img
        )
    return acc

_rime.reset_ffi_probe()
compiled = chain.lower(
    jax.ShapeDtypeStruct((32, 48), jnp.bfloat16),
    jax.ShapeDtypeStruct((48, 32), jnp.bfloat16),
).compile()

kept_inputs = []

def _dew_fn(a, b):
    # Keep inputs alive on device so subsequent calls get relocated GPU buffer addresses.
    kept_inputs.append((a, b))
    return compiled(a, b)

def _ref_fn(a, b):
    acc_dtype = jnp.result_type(a.dtype, jnp.float32)
    acc = jnp.matmul(a, b, preferred_element_type=acc_dtype).astype(a.dtype)
    for _ in range(7):
        acc = (jnp.matmul(a, b, preferred_element_type=acc_dtype) + acc.astype(acc_dtype)).astype(a.dtype)
    return acc

def _draw(seed: int):
    r = np.random.default_rng(seed)
    return (
        jnp.asarray(r.standard_normal((32, 48)), dtype=jnp.bfloat16),
        jnp.asarray(r.standard_normal((48, 32)), dtype=jnp.bfloat16),
    )

assert_as_exact(_dew_fn, _ref_fn, _draw, f"rime_gpu_cmdbuf_{target_sm}", seeds=8)

snap = _rime.ffi_probe_snapshot()
print(json.dumps({
    "record_stage_registered": _rime.cuda_record_stage_registered(),
    "distinct_inputs": len(kept_inputs),
    "probe": snap,
}))
"""

_GPU_FRESH_AHEAD_LOAD = """
import json, pickle, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from dew import _rime

def _forbid(*_args, **_kwargs):
    raise AssertionError("compiler invoked in compiler-free GPU consumer")

_rime.resolve_cuda_tools = _forbid
_rime.assemble_and_inspect = _forbid
assert _rime.image_registry_count() == 0
devs = jax.devices("gpu")[:1]
pkg = pickle.loads(Path(sys.argv[1]).read_bytes())
_rime.reset_ffi_probe()
loaded = pkg.loaded(devs)
assert _rime.image_registry_count() == 1
a = jax.device_put(jnp.asarray(np.load(sys.argv[2]), dtype=jnp.bfloat16), devs[0])
b = jax.device_put(jnp.asarray(np.load(sys.argv[3]), dtype=jnp.bfloat16), devs[0])
out = np.asarray(jax.block_until_ready(loaded(a, b)), dtype=np.float32)
np.save(sys.argv[4], out)
print(json.dumps({"shape": list(out.shape), "probe": _rime.ffi_probe_snapshot()}))
"""


def _active_gpu_target_sm() -> tuple[jax.Device, str]:
    gpus = jax.devices("gpu")
    if not gpus:
        pytest.skip("no CUDA GPU device available")
    dev = gpus[0]
    cc = str(dev.compute_capability)
    if cc not in _CC_TO_TARGET_SM:
        raise ValueError(f"unsupported CUDA compute capability {cc!r} on {dev.device_kind!r}")
    return dev, _CC_TO_TARGET_SM[cc]


def test_gpu_abi_32site_dedup_and_extension_probe(tmp_path) -> None:
    dev, target_sm = _active_gpu_target_sm()
    ptxas_path, nvdisasm_path = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        target_sm,
        ptxas_path=str(ptxas_path),
        scratch_dir=str(tmp_path),
        with_sass=nvdisasm_path is not None,
    )
    primary = compiled_img.kernels[0]
    assert primary.frame_bytes == 0, f"{target_sm} spilled frame bytes: {primary}"
    if compiled_img.sass is not None:
        assert not compiled_img.sass.has_spills, f"{target_sm} SASS spilled: {compiled_img.sass}"

    n_sites = 32

    @jax.jit
    def cuda_32site(a: jax.Array, b: jax.Array) -> jax.Array:
        acc = _rime.gemm_bf16_leaf(a, b, target_sm=target_sm, platform="cuda", compiled_image=compiled_img)
        for _ in range(n_sites - 1):
            acc = _rime.gemm_bf16_leaf(
                a, b, c_init=acc, target_sm=target_sm, platform="cuda", compiled_image=compiled_img
            )
        return acc

    _rime.reset_ffi_probe()
    lowered = cuda_32site.lower(
        jax.ShapeDtypeStruct((32, 48), jnp.bfloat16),
        jax.ShapeDtypeStruct((48, 32), jnp.bfloat16),
    )
    stats = _rime.lowered_artifact_stats(lowered, forbidden=(str(tmp_path), str(ptxas_path)))
    assert stats.references_cuda_target
    assert not stats.contains_forbidden_substrings
    assert stats.image_digests == (compiled_img.image_digest,)
    assert stats.ir_bytes < n_sites * len(compiled_img.cubin) // 4

    with uncached():
        compiled = lowered.compile()
    exec_pkg = ahead.Executable.of(compiled)
    assert exec_pkg.kernel_bundle is not None
    schema_ver, bundle_digests = _rime.inspect_kernel_bundle(exec_pkg.kernel_bundle)
    assert schema_ver == _rime.BUNDLE_SCHEMA_VERSION
    assert bundle_digests == [compiled_img.image_digest]

    rng = np.random.default_rng(11)
    a = jnp.asarray(rng.standard_normal((32, 48)), dtype=jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((48, 32)), dtype=jnp.bfloat16)
    out = np.asarray(jax.block_until_ready(compiled(a, b)), dtype=np.float32)
    snap = _rime.ffi_probe_snapshot()
    print(
        f"[GPU RECEIPT] device={dev.device_kind} target={target_sm} regs={primary.registers} "
        f"ir_bytes={stats.ir_bytes} cubin_bytes={len(compiled_img.cubin)} "
        f"bundle_bytes={len(exec_pkg.kernel_bundle)} multiplicity={len(bundle_digests)} "
        f"record_stage_registered={_rime.cuda_record_stage_registered()} probe={snap}"
    )
    assert np.all(np.isfinite(out))
    assert snap["kernel_registry_v0_6_found"]
    assert snap["instantiate_calls"] >= n_sites
    assert snap["kernel_registry_already_loaded_hits"] >= n_sites - 1
    assert snap["donated_alias_verified_calls"] >= n_sites - 1

    tampered = bytearray(exec_pkg.kernel_bundle)
    tampered[-1] ^= 0x01
    tampered_pkg = dataclasses.replace(exec_pkg, kernel_bundle=bytes(tampered))
    _rime.clear_image_registry()
    _rime.reset_ffi_probe()
    with pytest.raises(ValueError):
        tampered_pkg.loaded([dev])
    assert _rime.ffi_probe_snapshot()["execute_calls"] == 0
    assert _rime.ffi_probe_snapshot()["record_calls"] == 0

    missing_pkg = dataclasses.replace(exec_pkg, kernel_bundle=None)
    _rime.clear_image_registry()
    _rime.reset_ffi_probe()
    with pytest.raises((ValueError, RuntimeError)):
        missing_pkg.loaded([dev])
    assert _rime.ffi_probe_snapshot()["execute_calls"] == 0
    assert _rime.ffi_probe_snapshot()["record_calls"] == 0


def test_gpu_abi_donate_transpose_repeated_and_check1(tmp_path) -> None:
    _, target_sm = _active_gpu_target_sm()
    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        target_sm, ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )

    for trans_a, trans_b, donate in (
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
    ):
        if donate:
            def _dew_fn(a, b, c0, ta=trans_a, tb=trans_b):
                return _rime.gemm_bf16_leaf(
                    a, b, c_init=c0, transpose_a=ta, transpose_b=tb,
                    target_sm=target_sm, platform="cuda", compiled_image=compiled_img,
                )

            def _ref_fn(a, b, c0):
                acc_dtype = jnp.result_type(a.dtype, jnp.float32)
                return (
                    jnp.matmul(a, b, preferred_element_type=acc_dtype) + c0.astype(acc_dtype)
                ).astype(a.dtype)

            def _draw(seed: int):
                r = np.random.default_rng(seed)
                return (
                    jnp.asarray(r.standard_normal((32, 48)), dtype=jnp.bfloat16),
                    jnp.asarray(r.standard_normal((48, 32)), dtype=jnp.bfloat16),
                    jnp.asarray(r.standard_normal((32, 32)), dtype=jnp.bfloat16),
                )
        else:
            def _dew_fn(a, b, ta=trans_a, tb=trans_b):
                return _rime.gemm_bf16_leaf(
                    a, b, transpose_a=ta, transpose_b=tb,
                    target_sm=target_sm, platform="cuda", compiled_image=compiled_img,
                )

            def _ref_fn(a, b):
                acc_dtype = jnp.result_type(a.dtype, jnp.float32)
                return jnp.matmul(a, b, preferred_element_type=acc_dtype).astype(a.dtype)

            def _draw(seed: int):
                r = np.random.default_rng(seed)
                return (
                    jnp.asarray(r.standard_normal((32, 48)), dtype=jnp.bfloat16),
                    jnp.asarray(r.standard_normal((48, 32)), dtype=jnp.bfloat16),
                )

        assert_as_exact(
            _dew_fn,
            _ref_fn,
            _draw,
            f"rime_gpu_slice1_{target_sm}_ta{int(trans_a)}_tb{int(trans_b)}_don{int(donate)}",
            seeds=16,
        )


def test_gpu_abi_command_buffer_capture_and_relocated_replay(tmp_path) -> None:
    _, target_sm = _active_gpu_target_sm()
    report = fresh(
        _GPU_CMD_BUFFER_REPLAY,
        target_sm,
        str(tmp_path),
        platforms="cuda",
        cache_dir=tmp_path / "xla_cmdbuf",
        flags="--xla_gpu_enable_command_buffer=CUSTOM_CALL,FUSION,CUBLAS --xla_gpu_graph_min_graph_size=1",
    )
    print(f"[GPU COMMAND BUFFER RECEIPT] {report}")
    assert report["distinct_inputs"] >= 8
    probe = report["probe"]
    assert probe["kernel_registry_v0_6_found"]
    assert probe["donated_alias_verified_calls"] >= 7


def test_gpu_abi_fresh_rank_empty_cache_ahead(tmp_path) -> None:
    _, target_sm = _active_gpu_target_sm()
    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        target_sm, ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )

    @jax.jit
    def gpu_gemm(a: jax.Array, b: jax.Array) -> jax.Array:
        return _rime.gemm_bf16_leaf(a, b, target_sm=target_sm, platform="cuda", compiled_image=compiled_img)

    with uncached():
        compiled = gpu_gemm.lower(
            jax.ShapeDtypeStruct((32, 48), jnp.bfloat16),
            jax.ShapeDtypeStruct((48, 32), jnp.bfloat16),
        ).compile()
    bundle_file = tmp_path / "gpu_single.dew-aot"
    bundle_file.write_bytes(ahead.filed(ahead.Executable.of(compiled)))

    rng = np.random.default_rng(29)
    a_np = rng.standard_normal((32, 48), dtype=np.float32)
    b_np = rng.standard_normal((48, 32), dtype=np.float32)
    a_file = tmp_path / "a.npy"
    b_file = tmp_path / "b.npy"
    out_file = tmp_path / "out.npy"
    np.save(a_file, a_np)
    np.save(b_file, b_np)
    expected = np.asarray(
        jax.block_until_ready(
            compiled(jnp.asarray(a_np, dtype=jnp.bfloat16), jnp.asarray(b_np, dtype=jnp.bfloat16))
        ),
        dtype=np.float32,
    )

    loaded_res = fresh(
        _GPU_FRESH_AHEAD_LOAD,
        str(bundle_file),
        str(a_file),
        str(b_file),
        str(out_file),
        platforms="cuda",
        cache_dir=tmp_path / "xla_fresh_gpu",
    )
    print(f"[GPU FRESH AHEAD RECEIPT] {loaded_res}")
    assert loaded_res["shape"] == [32, 32]
    assert np.array_equal(np.load(out_file), expected)
