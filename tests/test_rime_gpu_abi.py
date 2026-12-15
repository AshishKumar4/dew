"""Real CUDA GPU base ABI proof for Rime (`_rime` / `rime-ffi` / `rime-ptx`).

Scope note: Vertical Slice #1 (`rime_gemm_bf16_leaf`) uses scalar global loads + dynamic SMEM tiling
+ FP32 FMA (`cluster = (0, 0, 0)`, 32-byte by-value `HostValue` metadata, no `CUtensorMap`).
Running this suite on `sm_89` (L4) qualifies the base Rime XLA FFI launch/dedup/bundle/record ABI;
Hopper/Blackwell TMA `CUtensorMap` + cluster launch qualification remains open until Stage 4 runs
on `sm_90a`/`sm_100a`/`sm_103a` hardware.

Proves all four base wire-format gates on physical NVIDIA CUDA hardware:
1. Extension probe (`XLA_FFI_Extension_KernelRegistry` v0.6 + `XLA_FFI_Extension_Record` v0.7),
   32-site content-addressed CUBIN deduplication (bundle multiplicity == 1, tiny HLO, zero host
   paths, zero `compiled.as_text()` dependency), and pre-launch failure on tampered/missing bundles.
2. Rectangular `M != K != N` (`48x64 @ 64x32`) nonsymmetric Check-1 (`assert_as_exact`) exactness
   across all 4 `(transpose_a, transpose_b)` layout pairs and donated in-place aliasing.
3. Genuine CUDA Command Buffer / CUDA Graph capture (`RECORD` Create + Update on relocated freshly
   allocated input/output GPU buffers — fails loudly if `RECORD` is not actually invoked).
4. Fresh-process compiler-free `ahead.Executable` AND raw `jax.export` GPU loads with empty XLA
   caches and empty `ImageRegistry`.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from process_support import fresh

from dew import _rime
from dew._cache import uncached
from dew.training import ahead
from tests.reference_error import assert_as_exact

pytestmark = pytest.mark.gpu(reason="proves Rime CUDA XLA FFI base ABI directly on NVIDIA GPU hardware")

_M, _K, _N = 48, 64, 32

_CC_TO_TARGET_SM: dict[str, str] = {
    "8.0": "sm_80",
    "8.6": "sm_86",
    "8.9": "sm_89",
    "9.0": "sm_90a",
    "10.0": "sm_100a",
    "10.3": "sm_103a",
    "12.0": "sm_120a",
}

_GPU_DIRECT_BASELINE = """
import json, sys
import jax, jax.numpy as jnp, numpy as np
from dew import _rime

target_sm = sys.argv[1]
scratch = sys.argv[2]
inputs_a = np.load(sys.argv[3])
inputs_b = np.load(sys.argv[4])
out_path = sys.argv[5]
M, K, N = 48, 64, 32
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
    jax.ShapeDtypeStruct((M, K), jnp.bfloat16),
    jax.ShapeDtypeStruct((K, N), jnp.bfloat16),
).compile()

outputs = []
for idx in range(inputs_a.shape[0]):
    a = jnp.asarray(inputs_a[idx], dtype=jnp.bfloat16)
    b = jnp.asarray(inputs_b[idx], dtype=jnp.bfloat16)
    outputs.append(np.asarray(jax.block_until_ready(compiled(a, b)), dtype=np.float32))
np.save(out_path, np.stack(outputs, axis=0))
print(json.dumps({"probe": _rime.ffi_probe_snapshot()}))
"""

_GPU_CMD_BUFFER_REPLAY = """
import json, sys
import jax, jax.numpy as jnp, numpy as np
from dew import _rime

target_sm = sys.argv[1]
scratch = sys.argv[2]
inputs_a = np.load(sys.argv[3])
inputs_b = np.load(sys.argv[4])
expected = np.load(sys.argv[5])
M, K, N = 48, 64, 32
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
    jax.ShapeDtypeStruct((M, K), jnp.bfloat16),
    jax.ShapeDtypeStruct((K, N), jnp.bfloat16),
).compile()

kept_inputs = []
kept_outputs = []
for idx in range(inputs_a.shape[0]):
    # Retain all previous input and output GPU buffers so every replay relocates device pointers.
    a = jax.block_until_ready(jnp.asarray(inputs_a[idx], dtype=jnp.bfloat16))
    b = jax.block_until_ready(jnp.asarray(inputs_b[idx], dtype=jnp.bfloat16))
    kept_inputs.append((a, b))
    out = jax.block_until_ready(compiled(a, b))
    kept_outputs.append(out)
    got = np.asarray(out, dtype=np.float32)
    assert np.array_equal(got, expected[idx]), f"relocated command-buffer replay {idx} diverged"

snap = _rime.ffi_probe_snapshot()
print(json.dumps({
    "record_stage_registered": _rime.cuda_record_stage_registered(),
    "distinct_inputs": len(kept_inputs),
    "distinct_outputs": len(kept_outputs),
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

_GPU_PERSISTENT_CACHE_PRODUCER = """
import json, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from dew import _rime

jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

target_sm = sys.argv[1]
out_npy = Path(sys.argv[2])
a_npy = Path(sys.argv[3])
b_npy = Path(sys.argv[4])
scratch = sys.argv[5]

@jax.jit
def fn(a, b):
    return _rime.gemm_bf16_leaf(a, b, target_sm=target_sm, platform="cuda", scratch_dir=scratch)

a = jnp.asarray(np.load(a_npy), dtype=jnp.bfloat16)
b = jnp.asarray(np.load(b_npy), dtype=jnp.bfloat16)
res = np.asarray(jax.block_until_ready(fn(a, b)), dtype=np.float32)
np.save(out_npy, res)
entry = _rime.lookup_schedule_ref_verified(_rime.gemm_bf16_leaf_schedule_key(target_sm))
assert entry is not None
print(json.dumps({"digest": entry["image_digest"], "shape": list(res.shape)}))
"""

_GPU_PERSISTENT_CACHE_CONSUMER = """
import importlib.metadata, importlib.util, json, os, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from dew import _rime

jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

# Truly compiler-free GPU host simulation: hide ALL assembler distributions and specs.
os.environ.pop("DEW_PTXAS", None)
_orig_version = importlib.metadata.version
_orig_find_spec = importlib.util.find_spec

def _runtime_only_version(name):
    if name in {"nvidia-cuda-nvcc", "nvidia-cuda-nvcc-cu12"}:
        raise importlib.metadata.PackageNotFoundError(name)
    return _orig_version(name)

def _runtime_only_find_spec(name, *args, **kwargs):
    if name in {"nvidia.cu13", "nvidia.cuda_nvcc"}:
        return None
    return _orig_find_spec(name, *args, **kwargs)

importlib.metadata.version = _runtime_only_version
importlib.util.find_spec = _runtime_only_find_spec
assert _rime.image_registry_count() == 0

target_sm = sys.argv[1]

# Prepare inputs BEFORE registering cache-hit listener so unrelated bfloat16 conversion compiles
# cannot satisfy `>= 1`; bracket ONLY `fn.lower(a, b).compile()`.
a = jax.block_until_ready(jnp.asarray(np.load(sys.argv[2]), dtype=jnp.bfloat16))
b = jax.block_until_ready(jnp.asarray(np.load(sys.argv[3]), dtype=jnp.bfloat16))

@jax.jit
def fn(x, y):
    return _rime.gemm_bf16_leaf(x, y, target_sm=target_sm, platform="cuda")

hits = [0]
def _on_event(name):
    if name == "/jax/compilation_cache/cache_hits":
        hits[0] += 1

jax.monitoring.register_event_listener(_on_event)
compiled = fn.lower(a, b).compile()
compile_hits = hits[0]

res = np.asarray(jax.block_until_ready(compiled(a, b)), dtype=np.float32)
np.save(sys.argv[4], res)
entry = _rime.lookup_schedule_ref_verified(_rime.gemm_bf16_leaf_schedule_key(target_sm))
assert entry is not None
print(json.dumps({
    "cache_hits": compile_hits,
    "digest": entry["image_digest"],
    "registry": _rime.image_registry_count(),
    "shape": list(res.shape),
}))
"""

_GPU_RAW_EXPORT_LOAD = """
import json, sys
from pathlib import Path
import jax, jax.export, jax.numpy as jnp, numpy as np
from dew import _rime

def _forbid(*_args, **_kwargs):
    raise AssertionError("compiler invoked in compiler-free raw GPU export consumer")

_rime.resolve_cuda_tools = _forbid
_rime.assemble_and_inspect = _forbid
assert _rime.image_registry_count() == 0
devs = jax.devices("gpu")[:1]
exported_bytes = Path(sys.argv[1]).read_bytes()
bundle_bytes = Path(sys.argv[2]).read_bytes()
_rime.registered()
assert _rime.install_kernel_bundle(bundle_bytes) == 1
exported = jax.export.deserialize(exported_bytes)
a = jax.device_put(jnp.asarray(np.load(sys.argv[3]), dtype=jnp.bfloat16), devs[0])
b = jax.device_put(jnp.asarray(np.load(sys.argv[4]), dtype=jnp.bfloat16), devs[0])
out = np.asarray(jax.block_until_ready(jax.jit(exported.call)(a, b)), dtype=np.float32)
np.save(sys.argv[5], out)
print(json.dumps({"shape": list(out.shape), "probe": _rime.ffi_probe_snapshot()}))
"""


def _active_gpu_target_sm():
    gpus = jax.devices("gpu")
    if not gpus:
        pytest.skip("no CUDA GPU device available")
    dev = gpus[0]
    cc = str(dev.compute_capability)
    if cc not in _CC_TO_TARGET_SM:
        raise ValueError(f"unsupported CUDA compute capability {cc!r} on {dev.device_kind!r}")
    return dev, _CC_TO_TARGET_SM[cc]


def test_gpu_abi_32site_dedup_and_extension_probe(tmp_path, monkeypatch) -> None:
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
        jax.ShapeDtypeStruct((_M, _K), jnp.bfloat16),
        jax.ShapeDtypeStruct((_K, _N), jnp.bfloat16),
    )
    stats = _rime.lowered_artifact_stats(lowered, forbidden=(str(tmp_path), str(ptxas_path)))
    assert stats.references_cuda_target
    assert not stats.contains_forbidden_substrings
    assert stats.image_digests == (compiled_img.image_digest,)
    assert stats.ir_bytes < n_sites * len(compiled_img.cubin) // 4

    with uncached():
        compiled = lowered.compile()
    # Prove GPU bundling never depends on compiled.as_text().
    monkeypatch.setattr(compiled, "as_text", lambda *_a, **_kw: None)
    exec_pkg = ahead.Executable.of(compiled)
    assert exec_pkg.kernel_bundle is not None
    schema_ver, bundle_digests = _rime.inspect_kernel_bundle(exec_pkg.kernel_bundle)
    assert schema_ver == _rime.BUNDLE_SCHEMA_VERSION
    assert bundle_digests == [compiled_img.image_digest]

    rng = np.random.default_rng(11)
    a = jnp.asarray(rng.standard_normal((_M, _K)), dtype=jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((_K, _N)), dtype=jnp.bfloat16)
    out = np.asarray(jax.block_until_ready(compiled(a, b)), dtype=np.float32)
    snap = _rime.ffi_probe_snapshot()
    print(
        f"[GPU RECEIPT] device={dev.device_kind} target={target_sm} regs={primary.registers} "
        f"ir_bytes={stats.ir_bytes} cubin_bytes={len(compiled_img.cubin)} "
        f"bundle_bytes={len(exec_pkg.kernel_bundle)} multiplicity={len(bundle_digests)} "
        f"record_stage_registered={_rime.cuda_record_stage_registered()} probe={snap}"
    )
    assert out.shape == (_M, _N) and np.all(np.isfinite(out))
    assert snap["kernel_registry_v0_6_found"]
    assert snap["instantiate_calls"] >= n_sites
    assert snap["kernel_registry_already_loaded_hits"] >= n_sites - 1
    assert snap["donated_alias_verified_calls"] >= n_sites - 1

    tampered = bytearray(exec_pkg.kernel_bundle)
    tampered[-1] ^= 0x01
    tampered_pkg = dataclasses.replace(exec_pkg, kernel_bundle=bytes(tampered))
    missing_pkg = dataclasses.replace(exec_pkg, kernel_bundle=None)
    # Disable persistent disk image cache alongside in-memory registry to prove true empty-cache refusal.
    prev_cache = _rime.persistent_cache_dir()
    try:
        _rime.set_persistent_cache_dir(None)
        _rime.clear_image_registry()
        _rime.reset_ffi_probe()
        with pytest.raises(ValueError):
            tampered_pkg.loaded([dev])
        assert _rime.ffi_probe_snapshot()["execute_calls"] == 0
        assert _rime.ffi_probe_snapshot()["record_calls"] == 0

        _rime.clear_image_registry()
        _rime.reset_ffi_probe()
        with pytest.raises((ValueError, RuntimeError)):
            loaded_missing = missing_pkg.loaded([dev])
            jax.block_until_ready(loaded_missing(a, b))
        assert _rime.ffi_probe_snapshot()["execute_calls"] == 0
        assert _rime.ffi_probe_snapshot()["record_calls"] == 0
    finally:
        _rime.set_persistent_cache_dir(prev_cache)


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
        (True, True, True),
    ):
        if donate:
            def _dew_don(a, b, c0, ta=trans_a, tb=trans_b):
                return _rime.gemm_bf16_leaf(
                    a, b, c_init=c0, transpose_a=ta, transpose_b=tb,
                    target_sm=target_sm, platform="cuda", compiled_image=compiled_img,
                )

            def _ref_don(a, b, c0):
                acc_dtype = jnp.result_type(a.dtype, jnp.float32)
                return (
                    jnp.matmul(a, b, preferred_element_type=acc_dtype) + c0.astype(acc_dtype)
                ).astype(a.dtype)

            def _draw_don(seed: int):
                r = np.random.default_rng(seed)
                ramp_a = np.linspace(-0.4, 0.6, _M * _K, dtype=np.float32).reshape(_M, _K)
                ramp_b = np.linspace(0.5, -0.3, _K * _N, dtype=np.float32).reshape(_K, _N)
                ramp_c = np.linspace(-0.2, 0.3, _M * _N, dtype=np.float32).reshape(_M, _N)
                return (
                    jnp.asarray(r.standard_normal((_M, _K)) + ramp_a, dtype=jnp.bfloat16),
                    jnp.asarray(r.standard_normal((_K, _N)) + ramp_b, dtype=jnp.bfloat16),
                    jnp.asarray(r.standard_normal((_M, _N)) + ramp_c, dtype=jnp.bfloat16),
                )

            dew_fn, ref_fn, draw_fn = _dew_don, _ref_don, _draw_don
        else:
            def _dew_plain(a, b, ta=trans_a, tb=trans_b):
                return _rime.gemm_bf16_leaf(
                    a, b, transpose_a=ta, transpose_b=tb,
                    target_sm=target_sm, platform="cuda", compiled_image=compiled_img,
                )

            def _ref_plain(a, b):
                acc_dtype = jnp.result_type(a.dtype, jnp.float32)
                return jnp.matmul(a, b, preferred_element_type=acc_dtype).astype(a.dtype)

            def _draw_plain(seed: int):
                r = np.random.default_rng(seed)
                ramp_a = np.linspace(-0.4, 0.6, _M * _K, dtype=np.float32).reshape(_M, _K)
                ramp_b = np.linspace(0.5, -0.3, _K * _N, dtype=np.float32).reshape(_K, _N)
                return (
                    jnp.asarray(r.standard_normal((_M, _K)) + ramp_a, dtype=jnp.bfloat16),
                    jnp.asarray(r.standard_normal((_K, _N)) + ramp_b, dtype=jnp.bfloat16),
                )

            dew_fn, ref_fn, draw_fn = _dew_plain, _ref_plain, _draw_plain

        assert_as_exact(
            dew_fn,
            ref_fn,
            draw_fn,
            f"rime_gpu_slice1_{target_sm}_ta{int(trans_a)}_tb{int(trans_b)}_don{int(donate)}",
            seeds=16,
        )


def test_gpu_abi_command_buffer_capture_and_relocated_replay(tmp_path) -> None:
    _, target_sm = _active_gpu_target_sm()
    ramp_a = np.linspace(-0.4, 0.6, _M * _K, dtype=np.float32).reshape(_M, _K)
    ramp_b = np.linspace(0.5, -0.3, _K * _N, dtype=np.float32).reshape(_K, _N)
    inputs_a = []
    inputs_b = []
    for seed in range(8):
        r = np.random.default_rng(seed)
        inputs_a.append((r.standard_normal((_M, _K)) + ramp_a).astype(np.float32))
        inputs_b.append((r.standard_normal((_K, _N)) + ramp_b).astype(np.float32))

    a_file = tmp_path / "cmdbuf_a.npy"
    b_file = tmp_path / "cmdbuf_b.npy"
    exp_file = tmp_path / "cmdbuf_expected.npy"
    np.save(a_file, np.stack(inputs_a, axis=0))
    np.save(b_file, np.stack(inputs_b, axis=0))

    # Explicitly disable command buffers for the direct EXECUTE baseline and verify zero RECORD calls.
    baseline = fresh(
        _GPU_DIRECT_BASELINE,
        target_sm,
        str(tmp_path),
        str(a_file),
        str(b_file),
        str(exp_file),
        platforms="cuda",
        cache_dir=tmp_path / "xla_direct",
        flags="--xla_gpu_enable_command_buffer=",
    )
    print(f"[GPU DIRECT BASELINE RECEIPT] {baseline}")
    assert baseline["probe"]["record_calls"] == 0, baseline
    assert baseline["probe"]["execute_calls"] >= 64, baseline

    report = fresh(
        _GPU_CMD_BUFFER_REPLAY,
        target_sm,
        str(tmp_path),
        str(a_file),
        str(b_file),
        str(exp_file),
        platforms="cuda",
        cache_dir=tmp_path / "xla_cmdbuf",
        flags="--xla_gpu_enable_command_buffer=CUSTOM_CALL,FUSION,CUBLAS --xla_gpu_graph_min_graph_size=1",
    )
    print(f"[GPU COMMAND BUFFER RECEIPT] {report}")
    assert report["record_stage_registered"] is True
    assert report["distinct_inputs"] == 8
    assert report["distinct_outputs"] == 8
    probe = report["probe"]
    assert probe["kernel_registry_v0_6_found"] is True
    assert probe["record_v0_7_found"] is True
    assert probe["record_create_calls"] >= 8, probe
    assert probe["record_update_calls"] >= 8, probe
    assert probe["donated_alias_verified_calls"] >= 7, probe


def test_gpu_abi_fresh_rank_empty_cache_ahead_and_raw_export(tmp_path) -> None:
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
            jax.ShapeDtypeStruct((_M, _K), jnp.bfloat16),
            jax.ShapeDtypeStruct((_K, _N), jnp.bfloat16),
        ).compile()
    bundle_file = tmp_path / "gpu_single.dew-aot"
    bundle_file.write_bytes(ahead.filed(ahead.Executable.of(compiled)))

    rng = np.random.default_rng(29)
    a_np = rng.standard_normal((_M, _K), dtype=np.float32) + np.linspace(-0.4, 0.5, _M * _K).reshape(_M, _K)
    b_np = rng.standard_normal((_K, _N), dtype=np.float32) + np.linspace(0.3, -0.6, _K * _N).reshape(_K, _N)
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
    assert loaded_res["shape"] == [_M, _N]
    assert np.array_equal(np.load(out_file), expected)

    # Automatic ordinary-jit GPU persistent-cache transport (zero compiled_image arg, zero ref JSON).
    gpu_pcache = tmp_path / "xla_gpu_pcache"
    p_out = tmp_path / "gpu_pcache_prod.npy"
    c_out = tmp_path / "gpu_pcache_hit.npy"
    p_res = fresh(
        _GPU_PERSISTENT_CACHE_PRODUCER,
        target_sm,
        str(p_out),
        str(a_file),
        str(b_file),
        str(tmp_path),
        platforms="cuda",
        cache_dir=gpu_pcache,
    )
    c_res = fresh(
        _GPU_PERSISTENT_CACHE_CONSUMER,
        target_sm,
        str(a_file),
        str(b_file),
        str(c_out),
        platforms="cuda",
        cache_dir=gpu_pcache,
    )
    print(f"[GPU PERSISTENT CACHE HIT RECEIPT] {c_res}")
    assert c_res["cache_hits"] >= 1, f"expected confirmed GPU JAX persistent-cache HIT, got {c_res}"
    assert c_res["digest"] == p_res["digest"] and c_res["registry"] == 1
    assert np.array_equal(np.load(c_out), expected)

    # Explicit sidecar raw jax.export.export(...).serialize() + atomic KernelBundle interop on GPU.
    exported = jax.export.export(
        gpu_gemm,
        disabled_checks=(jax.export.DisabledSafetyCheck.custom_call(_rime.CUDA_TARGET_NAME),),
    )(
        jax.ShapeDtypeStruct((_M, _K), jnp.bfloat16),
        jax.ShapeDtypeStruct((_K, _N), jnp.bfloat16),
    )
    exported_bytes = exported.serialize()
    export_bundle = _rime.bundle_for_exported(exported_bytes)
    assert export_bundle is not None
    exp_file = tmp_path / "gpu_raw.jaxexport"
    exp_bundle_file = tmp_path / "gpu_raw.rimekb"
    exp_out_file = tmp_path / "gpu_raw_out.npy"
    exp_file.write_bytes(exported_bytes)
    exp_bundle_file.write_bytes(export_bundle)

    raw_res = fresh(
        _GPU_RAW_EXPORT_LOAD,
        str(exp_file),
        str(exp_bundle_file),
        str(a_file),
        str(b_file),
        str(exp_out_file),
        platforms="cuda",
        cache_dir=tmp_path / "xla_fresh_gpu_export",
    )
    print(f"[GPU RAW EXPORT RECEIPT] {raw_res}")
    assert raw_res["shape"] == [_M, _N]
    assert np.array_equal(np.load(exp_out_file), expected)
