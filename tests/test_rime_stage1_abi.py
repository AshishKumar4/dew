"""Stage 1 canonicalization, post-transform RegionArena IR, Slice #1 PTX/CUBIN zero-spill audit,
and content-addressed XLA FFI ABI proof tests."""

from __future__ import annotations

import dataclasses
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from process_support import fresh

from dew import _rime, _stated
from dew._cache import uncached
from dew.training import ahead
from tests.reference_error import assert_as_exact

_FRESH_RANK_REPLAY = """
import json, pickle, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from dew import _rime
assert _rime.image_registry_count() == 0
devs = jax.devices("cpu")[:2]
pkg = pickle.loads(Path(sys.argv[1]).read_bytes())
loaded = pkg.loaded(devs)
assert _rime.image_registry_count() == 1
sharding = NamedSharding(Mesh(np.array(devs), ("rank",)), P())
a = jax.device_put(jnp.asarray(np.load(sys.argv[2]), dtype=jnp.bfloat16), sharding)
b = jax.device_put(jnp.asarray(np.load(sys.argv[3]), dtype=jnp.bfloat16), sharding)
out = np.asarray(loaded(a, b), dtype=np.float32)
print(json.dumps({"sum": float(out.sum()), "max": float(out.max()), "shape": list(out.shape)}))
"""


def _build_python_cyclic_ladder(k: int, *, flip_arm_at: int | None = None) -> dict[str, object]:
    """Constructs `k` ordered diamonds with distinct arm labels closed into ONE cyclic SCC
    (`3k + 1` dict vertices, `4k + 1` edges, `2^k` root-return paths)."""
    spine: list[dict[str, object]] = [{"spine": i} for i in range(k + 1)]
    for i in range(k):
        left_tag, right_tag = ("R", "L") if flip_arm_at == i else ("L", "R")
        left = {"arm": f"{left_tag}:{i}", "next": spine[i + 1]}
        right = {"arm": f"{right_tag}:{i}", "next": spine[i + 1]}
        spine[i]["arms"] = [left, right]
    spine[k]["back"] = spine[0]
    return spine[0]


def test_canon_cyclic_ladder_deep_chain_and_value_sharing() -> None:
    prev_bytes = 0
    for k in (10, 50, 200):
        ladder = _build_python_cyclic_ladder(k)
        digest, stats = _stated.stated_with_stats(ladder, "cyclic ladder")
        assert digest.startswith(f"canon:v{_rime.CANON_VERSION}:")
        assert stats["cyclic_nodes"] > 0
        if prev_bytes > 0:
            assert stats["encoded_bytes"] < prev_bytes * 8, (prev_bytes, stats)
        prev_bytes = stats["encoded_bytes"]

    d_base = _stated.stated(_build_python_cyclic_ladder(64), "ladder base")
    d_flip = _stated.stated(_build_python_cyclic_ladder(64, flip_arm_at=37), "ladder flip")
    assert d_base != d_flip

    chain: list[object] = [0]
    for i in range(1, 3_000):
        chain = [i, chain]
    chain_digest, chain_stats = _stated.stated_with_stats(chain, "deep chain")
    assert chain_digest.startswith(f"canon:v{_rime.CANON_VERSION}:")
    assert chain_stats["cyclic_nodes"] == 0
    assert chain_stats["acyclic_nodes"] >= 3_000

    big: object = "leaf"
    for i in range(100):
        big = (i, big, big)
    big_digest, big_stats = _stated.stated_with_stats(big, "big diamond")
    assert big_digest.startswith(f"canon:v{_rime.CANON_VERSION}:")
    assert big_stats["nodes_visited"] < 1_000

    shared_small: object = "leaf"
    for i in range(6):
        shared_small = (i, shared_small, shared_small)

    def _expanded(depth: int) -> object:
        if depth == 0:
            return "leaf"
        return (depth - 1, _expanded(depth - 1), _expanded(depth - 1))

    assert _stated.stated(shared_small, "shared") == _stated.stated(_expanded(6), "expanded")
    assert _stated.stated({"a": 1, "b": 2}, "m1") != _stated.stated({"b": 2, "a": 1}, "m2")

    @dataclasses.dataclass(frozen=True)
    class _SampleRecord:
        alpha: int
        beta: str

    r1 = _SampleRecord(1, "x")
    with pytest.raises(_stated.Unestablished):
        _stated.stated(r1, "local record")

    sentinel = object()
    with pytest.raises(_stated.Unestablished):
        _stated.stated(sentinel, "opaque object")
    override_digest = _stated.stated(sentinel, "known sentinel", known={id(sentinel): ["known", 42]})
    assert override_digest.startswith(f"canon:v{_rime.CANON_VERSION}:")


def test_post_transform_region_arena_capture() -> None:
    scale_a = np.asarray(2.0, dtype=np.float32)
    scale_b = np.asarray(3.0, dtype=np.float32)

    def _make_fn(scale: np.ndarray):
        def _step(carry, x):
            y = carry + x * scale.astype(x.dtype)
            return y, y

        def _body(x):
            _, ys = jax.lax.scan(_step, jnp.zeros_like(x[0]), x)
            return ys

        return _body

    sample = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16)
    closed_a = jax.make_jaxpr(_make_fn(scale_a))(sample)
    closed_b = jax.make_jaxpr(_make_fn(scale_b))(sample)
    closed_a2 = jax.make_jaxpr(_make_fn(scale_a))(sample)

    _, _, key_a = _rime.capture_closed_jaxpr(closed_a, numerics_policy="default", unsized_mesh=True)
    _, _, key_a2 = _rime.capture_closed_jaxpr(closed_a2, numerics_policy="default", unsized_mesh=True)
    _, _, key_b = _rime.capture_closed_jaxpr(closed_b, numerics_policy="default", unsized_mesh=True)
    _, _, key_acc = _rime.capture_closed_jaxpr(closed_a, numerics_policy="accurate", unsized_mesh=True)

    assert key_a == key_a2
    assert key_a != key_b
    assert key_a != key_acc

    devices = jax.devices("cpu")
    m1 = Mesh(np.array(devices[:1]), ("data",), axis_types=(AxisType.Explicit,))
    s1 = NamedSharding(m1, P("data", None))
    aval_m1 = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16, sharding=s1)
    c_m1 = jax.make_jaxpr(lambda x: x + jnp.bfloat16(1.0))(aval_m1)
    _, _, k_unsized = _rime.capture_closed_jaxpr(c_m1, unsized_mesh=True)
    _, _, k_sized = _rime.capture_closed_jaxpr(c_m1, unsized_mesh=False)
    assert k_unsized != k_sized


def test_slice1_ptx_assembly_and_cubin_zero_spill_sm90a_sm100a_sm103a(tmp_path) -> None:
    ptxas_path, nvdisasm_path = _rime.resolve_cuda_tools()
    fp = _rime.probe_ptxas_binary(str(ptxas_path), ["--gpu-name", "sm_90a", "-O3"])
    ver = fp["version"]
    assert ver >= (12, 0, 0)

    targets = ["sm_90a", "sm_100a"]
    if ver >= (13, 0, 0):
        targets.append("sm_103a")

    digests: dict[str, str] = {}
    for target in targets:
        assembled = _rime.compile_gemm_bf16_leaf(
            target,
            ptxas_path=str(ptxas_path),
            scratch_dir=str(tmp_path),
            with_sass=nvdisasm_path is not None,
        )
        assert assembled.cubin[:4] == b"\x7fELF"
        assert len(assembled.kernels) == 1
        primary = assembled.kernels[0]
        assert primary.name == _rime.GEMM_BF16_LEAF_SYMBOL
        assert primary.registers > 0
        assert primary.frame_bytes == 0, f"{target} spilled frame bytes: {primary}"
        assert primary.max_threads == (16, 16, 1)
        assert assembled.notes == (), f"{target} emitted ptxas notes: {assembled.notes}"
        if assembled.sass is not None:
            assert not assembled.sass.has_spills, f"{target} SASS spilled: {assembled.sass}"
            assert assembled.sass.local_loads == 0 and assembled.sass.local_stores == 0
        print(
            f"[RECEIPT] target={target} cubin_bytes={len(assembled.cubin)} "
            f"regs={primary.registers} frame={primary.frame_bytes} "
            f"sass_spills={assembled.sass.has_spills if assembled.sass else 'n/a'} "
            f"digest={assembled.image_digest[:16]}"
        )
        digests[target] = assembled.image_digest

    assert len(set(digests.values())) == len(targets)

    sem = _rime.blake3_domain_bytes("sem", b"gemm")
    facts = _rime.blake3_domain_bytes("facts", b"sm_90a")
    sched_a = _rime.blake3_domain_bytes("sched", b"tile=16")
    sched_b = _rime.blake3_domain_bytes("sched", b"tile=32")
    opts = _rime.blake3_domain_bytes("opts", b"-O3")
    rk_a = _rime.derive_target_artifact_key(
        sem, "sm_90a", facts, sched_a, opts, 1, 1, 1, ver, fp["build_id"], fp["binary_blake3"], ["-O3"]
    )
    rk_b = _rime.derive_target_artifact_key(
        sem, "sm_90a", facts, sched_b, opts, 1, 1, 1, ver, fp["build_id"], fp["binary_blake3"], ["-O3"]
    )
    assert rk_a != rk_b


def test_abi_proof_multi_site_dedup_and_bundle_integrity(tmp_path) -> None:
    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )
    cubin_size = len(compiled_img.cubin)
    assert cubin_size > 1_000

    n_sites = 32

    @jax.jit
    def multi_site_gemm(a: jax.Array, b: jax.Array) -> jax.Array:
        acc = _rime.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img)
        for _ in range(n_sites - 1):
            acc = _rime.gemm_bf16_leaf(
                a, b, c_init=acc, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img
            )
        return acc

    shape_a = jax.ShapeDtypeStruct((32, 48), jnp.bfloat16)
    shape_b = jax.ShapeDtypeStruct((48, 32), jnp.bfloat16)
    lowered = multi_site_gemm.lower(shape_a, shape_b)
    stats = _rime.lowered_artifact_stats(lowered, forbidden=(str(tmp_path), str(ptxas_path)))
    assert not stats.contains_forbidden_substrings
    assert stats.ir_bytes < n_sites * cubin_size // 4
    assert stats.image_digests == (compiled_img.image_digest,)

    with uncached():
        compiled = lowered.compile()
    exec_pkg = ahead.Executable.of(compiled)
    assert exec_pkg.kernel_bundle is not None
    schema_ver, bundle_digests = _rime.inspect_kernel_bundle(exec_pkg.kernel_bundle)
    assert schema_ver == _rime.BUNDLE_SCHEMA_VERSION
    assert bundle_digests == [compiled_img.image_digest]
    print(
        f"[RECEIPT] cpu_32site ir_bytes={stats.ir_bytes} cubin_bytes={cubin_size} "
        f"bundle_bytes={len(exec_pkg.kernel_bundle)} multiplicity={len(bundle_digests)}"
    )

    tampered = bytearray(exec_pkg.kernel_bundle)
    tampered[-1] ^= 0x01
    with pytest.raises(ValueError):
        _rime.install_kernel_bundle(bytes(tampered))

    tampered_pkg = dataclasses.replace(exec_pkg, kernel_bundle=bytes(tampered))
    _rime.clear_image_registry()
    _rime.reset_ffi_probe()
    with pytest.raises(ValueError):
        tampered_pkg.loaded(jax.devices("cpu")[:1])
    assert _rime.ffi_probe_snapshot()["execute_calls"] == 0

    missing_pkg = dataclasses.replace(exec_pkg, kernel_bundle=None)
    _rime.clear_image_registry()
    _rime.reset_ffi_probe()
    with pytest.raises((ValueError, RuntimeError)):
        missing_pkg.loaded(jax.devices("cpu")[:1])
    assert _rime.ffi_probe_snapshot()["execute_calls"] == 0


def test_abi_proof_donate_transpose_repeated_and_fresh_rank_ahead(tmp_path) -> None:
    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )
    n_sites = 8

    @jax.jit
    def donated_chain(a: jax.Array, b: jax.Array) -> jax.Array:
        acc = _rime.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img)
        for _ in range(n_sites - 1):
            acc = _rime.gemm_bf16_leaf(
                a, b, c_init=acc, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img
            )
        return acc

    with uncached():
        compiled = donated_chain.lower(
            jax.ShapeDtypeStruct((32, 48), jnp.bfloat16),
            jax.ShapeDtypeStruct((48, 32), jnp.bfloat16),
        ).compile()
    wire = ahead.filed(ahead.Executable.of(compiled))
    reloaded_pkg: ahead.Executable = pickle.loads(wire)
    _rime.clear_image_registry()
    assert _rime.image_registry_count() == 0
    _rime.reset_ffi_probe()

    fresh_compiled = reloaded_pkg.loaded(jax.devices("cpu")[:1])
    assert _rime.image_registry_count() == 1

    rng = np.random.default_rng(7)
    a_np = rng.standard_normal((32, 48), dtype=np.float32).astype(jnp.bfloat16)
    b_np = rng.standard_normal((48, 32), dtype=np.float32).astype(jnp.bfloat16)
    out1 = fresh_compiled(a_np, b_np)
    out2 = fresh_compiled(a_np, b_np)
    snap = _rime.ffi_probe_snapshot()
    print(f"[RECEIPT] cpu_abi_probe={snap}")
    assert snap["donated_alias_verified_calls"] >= 2 * (n_sites - 1)
    assert np.array_equal(np.asarray(out1), np.asarray(out2))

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
                    target_sm="sm_90a", platform="cpu", compiled_image=compiled_img,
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
                    target_sm="sm_90a", platform="cpu", compiled_image=compiled_img,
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
            f"rime_slice1_gemm_ta{int(trans_a)}_tb{int(trans_b)}_don{int(donate)}",
            seeds=16,
        )


def test_cold_deviceless_cuda_aot_lowering_and_two_rank_replay(tmp_path) -> None:
    """Proves cold deviceless CUDA AOT lowering for sm_90a emits tiny HLO with zero CUBIN
    bytes/paths and bundle multiplicity == 1, plus fresh two-rank CPU replay."""
    ptxas_path, _ = _rime.resolve_cuda_tools()
    compiled_img = _rime.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )

    from dew.nn.kernels.generation import compile_only_gpus

    deviceless_gpus = compile_only_gpus("sm90", 1)
    gpu_mesh = Mesh(np.array(deviceless_gpus), ("x",))
    gpu_sharding = NamedSharding(gpu_mesh, P())
    a_spec = jax.ShapeDtypeStruct((32, 48), jnp.bfloat16, sharding=gpu_sharding)
    b_spec = jax.ShapeDtypeStruct((48, 32), jnp.bfloat16, sharding=gpu_sharding)

    @jax.jit
    def cuda_multi_site(a: jax.Array, b: jax.Array) -> jax.Array:
        acc = _rime.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cuda", compiled_image=compiled_img)
        for _ in range(15):
            acc = _rime.gemm_bf16_leaf(
                a, b, c_init=acc, target_sm="sm_90a", platform="cuda", compiled_image=compiled_img
            )
        return acc

    lowered_cuda = cuda_multi_site.lower(a_spec, b_spec)
    stats = _rime.lowered_artifact_stats(lowered_cuda, forbidden=(str(tmp_path), str(ptxas_path)))
    assert stats.references_cuda_target
    assert not stats.contains_forbidden_substrings
    assert stats.image_digests == (compiled_img.image_digest,)
    assert stats.ir_bytes < 16 * len(compiled_img.cubin) // 4
    print(
        f"[RECEIPT] cuda_deviceless_16site ir_bytes={stats.ir_bytes} "
        f"cubin_bytes={len(compiled_img.cubin)} unique_digests={len(stats.image_digests)}"
    )

    # Real two-rank fresh-process empty-cache replay: serialize one atomic 2-device ahead.Executable
    # bundle to disk and load/execute it in two separate fresh Python processes with empty XLA caches
    # and zero PTX compiler invocation (compiler-free consumer proof).
    cpu_devices = jax.devices("cpu")[:2]
    cpu_mesh = Mesh(np.array(cpu_devices), ("rank",))
    cpu_sharding = NamedSharding(cpu_mesh, P())

    @jax.jit
    def two_rank_gemm(a: jax.Array, b: jax.Array) -> jax.Array:
        return _rime.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img)

    with uncached():
        compiled_cpu = two_rank_gemm.lower(
            jax.ShapeDtypeStruct((32, 48), jnp.bfloat16, sharding=cpu_sharding),
            jax.ShapeDtypeStruct((48, 32), jnp.bfloat16, sharding=cpu_sharding),
        ).compile()
    bundle_file = tmp_path / "two_rank.dew-aot"
    bundle_file.write_bytes(ahead.filed(ahead.Executable.of(compiled_cpu)))

    rng = np.random.default_rng(19)
    a_file = tmp_path / "a.npy"
    b_file = tmp_path / "b.npy"
    np.save(a_file, rng.standard_normal((32, 48), dtype=np.float32))
    np.save(b_file, rng.standard_normal((48, 32), dtype=np.float32))

    rank0 = fresh(
        _FRESH_RANK_REPLAY, str(bundle_file), str(a_file), str(b_file),
        platforms="cpu", cache_dir=tmp_path / "xla_r0",
        flags="--xla_force_host_platform_device_count=2",
    )
    rank1 = fresh(
        _FRESH_RANK_REPLAY, str(bundle_file), str(a_file), str(b_file),
        platforms="cpu", cache_dir=tmp_path / "xla_r1",
        flags="--xla_force_host_platform_device_count=2",
    )
    assert rank0 == rank1 and rank0["shape"] == [32, 32]
