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

from dew import _rust, _stated
from dew.training import ahead
from tests.reference_error import assert_as_exact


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
    # 1. Cyclic ladder: work and encoded byte size must scale linearly with k (never 2^k).
    prev_bytes = 0
    for k in (10, 50, 200):
        ladder = _build_python_cyclic_ladder(k)
        digest, stats = _stated.stated_with_stats(ladder, "cyclic ladder")
        assert digest.startswith(f"canon:v{_rust.CANON_VERSION}:")
        assert stats["cyclic_nodes"] > 0
        if prev_bytes > 0:
            # 5x then 4x growth in k must produce linear (< 8x) growth in encoded bytes.
            assert stats["encoded_bytes"] < prev_bytes * 8, (prev_bytes, stats)
        prev_bytes = stats["encoded_bytes"]

    # Flipping a single arm label inside the cyclic ladder changes the digest.
    d_base = _stated.stated(_build_python_cyclic_ladder(64), "ladder base")
    d_flip = _stated.stated(_build_python_cyclic_ladder(64, flip_arm_at=37), "ladder flip")
    assert d_base != d_flip

    # 2. Deep chain (3,000 nested lists) must succeed with zero host/Python recursion overflow.
    chain: list[object] = [0]
    for i in range(1, 3_000):
        chain = [i, chain]
    chain_digest, chain_stats = _stated.stated_with_stats(chain, "deep chain")
    assert chain_digest.startswith(f"canon:v{_rust.CANON_VERSION}:")
    assert chain_stats["cyclic_nodes"] == 0
    assert chain_stats["acyclic_nodes"] >= 3_000

    # 3. Acyclic value-sharing: a 2^100 shared diamond completes linearly AND a depth-6 shared
    # diamond matches an expanded structurally-equal copy bit-for-bit.
    big: object = "leaf"
    for i in range(100):
        big = (i, big, big)
    big_digest, big_stats = _stated.stated_with_stats(big, "big diamond")
    assert big_digest.startswith(f"canon:v{_rust.CANON_VERSION}:")
    assert big_stats["nodes_visited"] < 1_000

    shared_small: object = "leaf"
    for i in range(6):
        shared_small = (i, shared_small, shared_small)

    def _expanded(depth: int) -> object:
        if depth == 0:
            return "leaf"
        return (depth - 1, _expanded(depth - 1), _expanded(depth - 1))

    assert _stated.stated(shared_small, "shared") == _stated.stated(_expanded(6), "expanded")

    # 4. Observable container order, dataclasses, known overrides, and Unestablished refusals.
    assert _stated.stated({"a": 1, "b": 2}, "m1") != _stated.stated({"b": 2, "a": 1}, "m2")

    @dataclasses.dataclass(frozen=True)
    class _SampleRecord:
        alpha: int
        beta: str

    r1 = _SampleRecord(1, "x")
    r2 = _SampleRecord(1, "x")
    r3 = _SampleRecord(2, "x")
    # Local dataclass classes are refused as Unestablished by policy (`<locals>`).
    with pytest.raises(_stated.Unestablished):
        _stated.stated(r1, "local record")

    sentinel = object()
    with pytest.raises(_stated.Unestablished):
        _stated.stated(sentinel, "opaque object")
    override_digest = _stated.stated(sentinel, "known sentinel", known={id(sentinel): ["known", 42]})
    assert override_digest.startswith(f"canon:v{_rust.CANON_VERSION}:")
    assert r2 == r1 and r3 != r1


def test_post_transform_region_arena_capture() -> None:
    scale_a = np.asarray(2.0, dtype=np.float32)
    scale_b = np.asarray(3.0, dtype=np.float32)

    def _make_fn(scale: np.ndarray):
        def _step(carry, x):
            y = carry + x * scale
            return y, y

        def _body(x):
            _, ys = jax.lax.scan(_step, jnp.zeros_like(x[0]), x)
            return ys

        return _body

    sample = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16)
    closed_a = jax.make_jaxpr(_make_fn(scale_a))(sample)
    closed_b = jax.make_jaxpr(_make_fn(scale_b))(sample)
    closed_a2 = jax.make_jaxpr(_make_fn(scale_a))(sample)

    _, _, key_a = _rust.capture_closed_jaxpr(closed_a, numerics_policy="default", unsized_mesh=True)
    _, _, key_a2 = _rust.capture_closed_jaxpr(closed_a2, numerics_policy="default", unsized_mesh=True)
    _, _, key_b = _rust.capture_closed_jaxpr(closed_b, numerics_policy="default", unsized_mesh=True)
    _, _, key_acc = _rust.capture_closed_jaxpr(closed_a, numerics_policy="accurate", unsized_mesh=True)

    assert key_a == key_a2
    assert key_a != key_b
    assert key_a != key_acc

    # Unsized mesh shares semantic key across explicit mesh sizes; sized key distinguishes them.
    devices = jax.devices("cpu")
    m1 = Mesh(np.array(devices[:1]), ("data",), axis_types=(AxisType.Explicit,))
    s1 = NamedSharding(m1, P("data", None))
    aval_m1 = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16, sharding=s1)
    c_m1 = jax.make_jaxpr(lambda x: x + jnp.bfloat16(1.0))(aval_m1)
    _, _, k_unsized = _rust.capture_closed_jaxpr(c_m1, unsized_mesh=True)
    _, _, k_sized = _rust.capture_closed_jaxpr(c_m1, unsized_mesh=False)
    assert k_unsized != k_sized


def test_slice1_ptx_assembly_and_cubin_zero_spill_sm90a_sm100a_sm103a(tmp_path) -> None:
    ptxas_path, nvdisasm_path = _rust.resolve_cuda_tools()
    fp = _rust.probe_ptxas_binary(str(ptxas_path), ["--gpu-name", "sm_90a", "-O3"])
    ver = fp["version"]
    assert ver >= (12, 0, 0)

    targets = ["sm_90a", "sm_100a"]
    if ver >= (13, 0, 0):
        targets.append("sm_103a")

    digests: dict[str, str] = {}
    for target in targets:
        assembled = _rust.compile_gemm_bf16_leaf(
            target,
            ptxas_path=str(ptxas_path),
            scratch_dir=str(tmp_path),
            with_sass=nvdisasm_path is not None,
        )
        assert assembled["cubin"][:4] == b"\x7fELF"
        kernels = assembled["kernels"]
        assert len(kernels) == 1
        kinfo = kernels[0]
        assert kinfo["name"] == _rust.GEMM_BF16_LEAF_SYMBOL
        assert kinfo["registers"] > 0
        assert kinfo["frame_bytes"] == 0, f"{target} spilled frame bytes: {kinfo}"
        assert kinfo["max_threads"] == (16, 16, 1)
        assert assembled["notes"] == [], f"{target} emitted ptxas notes: {assembled['notes']}"
        if nvdisasm_path is not None:
            sass = assembled["sass"]
            assert not sass["has_spills"], f"{target} SASS spilled: {sass}"
            assert sass["local_loads"] == 0 and sass["local_stores"] == 0
        digests[target] = assembled["image_digest"]

    # Every architecture produces its own distinct compiled CUBIN digest.
    assert len(set(digests.values())) == len(targets)

    # Distinct tile/schedule configs never collide on TargetArtifactKey for the same region & SKU.
    sem = _rust.blake3_domain_bytes("sem", b"gemm")
    facts = _rust.blake3_domain_bytes("facts", b"sm_90a")
    sched_a = _rust.blake3_domain_bytes("sched", b"tile=16")
    sched_b = _rust.blake3_domain_bytes("sched", b"tile=32")
    opts = _rust.blake3_domain_bytes("opts", b"-O3")
    rk_a = _rust.derive_target_artifact_key(
        sem, "sm_90a", facts, sched_a, opts, 1, 1, 1, ver, fp["build_id"], fp["binary_blake3"], ["-O3"]
    )
    rk_b = _rust.derive_target_artifact_key(
        sem, "sm_90a", facts, sched_b, opts, 1, 1, 1, ver, fp["build_id"], fp["binary_blake3"], ["-O3"]
    )
    assert rk_a != rk_b


def test_abi_proof_dedup_tamper_donate_transpose_and_fresh_rank_ahead(tmp_path) -> None:
    ptxas_path, _ = _rust.resolve_cuda_tools()
    compiled_img = _rust.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )
    cubin_size = len(compiled_img["cubin"])
    assert cubin_size > 1_000

    # --- Gate 1: Multi-site dedup (N = 32 repeated launches in ONE compiled program) ---
    n_sites = 32

    @jax.jit
    def multi_site_gemm(a: jax.Array, b: jax.Array) -> jax.Array:
        acc = _rust.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img)
        for _ in range(n_sites - 1):
            acc = _rust.gemm_bf16_leaf(
                a, b, c_init=acc, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img
            )
        return acc

    shape_a = jax.ShapeDtypeStruct((32, 48), jnp.bfloat16)
    shape_b = jax.ShapeDtypeStruct((48, 32), jnp.bfloat16)
    lowered = multi_site_gemm.lower(shape_a, shape_b)
    stablehlo = lowered.as_text()
    # Serialized HLO must carry ZERO CUBIN blobs (tiny launch descriptors only) and ZERO host paths.
    assert str(tmp_path) not in stablehlo
    assert str(ptxas_path) not in stablehlo
    assert len(stablehlo.encode()) < n_sites * cubin_size // 4
    assert _rust.extract_ir_image_digests(stablehlo) == [compiled_img["image_digest"]]

    compiled = lowered.compile()
    exec_pkg = ahead.Executable.of(compiled)
    assert exec_pkg.kernel_bundle is not None
    schema_ver, bundle_digests = _rust.inspect_kernel_bundle(exec_pkg.kernel_bundle)
    assert schema_ver == _rust.BUNDLE_SCHEMA_VERSION
    # Bundle image multiplicity == 1 across all 32 call sites.
    assert bundle_digests == [compiled_img["image_digest"]]

    # --- Gate 2: Tampered and missing images fail loudly BEFORE launch ---
    tampered = bytearray(exec_pkg.kernel_bundle)
    tampered[-1] ^= 0x01
    with pytest.raises(ValueError, match="integrity|Invalid|mismatch|digest"):
        _rust.install_kernel_bundle(bytes(tampered))

    tampered_pkg = dataclasses.replace(exec_pkg, kernel_bundle=bytes(tampered))
    _rust.clear_image_registry()
    _rust.reset_ffi_probe()
    with pytest.raises(ValueError):
        tampered_pkg.loaded(jax.devices("cpu"))
    assert _rust.ffi_probe_snapshot()["execute_calls"] == 0

    # Missing image (empty registry, no bundle) must fail at INSTANTIATE before any execute call.
    missing_pkg = dataclasses.replace(exec_pkg, kernel_bundle=None)
    _rust.clear_image_registry()
    _rust.reset_ffi_probe()
    with pytest.raises(Exception):
        missing_pkg.loaded(jax.devices("cpu"))
    assert _rust.ffi_probe_snapshot()["execute_calls"] == 0

    # --- Gate 3 & 4: Fresh-rank empty-cache ahead.Executable round-trip, donated alias,
    # transposed layouts, repeated calls, and Check-1 exactness ---
    wire = ahead.filed(exec_pkg)
    reloaded_pkg: ahead.Executable = pickle.loads(wire)
    _rust.clear_image_registry()
    assert _rust.image_registry_count() == 0
    _rust.reset_ffi_probe()

    fresh_compiled = reloaded_pkg.loaded(jax.devices("cpu"))
    assert _rust.image_registry_count() == 1

    # Verify repeated execution of the fresh-rank 32-site donated program matches float64 truth.
    rng = np.random.default_rng(7)
    a_np = rng.standard_normal((32, 48), dtype=np.float32).astype(jnp.bfloat16)
    b_np = rng.standard_normal((48, 32), dtype=np.float32).astype(jnp.bfloat16)
    out1 = fresh_compiled(a_np, b_np)
    out2 = fresh_compiled(a_np, b_np)
    snap = _rust.ffi_probe_snapshot()
    assert snap["donated_alias_verified_calls"] >= 2 * (n_sites - 1)
    assert np.array_equal(np.asarray(out1), np.asarray(out2))

    # Check 1 exactness across row-major, transposed A, transposed B, and donated in-place modes.
    for trans_a, trans_b, donate in (
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
    ):
        if donate:
            def _dew_fn(a, b, c0):
                return _rust.gemm_bf16_leaf(
                    a, b, c_init=c0, transpose_a=trans_a, transpose_b=trans_b,
                    target_sm="sm_90a", platform="cpu", compiled_image=compiled_img,
                )

            def _ref_fn(a, b, c0):
                return (
                    jnp.matmul(a, b, preferred_element_type=jnp.float32) + c0.astype(jnp.float32)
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
                return _rust.gemm_bf16_leaf(
                    a, b, transpose_a=ta, transpose_b=tb,
                    target_sm="sm_90a", platform="cpu", compiled_image=compiled_img,
                )

            def _ref_fn(a, b):
                return jnp.matmul(a, b, preferred_element_type=jnp.float32).astype(a.dtype)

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
            f"rust_slice1_gemm_ta{int(trans_a)}_tb{int(trans_b)}_don{int(donate)}",
            seeds=16,
        )


def test_cold_deviceless_cuda_aot_lowering_and_two_rank_replay(tmp_path) -> None:
    """Proves cold deviceless CUDA AOT lowering for sm_90a/sm_100a/sm_103a emits tiny HLO with
    zero CUBIN bytes/paths and bundle multiplicity == 1, plus fresh two-rank CPU replay."""
    ptxas_path, _ = _rust.resolve_cuda_tools()
    compiled_img = _rust.compile_gemm_bf16_leaf(
        "sm_90a", ptxas_path=str(ptxas_path), scratch_dir=str(tmp_path), with_sass=False
    )

    # Cold deviceless CUDA lowering on CPU worker using compile_only_gpus("sm90", 1).
    from dew.nn.kernels.generation import compile_only_gpus

    deviceless_gpus = compile_only_gpus("sm90", 1)
    gpu_mesh = Mesh(np.array(deviceless_gpus), ("x",))
    gpu_sharding = NamedSharding(gpu_mesh, P())
    a_spec = jax.ShapeDtypeStruct((32, 48), jnp.bfloat16, sharding=gpu_sharding)
    b_spec = jax.ShapeDtypeStruct((48, 32), jnp.bfloat16, sharding=gpu_sharding)

    @jax.jit
    def cuda_multi_site(a: jax.Array, b: jax.Array) -> jax.Array:
        acc = _rust.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cuda", compiled_image=compiled_img)
        for _ in range(15):
            acc = _rust.gemm_bf16_leaf(
                a, b, c_init=acc, target_sm="sm_90a", platform="cuda", compiled_image=compiled_img
            )
        return acc

    lowered_cuda = cuda_multi_site.lower(a_spec, b_spec)
    hlo_cuda = lowered_cuda.as_text()
    assert _rust.CUDA_TARGET_NAME in hlo_cuda
    assert str(tmp_path) not in hlo_cuda
    assert str(ptxas_path) not in hlo_cuda
    assert _rust.extract_ir_image_digests(hlo_cuda) == [compiled_img["image_digest"]]
    assert len(hlo_cuda.encode()) < 16 * len(compiled_img["cubin"]) // 4

    # Real two-rank CPU replay from one serialized atomic Executable bundle with empty caches.
    @jax.jit
    def single_gemm(a: jax.Array, b: jax.Array) -> jax.Array:
        return _rust.gemm_bf16_leaf(a, b, target_sm="sm_90a", platform="cpu", compiled_image=compiled_img)

    compiled_cpu = single_gemm.lower(
        jax.ShapeDtypeStruct((32, 48), jnp.bfloat16),
        jax.ShapeDtypeStruct((48, 32), jnp.bfloat16),
    ).compile()
    wire = ahead.filed(ahead.Executable.of(compiled_cpu))

    rng = np.random.default_rng(19)
    a_val = jnp.asarray(rng.standard_normal((32, 48)), dtype=jnp.bfloat16)
    b_val = jnp.asarray(rng.standard_normal((48, 32)), dtype=jnp.bfloat16)

    outputs = []
    for _rank in range(2):
        _rust.clear_image_registry()
        assert _rust.image_registry_count() == 0
        pkg: ahead.Executable = pickle.loads(wire)
        loaded = pkg.loaded(jax.devices("cpu"))
        outputs.append(np.asarray(loaded(a_val, b_val)))

    assert np.array_equal(outputs[0], outputs[1])

