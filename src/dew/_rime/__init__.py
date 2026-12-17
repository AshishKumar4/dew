"""Thin Python facade over Rime (`_rime`), Dew's native Rust compiler core.

Zero import-time side effects and zero top-level JAX/NumPy imports so `dew._rime.facts` and
`dew.nn.kernels.targets` stay JAX-free for non-JAX environments (`_dew_torch`). JAX FFI target
registration happens on first call to `registered()` (also exposed via the `dew.kernel_wheels`
entry-point group in `dew.training.ahead`).
"""

from __future__ import annotations

import _rime
from dew._rime.artifacts import (
    CompiledArtifactStats,
    CompiledKernelImage,
    CudaToolchain,
    GemmLaunchPlan,
    KernelCubinRecord,
    KernelImageRef,
    SassAuditRecord,
    TensorView,
    attach_compiled_manifest,
    bundle_for_compiled,
    bundle_for_exported,
    compile_gemm_bf16_leaf,
    compile_with_manifest,
    cuda_record_stage_registered,
    custom_call_digest,
    gemm_bf16_leaf,
    gemm_bf16_leaf_schedule_key,
    install_bundle_refs,
    lowered_artifact_stats,
    record_compiled_manifest,
    registered,
    resolve_cuda_toolchain,
    resolve_cuda_tools,
    resolve_gemm_bf16_leaf_image,
    sync_persistent_cache_dir,
)
from dew._rime.capture import CapturedRegion, _RegionEncoder, capture_closed_jaxpr

CANON_VERSION: int = _rime.CANON_VERSION
REGION_IR_VERSION: int = _rime.REGION_IR_VERSION
BUNDLE_SCHEMA_VERSION: int = _rime.BUNDLE_SCHEMA_VERSION
LAUNCH_ABI_VERSION: int = _rime.LAUNCH_ABI_VERSION
RIME_CORE_VERSION: str = _rime.RIME_CORE_VERSION
RIME_SOURCE_DIGEST: str = _rime.RIME_SOURCE_DIGEST
RIME_ALGEBRA_SOURCE_DIGEST: str = _rime.RIME_ALGEBRA_SOURCE_DIGEST
CUDA_TARGET_NAME: str = _rime.CUDA_TARGET_NAME
CPU_ABI_TARGET_NAME: str = _rime.CPU_ABI_TARGET_NAME
GEMM_BF16_LEAF_SYMBOL: str = _rime.GEMM_BF16_LEAF_SYMBOL
GEMM_LEAF_TILE: int = _rime.GEMM_LEAF_TILE
GEMM_LEAF_SMEM_BYTES: int = _rime.GEMM_LEAF_SMEM_BYTES
CUDA_MAX_GRID_X: int = _rime.CUDA_MAX_GRID_X
CUDA_MAX_GRID_Y: int = _rime.CUDA_MAX_GRID_Y
CUDA_MAX_GRID_Z: int = _rime.CUDA_MAX_GRID_Z
FLAG_ACCUMULATE_INPLACE: int = _rime.FLAG_ACCUMULATE_INPLACE
FLAG_TRANSPOSE_A: int = _rime.FLAG_TRANSPOSE_A
FLAG_TRANSPOSE_B: int = _rime.FLAG_TRANSPOSE_B
CANON_NODE_KINDS: dict[str, int] = _rime.CANON_NODE_KINDS

CanonSession = _rime.CanonSession
RegionBuilder = _rime.RegionBuilder

blake3_array_fingerprint = _rime.blake3_array_fingerprint
blake3_domain_bytes = _rime.blake3_domain_bytes
blake3_file = _rime.blake3_file
derive_target_artifact_key = _rime.derive_target_artifact_key
fresh_local_exec_key = _rime.fresh_local_exec_key
emit_gemm_bf16_leaf = _rime.emit_gemm_bf16_leaf
gemm_leaf_grid = _rime.gemm_leaf_grid
probe_ptxas_binary = _rime.probe_ptxas_binary
assemble_and_inspect = _rime.assemble_and_inspect
inspect_cubin_bytes = _rime.inspect_cubin_bytes
install_verified_image = _rime.install_verified_image
encode_launch_descriptor = _rime.encode_launch_descriptor
decode_launch_descriptor = _rime.decode_launch_descriptor
set_persistent_cache_dir = _rime.set_persistent_cache_dir
persistent_cache_dir = _rime.persistent_cache_dir
persistent_cache_location = _rime.persistent_cache_location
install_schedule_ref = _rime.install_schedule_ref
lookup_schedule_ref_verified = _rime.lookup_schedule_ref_verified
export_kernel_bundle = _rime.export_kernel_bundle
install_kernel_bundle = _rime.install_kernel_bundle
inspect_kernel_bundle = _rime.inspect_kernel_bundle
inspect_kernel_bundle_entries = _rime.inspect_kernel_bundle_entries
has_verified_image = _rime.has_verified_image
clear_image_registry = _rime.clear_image_registry
image_registry_count = _rime.image_registry_count
reset_ffi_probe = _rime.reset_ffi_probe
ffi_probe_snapshot = _rime.ffi_probe_snapshot

__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "CANON_NODE_KINDS",
    "CANON_VERSION",
    "CPU_ABI_TARGET_NAME",
    "CUDA_MAX_GRID_X",
    "CUDA_MAX_GRID_Y",
    "CUDA_MAX_GRID_Z",
    "CUDA_TARGET_NAME",
    "FLAG_ACCUMULATE_INPLACE",
    "FLAG_TRANSPOSE_A",
    "FLAG_TRANSPOSE_B",
    "GEMM_BF16_LEAF_SYMBOL",
    "GEMM_LEAF_SMEM_BYTES",
    "GEMM_LEAF_TILE",
    "LAUNCH_ABI_VERSION",
    "REGION_IR_VERSION",
    "RIME_ALGEBRA_SOURCE_DIGEST",
    "RIME_CORE_VERSION",
    "RIME_SOURCE_DIGEST",
    "CanonSession",
    "CapturedRegion",
    "CompiledArtifactStats",
    "CompiledKernelImage",
    "CudaToolchain",
    "GemmLaunchPlan",
    "KernelCubinRecord",
    "KernelImageRef",
    "RegionBuilder",
    "SassAuditRecord",
    "TensorView",
    "_RegionEncoder",
    "assemble_and_inspect",
    "attach_compiled_manifest",
    "blake3_array_fingerprint",
    "blake3_domain_bytes",
    "blake3_file",
    "bundle_for_compiled",
    "bundle_for_exported",
    "capture_closed_jaxpr",
    "clear_image_registry",
    "compile_gemm_bf16_leaf",
    "compile_with_manifest",
    "cuda_record_stage_registered",
    "custom_call_digest",
    "decode_launch_descriptor",
    "derive_target_artifact_key",
    "emit_gemm_bf16_leaf",
    "encode_launch_descriptor",
    "export_kernel_bundle",
    "ffi_probe_snapshot",
    "fresh_local_exec_key",
    "gemm_bf16_leaf",
    "gemm_bf16_leaf_schedule_key",
    "gemm_leaf_grid",
    "has_verified_image",
    "image_registry_count",
    "inspect_cubin_bytes",
    "inspect_kernel_bundle",
    "inspect_kernel_bundle_entries",
    "install_bundle_refs",
    "install_kernel_bundle",
    "install_schedule_ref",
    "install_verified_image",
    "lookup_schedule_ref_verified",
    "lowered_artifact_stats",
    "persistent_cache_dir",
    "persistent_cache_location",
    "probe_ptxas_binary",
    "record_compiled_manifest",
    "registered",
    "reset_ffi_probe",
    "resolve_cuda_toolchain",
    "resolve_cuda_tools",
    "resolve_gemm_bf16_leaf_image",
    "set_persistent_cache_dir",
    "sync_persistent_cache_dir",
]
