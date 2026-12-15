"""Thin Python seam over Rime (`_rime`), Dew's native Rust compiler core.

Zero import-time side effects and zero top-level JAX/NumPy imports so `dew._rime.facts` and
`dew.nn.kernels.targets` stay JAX-free for non-JAX environments (`_dew_torch`). JAX FFI target
registration happens on first call to `registered()` (also exposed via the `dew.kernel_wheels`
entry-point group in `dew.training.ahead`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import importlib.metadata
import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
import threading
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import _rime

if TYPE_CHECKING:
    import jax
    import jax.export
    from jax._src import core as jax_core

CANON_VERSION: int = _rime.CANON_VERSION
REGION_IR_VERSION: int = _rime.REGION_IR_VERSION
BUNDLE_SCHEMA_VERSION: int = _rime.BUNDLE_SCHEMA_VERSION
LAUNCH_ABI_VERSION: int = _rime.LAUNCH_ABI_VERSION
RIME_CORE_VERSION: str = _rime.RIME_CORE_VERSION
CUDA_TARGET_NAME: str = _rime.CUDA_TARGET_NAME
CPU_ABI_TARGET_NAME: str = _rime.CPU_ABI_TARGET_NAME
GEMM_BF16_LEAF_SYMBOL: str = _rime.GEMM_BF16_LEAF_SYMBOL
GEMM_LEAF_TILE: int = _rime.GEMM_LEAF_TILE
GEMM_LEAF_SMEM_BYTES: int = _rime.GEMM_LEAF_SMEM_BYTES
FLAG_ACCUMULATE_INPLACE: int = _rime.FLAG_ACCUMULATE_INPLACE
FLAG_TRANSPOSE_A: int = _rime.FLAG_TRANSPOSE_A
FLAG_TRANSPOSE_B: int = _rime.FLAG_TRANSPOSE_B

CanonSession = _rime.CanonSession
RegionBuilder = _rime.RegionBuilder

blake3_array_fingerprint = _rime.blake3_array_fingerprint
blake3_domain_bytes = _rime.blake3_domain_bytes
blake3_file = _rime.blake3_file
derive_target_artifact_key = _rime.derive_target_artifact_key
fresh_local_exec_key = _rime.fresh_local_exec_key
emit_gemm_bf16_leaf = _rime.emit_gemm_bf16_leaf
probe_ptxas_binary = _rime.probe_ptxas_binary
assemble_and_inspect = _rime.assemble_and_inspect
inspect_cubin_bytes = _rime.inspect_cubin_bytes
install_verified_image = _rime.install_verified_image
encode_launch_descriptor = _rime.encode_launch_descriptor
decode_launch_descriptor = _rime.decode_launch_descriptor
set_persistent_cache_dir = _rime.set_persistent_cache_dir
persistent_cache_dir = _rime.persistent_cache_dir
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

_RIME_TARGETS: frozenset[str] = frozenset({CUDA_TARGET_NAME, CPU_ABI_TARGET_NAME})
_NAN_BITS: bytes = b"\x00\x00\x00\x00\x00\x00\xf8\x7f"
_COMPILED_MANIFESTS: weakref.WeakKeyDictionary[object, tuple[str, ...]] = weakref.WeakKeyDictionary()
_COMPILED_MANIFESTS_LOCK = threading.Lock()

# NodeKind discriminants matching `rime_canon::graph::NodeKind`.
_NK_NULL = 0
_NK_BOOL = 1
_NK_INT = 2
_NK_FLOAT = 3
_NK_COMPLEX = 4
_NK_STR = 5
_NK_BYTES = 6
_NK_DTYPE = 7
_NK_NDARRAY = 9
_NK_JAX_ARRAY = 10
_NK_SEQUENCE = 11
_NK_SET = 12
_NK_MAP = 13
_NK_MAP_ENTRY = 14
_NK_RECORD = 15
_NK_NAMED_FIELD = 16
_NK_NAMED = 17
_NK_CLASS = 18
_NK_PARTIAL = 26
_NK_NATIVE = 30
_NK_OBJECT = 33
_NK_FORMAT = 34
_NK_LAYOUT_AUTO = 35
_NK_DEVICE = 36
_NK_DEVICE_SHARDING = 37
_NK_TREE_NODE = 39
_NK_TREE_LEAF = 40
_NK_UNORDERED_SET = 48
_NK_UNORDERED_MAP = 49


@dataclasses.dataclass(frozen=True)
class KernelCubinRecord:
    """Per-kernel resource record decoded directly from ELF64 `.nv.info`."""

    name: str
    registers: int
    frame_bytes: int
    min_stack_bytes: int
    static_smem_bytes: int
    max_threads: tuple[int, int, int] | None


@dataclasses.dataclass(frozen=True)
class SassAuditRecord:
    """Structured SASS audit counters decoded from `nvdisasm`."""

    local_loads: int
    local_stores: int
    has_spills: bool
    uses_tmem: bool
    setmaxnreg_ops: int
    wgmma_ops: int
    tcgen05_ops: int


@dataclasses.dataclass(frozen=True)
class KernelImageRef:
    """Verified reference to an image installed in `ImageRegistry` (compiler-free consumer safe)."""

    target_sm: str
    recipe_key: str
    image_digest: str
    entry_symbol: str = GEMM_BF16_LEAF_SYMBOL
    smem_bytes: int = GEMM_LEAF_SMEM_BYTES


@dataclasses.dataclass(frozen=True)
class CompiledKernelImage:
    """Verified compiled PTX -> CUBIN image installed in the process `ImageRegistry`."""

    target_sm: str
    ptx: str
    cubin: bytes
    cubin_blake3: str
    elf_flags: int
    recipe_key: str
    image_digest: str
    assembler_version: tuple[int, int, int]
    assembler_build_id: str
    assembler_binary_blake3: str
    kernels: tuple[KernelCubinRecord, ...]
    notes: tuple[tuple[str, str], ...]
    sass: SassAuditRecord | None

    @property
    def ref(self) -> KernelImageRef:
        return KernelImageRef(
            target_sm=self.target_sm,
            recipe_key=self.recipe_key,
            image_digest=self.image_digest,
            entry_symbol=self.kernels[0].name if self.kernels else GEMM_BF16_LEAF_SYMBOL,
            smem_bytes=GEMM_LEAF_SMEM_BYTES,
        )


@dataclasses.dataclass(frozen=True)
class TensorView:
    """Typed tensor view owning logical shape, named dimensions, and canonical major-to-minor
    memory axis order. Boundary helpers convert once between JAX FFI's major-to-minor convention
    and XLA HLO's minor-to-major convention."""

    shape: tuple[int, ...]
    dtype: str
    dim_names: tuple[str, ...]
    major_to_minor: tuple[int, ...]

    def __post_init__(self) -> None:
        rank = len(self.shape)
        if len(self.dim_names) != rank or sorted(self.major_to_minor) != list(range(rank)):
            raise ValueError(
                f"invalid TensorView: shape={self.shape}, dim_names={self.dim_names}, "
                f"major_to_minor={self.major_to_minor}"
            )

    def jax_ffi_layout(self) -> tuple[int, ...]:
        """Axis order for `jax.ffi.ffi_call` (`input_layouts` / `output_layouts`: major-to-minor)."""
        return self.major_to_minor

    def xla_minor_to_major(self) -> tuple[int, ...]:
        """Axis order for XLA HLO / `jax.ffi.ffi_lowering` (minor-to-major)."""
        return tuple(reversed(self.major_to_minor))

    def is_transposed_2d(self) -> bool:
        if len(self.shape) != 2:
            raise ValueError(f"expected rank-2 TensorView, got rank {len(self.shape)}")
        return self.major_to_minor == (1, 0)

    def leading_dim(self) -> int:
        if len(self.shape) != 2:
            raise ValueError(f"expected rank-2 TensorView, got rank {len(self.shape)}")
        return self.shape[self.major_to_minor[-1]]


@dataclasses.dataclass(frozen=True)
class GemmLaunchPlan:
    """Typed launch plan for the Vertical Slice #1 scalar-load SMEM-tiled BF16 GEMM leaf.

    Mechanically derives `operand_dims`, `output_dims`, JAX major-to-minor layouts, aliases,
    grid/block/cluster geometry, and flags from typed `TensorView`s in one place.
    """

    target_sm: str
    operand_views: tuple[TensorView, ...]
    output_view: TensorView
    operand_dims: tuple[tuple[str, ...], ...]
    output_dims: tuple[str, ...]
    input_layouts: tuple[tuple[int, ...], ...]
    output_layout: tuple[int, ...]
    input_output_aliases: dict[int, int] | None
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    cluster: tuple[int, int, int]
    smem_bytes: int
    flags: int

    @classmethod
    def derive(
        cls,
        a_shape: tuple[int, int],
        b_shape: tuple[int, int],
        *,
        dtype: str,
        transpose_a: bool,
        transpose_b: bool,
        accumulate_inplace: bool,
        target_sm: str,
    ) -> GemmLaunchPlan:
        m, k = a_shape
        k_b, n = b_shape
        if k != k_b:
            raise ValueError(f"gemm_bf16_leaf contracting dimension mismatch: {a_shape} vs {b_shape}")
        a_view = TensorView(
            shape=(m, k),
            dtype=dtype,
            dim_names=("M", "K"),
            major_to_minor=(1, 0) if transpose_a else (0, 1),
        )
        b_view = TensorView(
            shape=(k, n),
            dtype=dtype,
            dim_names=("K", "N"),
            major_to_minor=(1, 0) if transpose_b else (0, 1),
        )
        c_view = TensorView(
            shape=(m, n),
            dtype=dtype,
            dim_names=("M", "N"),
            major_to_minor=(0, 1),
        )
        operand_views = (a_view, b_view, c_view) if accumulate_inplace else (a_view, b_view)
        flags = 0
        if accumulate_inplace:
            flags |= FLAG_ACCUMULATE_INPLACE
        if transpose_a:
            flags |= FLAG_TRANSPOSE_A
        if transpose_b:
            flags |= FLAG_TRANSPOSE_B
        return cls(
            target_sm=target_sm,
            operand_views=operand_views,
            output_view=c_view,
            operand_dims=tuple(view.dim_names for view in operand_views),
            output_dims=c_view.dim_names,
            input_layouts=tuple(view.jax_ffi_layout() for view in operand_views),
            output_layout=c_view.jax_ffi_layout(),
            input_output_aliases={2: 0} if accumulate_inplace else None,
            grid=(math.ceil(n / GEMM_LEAF_TILE), math.ceil(m / GEMM_LEAF_TILE), 1),
            block=(GEMM_LEAF_TILE, GEMM_LEAF_TILE, 1),
            cluster=(0, 0, 0),
            smem_bytes=GEMM_LEAF_SMEM_BYTES,
            flags=flags,
        )


@dataclasses.dataclass(frozen=True)
class CompiledArtifactStats:
    """Structured size, digest, and host-path-leak audit of a lowered StableHLO artifact."""

    ir_bytes: int
    image_digests: tuple[str, ...]
    references_cuda_target: bool
    contains_forbidden_substrings: bool


@dataclasses.dataclass(frozen=True)
class CapturedRegion:
    """Post-JAX-transform Region DAG capture retaining exact replay boundaries, opaque parameter
    instances, portability status, and single-pass `CanonSession` bulk-finalization stats."""

    builder: RegionBuilder
    root_region_id: int
    semantic_key: str
    replay_boundaries: tuple[jax_core.JaxprEqn, ...]
    opaque_params: tuple
    portable: bool
    param_canon_stats: Mapping[str, int] = dataclasses.field(default_factory=dict)
    python_objects_visited: int = 0


# Pinned producer assembler distributions matching `locks/cuda13.txt` and `locks/cuda12.txt`.
_DECLARED_ASSEMBLER_DISTS: tuple[tuple[str, str], ...] = (
    ("nvidia-cuda-nvcc", "nvidia.cu13"),
    ("nvidia-cuda-nvcc-cu12", "nvidia.cuda_nvcc"),
)
# Compiler-free runtime hosts map their declared CUDA runtime extra deterministically to its ONE
# pinned producer assembler identity so ordinary-`jit` persistent-cache consumers hit without
# having `nvidia-cuda-nvcc*` installed.
_RUNTIME_TO_PINNED_PRODUCER: tuple[tuple[str, str], ...] = (
    ("jax-cuda13-pjrt", "dist:nvidia-cuda-nvcc==13.4.92"),
    ("jax-cuda12-pjrt", "dist:nvidia-cuda-nvcc-cu12==12.9.86"),
)
_DEFAULT_CPU_PINNED_PRODUCER: str = "dist:nvidia-cuda-nvcc==13.4.92"


@dataclasses.dataclass(frozen=True)
class CudaToolchain:
    """Single resolved producer/lookup CUDA toolchain description.

    Both `gemm_bf16_leaf_schedule_key` and `compile_gemm_bf16_leaf` resolve through this ONE type
    so the preassembly lookup key ALWAYS matches the exact assembler binary or pinned distribution
    used to produce the CUBIN.
    """

    identity: str
    ptxas: Path | None
    nvdisasm: Path | None


def _installed_dist_version(dist_name: str) -> str | None:
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version(dist_name)
    return None


def resolve_cuda_tools(preferred_package: str | None = None) -> tuple[Path, Path | None]:
    """Resolves the pinned `ptxas` (and optional `nvdisasm`) executable from the declared installed
    CUDA wheel distribution (`nvidia.cu13` under `dewml[cuda13]` or `nvidia.cuda_nvcc` under
    `dewml[cuda12]`). Never hardcodes host paths and never switches assemblers by parsing errors.
    Compiler-free consumers loading precompiled bundles never call this function."""
    packages = (
        (preferred_package,)
        if preferred_package is not None
        else tuple(pkg for _dist, pkg in _DECLARED_ASSEMBLER_DISTS)
    )
    for package in packages:
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            continue
        for root in spec.submodule_search_locations:
            bin_dir = Path(root) / "bin"
            ptxas = bin_dir / "ptxas"
            if ptxas.is_file():
                nvdisasm = bin_dir / "nvdisasm"
                return ptxas.resolve(), (nvdisasm.resolve() if nvdisasm.is_file() else None)
    raise FileNotFoundError(
        "no pinned CUDA assembler distribution found (`nvidia.cu13` or `nvidia.cuda_nvcc`): "
        "install `dewml[cuda13]` or `dewml[cuda12]` for PTX assembly"
    )


def resolve_cuda_toolchain(
    ptxas_path: str | None = None,
    *,
    require_compiler: bool = True,
) -> CudaToolchain:
    """Resolves ONE unified CUDA toolchain description (`identity`, `ptxas`, `nvdisasm`).

    Resolution order (shared identically by keying and assembly):
    1. Explicit `ptxas_path` argument OR `DEW_PTXAS` environment variable -> keys by streaming
       BLAKE3 of that exact binary (`explicit_ptxas:<hex>`) and invokes that exact binary.
    2. Immutable producer declaration `DEW_RIME_TOOLCHAIN` (when `require_compiler=False`) ->
       lets compiler-free consumers match an explicit-`ptxas` or cross-extra producer cache
       without requiring the producer's `ptxas` binary on disk. When `require_compiler=True`,
       any set `DEW_RIME_TOOLCHAIN` is checked against the resolved compiler identity.
    3. Installed declared assembler distribution (`nvidia-cuda-nvcc` for `cuda13`, or
       `nvidia-cuda-nvcc-cu12` for `cuda12`) -> keys by `dist:<name>==<version>` and invokes
       `ptxas` from that exact distribution package.
    4. Compiler-free runtime host (no assembler distribution installed): fails if
       `require_compiler=True`; otherwise maps the installed CUDA runtime extra (`jax-cuda13-pjrt`
       or `jax-cuda12-pjrt`, or CPU-only default) deterministically to its pinned producer
       identity so persistent-cache hits succeed without assembler wheel metadata.
    """
    declared = os.environ.get("DEW_RIME_TOOLCHAIN") or None
    explicit = ptxas_path if ptxas_path is not None else os.environ.get("DEW_PTXAS")
    if explicit:
        resolved = Path(explicit).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"requested ptxas executable not found: {resolved}")
        identity = f"explicit_ptxas:{blake3_file(str(resolved))}"
        if declared is not None and declared != identity:
            raise ValueError(
                f"DEW_RIME_TOOLCHAIN={declared!r} does not match explicit ptxas identity {identity!r}"
            )
        candidate_disasm = resolved.with_name("nvdisasm")
        nvdisasm = candidate_disasm.resolve() if candidate_disasm.is_file() else None
        return CudaToolchain(identity=identity, ptxas=resolved, nvdisasm=nvdisasm)

    if declared is not None and not require_compiler:
        return CudaToolchain(identity=declared, ptxas=None, nvdisasm=None)

    for dist_name, import_pkg in _DECLARED_ASSEMBLER_DISTS:
        ver = _installed_dist_version(dist_name)
        if ver is not None:
            identity = f"dist:{dist_name}=={ver}"
            if declared is not None and declared != identity:
                raise ValueError(
                    f"DEW_RIME_TOOLCHAIN={declared!r} does not match installed assembler {identity!r}"
                )
            if not require_compiler:
                return CudaToolchain(identity=identity, ptxas=None, nvdisasm=None)
            ptxas, nvdisasm = resolve_cuda_tools(preferred_package=import_pkg)
            return CudaToolchain(identity=identity, ptxas=ptxas, nvdisasm=nvdisasm)

    if require_compiler:
        ptxas, nvdisasm = resolve_cuda_tools()
        identity = f"explicit_ptxas:{blake3_file(str(ptxas))}"
        if declared is not None and declared != identity:
            raise ValueError(
                f"DEW_RIME_TOOLCHAIN={declared!r} does not match resolved ptxas identity {identity!r}"
            )
        return CudaToolchain(identity=identity, ptxas=ptxas, nvdisasm=nvdisasm)

    for rt_dist, pinned_producer in _RUNTIME_TO_PINNED_PRODUCER:
        if _installed_dist_version(rt_dist) is not None:
            return CudaToolchain(identity=pinned_producer, ptxas=None, nvdisasm=None)
    return CudaToolchain(identity=_DEFAULT_CPU_PINNED_PRODUCER, ptxas=None, nvdisasm=None)


def _scratch_dir(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    configured = os.environ.get("DEW_SCRATCH_DIR")
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir())


def sync_persistent_cache_dir() -> str | None:
    """Syncs Rust `ImageRegistry`'s content-addressed persistent image store with JAX's configured
    persistent compilation cache (`jax_compilation_cache_dir` / `JAX_COMPILATION_CACHE_DIR`), so
    ordinary-`jit` cache hits reload verified kernel images automatically with zero paths in HLO."""
    import jax

    base = jax.config.jax_compilation_cache_dir or os.environ.get("JAX_COMPILATION_CACHE_DIR") or None
    target = str(Path(base) / "rime_images") if base else None
    if target != persistent_cache_dir():
        set_persistent_cache_dir(target)
    return target


_CUDA_RECORD_STAGE_REGISTERED: bool = False


def cuda_record_stage_registered() -> bool:
    """Whether the CUDA FFI target registered the `record` stage with the pinned JAX runtime."""
    registered()
    return _CUDA_RECORD_STAGE_REGISTERED


def _register_bundle(name: str, platform: str, *, include_record: bool) -> bool:
    import jax

    capsule = _rime.ffi_handler_capsule(name)
    # Register every execution stage explicitly; fail loudly rather than silently dropping `record`.
    stages: dict[str, object] = {
        "instantiate": capsule,
        "prepare": capsule,
        "initialize": capsule,
        "execute": capsule,
    }
    if include_record:
        stages["record"] = capsule
    jax.ffi.register_ffi_target(name, stages, platform=platform, api_version=1)
    return include_record


@functools.cache
def registered() -> None:
    """Registers Dew's Rust XLA FFI targets once per process (`dew.kernel_wheels` entry point)."""
    global _CUDA_RECORD_STAGE_REGISTERED
    sync_persistent_cache_dir()
    _CUDA_RECORD_STAGE_REGISTERED = _register_bundle(CUDA_TARGET_NAME, "CUDA", include_record=True)
    _register_bundle(CPU_ABI_TARGET_NAME, "cpu", include_record=False)


def install_bundle_refs(bundle_bytes: bytes) -> tuple[KernelImageRef, ...]:
    """Verifies and atomically installs `bundle_bytes` into `ImageRegistry`, returning typed
    `KernelImageRef`s usable by compiler-free consumers without invoking `ptxas`."""
    install_kernel_bundle(bundle_bytes)
    _, entries = inspect_kernel_bundle_entries(bundle_bytes)
    return tuple(
        KernelImageRef(
            target_sm=entry["target_sm"],
            recipe_key=entry["recipe_key"],
            image_digest=entry["image_digest"],
            entry_symbol=entry["entry_symbol"],
            smem_bytes=entry["smem_bytes"],
        )
        for entry in entries
    )


def gemm_bf16_leaf_schedule_key(
    target_sm: str,
    *,
    ptxas_path: str | None = None,
    ptx_source: str | None = None,
    toolchain_identity: str | None = None,
) -> str:
    """Deterministic preassembly lookup key for the Vertical Slice #1 BF16 GEMM leaf.

    Keyed on the ACTUAL emitted PTX body digest (`emit_gemm_bf16_leaf(target_sm)`), emitter build
    version (`RIME_CORE_VERSION`), explicit target SM, schedule/tile config, options, ABI/schema
    revisions, and the exact resolved CUDA toolchain identity — all without launching `ptxas`.
    """
    ptx = emit_gemm_bf16_leaf(target_sm) if ptx_source is None else ptx_source
    ptx_digest = blake3_domain_bytes("dew.ptx.source.v1", ptx.encode())
    tc_id = (
        toolchain_identity
        if toolchain_identity is not None
        else resolve_cuda_toolchain(ptxas_path=ptxas_path, require_compiler=False).identity
    )
    payload = (
        f"ptx={ptx_digest}|core={RIME_CORE_VERSION}|sm={target_sm}|tile={GEMM_LEAF_TILE}"
        f"|smem={GEMM_LEAF_SMEM_BYTES}|cluster=0,0,0|opt=-O3|abi={LAUNCH_ABI_VERSION}"
        f"|schema={BUNDLE_SCHEMA_VERSION}|toolchain={tc_id}"
    ).encode()
    return blake3_domain_bytes("dew.slice1.gemm_bf16_leaf.sched.v3", payload)


def compile_gemm_bf16_leaf(
    target_sm: str,
    ptxas_path: str | None = None,
    scratch_dir: str | None = None,
    *,
    with_sass: bool = False,
) -> CompiledKernelImage:
    """Compiles the Vertical Slice #1 BF16 GEMM leaf to a verified CUBIN, installs it into the
    process `ImageRegistry`, and records its authenticated schedule ref under the exact resolved
    `CudaToolchain` identity."""
    sync_persistent_cache_dir()
    toolchain = resolve_cuda_toolchain(ptxas_path=ptxas_path, require_compiler=True)
    assert toolchain.ptxas is not None
    resolved_ptxas = toolchain.ptxas
    resolved_nvdisasm = toolchain.nvdisasm

    ptx = emit_gemm_bf16_leaf(target_sm)
    assembled = assemble_and_inspect(
        ptx,
        target_sm,
        str(resolved_ptxas),
        str(_scratch_dir(scratch_dir)),
        [],
        str(resolved_nvdisasm) if (with_sass and resolved_nvdisasm is not None) else None,
    )
    kernels = tuple(
        KernelCubinRecord(
            name=entry["name"],
            registers=entry["registers"],
            frame_bytes=entry["frame_bytes"],
            min_stack_bytes=entry["min_stack_bytes"],
            static_smem_bytes=entry["static_smem_bytes"],
            max_threads=entry["max_threads"],
        )
        for entry in assembled["kernels"]
    )
    primary = kernels[0]
    semantic_key = blake3_domain_bytes("dew.slice1.gemm_bf16_leaf.semantic.v1", b"bf16_matmul_f32acc")
    target_facts_digest = blake3_domain_bytes("dew.slice1.facts.v1", target_sm.encode())
    schedule_digest = blake3_domain_bytes(
        "dew.slice1.schedule.v1",
        f"tile={GEMM_LEAF_TILE};smem={GEMM_LEAF_SMEM_BYTES};cluster=0,0,0;scalar_smem_bf16".encode(),
    )
    options_digest = blake3_domain_bytes("dew.slice1.options.v1", b"-O3")
    recipe_key = derive_target_artifact_key(
        semantic_key,
        target_sm,
        target_facts_digest,
        schedule_digest,
        options_digest,
        LAUNCH_ABI_VERSION,
        BUNDLE_SCHEMA_VERSION,
        1,
        assembled["assembler_version"],
        assembled["assembler_build_id"],
        assembled["assembler_binary_blake3"],
        ["--gpu-name", target_sm, "-O3"],
    )
    image_digest = install_verified_image(
        assembled["cubin"],
        recipe_key,
        target_sm,
        GEMM_BF16_LEAF_SYMBOL,
        GEMM_LEAF_SMEM_BYTES,
        primary.registers,
        primary.frame_bytes,
        uses_pdl=False,
        required_features=0,
    )
    install_schedule_ref(
        gemm_bf16_leaf_schedule_key(
            target_sm, ptx_source=ptx, toolchain_identity=toolchain.identity
        ),
        image_digest,
    )
    raw_sass = assembled["sass"]
    sass_record = (
        None
        if raw_sass is None
        else SassAuditRecord(
            local_loads=raw_sass["local_loads"],
            local_stores=raw_sass["local_stores"],
            has_spills=raw_sass["has_spills"],
            uses_tmem=raw_sass["uses_tmem"],
            setmaxnreg_ops=raw_sass["setmaxnreg_ops"],
            wgmma_ops=raw_sass["wgmma_ops"],
            tcgen05_ops=raw_sass["tcgen05_ops"],
        )
    )
    return CompiledKernelImage(
        target_sm=target_sm,
        ptx=ptx,
        cubin=assembled["cubin"],
        cubin_blake3=assembled["cubin_blake3"],
        elf_flags=assembled["elf_flags"],
        recipe_key=recipe_key,
        image_digest=image_digest,
        assembler_version=assembled["assembler_version"],
        assembler_build_id=assembled["assembler_build_id"],
        assembler_binary_blake3=assembled["assembler_binary_blake3"],
        kernels=kernels,
        notes=tuple(assembled["notes"]),
        sass=sass_record,
    )


def resolve_gemm_bf16_leaf_image(
    target_sm: str,
    *,
    ptxas_path: str | None = None,
    scratch_dir: str | None = None,
) -> CompiledKernelImage | KernelImageRef:
    """Resolves a verified Slice #1 image compiler-free from in-memory or persistent cache first;
    only invokes `ptxas` on a genuine cache miss. Tampered or missing referenced blobs fail loudly."""
    sync_persistent_cache_dir()
    cached = lookup_schedule_ref_verified(
        gemm_bf16_leaf_schedule_key(target_sm, ptxas_path=ptxas_path)
    )
    if cached is not None:
        return KernelImageRef(
            target_sm=cached["target_sm"],
            recipe_key=cached["recipe_key"],
            image_digest=cached["image_digest"],
            entry_symbol=cached["entry_symbol"],
            smem_bytes=cached["smem_bytes"],
        )
    return compile_gemm_bf16_leaf(target_sm, ptxas_path=ptxas_path, scratch_dir=scratch_dir)


def gemm_bf16_leaf(
    a: jax.Array,
    b: jax.Array,
    *,
    c_init: jax.Array | None = None,
    transpose_a: bool = False,
    transpose_b: bool = False,
    target_sm: str = "sm_90a",
    platform: str = "cuda",
    compiled_image: CompiledKernelImage | KernelImageRef | None = None,
    ptxas_path: str | None = None,
    scratch_dir: str | None = None,
) -> jax.Array:
    """Invokes the Vertical Slice #1 BF16 GEMM leaf through XLA FFI with content-addressed dedup.

    Layout, dimension provenance, aliasing, and launch geometry are derived once from typed
    `TensorView`s via `GemmLaunchPlan.derive`. Call sites carry only a compact `rime_launch_desc`
    attribute; XLA's `input_layouts` (major-to-minor), `output_layouts`, and `input_output_aliases`
    remain authoritative.
    """
    import jax
    import jax.numpy as jnp

    registered()
    sync_persistent_cache_dir()
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"gemm_bf16_leaf expects rank-2 operands, got {a.shape} and {b.shape}")
    if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
        raise ValueError(f"gemm_bf16_leaf expects bfloat16 operands, got {a.dtype} and {b.dtype}")

    m, k = int(a.shape[0]), int(a.shape[1])
    k_b, n = int(b.shape[0]), int(b.shape[1])
    if c_init is not None and (c_init.shape != (m, n) or c_init.dtype != jnp.bfloat16):
        raise ValueError(f"c_init must be bfloat16[{(m, n)}], got {c_init.dtype}[{c_init.shape}]")

    plan = GemmLaunchPlan.derive(
        (m, k),
        (k_b, n),
        dtype="bfloat16",
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        accumulate_inplace=c_init is not None,
        target_sm=target_sm,
    )

    image: CompiledKernelImage | KernelImageRef = (
        compiled_image
        if compiled_image is not None
        else resolve_gemm_bf16_leaf_image(target_sm, ptxas_path=ptxas_path, scratch_dir=scratch_dir)
    )
    if isinstance(image, CompiledKernelImage):
        # Idempotent per-digest installation so restoring artifact A never skips installing image B.
        if not has_verified_image(image.image_digest):
            primary = image.kernels[0]
            install_verified_image(
                image.cubin,
                image.recipe_key,
                image.target_sm,
                primary.name,
                plan.smem_bytes,
                primary.registers,
                primary.frame_bytes,
                uses_pdl=False,
                required_features=0,
            )
        image_ref = image.ref
    else:
        image_ref = image

    operands: tuple[jax.Array, ...] = (a, b) if c_init is None else (a, b, c_init)
    launch_desc = encode_launch_descriptor(
        image_ref.image_digest,
        image_ref.recipe_key,
        plan.target_sm,
        image_ref.entry_symbol,
        plan.grid,
        plan.block,
        plan.cluster,
        plan.smem_bytes,
        plan.flags,
        len(operands),
        1,
    )
    target_name = CUDA_TARGET_NAME if platform.lower() in ("cuda", "gpu") else CPU_ABI_TARGET_NAME
    call = jax.ffi.ffi_call(
        target_name,
        jax.ShapeDtypeStruct(plan.output_view.shape, jnp.bfloat16),
        input_layouts=plan.input_layouts,
        output_layouts=plan.output_layout,
        input_output_aliases=plan.input_output_aliases,
    )
    return call(*operands, rime_launch_desc=launch_desc)


def _decode_dict_attr_descriptor(dict_attr) -> str:
    """Extracts and BLAKE3-verifies `rime_launch_desc` from a typed MLIR `DictAttr`."""
    from jax.extend.mlir import ir

    if "rime_launch_desc" not in dict_attr:
        raise ValueError("Rime custom call backend_config missing `rime_launch_desc` attribute")
    raw_attr = dict_attr["rime_launch_desc"]
    if not isinstance(raw_attr, ir.StringAttr):
        raise ValueError(f"Rime `rime_launch_desc` must be an MLIR StringAttr, got {raw_attr}")
    desc = decode_launch_descriptor(ir.StringAttr(raw_attr).value.encode())
    return desc["image_digest"]


def _extract_descriptor_from_hlo_backend_config(raw_cfg: bytes | str) -> str:
    """Decodes the typed `rime_launch_desc` attribute from an XLA `HloInstructionProto.backend_config`
    (GPU JSON `custom_call_backend_config.attributes` or CPU MLIR DictAttr string)."""
    from jax._src.interpreters import mlir
    from jax.extend.mlir import ir

    text = raw_cfg.decode() if isinstance(raw_cfg, bytes | bytearray) else str(raw_cfg)
    stripped = text.strip()
    if not stripped:
        raise ValueError("Rime HLO custom-call has empty backend_config")
    attr_text = stripped
    if stripped.startswith('{"'):
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError("unexpected non-object JSON in Rime HLO custom-call backend_config")
        cc_cfg = parsed.get("custom_call_backend_config") or parsed.get("custom_call_config")
        if not isinstance(cc_cfg, dict) or not isinstance(cc_cfg.get("attributes"), str):
            raise ValueError("Rime GPU HLO custom-call backend_config missing `attributes` string")
        attr_text = cc_cfg["attributes"]
    with mlir.make_ir_context():
        attr = ir.Attribute.parse(attr_text)
        if not isinstance(attr, ir.DictAttr):
            raise ValueError(f"Rime HLO backend_config attributes did not parse as DictAttr: {attr}")
        return _decode_dict_attr_descriptor(ir.DictAttr(attr))


def custom_call_digest(operation) -> tuple[str, bool] | None:
    """If `operation` is a typed Rime `stablehlo.custom_call`, decodes and BLAKE3-verifies its
    `rime_launch_desc` and returns `(image_digest, is_cuda_target)`; returns `None` otherwise."""
    from jax.extend.mlir import ir

    if operation.name != "stablehlo.custom_call":
        return None
    if "call_target_name" not in operation.attributes:
        return None
    target_name = ir.StringAttr(operation.attributes["call_target_name"]).value
    if target_name not in _RIME_TARGETS:
        return None
    if "mhlo.backend_config" in operation.attributes:
        cfg_attr = operation.attributes["mhlo.backend_config"]
    elif "backend_config" in operation.attributes:
        cfg_attr = operation.attributes["backend_config"]
    else:
        raise ValueError(
            f"Rime stablehlo.custom_call `{target_name}` missing backend_config attribute"
        )
    if isinstance(cfg_attr, ir.DictAttr):
        digest = _decode_dict_attr_descriptor(ir.DictAttr(cfg_attr))
    elif isinstance(cfg_attr, ir.StringAttr):
        parsed_attr = ir.Attribute.parse(
            ir.StringAttr(cfg_attr).value, context=operation.context
        )
        if not isinstance(parsed_attr, ir.DictAttr):
            raise ValueError("Rime stablehlo.custom_call backend_config is not a DictAttr")
        digest = _decode_dict_attr_descriptor(ir.DictAttr(parsed_attr))
    else:
        raise ValueError(
            f"unsupported backend_config attribute type on `{target_name}`: {cfg_attr}"
        )
    return digest, target_name == CUDA_TARGET_NAME


def _manifest_from_mlir_module(module) -> tuple[tuple[str, ...], bool]:
    """Walks ONLY typed `stablehlo.custom_call` ops in `module` (ignoring all constants/data) and
    returns `(sorted_unique_image_digests, references_cuda_target)`."""
    digests: set[str] = set()
    saw_cuda = False
    stack = list(module.operation.regions)
    while stack:
        region = stack.pop()
        for block in region.blocks:
            for op in block.operations:
                operation = op.operation
                stack.extend(operation.regions)
                found = custom_call_digest(operation)
                if found is not None:
                    digest, is_cuda = found
                    digests.add(digest)
                    saw_cuda |= is_cuda
    return tuple(sorted(digests)), saw_cuda


def record_compiled_manifest(compiled: jax.stages.Compiled, digests: tuple[str, ...]) -> None:
    """Records the authoritative lowering-time Rime image manifest for `compiled`."""
    with _COMPILED_MANIFESTS_LOCK:
        _COMPILED_MANIFESTS[compiled] = digests


def attach_compiled_manifest(
    compiled: jax.stages.Compiled,
    lowered: jax.stages.Lowered,
) -> tuple[str, ...]:
    """Captures the authoritative sorted unique Rime image digests from `lowered`'s typed StableHLO
    `stablehlo.custom_call` ops and attaches them to `compiled`, enabling atomic bundle export even
    when the compiled XLA HLO exceeds the 2 GiB protobuf serialization limit."""
    module = lowered.compiler_ir(dialect="stablehlo")
    digests, _ = _manifest_from_mlir_module(module)
    record_compiled_manifest(compiled, digests)
    return digests


def compile_with_manifest(lowered: jax.stages.Lowered, *args, **kwargs) -> jax.stages.Compiled:
    """Compiles `lowered` and records its authoritative lowering-time Rime image manifest."""
    module = lowered.compiler_ir(dialect="stablehlo")
    digests, _ = _manifest_from_mlir_module(module)
    compiled = lowered.compile(*args, **kwargs)
    record_compiled_manifest(compiled, digests)
    return compiled


def bundle_for_compiled(compiled: jax.stages.Compiled) -> bytes | None:
    """Builds the deduplicated atomic `KernelBundle` (multiplicity == 1 per digest) from either an
    authoritative lowering-time manifest (`attach_compiled_manifest` / `compile_with_manifest`) or
    typed `HloInstructionProto` `custom-call` instructions in `compiled` (zero raw byte scanning,
    zero `as_text()` scraping).

    Fails loudly if XLA HLO serialization is unavailable (`None`, e.g. >2 GiB protobuf limit) and
    no authoritative lowering-time manifest was recorded — never silently emits an incomplete bundle.
    """
    from dew.telemetry import hlo

    with _COMPILED_MANIFESTS_LOCK:
        attached = _COMPILED_MANIFESTS.get(compiled)
    if attached is not None:
        return export_kernel_bundle(list(attached)) if attached else None

    modules = hlo.compiled_modules(compiled)
    if modules is None:
        raise RuntimeError(
            "cannot determine Rime kernel bundle manifest: XLA HLO module is unavailable "
            "(>2 GiB serialization limit) and no lowering-time manifest was attached; "
            "compile via dew._rime.compile_with_manifest or call attach_compiled_manifest(compiled, lowered)"
        )
    if not modules:
        return None
    digests: set[str] = set()
    for module in modules:
        for inst in hlo.instructions(module):
            if inst.opcode != "custom-call" or inst.custom_call_target not in _RIME_TARGETS:
                continue
            digests.add(_extract_descriptor_from_hlo_backend_config(inst.proto.backend_config))
    return export_kernel_bundle(sorted(digests)) if digests else None


def bundle_for_exported(exported: bytes | bytearray | jax.export.Exported) -> bytes | None:
    """Builds the deduplicated atomic `KernelBundle` for a `jax.export.Exported` artifact (or its
    serialized bytes) by walking typed `stablehlo.custom_call` ops (never raw byte scanning)."""
    import jax.export
    from jax._src.interpreters import mlir
    from jax.extend.mlir import ir

    artifact = (
        jax.export.deserialize(bytearray(exported))
        if isinstance(exported, bytes | bytearray)
        else exported
    )
    with mlir.make_ir_context():
        module = ir.Module.parse(artifact.mlir_module())
        digests, _ = _manifest_from_mlir_module(module)
    return export_kernel_bundle(list(digests)) if digests else None


def lowered_artifact_stats(
    lowered: jax.stages.Lowered,
    forbidden: Sequence[str] = (),
) -> CompiledArtifactStats:
    """Audits a lowered StableHLO artifact's byte size, typed `custom_call` image digests, and
    absence of host filesystem paths."""
    ir_text = lowered.as_text()
    module = lowered.compiler_ir(dialect="stablehlo")
    digests, saw_cuda = _manifest_from_mlir_module(module)
    return CompiledArtifactStats(
        ir_bytes=len(ir_text.encode()),
        image_digests=digests,
        references_cuda_target=saw_cuda,
        contains_forbidden_substrings=any(token in ir_text for token in forbidden),
    )


def _opaque_kind_for(primitive_name: str) -> int | None:
    return {
        "pjit": 0,
        "jit": 0,
        "custom_vjp_call": 1,
        "custom_vjp_call_jaxpr": 1,
        "custom_jvp_call": 2,
        "remat2": 3,
        "checkpoint": 3,
        "scan": 4,
        "cond": 5,
        "while": 6,
        "dew_marked_call": 7,
        "ffi_call": 8,
    }.get(primitive_name)


def _opt_enum_str(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, enum.Enum):
        return f"{type(value).__qualname__}:{value.name}"
    return str(value)


_AxisToken = tuple[str, str | int]
_ConstToken = tuple[str, str | int, bool]


def _write_framed(buf: bytearray, tag: bytes, payload: bytes) -> None:
    buf.extend(tag)
    buf.extend(struct.pack("<I", len(payload)))
    buf.extend(payload)


def _scalar_const_memo_tag(value, nid: int) -> tuple:
    if value is None:
        return ("none",)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("int", value)
    if type(value) is float:
        return ("float", struct.pack("<d", value) if not math.isnan(value) else _NAN_BITS)
    if type(value) is str:
        return ("str", value)
    if isinstance(value, bytes):
        return ("bytes", value)
    return ("nid", nid)


@dataclasses.dataclass(frozen=True)
class _ScannedAval:
    dtype: str
    shape: tuple[int, ...]
    weak_type: bool
    mesh_axes: tuple[tuple[_AxisToken, int, int | None], ...]
    partition_spec: tuple[tuple[_AxisToken, ...], ...]
    spec_unreduced: tuple[_AxisToken, ...]
    spec_reduced: tuple[_AxisToken, ...]
    spec_unreduced_kind: str | None
    memory_kind: str | None
    memory_space: str | None
    layout_nid: int | None
    varying_axes: tuple[_AxisToken, ...]
    manual_unreduced: tuple[_AxisToken, ...]
    manual_reduced: tuple[_AxisToken, ...]
    manual_unreduced_kind: str | None


_ParamEntry = tuple[str, bytes, int | tuple[int, ...]]


@dataclasses.dataclass(frozen=True)
class _ScannedEqn:
    prim_name: str
    in_atoms: tuple[tuple[str, int, _ConstToken | None], ...]
    out_vars: tuple[int, ...]
    param_entries: tuple[_ParamEntry, ...]
    subregion_slots: tuple[int, ...]
    effects: tuple[str, ...]
    boundary_kind: int | None
    boundary_replay_slot: int | None


@dataclasses.dataclass(frozen=True)
class _ScannedRegion:
    var_aval_slots: tuple[int, ...]
    constvars: tuple[tuple[int, _ConstToken, int], ...]
    invars: tuple[int, ...]
    out_atoms: tuple[tuple[str, int, _ConstToken | None], ...]
    eqns: tuple[_ScannedEqn, ...]
    effects: tuple[str, ...]


class _RegionEncoder:
    """Two-phase `O(V + E + B)` encoder from post-JAX-transform `ClosedJaxpr` to Rust `RegionBuilder`.

    Phase 1 scans all regions, avals, constants, and structured equation parameters into ONE shared
    `CanonSession` DAG/SCC arena (zero per-parameter finalization calls, zero recursive Python tree
    serialization), then bulk-finalizes ALL parameter roots in ONE `O(V + E + B)` Rust pass via
    `CanonSession.finalize_many_digest_bytes`.
    Phase 2 materializes resolved avals, typed injective mesh/partition/manual axis names, replay
    boundaries, and bottom-up regions into `RegionBuilder`.
    """

    def __init__(self) -> None:
        self.builder = RegionBuilder()
        self.aval_slot_map: dict[_ScannedAval, int] = {}
        self._scanned_avals: list[_ScannedAval] = []
        self._scanned_regions: list[_ScannedRegion] = []
        self.region_memo: dict[tuple[int, tuple], int] = {}
        self.replay_boundaries: list[jax_core.JaxprEqn] = []
        self.opaque_params: list = []
        self._opaque_slots: dict[int, int] = {}
        self._keepalive: list = []
        self._session_nonce: int = fresh_local_exec_key()
        self.portable: bool = True
        self._param_session = CanonSession()
        self._param_pending: list[tuple[int, object]] = []
        self._needed_param_roots: list[int] = []
        self.param_canon_stats: Mapping[str, int] = {}
        self.python_objects_visited: int = 0

    def _intern_opaque(self, opaque) -> bytes:
        """Assigns a session-unique local slot to an opaque object, retaining a strong reference
        and marking the capture nonportable so distinct same-type instances never collide."""
        self.portable = False
        oid = id(opaque)
        slot = self._opaque_slots.get(oid)
        if slot is None:
            slot = len(self.opaque_params)
            self._opaque_slots[oid] = slot
            self.opaque_params.append(opaque)
        kind = type(opaque)
        return f"{self._session_nonce}:{slot}:{kind.__module__}.{kind.__qualname__}".encode()

    def _intern_param(self, target) -> int:
        node_id, inserted = self._param_session.intern_or_alloc(id(target), 0, _NK_NULL, b"")
        if inserted:
            self._keepalive.append(target)
            self._param_pending.append((node_id, target))
        return node_id

    def _need_param_root(self, target) -> int:
        node_id = self._intern_param(target)
        self._needed_param_roots.append(node_id)
        return node_id

    def _encode_axis_token(self, axis) -> _AxisToken:
        """Encodes any hashable JAX axis name injectively without collapsing types
        (`int(1)` vs `str('1')` vs `bool(True)`)."""
        if type(axis) is bool:
            return ("s", "b:1" if axis else "b:0")
        if type(axis) is int:
            return ("s", f"i:{axis}")
        if type(axis) is str:
            return ("s", f"s:{axis}")
        if isinstance(axis, bytes):
            return ("s", f"y:{axis.hex()}")
        return ("p", self._need_param_root(axis))

    def _resolve_axis_token(self, tok: _AxisToken, digest_by_root: Mapping[int, bytes]) -> str:
        kind, payload = tok
        if kind == "s":
            assert isinstance(payload, str)
            return payload
        assert isinstance(payload, int)
        return f"c:{digest_by_root[payload].hex()}"

    def _array_fingerprint_bytes(self, array_like) -> tuple[int, bytes] | None:
        import jax
        import jax.numpy as jnp
        import numpy as np

        if isinstance(array_like, jax.Array):
            if not array_like.is_fully_addressable:
                return _NK_OBJECT, self._intern_opaque(array_like)
            if jnp.issubdtype(array_like.dtype, jax.dtypes.prng_key):
                contiguous = np.ascontiguousarray(np.asarray(jax.random.key_data(array_like)))
                dtype_name = f"prng_key:{array_like.dtype}"
            else:
                contiguous = np.ascontiguousarray(np.asarray(array_like))
                dtype_name = str(contiguous.dtype)
            fp = blake3_array_fingerprint(
                dtype_name, [int(dim) for dim in contiguous.shape], contiguous.tobytes()
            )
            return _NK_JAX_ARRAY, fp.encode()
        if isinstance(array_like, np.ndarray | np.generic):
            if isinstance(array_like, np.ndarray) and array_like.dtype.hasobject:
                return _NK_OBJECT, self._intern_opaque(array_like)
            contiguous = np.ascontiguousarray(np.asarray(array_like))
            fp = blake3_array_fingerprint(
                str(contiguous.dtype), [int(dim) for dim in contiguous.shape], contiguous.tobytes()
            )
            return _NK_NDARRAY, fp.encode()
        return None

    def _leaf_meta(self, cur) -> tuple[int, bytes] | None:
        import numpy as np

        if cur is None:
            return _NK_NULL, b""
        if type(cur) is bool:
            return _NK_BOOL, b"\x01" if cur else b"\x00"
        if type(cur) is int:
            return _NK_INT, str(cur).encode()
        if type(cur) is float:
            bits = struct.pack("<d", cur) if not math.isnan(cur) else _NAN_BITS
            return _NK_FLOAT, bits
        if type(cur) is complex:
            re_b = struct.pack("<d", cur.real) if not math.isnan(cur.real) else _NAN_BITS
            im_b = struct.pack("<d", cur.imag) if not math.isnan(cur.imag) else _NAN_BITS
            return _NK_COMPLEX, re_b + im_b
        if type(cur) is str:
            return _NK_STR, cur.encode()
        if isinstance(cur, bytes | bytearray):
            return _NK_BYTES, bytes(cur)
        if isinstance(cur, np.dtype):
            return _NK_DTYPE, str(cur).encode()
        if isinstance(cur, enum.Enum):
            tag = f"enum:{type(cur).__module__}.{type(cur).__qualname__}:{cur.name}"
            return _NK_NAMED, tag.encode()
        if isinstance(cur, type):
            return _NK_CLASS, f"{cur.__module__}.{cur.__qualname__}".encode()
        return self._array_fingerprint_bytes(cur)

    @staticmethod
    def _typed_scalar_le_bytes(value: float | complex, dtype) -> bytes:
        import numpy as np

        scalar = np.asarray(value, dtype=np.dtype(dtype))
        if scalar.dtype.byteorder == ">" or (scalar.dtype.byteorder == "=" and sys.byteorder == "big"):
            scalar = scalar.byteswap()
        return scalar.tobytes()

    def _jax_flattree_or_literal_meta(self, cur) -> tuple[int, bytes, list[int]] | None:
        from jax._src import flattree, literals

        if isinstance(cur, flattree.FTTuple):
            return _NK_RECORD, b"jax:FTTuple", [self._intern_param(e) for e in cur.elts]
        if isinstance(cur, flattree.FTSingleton):
            return _NK_RECORD, b"jax:FTSingleton", [self._intern_param(cur.val)]
        if isinstance(cur, flattree.FTStatic):
            return _NK_RECORD, b"jax:FTStatic", [self._intern_param(cur.val)]
        if isinstance(cur, flattree.FTFiltered):
            return _NK_RECORD, b"jax:FTFiltered", [self._intern_param(cur.val)]
        if isinstance(cur, flattree.FTDict):
            return _NK_RECORD, b"jax:FTDict", [
                self._intern_param(cur.keys),
                self._intern_param(cur._vals),
            ]
        if isinstance(cur, flattree.FTPyTree):
            return _NK_RECORD, b"jax:FTPyTree", [
                self._intern_param(cur.tree),
                self._intern_param(tuple(cur.vals)),
            ]
        if isinstance(cur, literals.TypedInt):
            return _NK_RECORD, b"jax:TypedInt", [
                self._intern_param(int(cur)),
                self._intern_param(cur.dtype),
            ]
        if isinstance(cur, literals.TypedFloat):
            return _NK_RECORD, b"jax:TypedFloat", [
                self._intern_param(self._typed_scalar_le_bytes(float(cur), cur.dtype)),
                self._intern_param(cur.dtype),
            ]
        if isinstance(cur, literals.TypedComplex):
            return _NK_RECORD, b"jax:TypedComplex", [
                self._intern_param(self._typed_scalar_le_bytes(complex(cur), cur.dtype)),
                self._intern_param(cur.dtype),
            ]
        kind = type(cur)
        if kind.__module__ in ("jax._src.flattree", "jax._src.util") and kind.__name__ in (
            "Either",
            "Left",
            "Right",
        ):
            if cur.is_left:
                return _NK_RECORD, b"jax:Either.Left", [self._intern_param(cur.from_left())]
            return _NK_RECORD, b"jax:Either.Right", [self._intern_param(cur.from_right())]
        return None

    def _jax_structural_meta(self, cur) -> tuple[int, bytes, list[int]] | None:
        import jax
        from jax._src import core as jax_core
        from jax._src.named_sharding import UNSPECIFIED
        from jax.core import ShapedArray
        from jax.experimental.layout import Format, Layout
        from jax.sharding import AbstractMesh, ManualAxisType, Mesh, NamedSharding, PartitionSpec

        from dew._rime import facts as rime_facts

        if cur is UNSPECIFIED:
            return _NK_NATIVE, b"jax:UNSPECIFIED", []
        if isinstance(cur, ManualAxisType):
            children = [
                self._intern_param(cur.varying),
                self._intern_param(cur.unreduced),
                self._intern_param(cur.reduced),
                self._intern_param(cur.unreduced_kind),
            ]
            return _NK_RECORD, b"jax:ManualAxisType", children
        if isinstance(cur, PartitionSpec):
            children = [
                self._intern_param(cur.partitions),
                self._intern_param(cur.unreduced),
                self._intern_param(cur.reduced),
                self._intern_param(cur.unreduced_kind),
            ]
            return _NK_RECORD, b"jax:PartitionSpec", children
        if cur is Layout.AUTO:
            return _NK_LAYOUT_AUTO, b"auto", []
        if isinstance(cur, Layout):
            children = [
                self._intern_param(cur.major_to_minor),
                self._intern_param(cur.tiling),
                self._intern_param(cur.sub_byte_element_size_in_bits),
            ]
            return _NK_RECORD, b"jax:Layout", children
        if isinstance(cur, Format):
            return _NK_FORMAT, b"jax:Format", [
                self._intern_param(cur.layout),
                self._intern_param(cur.sharding),
            ]
        if isinstance(cur, NamedSharding):
            children = [
                self._intern_param(cur.mesh),
                self._intern_param(cur.spec),
                self._intern_param(cur.memory_kind),
            ]
            return _NK_DEVICE_SHARDING, b"jax:NamedSharding", children
        if isinstance(cur, Mesh):
            sizes_node = self._param_session.alloc_node(_NK_SEQUENCE, b"mesh_sizes")
            size_children = [
                self._param_session.alloc_node(_NK_INT, str(int(cur.shape[name])).encode())
                for name in cur.axis_names
            ]
            self._param_session.set_children(sizes_node, size_children)
            children = [
                self._intern_param(cur.axis_names),
                self._intern_param(cur.axis_types),
                sizes_node,
            ]
            return _NK_DEVICE, b"jax:Mesh", children
        if isinstance(cur, AbstractMesh):
            children = [
                self._intern_param(cur.axis_sizes),
                self._intern_param(cur.axis_names),
                self._intern_param(cur.axis_types),
            ]
            return _NK_DEVICE, b"jax:AbstractMesh", children
        if isinstance(cur, ShapedArray):
            manual = cur.manual_axis_type
            manual_tuple = (
                None
                if manual is None
                else (manual.varying, manual.unreduced, manual.reduced, manual.unreduced_kind)
            )
            children = [
                self._intern_param(str(cur.dtype)),
                self._intern_param(tuple(int(d) for d in cur.shape)),
                self._intern_param(bool(cur.weak_type)),
                self._intern_param(cur.sharding),
                self._intern_param(cur.memory_space),
                self._intern_param(cur.layout),
                self._intern_param(manual_tuple),
            ]
            return _NK_RECORD, b"jax:ShapedArray", children
        if isinstance(cur, jax.tree_util.PyTreeDef):
            node = cur.node_data()
            if node is None:
                return _NK_TREE_LEAF, b"leaf", []
            node_kind, aux = node
            tag = f"{node_kind.__module__}.{node_kind.__qualname__}".encode()
            children = [self._intern_param(aux), *(self._intern_param(ch) for ch in cur.children())]
            return _NK_TREE_NODE, tag, children
        if isinstance(cur, jax.lax.DotAlgorithm):
            fields = (
                cur.lhs_precision_type,
                cur.rhs_precision_type,
                cur.accumulation_type,
                cur.lhs_component_count,
                cur.rhs_component_count,
                cur.num_primitive_operations,
                cur.allow_imprecise_accumulation,
            )
            return _NK_RECORD, b"jax:DotAlgorithm", [self._intern_param(part) for part in fields]
        if isinstance(cur, jax_core.Jaxpr):
            sub_slot = self._scan_jaxpr(cur.jaxpr, cur.consts)
            return _NK_NATIVE, f"jax:ClosedJaxpr:{sub_slot}".encode(), []
        if isinstance(cur, rime_facts.VALUE_TYPES):
            _, args = cur.__reduce__()
            tag = f"rime:{type(cur).__qualname__}".encode()
            return _NK_RECORD, tag, [self._intern_param(args)]
        return self._jax_flattree_or_literal_meta(cur)

    def _container_meta(self, cur) -> tuple[int, bytes, list[int]] | None:
        import jax

        if isinstance(cur, functools.partial):
            kind = type(cur)
            if kind not in (functools.partial, jax.tree_util.Partial):
                # Subclasses (including dataclass subclasses of Partial) may carry C-backed
                # or custom callable state; never let them fall through to dataclass reflection.
                return None
            tag = f"{kind.__module__}.{kind.__qualname__}".encode()
            children = [
                self._intern_param(cur.func),
                self._intern_param(cur.args),
                self._intern_param(cur.keywords),
            ]
            extra = cur.__dict__
            if extra:
                extra_nodes: list[int] = []
                for attr_name, attr_val in sorted(extra.items()):
                    fn_id = self._param_session.alloc_node(_NK_NAMED_FIELD, str(attr_name).encode())
                    self._param_session.set_children(fn_id, [self._intern_param(attr_val)])
                    extra_nodes.append(fn_id)
                attrs_node = self._param_session.alloc_node(_NK_RECORD, b"partial_attrs")
                self._param_session.set_children(attrs_node, extra_nodes)
                children.append(attrs_node)
            return _NK_PARTIAL, tag, children
        if isinstance(cur, tuple):
            kind = type(cur)
            tag = b"tuple" if kind is tuple else f"nt:{kind.__module__}.{kind.__qualname__}".encode()
            return _NK_SEQUENCE, tag, [self._intern_param(element) for element in cur]
        if isinstance(cur, list):
            return _NK_SEQUENCE, b"list", [self._intern_param(element) for element in cur]
        if isinstance(cur, set | frozenset):
            # Capture unordered members ONCE in the single arena; Rust `rime-canon` orders them
            # canonically from cached bottom-up Merkle digests with zero re-traversal.
            tag = b"frozenset" if isinstance(cur, frozenset) else b"set"
            return _NK_UNORDERED_SET, tag, [self._intern_param(element) for element in cur]
        if isinstance(cur, Mapping):
            kind = type(cur)
            tag = f"map:{kind.__module__}.{kind.__qualname__}".encode()
            entries: list[int] = []
            for key, entry_value in cur.items():
                entry_id = self._param_session.alloc_node(_NK_MAP_ENTRY, b"")
                self._param_session.set_children(
                    entry_id, [self._intern_param(key), self._intern_param(entry_value)]
                )
                entries.append(entry_id)
            return _NK_UNORDERED_MAP, tag, entries
        if (
            dataclasses.is_dataclass(cur)
            and not isinstance(cur, type)
            and all(base is object or dataclasses.is_dataclass(base) for base in type(cur).__mro__)
        ):
            kind = type(cur)
            tag = f"dc:{kind.__module__}.{kind.__qualname__}".encode()
            field_nodes: list[int] = []
            for field in dataclasses.fields(cur):
                fn_id = self._param_session.alloc_node(_NK_NAMED_FIELD, field.name.encode())
                self._param_session.set_children(fn_id, [self._intern_param(getattr(cur, field.name))])
                field_nodes.append(fn_id)
            return _NK_RECORD, tag, field_nodes
        return None

    def _drain_param_worklist(self) -> None:
        while self._param_pending:
            node_id, cur = self._param_pending.pop()
            self.python_objects_visited += 1
            leaf = self._leaf_meta(cur)
            if leaf is not None:
                kind_code, payload = leaf
                self._param_session.set_node_meta(node_id, kind_code, payload)
                self._param_session.set_children(node_id, [])
                continue
            # Check JAX structural types BEFORE container check (e.g., PartitionSpec vs tuple).
            structured = self._jax_structural_meta(cur) or self._container_meta(cur)
            if structured is not None:
                kind_code, payload, children = structured
                self._param_session.set_node_meta(node_id, kind_code, payload)
                self._param_session.set_children(node_id, children)
                continue
            self._param_session.set_node_meta(node_id, _NK_OBJECT, self._intern_opaque(cur))
            self._param_session.set_children(node_id, [])

    def _scan_const(self, value) -> tuple[_ConstToken, tuple]:
        import jax
        import jax.numpy as jnp
        import numpy as np

        if isinstance(value, jax.Array) and not value.is_fully_addressable:
            opaque_tag = self._intern_opaque(value)
            shape = [int(dim) for dim in value.shape]
            digest = blake3_domain_bytes(
                "dew.const.unaddressable.v1",
                f"{value.dtype}:{shape}:".encode() + opaque_tag,
            )
            return ("d", digest, False), ("d", digest, False)
        if isinstance(value, jax.Array | np.ndarray | np.generic):
            if isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
                contiguous = np.ascontiguousarray(np.asarray(jax.random.key_data(value)))
                dtype_name = f"prng_key:{value.dtype}"
            else:
                contiguous = np.ascontiguousarray(np.asarray(value))
                dtype_name = str(contiguous.dtype)
            digest = blake3_array_fingerprint(
                dtype_name,
                [int(dim) for dim in contiguous.shape],
                contiguous.tobytes(),
            )
            return ("d", digest, True), ("d", digest, True)
        nid = self._need_param_root(value)
        return ("p", nid, True), _scalar_const_memo_tag(value, nid)

    def _record_aval(self, aval: jax_core.AbstractValue) -> int:
        from jax.core import ShapedArray
        from jax.sharding import NamedSharding

        mesh_axes: list[tuple[_AxisToken, int, int | None]] = []
        partition_spec: list[tuple[_AxisToken, ...]] = []
        spec_unreduced: list[_AxisToken] = []
        spec_reduced: list[_AxisToken] = []
        spec_unreduced_kind: str | None = None
        memory_kind: str | None = None
        memory_space: str | None = None
        layout_nid: int | None = None
        varying_axes: list[_AxisToken] = []
        manual_unreduced: list[_AxisToken] = []
        manual_reduced: list[_AxisToken] = []
        manual_unreduced_kind: str | None = None

        if isinstance(aval, ShapedArray):
            dtype = str(aval.dtype)
            shape = tuple(int(dim) for dim in aval.shape)
            weak_type = bool(aval.weak_type)
            if isinstance(aval.sharding, NamedSharding):
                mesh = aval.sharding.mesh
                axis_types = mesh.axis_types
                axis_sizes = tuple(int(s) for s in mesh.axis_sizes)
                for pos, name in enumerate(mesh.axis_names):
                    raw_type = str(axis_types[pos]).lower() if pos < len(axis_types) else "auto"
                    mode = 2 if "manual" in raw_type else (1 if "explicit" in raw_type else 0)
                    size = int(axis_sizes[pos]) if pos < len(axis_sizes) else None
                    mesh_axes.append((self._encode_axis_token(name), mode, size))
                spec = aval.sharding.spec
                for dim in spec.partitions:
                    if dim is None:
                        partition_spec.append(())
                    elif isinstance(dim, tuple):
                        partition_spec.append(tuple(self._encode_axis_token(ax) for ax in dim))
                    else:
                        partition_spec.append((self._encode_axis_token(dim),))
                spec_unreduced = [self._encode_axis_token(ax) for ax in spec.unreduced]
                spec_reduced = [self._encode_axis_token(ax) for ax in spec.reduced]
                spec_unreduced_kind = _opt_enum_str(spec.unreduced_kind)
                memory_kind = aval.sharding.memory_kind
            memory_space = _opt_enum_str(aval.memory_space)
            if aval.layout is not None:
                layout_nid = self._need_param_root(aval.layout)
            manual = aval.manual_axis_type
            if manual is not None:
                varying_axes = [self._encode_axis_token(ax) for ax in manual.varying]
                manual_unreduced = [self._encode_axis_token(ax) for ax in manual.unreduced]
                manual_reduced = [self._encode_axis_token(ax) for ax in manual.reduced]
                manual_unreduced_kind = _opt_enum_str(manual.unreduced_kind)
        else:
            dtype = type(aval).__name__
            shape = ()
            weak_type = False

        scanned = _ScannedAval(
            dtype=dtype,
            shape=shape,
            weak_type=weak_type,
            mesh_axes=tuple(mesh_axes),
            partition_spec=tuple(partition_spec),
            spec_unreduced=tuple(spec_unreduced),
            spec_reduced=tuple(spec_reduced),
            spec_unreduced_kind=spec_unreduced_kind,
            memory_kind=memory_kind,
            memory_space=memory_space,
            layout_nid=layout_nid,
            varying_axes=tuple(varying_axes),
            manual_unreduced=tuple(manual_unreduced),
            manual_reduced=tuple(manual_reduced),
            manual_unreduced_kind=manual_unreduced_kind,
        )
        slot = self.aval_slot_map.get(scanned)
        if slot is None:
            slot = len(self._scanned_avals)
            self.aval_slot_map[scanned] = slot
            self._scanned_avals.append(scanned)
        return slot

    def _scan_var(self, local_vars: dict[int, int], var_aval_slots: list[int], var: jax_core.Var) -> int:
        key = id(var)
        local_vid = local_vars.get(key)
        if local_vid is None:
            local_vid = len(var_aval_slots)
            local_vars[key] = local_vid
            var_aval_slots.append(self._record_aval(var.aval))
        return local_vid

    def _scan_atom(
        self,
        local_vars: dict[int, int],
        var_aval_slots: list[int],
        atom: jax_core.Atom,
    ) -> tuple[str, int, _ConstToken | None]:
        from jax._src import core as jax_core

        if isinstance(atom, jax_core.Var):
            return ("var", self._scan_var(local_vars, var_aval_slots, atom), None)
        aval_slot = self._record_aval(atom.aval)
        const_tok, _ = self._scan_const(atom.val)
        return ("lit", aval_slot, const_tok)

    @staticmethod
    def _scan_effects(local_vars: Mapping[int, int], effects) -> tuple[str, ...]:
        from jax._src import effects as jax_effects

        if not effects:
            return ()
        encoded: list[str] = []
        for eff in effects:
            if isinstance(eff, jax_effects.JaxprInputEffect):
                inp = getattr(eff, "input", None)
                place = local_vars.get(id(inp)) if inp is not None else getattr(eff, "input_index", None)
                if place is not None:
                    encoded.append(f"in:{type(eff).__module__}.{type(eff).__qualname__}:{place}")
                    continue
            encoded.append(f"raw:{type(eff).__module__}.{type(eff).__qualname__}:{eff}")
        encoded.sort()
        return tuple(encoded)

    def _scan_jaxpr(self, jaxpr: jax_core.Jaxpr, consts: Sequence) -> int:
        from jax._src import core as jax_core

        const_tokens: list[_ConstToken] = []
        memo_parts: list[tuple] = []
        for cval in consts:
            ctok, mpart = self._scan_const(cval)
            const_tokens.append(ctok)
            memo_parts.append(mpart)
        memo_key = (id(jaxpr), tuple(memo_parts))
        cached_slot = self.region_memo.get(memo_key)
        if cached_slot is not None:
            return cached_slot
        self._keepalive.append(jaxpr)

        local_vars: dict[int, int] = {}
        var_aval_slots: list[int] = []
        constvars: list[tuple[int, _ConstToken, int]] = []
        for slot, (cvar, ctok) in enumerate(zip(jaxpr.constvars, const_tokens, strict=True)):
            local_vid = self._scan_var(local_vars, var_aval_slots, cvar)
            constvars.append((local_vid, ctok, slot))

        invars = tuple(self._scan_var(local_vars, var_aval_slots, var) for var in jaxpr.invars)
        scanned_eqns: list[_ScannedEqn] = []
        for eqn in jaxpr.eqns:
            prim_name = eqn.primitive.name
            subregion_slots: list[int] = []
            param_entries: list[_ParamEntry] = []
            for pname, pval in sorted(eqn.params.items()):
                pname_bytes = pname.encode()
                if isinstance(pval, jax_core.Jaxpr):
                    sub_idx = len(subregion_slots)
                    subregion_slots.append(self._scan_jaxpr(pval.jaxpr, pval.consts))
                    param_entries.append(("R", pname_bytes, sub_idx))
                elif (
                    isinstance(pval, tuple | list)
                    and len(pval) > 0
                    and all(isinstance(branch, jax_core.Jaxpr) for branch in pval)
                ):
                    branch_slots: list[int] = []
                    for branch in pval:
                        branch_slots.append(len(subregion_slots))
                        subregion_slots.append(self._scan_jaxpr(branch.jaxpr, branch.consts))
                    param_entries.append(("B", pname_bytes, tuple(branch_slots)))
                else:
                    param_entries.append(("P", pname_bytes, self._need_param_root(pval)))

            eqn_effects = self._scan_effects(local_vars, eqn.effects)
            okind = _opaque_kind_for(prim_name)
            replay_slot: int | None = None
            if okind is not None:
                replay_slot = len(self.replay_boundaries)
                self.replay_boundaries.append(eqn)

            in_atoms = tuple(self._scan_atom(local_vars, var_aval_slots, atom) for atom in eqn.invars)
            out_vars = tuple(self._scan_var(local_vars, var_aval_slots, var) for var in eqn.outvars)
            scanned_eqns.append(
                _ScannedEqn(
                    prim_name=prim_name,
                    in_atoms=in_atoms,
                    out_vars=out_vars,
                    param_entries=tuple(param_entries),
                    subregion_slots=tuple(subregion_slots),
                    effects=eqn_effects,
                    boundary_kind=okind,
                    boundary_replay_slot=replay_slot,
                )
            )

        out_atoms = tuple(self._scan_atom(local_vars, var_aval_slots, atom) for atom in jaxpr.outvars)
        region_effects = self._scan_effects(local_vars, jaxpr.effects)
        region_slot = len(self._scanned_regions)
        self._scanned_regions.append(
            _ScannedRegion(
                var_aval_slots=tuple(var_aval_slots),
                constvars=tuple(constvars),
                invars=invars,
                out_atoms=out_atoms,
                eqns=tuple(scanned_eqns),
                effects=region_effects,
            )
        )
        self.region_memo[memo_key] = region_slot
        return region_slot

    def _resolve_const(self, ctok: _ConstToken, digest_by_root: Mapping[int, bytes]) -> tuple[str, bool]:
        kind, payload, addressable = ctok
        if kind == "d":
            assert isinstance(payload, str)
            return payload, addressable
        assert isinstance(payload, int)
        return blake3_domain_bytes("dew.const.scalar.v1", digest_by_root[payload]), addressable

    def _finalize_param_roots(self) -> dict[int, bytes]:
        self._drain_param_worklist()
        # Preserve exact deterministic program-occurrence order (never arena allocation order!).
        ordered_roots = list(dict.fromkeys(self._needed_param_roots))
        if not ordered_roots:
            self.param_canon_stats = {
                "version": CANON_VERSION,
                "nodes_visited": 0,
                "edges_visited": 0,
                "acyclic_nodes": 0,
                "cyclic_nodes": 0,
                "encoded_bytes": 0,
                "sort_comparisons": 0,
                "unordered_cyclic_tie": 0,
            }
            return {}
        digests, stats = self._param_session.finalize_many_digest_bytes(ordered_roots)
        self.param_canon_stats = dict(stats)
        if stats.get("unordered_cyclic_tie", 0):
            # Never promote arbitrary iteration order into a portable key when cyclic unordered
            # keys tie structurally: keep execution strictly local via the session nonce.
            self.portable = False
            nonce_bytes = struct.pack("<Q", self._session_nonce)
            return {
                root: bytes.fromhex(blake3_domain_bytes("dew.canon.local_tie.v4", nonce_bytes + digest))
                for root, digest in zip(ordered_roots, digests, strict=True)
            }
        return dict(zip(ordered_roots, digests, strict=True))

    def _materialize_avals(self, digest_by_root: Mapping[int, bytes]) -> list[int]:
        resolved_aval_cache: dict[tuple, int] = {}
        aval_slot_to_id: list[int] = []
        for av in self._scanned_avals:
            mesh_axes = [
                (self._resolve_axis_token(tok, digest_by_root), mode, size)
                for tok, mode, size in av.mesh_axes
            ]
            partition_spec = [
                [self._resolve_axis_token(tok, digest_by_root) for tok in dim]
                for dim in av.partition_spec
            ]
            spec_unreduced = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.spec_unreduced
            )
            spec_reduced = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.spec_reduced
            )
            varying_axes = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.varying_axes
            )
            manual_unreduced = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.manual_unreduced
            )
            manual_reduced = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.manual_reduced
            )
            layout_bytes = b"" if av.layout_nid is None else digest_by_root[av.layout_nid]
            aval_key = (
                av.dtype,
                av.shape,
                av.weak_type,
                tuple(mesh_axes),
                tuple(tuple(d) for d in partition_spec),
                tuple(spec_unreduced),
                tuple(spec_reduced),
                av.spec_unreduced_kind,
                av.memory_kind,
                av.memory_space,
                layout_bytes,
                tuple(varying_axes),
                tuple(manual_unreduced),
                tuple(manual_reduced),
                av.manual_unreduced_kind,
            )
            rust_aval_id = resolved_aval_cache.get(aval_key)
            if rust_aval_id is None:
                rust_aval_id = self.builder.add_aval(
                    av.dtype,
                    list(av.shape),
                    av.weak_type,
                    mesh_axes,
                    partition_spec,
                    varying_axes,
                    av.memory_kind,
                    spec_unreduced,
                    spec_reduced,
                    av.spec_unreduced_kind,
                    av.memory_space,
                    layout_bytes,
                    manual_unreduced,
                    manual_reduced,
                    av.manual_unreduced_kind,
                )
                resolved_aval_cache[aval_key] = rust_aval_id
            aval_slot_to_id.append(rust_aval_id)
        return aval_slot_to_id

    @staticmethod
    def _encode_eqn_params(
        param_entries: tuple[_ParamEntry, ...],
        digest_by_root: Mapping[int, bytes],
    ) -> str:
        scalar_params = bytearray()
        for tag, pname_bytes, payload in param_entries:
            if tag == "R":
                assert isinstance(payload, int)
                _write_framed(scalar_params, b"R", pname_bytes + struct.pack("<I", payload))
            elif tag == "B":
                assert isinstance(payload, tuple)
                encoded_slots = pname_bytes + b":" + b",".join(str(slot).encode() for slot in payload)
                _write_framed(scalar_params, b"B", encoded_slots)
            else:
                assert isinstance(payload, int)
                _write_framed(scalar_params, b"K", pname_bytes)
                _write_framed(scalar_params, b"V", digest_by_root[payload])
        return blake3_domain_bytes("dew.eqn.params.v1", bytes(scalar_params))

    def _resolve_atoms(
        self,
        atoms: tuple[tuple[str, int, _ConstToken | None], ...],
        local_var_ids: list[int],
        aval_slot_to_id: list[int],
        digest_by_root: Mapping[int, bytes],
    ) -> list[tuple[str, int, str | None]]:
        resolved: list[tuple[str, int, str | None]] = []
        for kind, slot_ref, ctok in atoms:
            if kind == "var":
                resolved.append(("var", local_var_ids[slot_ref], None))
            else:
                assert ctok is not None
                ldig, _ = self._resolve_const(ctok, digest_by_root)
                resolved.append(("lit", aval_slot_to_id[slot_ref], ldig))
        return resolved

    def _materialize_regions(
        self,
        aval_slot_to_id: list[int],
        digest_by_root: Mapping[int, bytes],
    ) -> list[int]:
        region_slot_to_id: list[int] = []
        for reg in self._scanned_regions:
            local_var_ids = [self.builder.add_var(aval_slot_to_id[slot]) for slot in reg.var_aval_slots]
            constvars: list[tuple[int, str, bool, int]] = []
            for local_vid, ctok, slot in reg.constvars:
                cdigest, addressable = self._resolve_const(ctok, digest_by_root)
                constvars.append((local_var_ids[local_vid], cdigest, addressable, slot))
            invars = [local_var_ids[var_slot] for var_slot in reg.invars]

            eqns_encoded = []
            for eqn in reg.eqns:
                params_digest = self._encode_eqn_params(eqn.param_entries, digest_by_root)
                boundary_id: int | None = None
                if eqn.boundary_kind is not None and eqn.boundary_replay_slot is not None:
                    boundary_id = self.builder.add_boundary(
                        eqn.boundary_kind, eqn.prim_name, params_digest, eqn.boundary_replay_slot
                    )
                in_atoms = self._resolve_atoms(eqn.in_atoms, local_var_ids, aval_slot_to_id, digest_by_root)
                out_vars = [local_var_ids[var_slot] for var_slot in eqn.out_vars]
                subregions = [region_slot_to_id[sub_slot] for sub_slot in eqn.subregion_slots]
                eqns_encoded.append(
                    (
                        eqn.prim_name,
                        in_atoms,
                        out_vars,
                        params_digest,
                        list(eqn.effects),
                        subregions,
                        boundary_id,
                    )
                )

            out_atoms = self._resolve_atoms(reg.out_atoms, local_var_ids, aval_slot_to_id, digest_by_root)
            region_id = self.builder.add_region(
                constvars, invars, out_atoms, eqns_encoded, list(reg.effects)
            )
            region_slot_to_id.append(region_id)
        return region_slot_to_id

    def finalize_into_builder(self, root_slot: int) -> int:
        """Runs ONE bulk `CanonSession.finalize_many_digest_bytes` pass across all captured params
        and materializes resolved avals, boundaries, and regions into `self.builder`."""
        digest_by_root = self._finalize_param_roots()
        aval_slot_to_id = self._materialize_avals(digest_by_root)
        region_slot_to_id = self._materialize_regions(aval_slot_to_id, digest_by_root)
        return region_slot_to_id[root_slot]


def capture_closed_jaxpr(
    closed: jax_core.Jaxpr,
    *,
    numerics_policy: str = "default",
    unsized_mesh: bool = True,
) -> CapturedRegion:
    """Captures a post-JAX-transform `ClosedJaxpr` directly into Rust `RegionBuilder` (arena-indexed
    typed Region DAG) in `O(V + E + B)` and returns a `CapturedRegion` retaining the exact replay
    boundary table, opaque parameter table, portability status, and single-pass canonicalization stats.

    Preserves closed constant bindings, effects, nested `Manual`/`Explicit`/`Auto` mesh axes with
    injective typed axis identities, full placement/layout/memory-space/manual-axis identity, and
    opaque call/AD boundaries without StableHLO round-tripping.
    """
    encoder = _RegionEncoder()
    root_slot = encoder._scan_jaxpr(closed.jaxpr, closed.consts)
    root_id = encoder.finalize_into_builder(root_slot)
    sem_key = encoder.builder.semantic_key(root_id, numerics_policy, unsized_mesh)
    return CapturedRegion(
        builder=encoder.builder,
        root_region_id=root_id,
        semantic_key=sem_key,
        replay_boundaries=tuple(encoder.replay_boundaries),
        opaque_params=tuple(encoder.opaque_params),
        portable=encoder.portable,
        param_canon_stats=encoder.param_canon_stats,
        python_objects_visited=encoder.python_objects_visited,
    )
