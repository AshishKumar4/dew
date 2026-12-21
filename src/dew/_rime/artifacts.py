"""Rime compiled artifact lifecycle, CUDA toolchain resolution, XLA FFI registration, and
typed StableHLO/HLO bundle export.

Zero import-time side effects and zero top-level JAX/NumPy imports so `dew._rime` stays JAX-free
for non-JAX environments (`_dew_torch`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib.metadata
import importlib.util
import json
import os
import tempfile
import threading
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import rime as _rime

if TYPE_CHECKING:
    import jax
    import jax.export


def _default_nvdisasm() -> Path | None:
    """Lazy wrapper over `dew._devices.nvdisasm` so importing `dew._rime` stays JAX-free."""
    from dew import _devices

    return _devices.nvdisasm()

BUNDLE_SCHEMA_VERSION: int = _rime.BUNDLE_SCHEMA_VERSION
LAUNCH_ABI_VERSION: int = _rime.LAUNCH_ABI_VERSION
RIME_CORE_VERSION: str = _rime.RIME_CORE_VERSION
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

blake3_domain_bytes = _rime.blake3_domain_bytes
blake3_file = _rime.blake3_file
derive_target_artifact_key = _rime.derive_target_artifact_key
emit_gemm_bf16_leaf = _rime.emit_gemm_bf16_leaf
gemm_leaf_grid = _rime.gemm_leaf_grid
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
install_kernel_bundle_entries = _rime.install_kernel_bundle_entries
inspect_kernel_bundle_entries = _rime.inspect_kernel_bundle_entries
has_verified_image = _rime.has_verified_image

_RIME_TARGETS: frozenset[str] = frozenset({CUDA_TARGET_NAME, CPU_ABI_TARGET_NAME})
_COMPILED_MANIFESTS: weakref.WeakKeyDictionary[object, tuple[str, ...]] = weakref.WeakKeyDictionary()
_COMPILED_MANIFESTS_LOCK = threading.Lock()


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
        if m < 0 or k < 0 or k_b < 0 or n < 0:
            raise ValueError(f"gemm_bf16_leaf expects non-negative dimensions: {a_shape} vs {b_shape}")
        if k != k_b:
            raise ValueError(f"gemm_bf16_leaf contracting dimension mismatch: {a_shape} vs {b_shape}")
        grid = gemm_leaf_grid(m, n)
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
            grid=grid,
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


def resolve_cuda_tools(
    preferred_package: str | None = None,
    *,
    include_nvdisasm: bool = False,
    nvdisasm_resolver: Callable[[], Path | None] = _default_nvdisasm,
) -> tuple[Path, Path | None]:
    """Resolves the pinned `ptxas` executable from the declared installed CUDA wheel distribution
    (`nvidia.cu13` under `dewml[cuda13]` or `nvidia.cuda_nvcc` under `dewml[cuda12]`).
    Only probes `nvdisasm` via Dew's shared JAX-free `dew._devices.nvdisasm()` helper when
    `include_nvdisasm=True` so plain compilation never fails on a broken optional disassembler.
    Never hardcodes host paths and never switches assemblers by parsing errors.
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
                resolved_ptxas = ptxas.resolve()
                return resolved_ptxas, nvdisasm_resolver() if include_nvdisasm else None
    raise FileNotFoundError(
        "no pinned CUDA assembler distribution found (`nvidia.cu13` or `nvidia.cuda_nvcc`): "
        "install `dewml[cuda13]` or `dewml[cuda12]` for PTX assembly"
    )


def resolve_cuda_toolchain(
    ptxas_path: str | None = None,
    *,
    require_compiler: bool = True,
    need_nvdisasm: bool = False,
    nvdisasm_resolver: Callable[[], Path | None] = _default_nvdisasm,
) -> CudaToolchain:
    """Resolves ONE unified CUDA toolchain description (`identity`, `ptxas`, `nvdisasm`).

    `nvdisasm` is probed only when `need_nvdisasm=True` (SASS audit requests) so plain keying and
    compilation remain usable when an installed disassembler cannot report a release.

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
        explicit_path = Path(explicit)
        resolved = explicit_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"requested ptxas executable not found: {resolved}")
        identity = f"explicit_ptxas:{blake3_file(str(resolved))}"
        if declared is not None and declared != identity:
            raise ValueError(
                f"DEW_RIME_TOOLCHAIN={declared!r} does not match explicit ptxas identity {identity!r}"
            )
        nvdisasm: Path | None = None
        if need_nvdisasm:
            nvdisasm = nvdisasm_resolver()
            if nvdisasm is None:
                sibling = explicit_path.with_name("nvdisasm")
                if sibling.is_file():
                    nvdisasm = sibling.resolve()
        return CudaToolchain(identity=identity, ptxas=resolved, nvdisasm=nvdisasm)

    if declared is not None and not require_compiler:
        return CudaToolchain(identity=declared, ptxas=None, nvdisasm=None)

    from dew import _rime as _rime_pkg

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
            ptxas, nvdisasm = _rime_pkg.resolve_cuda_tools(
                preferred_package=import_pkg,
                include_nvdisasm=need_nvdisasm,
                nvdisasm_resolver=nvdisasm_resolver,
            )
            return CudaToolchain(identity=identity, ptxas=ptxas, nvdisasm=nvdisasm)

    if require_compiler:
        ptxas, nvdisasm = _rime_pkg.resolve_cuda_tools(
            include_nvdisasm=need_nvdisasm, nvdisasm_resolver=nvdisasm_resolver
        )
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
    """Syncs Rust `ImageRegistry`'s root-anchored persistent image store with JAX's configured
    persistent compilation cache (`jax_compilation_cache_dir` / `JAX_COMPILATION_CACHE_DIR`), so
    ordinary-`jit` cache hits reload verified kernel images automatically with zero paths in HLO
    while pinning the configured cache root before opening `rime_images/` handle-relative."""
    import jax

    base = jax.config.jax_compilation_cache_dir or os.environ.get("JAX_COMPILATION_CACHE_DIR") or None
    desired: tuple[str, str | None] | None = (base, "rime_images") if base else None
    if persistent_cache_location() != desired:
        if desired is not None:
            set_persistent_cache_dir(desired[0], desired[1])
        else:
            set_persistent_cache_dir(None, None)
    return str(Path(base) / "rime_images") if base else None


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
    """Verifies and atomically installs `bundle_bytes` into `ImageRegistry` in one pass, returning
    typed `KernelImageRef`s usable by compiler-free consumers without invoking `ptxas`."""
    _, entries = install_kernel_bundle_entries(bundle_bytes)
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
    nvdisasm_resolver: Callable[[], Path | None] = _default_nvdisasm,
) -> CompiledKernelImage:
    """Compiles the Vertical Slice #1 BF16 GEMM leaf to a verified CUBIN, installs it into the
    process `ImageRegistry`, and records its authenticated schedule ref under the exact resolved
    `CudaToolchain` identity."""
    sync_persistent_cache_dir()
    toolchain = resolve_cuda_toolchain(
        ptxas_path=ptxas_path,
        require_compiler=True,
        need_nvdisasm=with_sass,
        nvdisasm_resolver=nvdisasm_resolver,
    )
    assert toolchain.ptxas is not None
    resolved_ptxas = toolchain.ptxas
    resolved_nvdisasm = toolchain.nvdisasm

    if with_sass and resolved_nvdisasm is None:
        raise FileNotFoundError(
            "with_sass=True requires `nvdisasm`, but no `nvdisasm` executable was found beside "
            f"{resolved_ptxas} or via `dew._devices.nvdisasm()`"
        )

    from dew import _rime as _rime_pkg

    ptx = emit_gemm_bf16_leaf(target_sm)
    assembled = _rime_pkg.assemble_and_inspect(
        ptx,
        target_sm,
        str(resolved_ptxas),
        str(_scratch_dir(scratch_dir)),
        [],
        str(resolved_nvdisasm) if with_sass else None,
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
    if with_sass and raw_sass is None:
        raise RuntimeError(f"with_sass=True returned no SASS audit for {target_sm}")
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
        if not image.kernels:
            raise ValueError("compiled_image carries no parsed CUBIN kernel entries")
        primary = image.kernels[0]
        image_ref = image.ref
    else:
        primary = None
        image_ref = image

    if image_ref.entry_symbol != GEMM_BF16_LEAF_SYMBOL:
        raise ValueError(
            f"compiled_image entry symbol {image_ref.entry_symbol!r} is incompatible with "
            f"current leaf ABI symbol {GEMM_BF16_LEAF_SYMBOL!r}"
        )
    if image_ref.target_sm != plan.target_sm:
        raise ValueError(
            f"compiled_image target {image_ref.target_sm!r} does not match launch target {plan.target_sm!r}"
        )
    if image_ref.smem_bytes < plan.smem_bytes:
        raise ValueError(
            f"compiled_image smem_bytes={image_ref.smem_bytes} is below required {plan.smem_bytes}"
        )

    if isinstance(image, CompiledKernelImage):
        assert primary is not None
        # Idempotent per-digest installation so restoring artifact A never skips installing image B.
        if not has_verified_image(image.image_digest):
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
    typed per-instruction `HloInstructionProto` `custom-call` instructions in `compiled` (zero raw
    byte scanning, zero `as_text()` scraping).
    """
    from dew.telemetry import hlo

    with _COMPILED_MANIFESTS_LOCK:
        attached = _COMPILED_MANIFESTS.get(compiled)
    if attached is not None:
        return export_kernel_bundle(list(attached)) if attached else None

    modules = hlo.compiled_modules(compiled)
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

