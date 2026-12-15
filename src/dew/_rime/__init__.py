"""Thin Python seam over Rime (`_rime`, separate `dew-rime` distribution), Dew's native Rust compiler core.

Zero import-time side effects and zero top-level JAX/NumPy imports so `dew._rime.facts` and
`dew.nn.kernels.targets` stay JAX-free for non-JAX environments (`_dew_torch`). JAX FFI target
registration happens on first call to `registered()` (also exposed via the `dew.kernel_wheels`
entry-point group in `dew.training.ahead`).
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import importlib.util
import math
import os
import struct
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import _rime

if TYPE_CHECKING:
    import jax
    import jax.export
    from jax._src import core as jax_core
    from jax.sharding import NamedSharding

CANON_VERSION: int = _rime.CANON_VERSION
REGION_IR_VERSION: int = _rime.REGION_IR_VERSION
BUNDLE_SCHEMA_VERSION: int = _rime.BUNDLE_SCHEMA_VERSION
LAUNCH_ABI_VERSION: int = _rime.LAUNCH_ABI_VERSION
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
derive_target_artifact_key = _rime.derive_target_artifact_key
fresh_local_exec_key = _rime.fresh_local_exec_key
emit_gemm_bf16_leaf = _rime.emit_gemm_bf16_leaf
probe_ptxas_binary = _rime.probe_ptxas_binary
assemble_and_inspect = _rime.assemble_and_inspect
inspect_cubin_bytes = _rime.inspect_cubin_bytes
install_verified_image = _rime.install_verified_image
encode_launch_descriptor = _rime.encode_launch_descriptor
extract_ir_image_digests = _rime.extract_ir_image_digests
inspect_artifact_bytes = _rime.inspect_artifact_bytes
export_kernel_bundle = _rime.export_kernel_bundle
install_kernel_bundle = _rime.install_kernel_bundle
inspect_kernel_bundle = _rime.inspect_kernel_bundle
inspect_kernel_bundle_entries = _rime.inspect_kernel_bundle_entries
has_verified_image = _rime.has_verified_image
clear_image_registry = _rime.clear_image_registry
image_registry_count = _rime.image_registry_count
reset_ffi_probe = _rime.reset_ffi_probe
ffi_probe_snapshot = _rime.ffi_probe_snapshot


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
    """Structured size, digest, and host-path-leak audit of a lowered/compiled XLA artifact."""

    ir_bytes: int
    image_digests: tuple[str, ...]
    references_cuda_target: bool
    contains_forbidden_substrings: bool


@dataclasses.dataclass(frozen=True)
class CapturedRegion:
    """Post-JAX-transform Region DAG capture retaining exact replay boundaries, opaque parameter
    instances, and portability status alongside the Rust `RegionBuilder` and `SemanticKey`."""

    builder: RegionBuilder
    root_region_id: int
    semantic_key: str
    replay_boundaries: tuple[jax_core.JaxprEqn, ...]
    opaque_params: tuple
    portable: bool


def resolve_cuda_tools() -> tuple[Path, Path | None]:
    """Resolves the pinned `ptxas` (and optional `nvdisasm`) executable from the declared installed
    CUDA wheel distribution (`nvidia.cu13` under `dewml[cuda13]` or `nvidia.cuda_nvcc` under
    `dewml[cuda12]`). Never hardcodes host paths and never switches assemblers by parsing errors.
    Compiler-free consumers loading precompiled bundles never call this function."""
    for package in ("nvidia.cu13", "nvidia.cuda_nvcc"):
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


def _scratch_dir(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    configured = os.environ.get("DEW_SCRATCH_DIR")
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir())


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


@functools.cache
def compile_gemm_bf16_leaf(
    target_sm: str,
    ptxas_path: str | None = None,
    scratch_dir: str | None = None,
    *,
    with_sass: bool = False,
) -> CompiledKernelImage:
    """Compiles the Vertical Slice #1 BF16 GEMM leaf to a verified CUBIN once per `(target_sm, ptxas)`
    and installs it into the process `ImageRegistry`."""
    resolved_ptxas: Path
    resolved_nvdisasm: Path | None = None
    if ptxas_path is None:
        resolved_ptxas, resolved_nvdisasm = resolve_cuda_tools()
    else:
        resolved_ptxas = Path(ptxas_path)
        candidate_disasm = resolved_ptxas.with_name("nvdisasm")
        if candidate_disasm.is_file():
            resolved_nvdisasm = candidate_disasm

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
        else compile_gemm_bf16_leaf(target_sm, ptxas_path=ptxas_path, scratch_dir=scratch_dir)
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


def bundle_for_executable(executable_bytes: bytes | bytearray) -> bytes | None:
    """Builds the deduplicated atomic `KernelBundle` (multiplicity == 1 per digest) directly from
    serialized executable or export artifact bytes via checksum-verified binary scanning (never
    scraping `compiled.as_text()`). Fails loudly if a Rime FFI target is referenced without valid
    launch descriptors or if any referenced image digest is missing from `ImageRegistry`."""
    audit = inspect_artifact_bytes(bytes(executable_bytes))
    digests = audit["image_digests"]
    if digests:
        return export_kernel_bundle(digests)
    if audit["references_cuda_target"] or audit["references_cpu_target"]:
        raise ValueError(
            "serialized artifact references a Rime FFI target with no valid checksummed launch descriptors"
        )
    return None


def bundle_for_exported(exported: bytes | bytearray | jax.export.Exported) -> bytes | None:
    """Builds the deduplicated atomic `KernelBundle` for a `jax.export.Exported` artifact (or its
    already-serialized bytes) without invoking `as_text()`."""
    raw = bytes(exported) if isinstance(exported, (bytes, bytearray)) else bytes(exported.serialize())
    return bundle_for_executable(raw)


def lowered_artifact_stats(
    lowered: jax.stages.Lowered,
    forbidden: Sequence[str] = (),
) -> CompiledArtifactStats:
    """Inspects a lowered StableHLO artifact's byte size, referenced image digests, and absence of
    host filesystem paths."""
    ir_text = lowered.as_text()
    ir_bytes = ir_text.encode()
    audit = inspect_artifact_bytes(ir_bytes)
    return CompiledArtifactStats(
        ir_bytes=len(ir_bytes),
        image_digests=tuple(audit["image_digests"]),
        references_cuda_target=audit["references_cuda_target"],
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


def _sharding_axes(
    sharding: NamedSharding,
) -> tuple[list[tuple[str, int, int | None]], list[list[str]], str | None]:
    mesh = sharding.mesh
    axis_types = mesh.axis_types
    axis_sizes = tuple(mesh.shape[name] for name in mesh.axis_names)
    mesh_axes: list[tuple[str, int, int | None]] = []
    for pos, name in enumerate(mesh.axis_names):
        raw_type = str(axis_types[pos]).lower() if pos < len(axis_types) else "auto"
        mode = 2 if "manual" in raw_type else (1 if "explicit" in raw_type else 0)
        size = int(axis_sizes[pos]) if pos < len(axis_sizes) else None
        mesh_axes.append((str(name), mode, size))
    partition_spec: list[list[str]] = []
    for dim in sharding.spec:
        if dim is None:
            partition_spec.append([])
        elif isinstance(dim, tuple):
            partition_spec.append([str(axis) for axis in dim])
        else:
            partition_spec.append([str(dim)])
    return mesh_axes, partition_spec, sharding.memory_kind


def _aval_mesh_info(
    aval: jax_core.AbstractValue,
) -> tuple[list[tuple[str, int, int | None]], list[list[str]], list[str], str | None]:
    from jax.core import ShapedArray
    from jax.sharding import NamedSharding

    mesh_axes: list[tuple[str, int, int | None]] = []
    partition_spec: list[list[str]] = []
    varying_axes: list[str] = []
    memory_kind: str | None = None

    if isinstance(aval, ShapedArray):
        if isinstance(aval.sharding, NamedSharding):
            mesh_axes, partition_spec, memory_kind = _sharding_axes(aval.sharding)
        if aval.mat is not None:
            varying_axes = sorted(str(axis) for axis in aval.mat.varying)
    return mesh_axes, partition_spec, varying_axes, memory_kind


def _write_framed(buf: bytearray, tag: bytes, payload: bytes) -> None:
    buf.extend(tag)
    buf.extend(struct.pack("<I", len(payload)))
    buf.extend(payload)


class _RegionEncoder:
    """Encodes a post-JAX-transform `ClosedJaxpr` directly into Rust `RegionBuilder` in `O(V + E)`
    with context-qualified subregion memoization, exact replay boundary retention, and collision-free
    handling of opaque parameters."""

    def __init__(self) -> None:
        self.builder = RegionBuilder()
        self.aval_cache: dict[tuple, int] = {}
        self.region_memo: dict[tuple[int, tuple[tuple[str, bool], ...]], int] = {}
        self.replay_boundaries: list[jax_core.JaxprEqn] = []
        self.opaque_params: list = []
        self._opaque_slots: dict[int, int] = {}
        self._keepalive: list = []
        self._session_nonce: int = fresh_local_exec_key()
        self.portable: bool = True

    def _intern_opaque(self, value) -> bytes:
        """Assigns a session-unique local slot to an unknown/opaque object, retaining a strong
        reference and marking the capture nonportable so distinct same-type instances never collide."""
        self.portable = False
        oid = id(value)
        slot = self._opaque_slots.get(oid)
        if slot is None:
            slot = len(self.opaque_params)
            self._opaque_slots[oid] = slot
            self.opaque_params.append(value)
        kind = type(value)
        return f"{self._session_nonce}:{slot}:{kind.__module__}.{kind.__qualname__}".encode()

    def _encode_scalar(self, out: bytearray, cur) -> bool:
        """Encodes primitive scalars, bytes, enums, dtypes, and classes. Returns True if handled."""
        import numpy as np

        if cur is None:
            _write_framed(out, b"N", b"")
        elif type(cur) is bool:
            _write_framed(out, b"B", b"\x01" if cur else b"\x00")
        elif type(cur) is int:
            _write_framed(out, b"I", str(cur).encode())
        elif type(cur) is float:
            nan_bits = b"\x00\x00\x00\x00\x00\x00\xf8\x7f"
            _write_framed(out, b"F", struct.pack("<d", cur) if not math.isnan(cur) else nan_bits)
        elif type(cur) is complex:
            nan_bits = b"\x00\x00\x00\x00\x00\x00\xf8\x7f"
            re_b = struct.pack("<d", cur.real) if not math.isnan(cur.real) else nan_bits
            im_b = struct.pack("<d", cur.imag) if not math.isnan(cur.imag) else nan_bits
            _write_framed(out, b"C", re_b + im_b)
        elif type(cur) is str:
            _write_framed(out, b"S", cur.encode())
        elif isinstance(cur, (bytes, bytearray)):
            _write_framed(out, b"Y", bytes(cur))
        elif isinstance(cur, enum.Enum):
            tag = f"{type(cur).__module__}.{type(cur).__qualname__}:{cur.name}"
            _write_framed(out, b"E", tag.encode())
        elif isinstance(cur, np.dtype):
            _write_framed(out, b"D", str(cur).encode())
        elif isinstance(cur, type):
            _write_framed(out, b"K", f"{cur.__module__}.{cur.__qualname__}".encode())
        else:
            return False
        return True

    def _encode_array(self, out: bytearray, cur) -> bool:
        """Encodes JAX and NumPy arrays/scalars by BLAKE3 content fingerprint. Returns True if handled."""
        import jax
        import jax.numpy as jnp
        import numpy as np

        if isinstance(cur, jax.Array):
            if not cur.is_fully_addressable:
                _write_framed(out, b"O", self._intern_opaque(cur))
                return True
            if jnp.issubdtype(cur.dtype, jax.dtypes.prng_key):
                contiguous = np.ascontiguousarray(np.asarray(jax.random.key_data(cur)))
                dtype_name = f"prng_key:{cur.dtype}"
            else:
                contiguous = np.ascontiguousarray(np.asarray(cur))
                dtype_name = str(contiguous.dtype)
            fp = blake3_array_fingerprint(
                dtype_name, [int(dim) for dim in contiguous.shape], contiguous.tobytes()
            )
            _write_framed(out, b"A", fp.encode())
            return True
        if isinstance(cur, (np.ndarray, np.generic)):
            if isinstance(cur, np.ndarray) and cur.dtype.hasobject:
                _write_framed(out, b"O", self._intern_opaque(cur))
                return True
            contiguous = np.ascontiguousarray(np.asarray(cur))
            fp = blake3_array_fingerprint(
                str(contiguous.dtype), [int(dim) for dim in contiguous.shape], contiguous.tobytes()
            )
            _write_framed(out, b"A", fp.encode())
            return True
        return False

    def _encode_jax_structural(self, out: bytearray, stack: list, cur) -> bool:
        """Encodes JAX sharding, layout, abstract-value, PyTreeDef, and pure `jax._src.*` structural
        metadata containers without opaque collisions. Returns True if handled."""
        import jax
        from jax.core import ShapedArray
        from jax.experimental.layout import Layout
        from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec

        if isinstance(cur, PartitionSpec):
            _write_framed(out, b"P", b"4")
            stack.extend((cur.unreduced_kind, cur.reduced, cur.unreduced, cur.partitions))
            return True
        if cur is Layout.AUTO:
            _write_framed(out, b"LY", b"auto")
            return True
        if isinstance(cur, Layout):
            _write_framed(out, b"LY", b"3")
            stack.extend((cur.sub_byte_element_size_in_bits, cur.tiling, cur.major_to_minor))
            return True
        if isinstance(cur, NamedSharding):
            mesh_axes, pspec, mem_kind = _sharding_axes(cur)
            _write_framed(out, b"SH", f"{mesh_axes}|{pspec}|{mem_kind}".encode())
            return True
        if isinstance(cur, Mesh):
            axes = [
                (str(name), str(kind), int(cur.shape[name]))
                for name, kind in zip(cur.axis_names, cur.axis_types, strict=False)
            ]
            _write_framed(out, b"MS", str(axes).encode())
            return True
        if isinstance(cur, AbstractMesh):
            _write_framed(out, b"AM", b"3")
            stack.extend((cur.axis_types, cur.axis_names, cur.axis_sizes))
            return True
        if isinstance(cur, ShapedArray):
            aval_id = self.intern_aval(cur)
            dims = tuple(int(d) for d in cur.shape)
            _write_framed(out, b"AV", f"{aval_id}:{cur.dtype}:{dims}".encode())
            return True
        if isinstance(cur, jax.tree_util.PyTreeDef):
            node = cur.node_data()
            children = cur.children()
            if node is None:
                _write_framed(out, b"PT", b"leaf")
            else:
                node_kind, aux = node
                tag = f"{node_kind.__module__}.{node_kind.__qualname__}:{len(children)}"
                _write_framed(out, b"PT", tag.encode())
                stack.extend(reversed(children))
                stack.append(aux)
            return True
        return self._encode_jax_internal_struct(out, stack, cur)

    def _encode_jax_internal_struct(self, out: bytearray, stack: list, cur) -> bool:
        """Encodes non-callable `jax._src.*` value containers (e.g. `FlatTree` in `scan` `ft_in`/
        `ft_out`) via their defined slot/dict attributes. Any nested closure or opaque attribute
        still falls through to `_intern_opaque` and marks the capture nonportable."""
        kind = type(cur)
        if not kind.__module__.startswith("jax._src.") or callable(cur):
            return False
        names: set[str] = set()
        for cls in kind.__mro__:
            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot not in ("__dict__", "__weakref__"):
                    names.add(slot)
        inst_dict = getattr(cur, "__dict__", None)
        if isinstance(inst_dict, dict):
            names.update(inst_dict.keys())
        attrs = [(name, getattr(cur, name)) for name in sorted(names) if hasattr(cur, name)]
        if not attrs:
            return False
        _write_framed(out, b"JX", f"{kind.__module__}.{kind.__qualname__}:{len(attrs)}".encode())
        for name, val in reversed(attrs):
            stack.append(val)
            stack.append(name)
        return True

    def _encode_container(self, out: bytearray, stack: list, cur) -> bool:
        """Encodes Python containers and dataclasses deterministically. Returns True if handled."""
        if isinstance(cur, tuple):
            kind = type(cur)
            if kind is not tuple:
                _write_framed(out, b"NT", f"{kind.__module__}.{kind.__qualname__}:{len(cur)}".encode())
            else:
                _write_framed(out, b"T", str(len(cur)).encode())
            stack.extend(reversed(cur))
            return True
        if isinstance(cur, list):
            _write_framed(out, b"L", str(len(cur)).encode())
            stack.extend(reversed(cur))
            return True
        if isinstance(cur, (set, frozenset)):
            encoded_members = sorted(self.encode_param_value(member) for member in cur)
            _write_framed(out, b"Q", str(len(encoded_members)).encode())
            for item_bytes in encoded_members:
                _write_framed(out, b"q", item_bytes)
            return True
        if isinstance(cur, Mapping):
            encoded_pairs = sorted(
                (self.encode_param_value(k), self.encode_param_value(v)) for k, v in cur.items()
            )
            _write_framed(out, b"M", str(len(encoded_pairs)).encode())
            for kb, vb in encoded_pairs:
                _write_framed(out, b"k", kb)
                _write_framed(out, b"v", vb)
            return True
        if dataclasses.is_dataclass(cur) and not isinstance(cur, type):
            kind = type(cur)
            fields = dataclasses.fields(cur)
            _write_framed(out, b"DC", f"{kind.__module__}.{kind.__qualname__}:{len(fields)}".encode())
            for field in reversed(fields):
                stack.append(getattr(cur, field.name))
                stack.append(field.name)
            return True
        return False

    def encode_param_value(self, value) -> bytes:
        """Deterministically encodes an equation parameter or literal value using unambiguous
        length-delimited framing without relying on `repr()` or colliding opaque class names."""
        out = bytearray()
        stack: list = [value]
        while stack:
            cur = stack.pop()
            if (
                self._encode_scalar(out, cur)
                or self._encode_array(out, cur)
                or self._encode_container(out, stack, cur)
                or self._encode_jax_structural(out, stack, cur)
            ):
                continue
            _write_framed(out, b"O", self._intern_opaque(cur))
        return bytes(out)

    def digest_region_const(self, value) -> tuple[str, bool]:
        import jax
        import jax.numpy as jnp
        import numpy as np

        if isinstance(value, jax.Array) and not value.is_fully_addressable:
            opaque_tag = self._intern_opaque(value)
            shape = [int(dim) for dim in value.shape]
            return (
                blake3_domain_bytes(
                    "dew.const.unaddressable.v1",
                    f"{value.dtype}:{shape}:".encode() + opaque_tag,
                ),
                False,
            )
        if isinstance(value, (jax.Array, np.ndarray, np.generic)):
            if isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
                contiguous = np.ascontiguousarray(np.asarray(jax.random.key_data(value)))
                dtype_name = f"prng_key:{value.dtype}"
            else:
                contiguous = np.ascontiguousarray(np.asarray(value))
                dtype_name = str(contiguous.dtype)
            return (
                blake3_array_fingerprint(
                    dtype_name,
                    [int(dim) for dim in contiguous.shape],
                    contiguous.tobytes(),
                ),
                True,
            )
        return blake3_domain_bytes("dew.const.scalar.v1", self.encode_param_value(value)), True

    def intern_aval(self, aval: jax_core.AbstractValue) -> int:
        from jax.core import ShapedArray

        if isinstance(aval, ShapedArray):
            dtype = str(aval.dtype)
            shape = [int(dim) for dim in aval.shape]
            weak_type = bool(aval.weak_type)
        else:
            dtype = type(aval).__name__
            shape = []
            weak_type = False
        mesh_axes, partition_spec, varying_axes, memory_kind = _aval_mesh_info(aval)
        key = (
            dtype,
            tuple(shape),
            weak_type,
            tuple(mesh_axes),
            tuple(tuple(dim_axes) for dim_axes in partition_spec),
            tuple(varying_axes),
            memory_kind,
        )
        if key not in self.aval_cache:
            self.aval_cache[key] = self.builder.add_aval(
                dtype, shape, weak_type, mesh_axes, partition_spec, varying_axes, memory_kind
            )
        return self.aval_cache[key]

    def _intern_region_var(self, var_ids: dict[int, int], var: jax_core.Var) -> int:
        key = id(var)
        if key not in var_ids:
            var_ids[key] = self.builder.add_var(self.intern_aval(var.aval))
        return var_ids[key]

    def _encode_atom(
        self, var_ids: dict[int, int], atom: jax_core.Atom
    ) -> tuple[str, int, str | None]:
        from jax._src import core as jax_core

        if isinstance(atom, jax_core.Var):
            return ("var", self._intern_region_var(var_ids, atom), None)
        aval_id = self.intern_aval(atom.aval)
        lit_digest, _ = self.digest_region_const(atom.val)
        return ("lit", aval_id, lit_digest)

    def encode_jaxpr(self, jaxpr: jax_core.Jaxpr, consts: Sequence) -> int:
        from jax._src import core as jax_core

        const_digests: list[tuple[str, bool]] = [
            self.digest_region_const(cval) for cval in consts
        ]
        memo_key = (id(jaxpr), tuple(const_digests))
        cached_region = self.region_memo.get(memo_key)
        if cached_region is not None:
            return cached_region
        self._keepalive.append(jaxpr)

        var_ids: dict[int, int] = {}
        constvars: list[tuple[int, str, bool, int]] = []
        for slot, (cvar, (cdigest, addressable)) in enumerate(
            zip(jaxpr.constvars, const_digests, strict=True)
        ):
            vid = self._intern_region_var(var_ids, cvar)
            constvars.append((vid, cdigest, addressable, slot))

        invars = [self._intern_region_var(var_ids, var) for var in jaxpr.invars]
        eqns_encoded = []
        for eqn in jaxpr.eqns:
            prim_name = eqn.primitive.name
            subregions: list[int] = []
            scalar_params = bytearray()
            for pname, pval in sorted(eqn.params.items()):
                pname_bytes = pname.encode()
                if isinstance(pval, jax_core.Jaxpr):
                    sub_idx = len(subregions)
                    subregions.append(self.encode_jaxpr(pval.jaxpr, pval.consts))
                    _write_framed(scalar_params, b"R", pname_bytes + struct.pack("<I", sub_idx))
                elif (
                    isinstance(pval, (tuple, list))
                    and len(pval) > 0
                    and all(isinstance(branch, jax_core.Jaxpr) for branch in pval)
                ):
                    branch_slots: list[int] = []
                    for branch in pval:
                        branch_slots.append(len(subregions))
                        subregions.append(self.encode_jaxpr(branch.jaxpr, branch.consts))
                    payload = pname_bytes + b":" + b",".join(str(slot).encode() for slot in branch_slots)
                    _write_framed(scalar_params, b"B", payload)
                else:
                    _write_framed(scalar_params, b"K", pname_bytes)
                    _write_framed(scalar_params, b"V", self.encode_param_value(pval))

            params_digest = blake3_domain_bytes("dew.eqn.params.v1", bytes(scalar_params))
            eqn_effects = sorted(str(eff) for eff in eqn.effects)
            boundary_id: int | None = None
            okind = _opaque_kind_for(prim_name)
            if okind is not None:
                slot = len(self.replay_boundaries)
                self.replay_boundaries.append(eqn)
                boundary_id = self.builder.add_boundary(okind, prim_name, params_digest, slot)

            in_atoms = [self._encode_atom(var_ids, atom) for atom in eqn.invars]
            out_vars = [self._intern_region_var(var_ids, var) for var in eqn.outvars]
            eqns_encoded.append(
                (prim_name, in_atoms, out_vars, params_digest, eqn_effects, subregions, boundary_id)
            )

        out_atoms = [self._encode_atom(var_ids, atom) for atom in jaxpr.outvars]
        region_effects = sorted(str(eff) for eff in jaxpr.effects)
        region_id = self.builder.add_region(constvars, invars, out_atoms, eqns_encoded, region_effects)
        self.region_memo[memo_key] = region_id
        return region_id


def capture_closed_jaxpr(
    closed: jax_core.Jaxpr,
    *,
    numerics_policy: str = "default",
    unsized_mesh: bool = True,
) -> CapturedRegion:
    """Captures a post-JAX-transform `ClosedJaxpr` directly into Rust `RegionBuilder` (arena-indexed
    typed Region DAG) in `O(V + E)` and returns a `CapturedRegion` retaining the exact replay
    boundary table, opaque parameter table, and portability status.

    Preserves closed constant bindings, effects, nested `Manual`/`Explicit`/`Auto` mesh axes,
    manual variance (`pvary`/VMA), and opaque call/AD boundaries without StableHLO round-tripping.
    """
    encoder = _RegionEncoder()
    root_id = encoder.encode_jaxpr(closed.jaxpr, closed.consts)
    sem_key = encoder.builder.semantic_key(root_id, numerics_policy, unsized_mesh)
    return CapturedRegion(
        builder=encoder.builder,
        root_region_id=root_id,
        semantic_key=sem_key,
        replay_boundaries=tuple(encoder.replay_boundaries),
        opaque_params=tuple(encoder.opaque_params),
        portable=encoder.portable,
    )
