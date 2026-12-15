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
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import _rime

if TYPE_CHECKING:
    import jax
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
export_kernel_bundle = _rime.export_kernel_bundle
install_kernel_bundle = _rime.install_kernel_bundle
inspect_kernel_bundle = _rime.inspect_kernel_bundle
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


@dataclasses.dataclass(frozen=True)
class CompiledArtifactStats:
    """Structured size, digest, and host-path-leak audit of a lowered/compiled XLA artifact."""

    ir_bytes: int
    image_digests: tuple[str, ...]
    references_cuda_target: bool
    contains_forbidden_substrings: bool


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
    """Whether the pinned JAX runtime accepted the `record` stage in `register_ffi_target`."""
    registered()
    return _CUDA_RECORD_STAGE_REGISTERED


def _register_bundle(name: str, platform: str, *, include_record: bool) -> bool:
    import jax

    capsule = _rime.ffi_handler_capsule(name)
    # Register all execution stages explicitly so XLA invokes INSTANTIATE, PREPARE, INITIALIZE,
    # EXECUTE (and RECORD on CUDA when supported by the pinned JAX wheel).
    stages: dict[str, object] = {
        "instantiate": capsule,
        "prepare": capsule,
        "initialize": capsule,
        "execute": capsule,
    }
    if include_record:
        stages["record"] = capsule
    try:
        jax.ffi.register_ffi_target(name, stages, platform=platform, api_version=1)
        return include_record
    except (TypeError, ValueError):
        if include_record:
            stages.pop("record", None)
            jax.ffi.register_ffi_target(name, stages, platform=platform, api_version=1)
            return False
        raise


@functools.cache
def registered() -> None:
    """Registers Dew's Rust XLA FFI targets once per process (`dew.kernel_wheels` entry point)."""
    global _CUDA_RECORD_STAGE_REGISTERED
    _CUDA_RECORD_STAGE_REGISTERED = _register_bundle(CUDA_TARGET_NAME, "CUDA", include_record=True)
    _register_bundle(CPU_ABI_TARGET_NAME, "cpu", include_record=False)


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
        f"tile={GEMM_LEAF_TILE};smem={GEMM_LEAF_SMEM_BYTES}".encode(),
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
    compiled_image: CompiledKernelImage | None = None,
    ptxas_path: str | None = None,
    scratch_dir: str | None = None,
) -> jax.Array:
    """Invokes the Vertical Slice #1 BF16 GEMM leaf through XLA FFI with content-addressed dedup.

    Call sites carry only a ~130 B `rime_launch_desc` attribute (full 32-byte `image_digest` +
    launch metadata); XLA's `input_layouts`, `output_layouts`, and `input_output_aliases` remain
    authoritative.
    """
    import jax
    import jax.numpy as jnp

    registered()
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"gemm_bf16_leaf expects rank-2 operands, got {a.shape} and {b.shape}")
    if a.dtype != jnp.bfloat16 or b.dtype != jnp.bfloat16:
        raise ValueError(f"gemm_bf16_leaf expects bfloat16 operands, got {a.dtype} and {b.dtype}")

    m, k = a.shape
    k_b, n = b.shape
    if k != k_b:
        raise ValueError(f"gemm_bf16_leaf contracting dimension mismatch: {a.shape} vs {b.shape}")

    image = (
        compiled_image
        if compiled_image is not None
        else compile_gemm_bf16_leaf(target_sm, ptxas_path=ptxas_path, scratch_dir=scratch_dir)
    )
    if image_registry_count() == 0:
        primary = image.kernels[0]
        install_verified_image(
            image.cubin,
            image.recipe_key,
            target_sm,
            GEMM_BF16_LEAF_SYMBOL,
            GEMM_LEAF_SMEM_BYTES,
            primary.registers,
            primary.frame_bytes,
            uses_pdl=False,
            required_features=0,
        )

    flags = 0
    if c_init is not None:
        if c_init.shape != (m, n) or c_init.dtype != jnp.bfloat16:
            raise ValueError(f"c_init must be bfloat16[{(m, n)}], got {c_init.dtype}[{c_init.shape}]")
        flags |= FLAG_ACCUMULATE_INPLACE
    if transpose_a:
        flags |= FLAG_TRANSPOSE_A
    if transpose_b:
        flags |= FLAG_TRANSPOSE_B

    grid = (math.ceil(n / GEMM_LEAF_TILE), math.ceil(m / GEMM_LEAF_TILE), 1)
    block = (GEMM_LEAF_TILE, GEMM_LEAF_TILE, 1)
    operands: tuple[jax.Array, ...] = (a, b) if c_init is None else (a, b, c_init)

    a_layout = (0, 1) if transpose_a else (1, 0)
    b_layout = (0, 1) if transpose_b else (1, 0)
    c_layout = (1, 0)
    in_layouts = (a_layout, b_layout) if c_init is None else (a_layout, b_layout, c_layout)
    aliases = {2: 0} if c_init is not None else None

    launch_desc = encode_launch_descriptor(
        image.image_digest,
        image.recipe_key,
        target_sm,
        GEMM_BF16_LEAF_SYMBOL,
        grid,
        block,
        (0, 0, 0),
        GEMM_LEAF_SMEM_BYTES,
        flags,
        len(operands),
        1,
    )
    target_name = CUDA_TARGET_NAME if platform.lower() in ("cuda", "gpu") else CPU_ABI_TARGET_NAME
    call = jax.ffi.ffi_call(
        target_name,
        jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        input_layouts=in_layouts,
        output_layouts=c_layout,
        input_output_aliases=aliases,
    )
    return call(*operands, rime_launch_desc=launch_desc)


def bundle_for_compiled(compiled: jax.stages.Compiled) -> bytes | None:
    """Builds the deduplicated atomic `KernelBundle` (multiplicity == 1 per digest) for all Dew Rust
    kernels referenced by `compiled`, or `None` when `compiled` invokes none."""
    ir_text = compiled.as_text()
    if not ir_text:
        return None
    digests = extract_ir_image_digests(ir_text)
    if not digests:
        return None
    return export_kernel_bundle(digests)


def lowered_artifact_stats(
    lowered: jax.stages.Lowered,
    forbidden: Sequence[str] = (),
) -> CompiledArtifactStats:
    """Inspects a lowered StableHLO artifact's byte size, referenced image digests, and absence of
    host filesystem paths."""
    ir_text = lowered.as_text()
    return CompiledArtifactStats(
        ir_bytes=len(ir_text.encode()),
        image_digests=tuple(extract_ir_image_digests(ir_text)),
        references_cuda_target=CUDA_TARGET_NAME in ir_text,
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


def _encode_param_value(value) -> bytes:
    """Deterministically encodes an equation parameter or literal scalar without relying on `repr()`
    or host object addresses."""
    import numpy as np
    from jax.sharding import Mesh, NamedSharding

    parts: list[bytes] = []
    stack: list = [value]
    while stack:
        cur = stack.pop()
        if cur is None:
            parts.append(b"N")
        elif type(cur) is bool:
            parts.append(b"B1" if cur else b"B0")
        elif type(cur) is int:
            parts.append(f"I{cur}".encode())
        elif type(cur) is float:
            parts.append(f"F{cur.hex()}".encode())
        elif type(cur) is complex:
            parts.append(f"C{cur.real.hex()}|{cur.imag.hex()}".encode())
        elif type(cur) is str:
            raw = cur.encode()
            parts.append(f"S{len(raw)}:".encode() + raw)
        elif type(cur) is bytes:
            parts.append(f"Y{len(cur)}:".encode() + cur)
        elif isinstance(cur, enum.Enum):
            parts.append(f"E{type(cur).__module__}.{type(cur).__qualname__}:{cur.name}".encode())
        elif isinstance(cur, np.dtype):
            parts.append(f"D{cur}".encode())
        elif isinstance(cur, (np.ndarray, np.generic)):
            contiguous = np.ascontiguousarray(np.asarray(cur))
            fp = blake3_array_fingerprint(
                str(contiguous.dtype), [int(dim) for dim in contiguous.shape], contiguous.tobytes()
            )
            parts.append(f"A{fp}".encode())
        elif isinstance(cur, (tuple, list)):
            tag = b"T" if isinstance(cur, tuple) else b"L"
            parts.append(tag + f"{len(cur)}".encode())
            stack.extend(reversed(cur))
        elif isinstance(cur, (set, frozenset)):
            parts.append(f"Q{len(cur)}".encode())
            parts.extend(sorted((_encode_param_value(member) for member in cur), reverse=True))
        elif isinstance(cur, Mapping):
            parts.append(f"M{len(cur)}".encode())
            for map_key, map_val in sorted(cur.items(), key=lambda pair: str(pair[0]), reverse=True):
                stack.append(map_val)
                stack.append(map_key)
        elif isinstance(cur, type):
            parts.append(f"K{cur.__module__}.{cur.__qualname__}".encode())
        elif isinstance(cur, NamedSharding):
            mesh_axes, pspec, mem_kind = _sharding_axes(cur)
            parts.append(f"SH{mesh_axes}|{pspec}|{mem_kind}".encode())
        elif isinstance(cur, Mesh):
            axes = [
                (str(name), str(kind))
                for name, kind in zip(cur.axis_names, cur.axis_types, strict=False)
            ]
            parts.append(f"MS{axes}".encode())
        else:
            kind = type(cur)
            parts.append(f"O{kind.__module__}.{kind.__qualname__}".encode())
    return b"\0".join(parts)


def _digest_region_const(value) -> tuple[str, bool]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    if isinstance(value, jax.Array) and not value.is_fully_addressable:
        shape = [int(dim) for dim in value.shape]
        return blake3_domain_bytes("dew.const.unaddressable.v1", f"{value.dtype}:{shape}".encode()), False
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
    return blake3_domain_bytes("dew.const.scalar.v1", _encode_param_value(value)), True


class _RegionEncoder:
    """Encodes a post-JAX-transform `ClosedJaxpr` directly into Rust `RegionBuilder`."""

    def __init__(self) -> None:
        self.builder = RegionBuilder()
        self.aval_cache: dict[tuple, int] = {}
        self.var_ids: dict[int, int] = {}
        self.replay_boundaries: list[jax_core.JaxprEqn] = []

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

    def intern_var(self, var: jax_core.Var) -> int:
        key = id(var)
        if key not in self.var_ids:
            self.var_ids[key] = self.builder.add_var(self.intern_aval(var.aval))
        return self.var_ids[key]

    def encode_atom(self, atom: jax_core.Atom) -> tuple[str, int, str | None]:
        from jax._src import core as jax_core

        if isinstance(atom, jax_core.Var):
            return ("var", self.intern_var(atom), None)
        aval_id = self.intern_aval(atom.aval)
        lit_digest, _ = _digest_region_const(atom.val)
        return ("lit", aval_id, lit_digest)

    def encode_jaxpr(self, jaxpr: jax_core.Jaxpr, consts: Sequence) -> int:
        from jax._src import core as jax_core

        constvars: list[tuple[int, str, bool, int]] = []
        for slot, (cvar, cval) in enumerate(zip(jaxpr.constvars, consts, strict=True)):
            vid = self.intern_var(cvar)
            cdigest, addressable = _digest_region_const(cval)
            constvars.append((vid, cdigest, addressable, slot))

        invars = [self.intern_var(var) for var in jaxpr.invars]
        eqns_encoded = []
        for eqn in jaxpr.eqns:
            prim_name = eqn.primitive.name
            subregions: list[int] = []
            scalar_params: list[bytes] = []
            for pname, pval in sorted(eqn.params.items()):
                if isinstance(pval, jax_core.Jaxpr):
                    subregions.append(self.encode_jaxpr(pval.jaxpr, pval.consts))
                elif isinstance(pval, tuple) and all(
                    isinstance(branch, jax_core.Jaxpr) for branch in pval
                ):
                    subregions.extend(self.encode_jaxpr(branch.jaxpr, branch.consts) for branch in pval)
                else:
                    scalar_params.append(pname.encode() + b"=" + _encode_param_value(pval))

            params_digest = blake3_domain_bytes("dew.eqn.params.v1", b"\0".join(scalar_params))
            eqn_effects = sorted(str(eff) for eff in eqn.effects)
            boundary_id: int | None = None
            okind = _opaque_kind_for(prim_name)
            if okind is not None:
                slot = len(self.replay_boundaries)
                self.replay_boundaries.append(eqn)
                boundary_id = self.builder.add_boundary(okind, prim_name, params_digest, slot)

            in_atoms = [self.encode_atom(atom) for atom in eqn.invars]
            out_vars = [self.intern_var(var) for var in eqn.outvars]
            eqns_encoded.append(
                (prim_name, in_atoms, out_vars, params_digest, eqn_effects, subregions, boundary_id)
            )

        out_atoms = [self.encode_atom(atom) for atom in jaxpr.outvars]
        region_effects = sorted(str(eff) for eff in jaxpr.effects)
        return self.builder.add_region(constvars, invars, out_atoms, eqns_encoded, region_effects)


def capture_closed_jaxpr(
    closed: jax_core.Jaxpr,
    *,
    numerics_policy: str = "default",
    unsized_mesh: bool = True,
) -> tuple[RegionBuilder, int, str]:
    """Captures a post-JAX-transform `ClosedJaxpr` directly into Rust `RegionBuilder` (arena-indexed
    typed Region DAG) and returns `(builder, root_region_id, semantic_key_hex)`.

    Preserves closed constant bindings, effects, nested `Manual`/`Explicit`/`Auto` mesh axes,
    manual variance (`pvary`/VMA), and opaque call/AD boundaries without StableHLO round-tripping.
    """
    encoder = _RegionEncoder()
    root_id = encoder.encode_jaxpr(closed.jaxpr, closed.consts)
    sem_key = encoder.builder.semantic_key(root_id, numerics_policy, unsized_mesh)
    return encoder.builder, root_id, sem_key
