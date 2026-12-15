"""Static type stubs for Rime (`_rime`), Dew's native Rust PyO3 compiler core."""

from collections.abc import Sequence
from typing import TypedDict

CANON_VERSION: int
REGION_IR_VERSION: int
BUNDLE_SCHEMA_VERSION: int
LAUNCH_ABI_VERSION: int
CUDA_TARGET_NAME: str
CPU_ABI_TARGET_NAME: str
GEMM_BF16_LEAF_SYMBOL: str
GEMM_LEAF_TILE: int
GEMM_LEAF_SMEM_BYTES: int
FLAG_ACCUMULATE_INPLACE: int
FLAG_TRANSPOSE_A: int
FLAG_TRANSPOSE_B: int

class PtxasProbe(TypedDict):
    version: tuple[int, int, int]
    build_id: str
    binary_blake3: str

class KernelCubinDict(TypedDict):
    name: str
    registers: int
    frame_bytes: int
    min_stack_bytes: int
    static_smem_bytes: int
    max_threads: tuple[int, int, int] | None

class SassAuditDict(TypedDict):
    local_loads: int
    local_stores: int
    has_spills: bool
    uses_tmem: bool
    setmaxnreg_ops: int
    wgmma_ops: int
    tcgen05_ops: int

class AssembledCubinDict(TypedDict):
    target_sm: str
    cubin: bytes
    cubin_blake3: str
    elf_flags: int
    assembler_version: tuple[int, int, int]
    assembler_build_id: str
    assembler_binary_blake3: str
    kernels: list[KernelCubinDict]
    notes: list[tuple[str, str]]
    sass: SassAuditDict | None

class CubinInspectDict(TypedDict):
    elf_flags: int
    kernels: list[KernelCubinDict]

class FfiProbeSnapshot(TypedDict):
    instantiate_calls: int
    initialize_calls: int
    execute_calls: int
    record_calls: int
    record_create_calls: int
    record_update_calls: int
    kernel_registry_v0_6_found: bool
    record_v0_7_found: bool
    kernel_registry_already_loaded_hits: int
    donated_alias_verified_calls: int

class CanonSession:
    def __init__(self) -> None: ...
    def intern_or_alloc(
        self, obj_key: int, policy_ctx: int, kind: int, payload: bytes
    ) -> tuple[int, bool]: ...
    def alloc_node(self, kind: int, payload: bytes) -> int: ...
    def set_node_meta(self, node_id: int, kind: int, payload: bytes) -> None: ...
    def set_children(self, node_id: int, children: Sequence[int]) -> None: ...
    def finalize(self, root_id: int) -> tuple[str, dict[str, int]]: ...

class RegionBuilder:
    def __init__(self) -> None: ...
    def add_aval(
        self,
        dtype: str,
        shape: Sequence[int],
        weak_type: bool,
        mesh_axes: Sequence[tuple[str, int, int | None]],
        partition_spec: Sequence[Sequence[str]],
        varying_axes: Sequence[str],
        memory_kind: str | None,
    ) -> int: ...
    def add_var(self, aval_id: int) -> int: ...
    def add_boundary(
        self, kind_code: int, target_name: str, payload_digest_hex: str, replay_slot: int
    ) -> int: ...
    def add_region(
        self,
        constvars: Sequence[tuple[int, str, bool, int]],
        invars: Sequence[int],
        outvars: Sequence[tuple[str, int, str | None]],
        eqns: Sequence[
            tuple[
                str,
                Sequence[tuple[str, int, str | None]],
                Sequence[int],
                str,
                Sequence[str],
                Sequence[int],
                int | None,
            ]
        ],
        effects: Sequence[str],
    ) -> int: ...
    def semantic_key(
        self, root_region: int, numerics_policy: str, unsized_mesh: bool
    ) -> str: ...

def blake3_array_fingerprint(dtype: str, shape: Sequence[int], raw_bytes: bytes) -> str: ...
def blake3_domain_bytes(domain: str, data: bytes) -> str: ...
def derive_target_artifact_key(
    semantic_key_hex: str,
    target_sm: str,
    target_facts_digest_hex: str,
    schedule_digest_hex: str,
    options_digest_hex: str,
    launch_abi_version: int,
    bundle_schema_version: int,
    rule_revision: int,
    assembler_version: tuple[int, int, int],
    assembler_build_id: str,
    assembler_binary_blake3_hex: str,
    assembler_flags: Sequence[str],
) -> str: ...
def fresh_local_exec_key() -> int: ...
def emit_gemm_bf16_leaf(target_sm: str) -> str: ...
def probe_ptxas_binary(ptxas_path: str, flags: Sequence[str]) -> PtxasProbe: ...
def assemble_and_inspect(
    ptx: str,
    target_sm: str,
    ptxas_path: str,
    scratch_dir: str,
    extra_flags: Sequence[str],
    nvdisasm_path: str | None = None,
) -> AssembledCubinDict: ...
def inspect_cubin_bytes(cubin: bytes) -> CubinInspectDict: ...
def install_verified_image(
    cubin: bytes,
    recipe_key_hex: str,
    target_sm: str,
    entry_symbol: str,
    smem_bytes: int,
    reg_count: int = 0,
    frame_bytes: int = 0,
    uses_pdl: bool = False,
    required_features: int = 0,
) -> str: ...
def encode_launch_descriptor(
    image_digest_hex: str,
    recipe_key_hex: str,
    target_sm: str,
    entry_symbol: str,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    cluster: tuple[int, int, int],
    smem_bytes: int,
    flags: int,
    num_inputs: int,
    num_outputs: int,
) -> str: ...
def extract_ir_image_digests(ir_text: str) -> list[str]: ...
def export_kernel_bundle(digest_hexes: Sequence[str]) -> bytes: ...
def install_kernel_bundle(bundle_bytes: bytes) -> int: ...
def inspect_kernel_bundle(bundle_bytes: bytes) -> tuple[int, list[str]]: ...
def clear_image_registry() -> None: ...
def image_registry_count() -> int: ...
def ffi_handler_capsule(target_name: str) -> object: ...
def reset_ffi_probe() -> None: ...
def ffi_probe_snapshot() -> FfiProbeSnapshot: ...
