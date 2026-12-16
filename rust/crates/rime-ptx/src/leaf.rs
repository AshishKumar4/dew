//! Vertical Slice #1 BF16 GEMM leaf kernel emitted directly as pure-Rust PTX.
//!
//! Scalar global-load + dynamic SMEM-tiled (`16x16`) + FP32 FMA leaf kernel targeting explicit
//! CUDA SM architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`).
//! Supports row-major / transposed operands, donated in-place accumulation (`C += A @ B`), and a
//! 32-byte aligned by-value `HostValue` metadata struct with `cluster = (0, 0, 0)`. This leaf
//! qualifies the base XLA FFI launch/dedup/bundle/record ABI across all CUDA SMs; Hopper/Blackwell
//! TMA `CUtensorMap` + cluster launch qualification lives in Stage 4.

use rime_facts::{FactsError, TargetSm};

use crate::PtxError;

/// Entry symbol of the Vertical Slice #1 BF16 GEMM leaf kernel.
pub const GEMM_BF16_LEAF_SYMBOL: &str = "rime_gemm_bf16_leaf";

/// Tile edge length (`16x16` threads per block = 256 threads, 1024 B dynamic SMEM).
pub const GEMM_LEAF_TILE: u32 = 16;

/// Dynamic shared memory bytes required by `rime_gemm_bf16_leaf` (2 x 16x16 bf16 tiles = 1024 B).
pub const GEMM_LEAF_SMEM_BYTES: u32 = 2 * GEMM_LEAF_TILE * GEMM_LEAF_TILE * 2;

/// Flag bits in `GemmLeafMeta::flags`.
pub const FLAG_ACCUMULATE_INPLACE: u32 = 1 << 0;
pub const FLAG_TRANSPOSE_A: u32 = 1 << 1;
pub const FLAG_TRANSPOSE_B: u32 = 1 << 2;

/// By-value 32-byte host metadata struct passed to `rime_gemm_bf16_leaf` as an XLA FFI `HostValue`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct GemmLeafMeta {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lda: u32,
    pub ldb: u32,
    pub ldc: u32,
    pub flags: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(std::mem::size_of::<GemmLeafMeta>() == 32);
    assert!(std::mem::align_of::<GemmLeafMeta>() == 16);
};

/// Emits pure-Rust PTX source for `rime_gemm_bf16_leaf` targeting an explicit CUDA `TargetSm`.
pub fn emit_gemm_bf16_leaf_ptx(target: TargetSm) -> Result<String, PtxError> {
    let arch = target
        .ptx_arch_name()
        .ok_or(FactsError::NotCudaTarget { target })?;
    let (isa_major, isa_minor) = target
        .min_ptx_isa()
        .ok_or(FactsError::NotCudaTarget { target })?;

    // Emit clean SSA-style PTX with 32-bit shared offsets, strength-reduced tile pointers,
    // zero local memory/spills (`frame_bytes == 0`), and explicit `.maxntid 16, 16, 1`.
    // All arithmetic accumulates in FP32 with a single RN conversion to BF16 on store.
    let ptx = format!(
        r#".version {isa_major}.{isa_minor}
.target {arch}
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {sym}(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .align 16 .b8 param_meta[32]
)
.maxntid 16, 16, 1
{{
    .reg .pred %p<12>;
    .reg .b16 %h<6>;
    .reg .b32 %r<36>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];

    ld.param.u32 %r0, [param_meta + 0];   // M
    ld.param.u32 %r1, [param_meta + 4];   // N
    ld.param.u32 %r2, [param_meta + 8];   // K
    ld.param.u32 %r3, [param_meta + 12];  // lda
    ld.param.u32 %r4, [param_meta + 16];  // ldb
    ld.param.u32 %r5, [param_meta + 20];  // ldc
    ld.param.u32 %r6, [param_meta + 24];  // flags

    mov.u32 %r7, %tid.x;                  // tx in [0, 16)
    mov.u32 %r8, %tid.y;                  // ty in [0, 16)
    mov.u32 %r9, %ctaid.x;                // bx (N tile)
    mov.u32 %r10, %ctaid.y;               // by (M tile)

    shl.b32 %r11, %r10, 4;                // row_base = by * 16
    add.u32 %r12, %r11, %r8;              // row = by * 16 + ty
    shl.b32 %r13, %r9, 4;                 // col_base = bx * 16
    add.u32 %r14, %r13, %r7;              // col = bx * 16 + tx

    and.b32 %r15, %r6, 2;                 // transpose_a
    setp.ne.u32 %p1, %r15, 0;
    and.b32 %r16, %r6, 4;                 // transpose_b
    setp.ne.u32 %p2, %r16, 0;

    // 32-bit shared memory base offset (`tile_a` at +0 [512 B], `tile_b` at +512 [512 B]).
    mov.u64 %rd3, smem;
    cvt.u32.u64 %r17, %rd3;               // smem_base (u32)

    // Thread's SMEM write offset: smem_base + (ty * 16 + tx) * 2
    shl.b32 %r18, %r8, 4;
    add.u32 %r18, %r18, %r7;
    shl.b32 %r18, %r18, 1;
    add.u32 %r18, %r17, %r18;             // wr_a = &smem_a[ty][tx] (wr_b = wr_a + 512)

    // Strength-reduced inner-loop read bases:
    //   rd_a_base = smem_base + ty * 32      (step +2 per kk)
    //   rd_b_base = smem_base + 512 + tx * 2 (step +32 per kk)
    shl.b32 %r25, %r8, 5;
    add.u32 %r25, %r17, %r25;             // rd_a_base
    shl.b32 %r26, %r7, 1;
    add.u32 %r26, %r17, %r26;
    add.u32 %r26, %r26, 512;              // rd_b_base

    mov.f32 %f0, 0f00000000;              // acc = 0.0f
    mov.u32 %r19, 0;                      // k0 = 0

LOOP_K:
    setp.ge.u32 %p0, %r19, %r2;
    @%p0 bra LOOP_K_END;

    // Load A[row, k0 + tx] -> smem_a[ty][tx]
    add.u32 %r20, %r19, %r7;              // ka = k0 + tx
    setp.lt.u32 %p3, %r12, %r0;
    setp.lt.u32 %p4, %r20, %r2;
    and.pred %p3, %p3, %p4;
    mov.b16 %h0, 0;
    @!%p3 bra SKIP_LOAD_A;
    @%p1 bra A_TRANSPOSED;
    mul.wide.u32 %rd4, %r12, %r3;         // (u64)row * (u64)lda
    cvt.u64.u32 %rd7, %r20;               // (u64)ka
    bra A_ADDR_DONE;
A_TRANSPOSED:
    mul.wide.u32 %rd4, %r20, %r3;         // (u64)ka * (u64)lda
    cvt.u64.u32 %rd7, %r12;               // (u64)row
A_ADDR_DONE:
    add.u64 %rd4, %rd4, %rd7;
    shl.b64 %rd4, %rd4, 1;                // * sizeof(bf16)
    add.u64 %rd4, %rd0, %rd4;
    ld.global.u16 %h0, [%rd4];
SKIP_LOAD_A:
    st.shared.u16 [%r18], %h0;

    // Load B[k0 + ty, col] -> smem_b[ty][tx]
    add.u32 %r22, %r19, %r8;              // kb = k0 + ty
    setp.lt.u32 %p5, %r22, %r2;
    setp.lt.u32 %p6, %r14, %r1;
    and.pred %p5, %p5, %p6;
    mov.b16 %h1, 0;
    @!%p5 bra SKIP_LOAD_B;
    @%p2 bra B_TRANSPOSED;
    mul.wide.u32 %rd5, %r22, %r4;         // (u64)kb * (u64)ldb
    cvt.u64.u32 %rd7, %r14;               // (u64)col
    bra B_ADDR_DONE;
B_TRANSPOSED:
    mul.wide.u32 %rd5, %r14, %r4;         // (u64)col * (u64)ldb
    cvt.u64.u32 %rd7, %r22;               // (u64)kb
B_ADDR_DONE:
    add.u64 %rd5, %rd5, %rd7;
    shl.b64 %rd5, %rd5, 1;                // * sizeof(bf16)
    add.u64 %rd5, %rd1, %rd5;
    ld.global.u16 %h1, [%rd5];
SKIP_LOAD_B:
    st.shared.u16 [%r18 + 512], %h1;

    bar.sync 0;

    // Inner K-tile dot product: kk in [0, 16), strength-reduced shared pointers (zero address-reg bloat).
    mov.u32 %r24, 0;
    mov.u32 %r27, %r25;                   // cur_a = rd_a_base
    mov.u32 %r28, %r26;                   // cur_b = rd_b_base
LOOP_KK:
    setp.ge.u32 %p7, %r24, 16;
    @%p7 bra LOOP_KK_END;

    ld.shared.u16 %h2, [%r27];
    ld.shared.u16 %h3, [%r28];

    // Exact BF16 -> FP32 bit promotion (shift left 16 bits).
    cvt.u32.u16 %r29, %h2;
    shl.b32 %r29, %r29, 16;
    mov.b32 %f1, %r29;

    cvt.u32.u16 %r30, %h3;
    shl.b32 %r30, %r30, 16;
    mov.b32 %f2, %r30;

    fma.rn.f32 %f0, %f1, %f2, %f0;

    add.u32 %r27, %r27, 2;
    add.u32 %r28, %r28, 32;
    add.u32 %r24, %r24, 1;
    bra LOOP_KK;
LOOP_KK_END:

    bar.sync 0;
    add.u32 %r19, %r19, 16;
    bra LOOP_K;
LOOP_K_END:

    // Bounds check output C[row, col].
    setp.lt.u32 %p8, %r12, %r0;
    setp.lt.u32 %p9, %r14, %r1;
    and.pred %p8, %p8, %p9;
    @!%p8 bra DONE;

    mul.wide.u32 %rd6, %r12, %r5;         // (u64)row * (u64)ldc
    cvt.u64.u32 %rd7, %r14;               // (u64)col
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 1;                // * sizeof(bf16)
    add.u64 %rd6, %rd2, %rd6;

    // Optional in-place accumulation (`flags & 1`).
    and.b32 %r32, %r6, 1;
    setp.ne.u32 %p10, %r32, 0;
    @!%p10 bra STORE_OUT;
    ld.global.u16 %h4, [%rd6];
    cvt.u32.u16 %r33, %h4;
    shl.b32 %r33, %r33, 16;
    mov.b32 %f3, %r33;
    add.f32 %f0, %f0, %f3;

STORE_OUT:
    cvt.rn.bf16.f32 %h5, %f0;
    st.global.u16 [%rd6], %h5;

DONE:
    ret;
}}
"#,
        sym = GEMM_BF16_LEAF_SYMBOL
    );
    Ok(ptx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_distinct_target_headers_for_hopper_and_blackwell() {
        let p90 = emit_gemm_bf16_leaf_ptx(TargetSm::Sm90a).unwrap();
        let p100 = emit_gemm_bf16_leaf_ptx(TargetSm::Sm100a).unwrap();
        let p103 = emit_gemm_bf16_leaf_ptx(TargetSm::Sm103a).unwrap();
        assert!(p90.contains(".version 8.0\n.target sm_90a\n"));
        assert!(p100.contains(".version 8.6\n.target sm_100a\n"));
        assert!(p103.contains(".version 8.8\n.target sm_103a\n"));
        assert!(!p90.contains("mad.lo.u32"), "global A/B/C indexing must stay 64-bit");
        assert!(p90.contains("mul.wide.u32 %rd4") && p90.contains("shl.b64 %rd4, %rd4, 1"));
        assert!(emit_gemm_bf16_leaf_ptx(TargetSm::TpuV6e).is_err());
    }
}
