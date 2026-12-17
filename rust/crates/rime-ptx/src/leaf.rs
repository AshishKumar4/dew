//! Vertical Slice #1 BF16 GEMM leaf kernel emitted directly as pure-Rust PTX.
//!
//! Scalar global-load + dynamic SMEM-tiled (`16x16`) + FP32 FMA leaf kernel targeting explicit
//! CUDA SM architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`).
//! Supports row-major / transposed operands, donated in-place accumulation (`C += A @ B`), and a
//! 64-byte aligned by-value `HostValue` metadata struct with full 64-bit dimensions/strides and
//! overflow-free K-tile iteration (`cluster = (0, 0, 0)`). This leaf qualifies the base XLA FFI
//! launch/dedup/bundle/record ABI across all CUDA SMs; Hopper/Blackwell TMA `CUtensorMap` +
//! cluster launch qualification lives in Stage 4.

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

/// By-value 64-byte host metadata struct passed to `rime_gemm_bf16_leaf` as an XLA FFI `HostValue`.
///
/// Preserves full 64-bit matrix extents and strides (`m`, `n`, `k`, `lda`, `ldb`, `ldc`) so
/// contracting or outer dimensions at or above `2^32` never truncate across the ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct GemmLeafMeta {
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lda: u64,
    pub ldb: u64,
    pub ldc: u64,
    pub flags: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(std::mem::size_of::<GemmLeafMeta>() == 64);
    assert!(std::mem::align_of::<GemmLeafMeta>() == 16);
    assert!(std::mem::offset_of!(GemmLeafMeta, m) == 0);
    assert!(std::mem::offset_of!(GemmLeafMeta, n) == 8);
    assert!(std::mem::offset_of!(GemmLeafMeta, k) == 16);
    assert!(std::mem::offset_of!(GemmLeafMeta, lda) == 24);
    assert!(std::mem::offset_of!(GemmLeafMeta, ldb) == 32);
    assert!(std::mem::offset_of!(GemmLeafMeta, ldc) == 40);
    assert!(std::mem::offset_of!(GemmLeafMeta, flags) == 48);
};

/// Overflow-free 64-bit K-tile iteration step mirroring the PTX `LOOP_K` transition.
///
/// Given current tile base `k0 < k`, returns `(remaining, next_k0)` where `remaining = k - k0 >= 1`
/// bounds lane offsets (`lane < remaining` iff `k0 + lane < k`, without overflowing `k0 + lane`),
/// and `next_k0 = Some(k0 + tile)` iff `remaining > tile` (strictly `< k <= u64::MAX`), else `None`.
#[inline]
pub const fn next_k_tile(k0: u64, k: u64, tile: u64) -> Option<(u64, Option<u64>)> {
    if k0 >= k || tile == 0 {
        return None;
    }
    let rem = k - k0;
    let next = if rem > tile { Some(k0 + tile) } else { None };
    Some((rem, next))
}

/// Emits pure-Rust PTX source for `rime_gemm_bf16_leaf` targeting an explicit CUDA `TargetSm`.
pub fn emit_gemm_bf16_leaf_ptx(target: TargetSm) -> Result<String, PtxError> {
    let arch = target
        .ptx_arch_name()
        .ok_or(FactsError::NotCudaTarget { target })?;
    let (isa_major, isa_minor) = target
        .min_ptx_isa()
        .ok_or(FactsError::NotCudaTarget { target })?;

    // Emit clean SSA-style PTX with 64-bit dimensions/strides, overflow-free remaining-K tiling,
    // 32-bit shared offsets, strength-reduced tile pointers, zero local memory/spills
    // (`frame_bytes == 0`), and explicit `.maxntid 16, 16, 1`. All arithmetic accumulates in FP32
    // with a single RN conversion to BF16 on store.
    let ptx = format!(
        r#".version {isa_major}.{isa_minor}
.target {arch}
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry {sym}(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .align 16 .b8 param_meta[64]
)
.maxntid 16, 16, 1
{{
    .reg .pred %p<12>;
    .reg .b16 %h<6>;
    .reg .b32 %r<24>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<18>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];

    ld.param.u64 %rd3, [param_meta + 0];   // M
    ld.param.u64 %rd4, [param_meta + 8];   // N
    ld.param.u64 %rd5, [param_meta + 16];  // K
    ld.param.u64 %rd6, [param_meta + 24];  // lda
    ld.param.u64 %rd7, [param_meta + 32];  // ldb
    ld.param.u64 %rd8, [param_meta + 40];  // ldc
    ld.param.u32 %r0,  [param_meta + 48];  // flags

    mov.u32 %r1, %tid.x;                   // tx in [0, 16)
    mov.u32 %r2, %tid.y;                   // ty in [0, 16)
    mov.u32 %r3, %ctaid.x;                 // bx (N tile)
    mov.u32 %r4, %ctaid.y;                 // by (M tile)

    cvt.u64.u32 %rd9, %r4;
    shl.b64 %rd9, %rd9, 4;
    cvt.u64.u32 %rd10, %r2;
    add.u64 %rd9, %rd9, %rd10;             // row = (u64)by * 16 + (u64)ty

    cvt.u64.u32 %rd11, %r3;
    shl.b64 %rd11, %rd11, 4;
    cvt.u64.u32 %rd12, %r1;
    add.u64 %rd11, %rd11, %rd12;           // col = (u64)bx * 16 + (u64)tx

    and.b32 %r5, %r0, 2;                   // transpose_a
    setp.ne.u32 %p1, %r5, 0;
    and.b32 %r6, %r0, 4;                   // transpose_b
    setp.ne.u32 %p2, %r6, 0;

    // 32-bit shared memory base offset (`tile_a` at +0 [512 B], `tile_b` at +512 [512 B]).
    mov.u64 %rd17, smem;
    cvt.u32.u64 %r7, %rd17;                // smem_base (u32)

    // Thread's SMEM write offset: smem_base + (ty * 16 + tx) * 2
    shl.b32 %r8, %r2, 4;
    add.u32 %r8, %r8, %r1;
    shl.b32 %r8, %r8, 1;
    add.u32 %r8, %r7, %r8;                 // wr_a = &smem_a[ty][tx] (wr_b = wr_a + 512)

    // Strength-reduced inner-loop read bases:
    //   rd_a_base = smem_base + ty * 32      (step +2 per kk)
    //   rd_b_base = smem_base + 512 + tx * 2 (step +32 per kk)
    shl.b32 %r9, %r2, 5;
    add.u32 %r9, %r7, %r9;                 // rd_a_base
    shl.b32 %r10, %r1, 1;
    add.u32 %r10, %r7, %r10;
    add.u32 %r10, %r10, 512;               // rd_b_base

    mov.f32 %f0, 0f00000000;               // acc = 0.0f
    mov.u64 %rd13, 0;                      // k0 = 0
    setp.eq.u64 %p0, %rd5, 0;
    @%p0 bra LOOP_K_END;

LOOP_K:
    // Invariant: k0 < K, so rem = K - k0 >= 1 without underflow; comparing lane < rem guards
    // k0 + lane < K without ever wrapping even at K == u64::MAX.
    sub.u64 %rd14, %rd5, %rd13;            // rem = K - k0

    // Load A[row, k0 + tx] -> smem_a[ty][tx]
    cvt.u64.u32 %rd15, %r1;                // (u64)tx
    setp.lt.u64 %p3, %rd9, %rd3;           // row < M
    setp.lt.u64 %p4, %rd15, %rd14;         // tx < rem
    and.pred %p3, %p3, %p4;
    mov.b16 %h0, 0;
    @!%p3 bra SKIP_LOAD_A;
    add.u64 %rd15, %rd13, %rd15;           // ka = k0 + tx (< K)
    @%p1 bra A_TRANSPOSED;
    mul.lo.u64 %rd16, %rd9, %rd6;          // row * lda
    add.u64 %rd16, %rd16, %rd15;           // + ka
    bra A_ADDR_DONE;
A_TRANSPOSED:
    mul.lo.u64 %rd16, %rd15, %rd6;         // ka * lda
    add.u64 %rd16, %rd16, %rd9;            // + row
A_ADDR_DONE:
    shl.b64 %rd16, %rd16, 1;               // * sizeof(bf16)
    add.u64 %rd16, %rd0, %rd16;
    ld.global.u16 %h0, [%rd16];
SKIP_LOAD_A:
    st.shared.u16 [%r8], %h0;

    // Load B[k0 + ty, col] -> smem_b[ty][tx]
    cvt.u64.u32 %rd15, %r2;                // (u64)ty
    setp.lt.u64 %p5, %rd15, %rd14;         // ty < rem
    setp.lt.u64 %p6, %rd11, %rd4;          // col < N
    and.pred %p5, %p5, %p6;
    mov.b16 %h1, 0;
    @!%p5 bra SKIP_LOAD_B;
    add.u64 %rd15, %rd13, %rd15;           // kb = k0 + ty (< K)
    @%p2 bra B_TRANSPOSED;
    mul.lo.u64 %rd16, %rd15, %rd7;         // kb * ldb
    add.u64 %rd16, %rd16, %rd11;           // + col
    bra B_ADDR_DONE;
B_TRANSPOSED:
    mul.lo.u64 %rd16, %rd11, %rd7;         // col * ldb
    add.u64 %rd16, %rd16, %rd15;           // + kb
B_ADDR_DONE:
    shl.b64 %rd16, %rd16, 1;               // * sizeof(bf16)
    add.u64 %rd16, %rd1, %rd16;
    ld.global.u16 %h1, [%rd16];
SKIP_LOAD_B:
    st.shared.u16 [%r8 + 512], %h1;

    bar.sync 0;

    // Inner K-tile dot product: kk in [0, 16), strength-reduced shared pointers (zero address-reg bloat).
    mov.u32 %r11, 0;
    mov.u32 %r12, %r9;                     // cur_a = rd_a_base
    mov.u32 %r13, %r10;                    // cur_b = rd_b_base
LOOP_KK:
    setp.ge.u32 %p7, %r11, 16;
    @%p7 bra LOOP_KK_END;

    ld.shared.u16 %h2, [%r12];
    ld.shared.u16 %h3, [%r13];

    // Exact BF16 -> FP32 bit promotion (shift left 16 bits).
    cvt.u32.u16 %r14, %h2;
    shl.b32 %r14, %r14, 16;
    mov.b32 %f1, %r14;

    cvt.u32.u16 %r15, %h3;
    shl.b32 %r15, %r15, 16;
    mov.b32 %f2, %r15;

    fma.rn.f32 %f0, %f1, %f2, %f0;

    add.u32 %r12, %r12, 2;
    add.u32 %r13, %r13, 32;
    add.u32 %r11, %r11, 1;
    bra LOOP_KK;
LOOP_KK_END:

    bar.sync 0;
    setp.le.u64 %p0, %rd14, 16;            // rem <= 16 -> final tile finished
    @%p0 bra LOOP_K_END;
    add.u64 %rd13, %rd13, 16;              // k0 += 16 (guaranteed < K <= u64::MAX)
    bra LOOP_K;
LOOP_K_END:

    // Bounds check output C[row, col].
    setp.lt.u64 %p8, %rd9, %rd3;           // row < M
    setp.lt.u64 %p9, %rd11, %rd4;          // col < N
    and.pred %p8, %p8, %p9;
    @!%p8 bra DONE;

    mul.lo.u64 %rd16, %rd9, %rd8;          // row * ldc
    add.u64 %rd16, %rd16, %rd11;           // + col
    shl.b64 %rd16, %rd16, 1;               // * sizeof(bf16)
    add.u64 %rd16, %rd2, %rd16;

    // Optional in-place accumulation (`flags & 1`).
    and.b32 %r16, %r0, 1;
    setp.ne.u32 %p10, %r16, 0;
    @!%p10 bra STORE_OUT;
    ld.global.u16 %h4, [%rd16];
    cvt.u32.u16 %r17, %h4;
    shl.b32 %r17, %r17, 16;
    mov.b32 %f3, %r17;
    add.f32 %f0, %f0, %f3;

STORE_OUT:
    cvt.rn.bf16.f32 %h5, %f0;
    st.global.u16 [%rd16], %h5;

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
    fn emits_distinct_target_headers_and_terminates_overflow_free_at_u32_and_u64_boundaries() {
        let p90 = emit_gemm_bf16_leaf_ptx(TargetSm::Sm90a).unwrap();
        let p100 = emit_gemm_bf16_leaf_ptx(TargetSm::Sm100a).unwrap();
        let p103 = emit_gemm_bf16_leaf_ptx(TargetSm::Sm103a).unwrap();
        assert!(p90.contains(".version 8.0\n.target sm_90a\n"));
        assert!(p100.contains(".version 8.6\n.target sm_100a\n"));
        assert!(p103.contains(".version 8.8\n.target sm_103a\n"));
        assert!(emit_gemm_bf16_leaf_ptx(TargetSm::TpuV6e).is_err());

        // Verify the exact overflow-free K-tile step arithmetic across 0, small, u32::MAX, 2^32,
        // and u64::MAX boundaries (no wrapping on k0 + 16 or k0 + lane).
        let tile = u64::from(GEMM_LEAF_TILE);
        assert_eq!(next_k_tile(0, 0, tile), None);
        assert_eq!(next_k_tile(0, 1, tile), Some((1, None)));
        assert_eq!(next_k_tile(0, 16, tile), Some((16, None)));
        assert_eq!(next_k_tile(0, 17, tile), Some((17, Some(16))));
        assert_eq!(next_k_tile(16, 17, tile), Some((1, None)));

        for k in [
            u64::from(u32::MAX),
            1u64 << 32,
            (1u64 << 32) + 17,
            u64::MAX - 15,
            u64::MAX,
        ] {
            let last_tile_base = ((k - 1) / tile) * tile;
            let (rem, next) = next_k_tile(last_tile_base, k, tile).expect("final tile valid");
            assert!(rem >= 1 && rem <= tile);
            assert_eq!(next, None, "final tile at k={k} must terminate without wrapping");
            // Every valid lane in the final tile stays strictly below k without overflow.
            for lane in 0..tile {
                if lane < rem {
                    assert_eq!(last_tile_base.checked_add(lane).unwrap(), last_tile_base + lane);
                    assert!(last_tile_base + lane < k);
                }
            }
            if last_tile_base >= tile {
                let prev_base = last_tile_base - tile;
                let (prev_rem, prev_next) =
                    next_k_tile(prev_base, k, tile).expect("penultimate tile valid");
                assert!(prev_rem > tile);
                assert_eq!(prev_next, Some(last_tile_base));
            }
        }
    }
}
