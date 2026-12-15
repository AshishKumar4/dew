//! Content-addressed `KernelBundle` wire codec and compact HLO `LaunchDescriptor`.
//!
//! Design invariants:
//! - Call sites inside HLO/StableHLO carry ONLY a tiny `LaunchDescriptor` (~130 bytes) with a
//!   full 32-byte `image_digest` and minimal launch facts. Zero CUBIN bytes, zero filesystem
//!   paths, and zero process handles appear in HLO.
//! - One `KernelBundle` travels atomically alongside the serialized executable (`ahead.Executable`),
//!   storing each unique CUBIN image at most ONCE (multiplicity == 1 per full digest).
//! - `KernelBundle::decode_and_verify` validates magic, version, framing, ELF64 header, and full
//!   32-byte BLAKE3 digest for EVERY blob before any image enters `ImageRegistry`.

use std::collections::BTreeMap;

use rime_canon::framing::{from_hex, to_hex};
use rime_facts::TargetSm;

use crate::FfiError;

/// Provisional bundle wire schema version (unfrozen until Stage 4 Hopper/Blackwell TMA+cluster ABI proof).
pub const BUNDLE_SCHEMA_VERSION: u32 = 1;
/// Provisional launch descriptor ABI version (unfrozen until Stage 4 Hopper/Blackwell TMA+cluster ABI proof).
pub const LAUNCH_ABI_VERSION: u32 = 1;

const BUNDLE_MAGIC: &[u8; 8] = b"RIMEKB01";
const LAUNCH_MAGIC: &[u8; 4] = b"DWLD";
/// Fixed byte header before `entry_symbol` in `LaunchDescriptor` (magic + abi + 2x32B digests + sm + args/rets + 3x12B dims + smem + flags + u32 sym_len).
const LAUNCH_HEADER_BYTES: usize = 4 + 4 + 32 + 32 + 2 + 1 + 1 + 12 + 12 + 12 + 4 + 4 + 4;
const LAUNCH_CHECKSUM_BYTES: usize = 4;
const MAX_ENTRY_SYMBOL_BYTES: usize = 1024;

/// One deduplicated compiled kernel binary inside a `KernelBundle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageEntry {
    pub image_digest: [u8; 32],
    pub recipe_key: [u8; 32],
    pub target_sm: TargetSm,
    pub entry_symbol: String,
    pub smem_bytes: u32,
    pub uses_pdl: bool,
    pub required_features: u32,
    pub reg_count: u32,
    pub frame_bytes: u32,
    pub cubin: Vec<u8>,
}

impl ImageEntry {
    /// Verifies that `self.cubin` hashes to `self.image_digest` and is a valid ELF64 CUBIN.
    pub fn verify(&self) -> Result<(), FfiError> {
        let computed = *blake3::hash(&self.cubin).as_bytes();
        if computed != self.image_digest {
            return Err(FfiError::DigestMismatch {
                digest: to_hex(&self.image_digest),
                computed: to_hex(&computed),
            });
        }
        // Verify ELF64 magic and structure via `rime_ptx::cubin::inspect_cubin`.
        rime_ptx::cubin::inspect_cubin(&self.cubin)?;
        Ok(())
    }
}

/// Atomic deduplicated image bundle carried beside a serialized XLA executable.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KernelBundle {
    pub schema_version: u32,
    pub entries: BTreeMap<[u8; 32], ImageEntry>,
}

impl KernelBundle {
    pub fn new() -> Self {
        Self {
            schema_version: BUNDLE_SCHEMA_VERSION,
            entries: BTreeMap::new(),
        }
    }

    pub fn insert_verified(&mut self, entry: ImageEntry) -> Result<(), FfiError> {
        entry.verify()?;
        self.entries.insert(entry.image_digest, entry);
        Ok(())
    }

    /// Encodes the bundle with unambiguous length-delimited binary framing.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(BUNDLE_MAGIC);
        out.extend_from_slice(&self.schema_version.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());

        for entry in self.entries.values() {
            out.extend_from_slice(&entry.image_digest);
            out.extend_from_slice(&entry.recipe_key);
            out.extend_from_slice(&entry.target_sm.as_u16().to_le_bytes());
            out.push(u8::from(entry.uses_pdl));
            out.push(0); // reserved alignment byte
            out.extend_from_slice(&entry.smem_bytes.to_le_bytes());
            out.extend_from_slice(&entry.required_features.to_le_bytes());
            out.extend_from_slice(&entry.reg_count.to_le_bytes());
            out.extend_from_slice(&entry.frame_bytes.to_le_bytes());
            write_len_bytes(&mut out, entry.entry_symbol.as_bytes());
            write_len_bytes(&mut out, &entry.cubin);
        }
        out
    }

    /// Decodes a bundle and verifies EVERY entry's BLAKE3 digest and ELF64 validity before returning.
    pub fn decode_and_verify(bytes: &[u8]) -> Result<Self, FfiError> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_exact(8)?;
        if magic != BUNDLE_MAGIC {
            return Err(FfiError::InvalidBundle("bad magic header".into()));
        }
        let schema_version = cur.read_u32()?;
        if schema_version != BUNDLE_SCHEMA_VERSION {
            return Err(FfiError::InvalidBundle(format!(
                "unsupported schema_version {schema_version} (expected {BUNDLE_SCHEMA_VERSION})"
            )));
        }
        let count = cur.read_u32()? as usize;
        let mut entries = BTreeMap::new();

        for _ in 0..count {
            let image_digest = cur.read_array32()?;
            let recipe_key = cur.read_array32()?;
            let sm_code = cur.read_u16()?;
            let target_sm = TargetSm::from_u16(sm_code).ok_or_else(|| {
                FfiError::InvalidBundle(format!("unknown target_sm code {sm_code}"))
            })?;
            let uses_pdl = cur.read_u8()? != 0;
            let _reserved = cur.read_u8()?;
            let smem_bytes = cur.read_u32()?;
            let required_features = cur.read_u32()?;
            let reg_count = cur.read_u32()?;
            let frame_bytes = cur.read_u32()?;
            let sym_bytes = cur.read_len_bytes()?;
            let entry_symbol = std::str::from_utf8(sym_bytes)
                .map_err(|_| FfiError::InvalidBundle("non-utf8 entry symbol".into()))?
                .to_string();
            let cubin = cur.read_len_bytes()?.to_vec();

            let entry = ImageEntry {
                image_digest,
                recipe_key,
                target_sm,
                entry_symbol,
                smem_bytes,
                uses_pdl,
                required_features,
                reg_count,
                frame_bytes,
                cubin,
            };
            entry.verify()?;
            if entries.insert(entry.image_digest, entry).is_some() {
                return Err(FfiError::InvalidBundle(
                    "duplicate image_digest in bundle (multiplicity must be 1)".into(),
                ));
            }
        }
        if !cur.is_empty() {
            return Err(FfiError::InvalidBundle(
                "trailing bytes after bundle entries".into(),
            ));
        }

        Ok(Self {
            schema_version,
            entries,
        })
    }
}

/// Compact per-call-site launch descriptor carried as an HLO FFI attribute (`rime_launch_desc`).
/// Contains ZERO CUBIN bytes, ZERO filesystem paths, and ZERO process handles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchDescriptor {
    pub abi_version: u32,
    pub image_digest: [u8; 32],
    pub recipe_key: [u8; 32],
    pub target_sm: TargetSm,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub cluster: [u32; 3],
    pub smem_bytes: u32,
    pub flags: u32,
    pub expected_args: u8,
    pub expected_rets: u8,
    pub entry_symbol: String,
}

impl LaunchDescriptor {
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(LAUNCH_HEADER_BYTES + self.entry_symbol.len() + LAUNCH_CHECKSUM_BYTES);
        out.extend_from_slice(LAUNCH_MAGIC);
        out.extend_from_slice(&self.abi_version.to_le_bytes());
        out.extend_from_slice(&self.image_digest);
        out.extend_from_slice(&self.recipe_key);
        out.extend_from_slice(&self.target_sm.as_u16().to_le_bytes());
        out.push(self.expected_args);
        out.push(self.expected_rets);
        for v in self.grid {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.block {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.cluster {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.smem_bytes.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        let sym = self.entry_symbol.as_bytes();
        out.extend_from_slice(&(sym.len() as u32).to_le_bytes());
        out.extend_from_slice(sym);
        let checksum = blake3::hash(&out);
        out.extend_from_slice(&checksum.as_bytes()[..LAUNCH_CHECKSUM_BYTES]);
        out
    }

    pub fn encode_hex(&self) -> String {
        let raw = self.encode_bytes();
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(raw.len() * 2);
        for b in raw {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    pub fn decode_hex(hex: &str) -> Result<Self, FfiError> {
        Self::decode_hex_bytes(hex.as_bytes())
    }

    pub fn decode_hex_bytes(b: &[u8]) -> Result<Self, FfiError> {
        if b.len() % 2 != 0 {
            return Err(FfiError::InvalidLaunchDescriptor(
                "odd hex length".into(),
            ));
        }
        let mut bytes = Vec::with_capacity(b.len() / 2);
        for i in (0..b.len()).step_by(2) {
            let hi = nibble(b[i])?;
            let lo = nibble(b[i + 1])?;
            bytes.push((hi << 4) | lo);
        }
        Self::decode_bytes(&bytes)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, FfiError> {
        if bytes.len() < LAUNCH_HEADER_BYTES + LAUNCH_CHECKSUM_BYTES {
            return Err(FfiError::InvalidLaunchDescriptor(
                "truncated launch descriptor".into(),
            ));
        }
        let body_len = bytes.len() - LAUNCH_CHECKSUM_BYTES;
        let expected_sum = blake3::hash(&bytes[..body_len]);
        if &bytes[body_len..] != &expected_sum.as_bytes()[..LAUNCH_CHECKSUM_BYTES] {
            return Err(FfiError::InvalidLaunchDescriptor(
                "launch descriptor checksum mismatch".into(),
            ));
        }
        Self::decode_body(&bytes[..body_len])
    }

    pub(crate) fn decode_body(body: &[u8]) -> Result<Self, FfiError> {
        let mut cur = Cursor::new(body);
        let magic = cur.read_exact(4)?;
        if magic != LAUNCH_MAGIC {
            return Err(FfiError::InvalidLaunchDescriptor("bad launch magic".into()));
        }
        let abi_version = cur.read_u32()?;
        if abi_version != LAUNCH_ABI_VERSION {
            return Err(FfiError::InvalidLaunchDescriptor(format!(
                "unsupported launch abi_version {abi_version} (expected {LAUNCH_ABI_VERSION})"
            )));
        }
        let image_digest = cur.read_array32()?;
        let recipe_key = cur.read_array32()?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code).ok_or_else(|| {
            FfiError::InvalidLaunchDescriptor(format!("unknown target_sm code {sm_code}"))
        })?;
        let expected_args = cur.read_u8()?;
        let expected_rets = cur.read_u8()?;
        let grid = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
        let block = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
        let cluster = [cur.read_u32()?, cur.read_u32()?, cur.read_u32()?];
        let smem_bytes = cur.read_u32()?;
        let flags = cur.read_u32()?;
        let sym_len = cur.read_u32()? as usize;
        if sym_len > MAX_ENTRY_SYMBOL_BYTES {
            return Err(FfiError::InvalidLaunchDescriptor(format!(
                "entry symbol length {sym_len} exceeds limit {MAX_ENTRY_SYMBOL_BYTES}"
            )));
        }
        let sym_bytes = cur.read_exact(sym_len)?;
        let entry_symbol = std::str::from_utf8(sym_bytes)
            .map_err(|_| FfiError::InvalidLaunchDescriptor("non-utf8 entry symbol".into()))?
            .to_string();
        if !cur.is_empty() {
            return Err(FfiError::InvalidLaunchDescriptor(
                "trailing bytes in launch descriptor".into(),
            ));
        }
        Ok(Self {
            abi_version,
            image_digest,
            recipe_key,
            target_sm,
            grid,
            block,
            cluster,
            smem_bytes,
            flags,
            expected_args,
            expected_rets,
            entry_symbol,
        })
    }
}

/// Helper for parsing a 64-char hex digest into `[u8; 32]`.
pub fn parse_digest_hex(hex: &str) -> Result<[u8; 32], FfiError> {
    from_hex(hex).ok_or_else(|| FfiError::InvalidLaunchDescriptor(format!("invalid hex digest {hex:?}")))
}

fn write_len_bytes(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(data);
}

fn nibble(b: u8) -> Result<u8, FfiError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(FfiError::InvalidLaunchDescriptor("invalid hex char".into())),
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pos == self.bytes.len()
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], FfiError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| FfiError::InvalidBundle("cursor overflow".into()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| FfiError::InvalidBundle("unexpected EOF".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, FfiError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, FfiError> {
        let s = self.read_exact(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, FfiError> {
        let s = self.read_exact(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, FfiError> {
        let s = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_array32(&mut self) -> Result<[u8; 32], FfiError> {
        let s = self.read_exact(32)?;
        let mut arr = [0u8; 32];
        arr.copy_from_slice(s);
        Ok(arr)
    }

    fn read_len_bytes(&mut self) -> Result<&'a [u8], FfiError> {
        let len = self.read_u64()? as usize;
        self.read_exact(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_descriptor_roundtrip_is_compact_and_checksummed() {
        let desc = LaunchDescriptor {
            abi_version: LAUNCH_ABI_VERSION,
            image_digest: [0xab; 32],
            recipe_key: [0xcd; 32],
            target_sm: TargetSm::Sm90a,
            grid: [4, 4, 1],
            block: [16, 16, 1],
            cluster: [0, 0, 0],
            smem_bytes: 1024,
            flags: 0,
            expected_args: 2,
            expected_rets: 1,
            entry_symbol: "rime_gemm_bf16_leaf".into(),
        };
        let raw = desc.encode_bytes();
        assert!(raw.len() < 160, "launch descriptor bloated: {} B", raw.len());
        let hex = desc.encode_hex();
        let decoded = LaunchDescriptor::decode_hex(&hex).unwrap();
        assert_eq!(decoded, desc);

        // 1-bit flip fails checksum verification.
        let mut bad_raw = raw.clone();
        bad_raw[20] ^= 0x01;
        assert!(LaunchDescriptor::decode_bytes(&bad_raw).is_err());
        assert!(LaunchDescriptor::decode_bytes(&raw[..raw.len() - 1]).is_err());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn verify_launch_descriptor_roundtrip_and_bitflip_no_panic() {
        let sm_choice: u8 = kani::any();
        let target_sm = match sm_choice % 5 {
            0 => TargetSm::Sm80,
            1 => TargetSm::Sm89,
            2 => TargetSm::Sm90a,
            3 => TargetSm::Sm100a,
            _ => TargetSm::Sm103a,
        };
        let suffix: [u8; 4] = [
            b'a' + (kani::any::<u8>() % 26),
            b'a' + (kani::any::<u8>() % 26),
            b'0' + (kani::any::<u8>() % 10),
            b'0' + (kani::any::<u8>() % 10),
        ];
        let mut sym = String::from("rime_");
        sym.push_str(core::str::from_utf8(&suffix).unwrap());
        let expected_len = LAUNCH_HEADER_BYTES + sym.len() + LAUNCH_CHECKSUM_BYTES;
        let desc = LaunchDescriptor {
            abi_version: LAUNCH_ABI_VERSION,
            image_digest: [0x11u8; 32],
            recipe_key: [0x22u8; 32],
            target_sm,
            grid: [kani::any(), 1, 1],
            block: [16, 16, 1],
            cluster: [0, 0, 0],
            smem_bytes: kani::any(),
            flags: kani::any(),
            expected_args: kani::any(),
            expected_rets: kani::any(),
            entry_symbol: sym,
        };
        let raw = desc.encode_bytes();
        assert_eq!(raw.len(), expected_len);
        assert_eq!(raw.len(), 137);
        let decoded = LaunchDescriptor::decode_bytes(&raw).expect("valid frame must decode");
        assert_eq!(decoded, desc);

        // Any single-bit mutation anywhere in the encoded frame must be rejected without panicking.
        let flip_idx: usize = kani::any();
        kani::assume(flip_idx < raw.len());
        let flip_mask: u8 = 1u8 << (kani::any::<u8>() & 7);
        let mut mutated = raw;
        mutated[flip_idx] ^= flip_mask;
        assert!(LaunchDescriptor::decode_bytes(&mutated).is_err());
    }

    #[kani::proof]
    fn verify_launch_descriptor_body_arbitrary_fields_no_panic() {
        // Exercises every parse & bounds check below `decode_bytes`'s checksum gate using
        // production wire constants (`LAUNCH_MAGIC`, `LAUNCH_ABI_VERSION`, `LAUNCH_HEADER_BYTES`).
        let mut body = [0u8; LAUNCH_HEADER_BYTES + 12];
        body[0..4].copy_from_slice(LAUNCH_MAGIC);
        let abi: u32 = kani::any();
        body[4..8].copy_from_slice(&abi.to_le_bytes());
        let sm_code: u16 = kani::any();
        body[72..74].copy_from_slice(&sm_code.to_le_bytes());
        body[74] = kani::any(); // expected_args
        body[75] = kani::any(); // expected_rets
        let sym_len: u32 = kani::any();
        body[120..124].copy_from_slice(&sym_len.to_le_bytes());
        body[124] = kani::any();
        body[125] = kani::any();
        body[126] = kani::any();
        body[127] = kani::any();
        let body_len: usize = kani::any();
        kani::assume(body_len <= body.len());
        let _ = LaunchDescriptor::decode_body(&body[..body_len]);
    }

    #[kani::proof]
    fn verify_launch_descriptor_checksummed_arbitrary_no_panic() {
        // Constructs a frame with a REAL valid 4-byte BLAKE3 checksum so `decode_bytes` passes
        // checksum validation and reaches target_sm, sym_len, UTF-8, and trailing-byte checks.
        let mut buf = [0u8; LAUNCH_HEADER_BYTES + 8 + LAUNCH_CHECKSUM_BYTES];
        buf[0..4].copy_from_slice(LAUNCH_MAGIC);
        buf[4..8].copy_from_slice(&LAUNCH_ABI_VERSION.to_le_bytes());
        let sm_code: u16 = kani::any();
        buf[72..74].copy_from_slice(&sm_code.to_le_bytes());
        let sym_len: u32 = kani::any();
        buf[120..124].copy_from_slice(&sym_len.to_le_bytes());
        buf[124] = kani::any();
        buf[125] = kani::any();
        let tail_bytes: usize = kani::any();
        kani::assume(tail_bytes <= 8);
        let body_len = LAUNCH_HEADER_BYTES + tail_bytes;
        let sum = blake3::hash(&buf[..body_len]);
        buf[body_len..body_len + LAUNCH_CHECKSUM_BYTES]
            .copy_from_slice(&sum.as_bytes()[..LAUNCH_CHECKSUM_BYTES]);
        let _ = LaunchDescriptor::decode_bytes(&buf[..body_len + LAUNCH_CHECKSUM_BYTES]);
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn verify_kernel_bundle_full_header_decode_no_panic() {
        // Exact production bundle wire layout:
        // [0..8]=BUNDLE_MAGIC, [8..12]=schema_version, [12..16]=count,
        // entry 0: [16..48]=image_digest, [48..80]=recipe_key, [80..82]=sm_code,
        // [82]=uses_pdl, [83]=reserved, [84..100]=4xu32, [100..108]=sym_len.
        let mut buf = [0u8; 160];
        buf[0..8].copy_from_slice(BUNDLE_MAGIC);
        buf[8..12].copy_from_slice(&BUNDLE_SCHEMA_VERSION.to_le_bytes());
        let entry_count: u32 = kani::any();
        kani::assume(entry_count <= 2);
        buf[12..16].copy_from_slice(&entry_count.to_le_bytes());
        let sm_code: u16 = kani::any();
        buf[80..82].copy_from_slice(&sm_code.to_le_bytes());
        let sym_len: u64 = kani::any();
        buf[100..108].copy_from_slice(&sym_len.to_le_bytes());
        let len: usize = kani::any();
        kani::assume(len <= buf.len());
        let _ = KernelBundle::decode_and_verify(&buf[..len]);
    }
}
