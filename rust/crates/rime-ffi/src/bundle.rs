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

/// Provisional bundle wire schema version (locks after Stage-1 ABI proof passes on pinned jaxlib).
pub const BUNDLE_SCHEMA_VERSION: u32 = 1;
pub const LAUNCH_ABI_VERSION: u32 = 1;

const BUNDLE_MAGIC: &[u8; 8] = b"RIMEKB01";
const LAUNCH_MAGIC: &[u8; 4] = b"DWLD";
const LAUNCH_MAGIC_HEX: &[u8; 8] = b"44574c44";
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

    fn decode_hex_bytes(b: &[u8]) -> Result<Self, FfiError> {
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
        let mut cur = Cursor::new(&bytes[..body_len]);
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

/// Structured manifest extraction result from raw serialized executable / export bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactManifestAudit {
    pub image_digests: Vec<[u8; 32]>,
    pub references_cuda_target: bool,
    pub references_cpu_target: bool,
    pub descriptor_sites: usize,
}

impl ArtifactManifestAudit {
    pub fn references_any_rime_target(&self) -> bool {
        self.references_cuda_target || self.references_cpu_target
    }
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn decode_hex_u32_le(hex8: &[u8]) -> Option<u32> {
    if hex8.len() != 8 {
        return None;
    }
    let mut b = [0u8; 4];
    for i in 0..4 {
        let hi = nibble(hex8[2 * i]).ok()?;
        let lo = nibble(hex8[2 * i + 1]).ok()?;
        b[i] = (hi << 4) | lo;
    }
    Some(u32::from_le_bytes(b))
}

/// Inspects raw serialized artifact bytes (`serialize_executable.serialize`, `jax.export.serialize`,
/// or StableHLO) in a single pass, verifying every `LaunchDescriptor` by exact framed length and
/// trailing 4-byte BLAKE3 checksum without scraping HLO text.
pub fn inspect_artifact_bytes(bytes: &[u8]) -> ArtifactManifestAudit {
    use crate::handler::{CPU_ABI_TARGET_NAME, CUDA_TARGET_NAME};

    let mut found = std::collections::BTreeSet::new();
    let mut descriptor_sites = 0usize;

    // 1. Scan for hex-encoded `LaunchDescriptor`s (`44574c44` = "DWLD") using exact header length
    //    so adjacent hex bytes in protobufs or MLIR bytecode never corrupt framing.
    let min_hex_len = (LAUNCH_HEADER_BYTES + LAUNCH_CHECKSUM_BYTES) * 2;
    let sym_len_hex_offset = (LAUNCH_HEADER_BYTES - 4) * 2;
    let mut i = 0usize;
    while i + min_hex_len <= bytes.len() {
        if &bytes[i..i + 8] == LAUNCH_MAGIC_HEX {
            if let Some(sym_len) = decode_hex_u32_le(&bytes[i + sym_len_hex_offset..i + sym_len_hex_offset + 8]) {
                let sym_len = sym_len as usize;
                if sym_len <= MAX_ENTRY_SYMBOL_BYTES {
                    let total_hex = (LAUNCH_HEADER_BYTES + sym_len + LAUNCH_CHECKSUM_BYTES) * 2;
                    if i + total_hex <= bytes.len()
                        && let Ok(desc) = LaunchDescriptor::decode_hex_bytes(&bytes[i..i + total_hex])
                    {
                        found.insert(desc.image_digest);
                        descriptor_sites += 1;
                        i += total_hex;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    // 2. Scan for raw binary `LaunchDescriptor`s (`DWLD`) in case an artifact stores U8 array attrs.
    let min_bin_len = LAUNCH_HEADER_BYTES + LAUNCH_CHECKSUM_BYTES;
    let sym_len_bin_offset = LAUNCH_HEADER_BYTES - 4;
    let mut j = 0usize;
    while j + min_bin_len <= bytes.len() {
        if &bytes[j..j + 4] == LAUNCH_MAGIC {
            let sym_len = u32::from_le_bytes([
                bytes[j + sym_len_bin_offset],
                bytes[j + sym_len_bin_offset + 1],
                bytes[j + sym_len_bin_offset + 2],
                bytes[j + sym_len_bin_offset + 3],
            ]) as usize;
            if sym_len <= MAX_ENTRY_SYMBOL_BYTES {
                let total_bin = LAUNCH_HEADER_BYTES + sym_len + LAUNCH_CHECKSUM_BYTES;
                if j + total_bin <= bytes.len()
                    && let Ok(desc) = LaunchDescriptor::decode_bytes(&bytes[j..j + total_bin])
                {
                    found.insert(desc.image_digest);
                    descriptor_sites += 1;
                    j += total_bin;
                    continue;
                }
            }
        }
        j += 1;
    }

    ArtifactManifestAudit {
        image_digests: found.into_iter().collect(),
        references_cuda_target: contains_subslice(bytes, CUDA_TARGET_NAME.as_bytes()),
        references_cpu_target: contains_subslice(bytes, CPU_ABI_TARGET_NAME.as_bytes()),
        descriptor_sites,
    }
}

/// Convenience wrapper extracting verified `image_digest`s from UTF-8 IR text via the single
/// checksum-verified binary scanner.
pub fn extract_digests_from_ir_text(text: &str) -> Result<Vec<[u8; 32]>, FfiError> {
    Ok(inspect_artifact_bytes(text.as_bytes()).image_digests)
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

        // Exact framed length handles immediately adjacent hex digits in binary artifacts.
        let mut artifact = Vec::new();
        artifact.extend_from_slice(b"\x00\x01rime_kernel_launch\x02");
        artifact.extend_from_slice(hex.as_bytes());
        artifact.extend_from_slice(b"deadbeef01234567");
        artifact.extend_from_slice(&raw);
        let audit = inspect_artifact_bytes(&artifact);
        assert!(audit.references_cuda_target);
        assert!(!audit.references_cpu_target);
        assert_eq!(audit.image_digests, vec![[0xab; 32]]);
        assert_eq!(audit.descriptor_sites, 2);

        // Target reference with no valid descriptor surfaces loudly.
        let broken = b"custom_call rime_kernel_launch missing_desc";
        let broken_audit = inspect_artifact_bytes(broken);
        assert!(broken_audit.references_any_rime_target());
        assert!(broken_audit.image_digests.is_empty());
    }
}
