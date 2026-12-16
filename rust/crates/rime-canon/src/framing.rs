//! Unambiguous length-delimited canonical binary framing for cryptographic digests.

/// Streaming BLAKE3 writer where every variable-length field is prefixed by its `u64` LE byte length.
pub struct DigestWriter {
    hasher: blake3::Hasher,
    bytes_written: u64,
}

impl DigestWriter {
    pub fn new(domain: &[u8]) -> Self {
        let mut writer = Self {
            hasher: blake3::Hasher::new(),
            bytes_written: 0,
        };
        writer.write_bytes(domain);
        writer
    }

    #[inline]
    pub fn write_u8(&mut self, value: u8) {
        self.hasher.update(&[value]);
        self.bytes_written += 1;
    }

    #[inline]
    pub fn write_bool(&mut self, value: bool) {
        self.write_u8(u8::from(value));
    }

    #[inline]
    pub fn write_u16(&mut self, value: u16) {
        self.hasher.update(&value.to_le_bytes());
        self.bytes_written += 2;
    }

    #[inline]
    pub fn write_u32(&mut self, value: u32) {
        self.hasher.update(&value.to_le_bytes());
        self.bytes_written += 4;
    }

    #[inline]
    pub fn write_u64(&mut self, value: u64) {
        self.hasher.update(&value.to_le_bytes());
        self.bytes_written += 8;
    }

    #[inline]
    pub fn write_i64(&mut self, value: i64) {
        self.hasher.update(&value.to_le_bytes());
        self.bytes_written += 8;
    }

    #[inline]
    pub fn write_hash32(&mut self, hash: &[u8; 32]) {
        self.hasher.update(hash);
        self.bytes_written += 32;
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        self.hasher.update(bytes);
        self.bytes_written += bytes.len() as u64;
    }

    #[inline]
    pub fn write_str(&mut self, text: &str) {
        self.write_bytes(text.as_bytes());
    }

    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    pub fn finalize(self) -> ([u8; 32], u64) {
        (*self.hasher.finalize().as_bytes(), self.bytes_written)
    }
}

/// Computes a length-delimited domain-separated BLAKE3 digest over `data`.
pub fn blake3_domain(domain: &[u8], data: &[u8]) -> [u8; 32] {
    let mut writer = DigestWriter::new(domain);
    writer.write_bytes(data);
    writer.finalize().0
}

/// Formats a 32-byte digest as lowercase hex.
pub fn to_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Parses a 64-character hex string into a 32-byte digest.
pub fn from_hex(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
