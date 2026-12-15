//! Computes deterministic, cross-platform Rust source digests at build time so Python-side
//! derivation, verdict, and generator caches invalidate automatically whenever any Rust compiler
//! source changes — without relying on manual `Cargo.toml` version bumps or platform-specific
//! compiled binary hashes.

use std::fs;
use std::path::{Path, PathBuf};

/// Minimal self-contained SHA-256 (FIPS 180-4) requiring zero build-dependencies.
struct Sha256 {
    state: [u32; 8],
    len_bits: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            len_bits: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.len_bits = self.len_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bits = self.len_bits;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let mut pad = [0u8; 64];
            pad[..64 - self.buf_len].fill(0);
            self.update(&pad[..64 - self.buf_len]);
        }
        let zeros = 56 - self.buf_len;
        let zero_pad = [0u8; 56];
        self.update(&zero_pad[..zeros]);
        let len_bytes = bits.to_be_bytes();
        self.buf[56..64].copy_from_slice(&len_bytes);
        let block = self.buf;
        self.compress(&block);
        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .filter_map(|res| res.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_files(root, &path, out);
        } else if matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("rs" | "toml" | "json")
        ) {
            let rel = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
}

fn hash_paths(files: &[(String, PathBuf)]) -> String {
    let mut sorted: Vec<(String, PathBuf)> = files.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    sorted.dedup_by(|a, b| a.0 == b.0);
    let mut hasher = Sha256::new();
    for (rel, path) in &sorted {
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = fs::read(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        hasher.update(rel.as_bytes());
        hasher.update(&[0]);
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        hasher.update(&[0]);
    }
    hasher.finalize_hex()
}

fn push_file(root: &Path, rel: &str, out: &mut Vec<(String, PathBuf)>) {
    let path = root.join(rel);
    if path.is_file() {
        out.push((rel.replace('\\', "/"), path));
    }
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let rust_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("rime-py must sit under rust/crates/rime-py")
        .to_path_buf();

    let mut algebra_files: Vec<(String, PathBuf)> = Vec::new();
    push_file(&rust_root, "Cargo.toml", &mut algebra_files);
    push_file(&rust_root, "Cargo.lock", &mut algebra_files);
    for crate_name in ["rime-algebra", "rime-facts", "rime-canon"] {
        push_file(
            &rust_root,
            &format!("crates/{crate_name}/Cargo.toml"),
            &mut algebra_files,
        );
        collect_files(
            &rust_root,
            &rust_root.join("crates").join(crate_name).join("src"),
            &mut algebra_files,
        );
        let data_dir = rust_root.join("crates").join(crate_name).join("data");
        if data_dir.is_dir() {
            collect_files(&rust_root, &data_dir, &mut algebra_files);
        }
    }
    push_file(
        &rust_root,
        "crates/rime-py/src/algebra_py.rs",
        &mut algebra_files,
    );
    push_file(
        &rust_root,
        "crates/rime-py/src/facts_py.rs",
        &mut algebra_files,
    );

    let mut all_files = algebra_files.clone();
    for crate_name in ["rime-ptx", "rime-ffi"] {
        push_file(
            &rust_root,
            &format!("crates/{crate_name}/Cargo.toml"),
            &mut all_files,
        );
        collect_files(
            &rust_root,
            &rust_root.join("crates").join(crate_name).join("src"),
            &mut all_files,
        );
    }
    push_file(&rust_root, "crates/rime-py/Cargo.toml", &mut all_files);
    push_file(&rust_root, "crates/rime-py/build.rs", &mut all_files);
    push_file(&rust_root, "crates/rime-py/src/lib.rs", &mut all_files);

    let algebra_digest = hash_paths(&algebra_files);
    let source_digest = hash_paths(&all_files);
    println!("cargo:rustc-env=RIME_ALGEBRA_SOURCE_DIGEST={algebra_digest}");
    println!("cargo:rustc-env=RIME_SOURCE_DIGEST={source_digest}");
}
