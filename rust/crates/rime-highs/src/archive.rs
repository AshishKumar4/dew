//! Authenticated HiGHS source-archive cache resolver shared by `build.rs` and unit tests.
//!
//! Caches ONLY the compressed tarball `highs-<commit>.tar.gz`, verifies its FIPS 180-4 SHA-256
//! against the pinned digest on EVERY cold and warm build (refusing symlinks and mismatches
//! loudly), ignores any legacy unpacked directory under the shared cache root, and always extracts
//! a fresh source tree into Cargo's isolated `$OUT_DIR/highs-src`.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Minimal pure-Rust FIPS 180-4 SHA-256 (avoids OS-specific `sha256sum`/`shasum` tooling and extra deps).
pub(crate) fn sha256_hex(data: &[u8]) -> String {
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
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for (&k_i, &w_i) in K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

fn verify_regular_archive(path: &Path, expected_sha256: &str) -> Result<Vec<u8>, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed inspecting cached archive {}: {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "cached HiGHS archive {} must be a regular file (refusing symlink/directory)",
            path.display()
        ));
    }
    let bytes =
        fs::read(path).map_err(|e| format!("failed reading archive {}: {e}", path.display()))?;
    let got_sha = sha256_hex(&bytes);
    if got_sha != expected_sha256 {
        return Err(format!(
            "HiGHS archive {} SHA-256 mismatch: expected {expected_sha256}, got {got_sha}",
            path.display()
        ));
    }
    Ok(bytes)
}

/// Resolves the SHA-256-verified HiGHS source archive under `cache_root` (fetching via `fetch`
/// only when absent) and extracts a fresh isolated source tree into `out_dir/highs-src`.
///
/// Returns `(cached_archive_path, extracted_src_dir)`.
pub(crate) fn resolve_verified_archive<F>(
    cache_root: &Path,
    out_dir: &Path,
    commit: &str,
    top_dir: &str,
    expected_sha256: &str,
    fetch: F,
) -> Result<(PathBuf, PathBuf), String>
where
    F: FnOnce(&Path) -> Result<(), String>,
{
    // Sanity-check pure-Rust SHA-256 against NIST "abc" vector before trusting verification.
    if sha256_hex(b"abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
        return Err("internal SHA-256 self-check failed".to_owned());
    }

    fs::create_dir_all(cache_root).map_err(|e| {
        format!(
            "create HiGHS cache directory {}: {e}",
            cache_root.display()
        )
    })?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create HiGHS out_dir {}: {e}", out_dir.display()))?;

    let cached_archive = cache_root.join(format!("highs-{commit}.tar.gz"));
    let verified_bytes = match fs::symlink_metadata(&cached_archive) {
        Ok(_) => verify_regular_archive(&cached_archive, expected_sha256)?,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            let pid = std::process::id();
            let tmp_archive = cache_root.join(format!("highs-{commit}.{pid}.tar.gz.tmp"));
            let _ = fs::remove_file(&tmp_archive);
            fetch(&tmp_archive)?;
            let bytes = match verify_regular_archive(&tmp_archive, expected_sha256) {
                Ok(bytes) => bytes,
                Err(err) => {
                    let _ = fs::remove_file(&tmp_archive);
                    return Err(err);
                }
            };
            if fs::rename(&tmp_archive, &cached_archive).is_err() {
                let _ = fs::remove_file(&tmp_archive);
                verify_regular_archive(&cached_archive, expected_sha256)?
            } else {
                bytes
            }
        }
        Err(err) => {
            return Err(format!(
                "failed inspecting cached archive {}: {err}",
                cached_archive.display()
            ));
        }
    };

    // Always unpack the exact SHA-256-verified bytes inside Cargo's isolated `$OUT_DIR`,
    // eliminating both shared-cache TOCTOU races and any trust in unpacked cache directories.
    let pid = std::process::id();
    let stage = out_dir.join(format!("highs-stage-{pid}"));
    let src_dir = out_dir.join("highs-src");
    let _ = fs::remove_dir_all(&stage);
    let _ = fs::remove_dir_all(&src_dir);
    fs::create_dir_all(&stage)
        .map_err(|e| format!("create HiGHS staging dir {}: {e}", stage.display()))?;
    let verified_tar = stage.join("verified.tar.gz");
    fs::write(&verified_tar, &verified_bytes).map_err(|e| {
        let _ = fs::remove_dir_all(&stage);
        format!("write verified HiGHS archive {}: {e}", verified_tar.display())
    })?;

    let tar_status = Command::new("tar")
        .arg("-xzf")
        .arg(&verified_tar)
        .arg("-C")
        .arg(&stage)
        .status()
        .map_err(|e| format!("invoke tar to unpack HiGHS archive: {e}"))?;
    let _ = fs::remove_file(&verified_tar);
    if !tar_status.success() {
        let _ = fs::remove_dir_all(&stage);
        return Err(format!(
            "tar failed unpacking verified HiGHS archive {} (status={tar_status})",
            cached_archive.display()
        ));
    }

    let unpacked = stage.join(top_dir);
    if !unpacked.join("CMakeLists.txt").is_file() {
        let _ = fs::remove_dir_all(&stage);
        return Err(format!(
            "unpacked HiGHS archive missing CMakeLists.txt at {}",
            unpacked.display()
        ));
    }
    fs::rename(&unpacked, &src_dir).map_err(|e| {
        let _ = fs::remove_dir_all(&stage);
        format!("publish isolated HiGHS source {}: {e}", src_dir.display())
    })?;
    let _ = fs::remove_dir_all(&stage);
    Ok((cached_archive, src_dir))
}
