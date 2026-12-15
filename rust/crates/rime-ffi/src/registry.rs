//! Process-wide verified content-addressed `ImageRegistry` with optional content-addressed
//! persistent image store beside XLA's compilation cache.
//!
//! All entries are cryptographically verified (full 32-byte BLAKE3 + valid ELF64 CUBIN) before
//! insertion. Atomic bundle install validates every image before publishing any entry.
//!
//! Zero filesystem paths ever appear in HLO/StableHLO: when a fresh process hits XLA's persistent
//! compilation cache, `get_verified` resolves the full 32-byte digest from the configured
//! persistent store (`<dir>/<digest_hex>.rimekb`), verifies its BLAKE3 digest and ELF64 structure,
//! and installs it into memory once before launch.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use rime_canon::framing::to_hex;

use crate::FfiError;
use crate::bundle::{ImageEntry, KernelBundle};

static REGISTRY: OnceLock<RwLock<HashMap<[u8; 32], Arc<ImageEntry>>>> = OnceLock::new();
static PERSISTENT_DIR: OnceLock<RwLock<Option<PathBuf>>> = OnceLock::new();
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn table() -> &'static RwLock<HashMap<[u8; 32], Arc<ImageEntry>>> {
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

fn persistent_slot() -> &'static RwLock<Option<PathBuf>> {
    PERSISTENT_DIR.get_or_init(|| RwLock::new(None))
}

/// Configures the optional content-addressed persistent image cache directory (e.g.
/// `<jax_compilation_cache_dir>/rime_images`). Passing `None` disables disk lookup/persistence.
pub fn set_persistent_cache_dir(dir: Option<PathBuf>) {
    let mut guard = persistent_slot()
        .write()
        .expect("persistent cache dir lock poisoned");
    *guard = dir;
}

/// Returns the currently configured persistent image cache directory, if any.
pub fn persistent_cache_dir() -> Option<PathBuf> {
    persistent_slot()
        .read()
        .expect("persistent cache dir lock poisoned")
        .clone()
}

fn cache_entry_path(dir: &Path, digest: &[u8; 32]) -> PathBuf {
    dir.join(format!("{}.rimekb", to_hex(digest)))
}

fn persist_entry_if_configured(entry: &ImageEntry) {
    let Some(dir) = persistent_cache_dir() else {
        return;
    };
    let final_path = cache_entry_path(&dir, &entry.image_digest);
    if final_path.is_file() {
        return;
    }
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let mut single = KernelBundle::new();
    single.entries.insert(entry.image_digest, entry.clone());
    let encoded = single.encode();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(
        ".{}.{}.{}.tmp",
        to_hex(&entry.image_digest),
        std::process::id(),
        seq
    ));
    if std::fs::write(&tmp_path, &encoded).is_ok() {
        let _ = std::fs::rename(&tmp_path, &final_path);
    } else {
        let _ = std::fs::remove_file(&tmp_path);
    }
}

/// Verifies and installs a single kernel image into the registry (and atomically persists it into
/// the content-addressed persistent image cache if configured).
pub fn install_entry(entry: ImageEntry) -> Result<[u8; 32], FfiError> {
    entry.verify()?;
    persist_entry_if_configured(&entry);
    let digest = entry.image_digest;
    let mut guard = table().write().expect("image registry lock poisoned");
    guard.insert(digest, Arc::new(entry));
    Ok(digest)
}

/// Verifies EVERY entry in `bundle` before atomically installing all of them.
pub fn install_bundle(bundle: KernelBundle) -> Result<usize, FfiError> {
    for entry in bundle.entries.values() {
        entry.verify()?;
    }
    let count = bundle.entries.len();
    let mut guard = table().write().expect("image registry lock poisoned");
    for (digest, entry) in bundle.entries {
        guard.insert(digest, Arc::new(entry));
    }
    Ok(count)
}

/// Decodes and verifies raw bundle bytes, then atomically installs them.
pub fn install_bundle_bytes(bytes: &[u8]) -> Result<usize, FfiError> {
    let bundle = KernelBundle::decode_and_verify(bytes)?;
    install_bundle(bundle)
}

/// Looks up a previously verified kernel image by full 32-byte digest.
/// If absent from in-memory `ImageRegistry` and a persistent image cache dir is configured,
/// automatically loads, verifies (full BLAKE3 + ELF64), and installs `<dir>/<digest>.rimekb` once.
pub fn get_verified(digest: &[u8; 32]) -> Result<Arc<ImageEntry>, FfiError> {
    {
        let guard = table().read().expect("image registry lock poisoned");
        if let Some(found) = guard.get(digest) {
            return Ok(Arc::clone(found));
        }
    }
    if let Some(dir) = persistent_cache_dir() {
        let path = cache_entry_path(&dir, digest);
        if path.is_file() {
            let bytes = std::fs::read(&path).map_err(|err| {
                FfiError::InvalidBundle(format!(
                    "failed reading persistent image cache {}: {err}",
                    path.display()
                ))
            })?;
            let bundle = KernelBundle::decode_and_verify(&bytes)?;
            let entry = bundle.entries.get(digest).cloned().ok_or_else(|| {
                FfiError::InvalidBundle(format!(
                    "persistent image file {} does not hold requested digest {}",
                    path.display(),
                    to_hex(digest)
                ))
            })?;
            let arc = Arc::new(entry);
            let mut guard = table().write().expect("image registry lock poisoned");
            guard.insert(*digest, Arc::clone(&arc));
            return Ok(arc);
        }
    }
    Err(FfiError::MissingImage(to_hex(digest)))
}

/// Builds a deduplicated `KernelBundle` (exact multiplicity == 1 per unique digest) for the
/// requested digests. Fails loudly if any digest is missing.
pub fn export_bundle(digests: &[[u8; 32]]) -> Result<KernelBundle, FfiError> {
    let mut bundle = KernelBundle::new();
    for digest in digests {
        if bundle.entries.contains_key(digest) {
            continue;
        }
        let entry = get_verified(digest)?;
        bundle.entries.insert(*digest, (*entry).clone());
    }
    Ok(bundle)
}

/// Clears all installed in-memory images (used to prove fresh-rank empty-cache loads).
pub fn clear() {
    let mut guard = table().write().expect("image registry lock poisoned");
    guard.clear();
}

/// Returns whether a verified image with `digest` is currently installed in memory.
pub fn contains(digest: &[u8; 32]) -> bool {
    table()
        .read()
        .expect("image registry lock poisoned")
        .contains_key(digest)
}

/// Returns the number of unique verified images currently installed in memory.
pub fn count() -> usize {
    table().read().expect("image registry lock poisoned").len()
}
