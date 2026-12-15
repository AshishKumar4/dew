//! Process-wide verified content-addressed `ImageRegistry`.
//!
//! All entries are cryptographically verified (full 32-byte BLAKE3 + valid ELF64 CUBIN) before
//! insertion. Atomic bundle install validates every image before publishing any entry.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use rime_canon::framing::to_hex;

use crate::FfiError;
use crate::bundle::{ImageEntry, KernelBundle};

static REGISTRY: OnceLock<RwLock<HashMap<[u8; 32], Arc<ImageEntry>>>> = OnceLock::new();

fn table() -> &'static RwLock<HashMap<[u8; 32], Arc<ImageEntry>>> {
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Verifies and installs a single kernel image into the registry.
pub fn install_entry(entry: ImageEntry) -> Result<[u8; 32], FfiError> {
    entry.verify()?;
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
pub fn get_verified(digest: &[u8; 32]) -> Result<Arc<ImageEntry>, FfiError> {
    let guard = table().read().expect("image registry lock poisoned");
    guard
        .get(digest)
        .cloned()
        .ok_or_else(|| FfiError::MissingImage(to_hex(digest)))
}

/// Builds a deduplicated `KernelBundle` (exact multiplicity == 1 per unique digest) for the
/// requested digests. Fails loudly if any digest is missing.
pub fn export_bundle(digests: &[[u8; 32]]) -> Result<KernelBundle, FfiError> {
    let guard = table().read().expect("image registry lock poisoned");
    let mut bundle = KernelBundle::new();
    for digest in digests {
        if bundle.entries.contains_key(digest) {
            continue;
        }
        let entry = guard
            .get(digest)
            .ok_or_else(|| FfiError::MissingImage(to_hex(digest)))?;
        bundle.entries.insert(*digest, (**entry).clone());
    }
    Ok(bundle)
}

/// Clears all installed images (used to prove fresh-rank empty-cache loads).
pub fn clear() {
    let mut guard = table().write().expect("image registry lock poisoned");
    guard.clear();
}

/// Returns whether a verified image with `digest` is currently installed in the registry.
pub fn contains(digest: &[u8; 32]) -> bool {
    table()
        .read()
        .expect("image registry lock poisoned")
        .contains_key(digest)
}

/// Returns the number of unique verified images currently installed.
pub fn count() -> usize {
    table().read().expect("image registry lock poisoned").len()
}
