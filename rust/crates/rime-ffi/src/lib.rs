//! Pure-Rust XLA FFI v0.5 runtime, XLA `4816cb78` `KernelRegistry` (0.6) / `Record` (0.7)
//! extension bindings, content-addressed `KernelBundle` wire codec, and verified `ImageRegistry`.
//!
//! Zero compile-time link dependency on CUDA, `libcuda`, `nvptxcompiler`, or `jaxlib`.

pub mod bundle;
pub mod handler;
pub mod registry;
pub mod xla_c_api;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum FfiError {
    #[error(transparent)]
    Facts(#[from] rime_facts::FactsError),
    #[error(transparent)]
    Ptx(#[from] rime_ptx::PtxError),
    #[error("invalid kernel bundle wire format: {0}")]
    InvalidBundle(String),
    #[error("invalid launch descriptor: {0}")]
    InvalidLaunchDescriptor(String),
    #[error("image digest {digest} failed integrity verification (computed {computed})")]
    DigestMismatch { digest: String, computed: String },
    #[error("required kernel image {0} is not installed in verified registry")]
    MissingImage(String),
    #[error("target mismatch for image {digest}: descriptor expects {expected}, image is {actual}")]
    TargetMismatch {
        digest: String,
        expected: String,
        actual: String,
    },
    #[error("failed to persist verified kernel image cache entry: {0}")]
    CachePersist(String),
}
