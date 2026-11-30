use std::borrow::Cow;
use std::path::{Path, PathBuf};

use thiserror::Error;

/// A load, tokenization, session, or backend error.
#[derive(Debug, Error)]
pub enum Error {
    #[error(transparent)]
    Checkpoint(Box<CheckpointError>),
    #[error("cannot determine available CPUs: {0}")]
    CpuDiscovery(#[source] std::io::Error),
    #[error("requested {requested} CPU workers, but affinity allows {available} logical CPUs")]
    CpuWorkerLimit {
        requested: std::num::NonZeroUsize,
        available: std::num::NonZeroUsize,
    },
    #[error("could not start CPU workers: {0}")]
    CpuWorkerPool(#[source] rayon::ThreadPoolBuildError),
    #[error("CPU {buffer} buffer size exceeds addressable memory")]
    CpuBufferSizeOverflow { buffer: &'static str },
    #[error("cannot allocate {bytes} bytes for the CPU {buffer} buffer")]
    CpuBufferAllocation { buffer: &'static str, bytes: usize },
    #[error("cannot reserve {elements} elements for the {buffer} buffer: {source}")]
    HostBufferAllocation {
        buffer: &'static str,
        elements: usize,
        #[source]
        source: std::collections::TryReserveError,
    },
    #[error("cannot allocate tokenizer output or working memory: {0}")]
    EncodeAllocation(#[source] std::collections::TryReserveError),
    #[error(
        "a chat function or parameter name must be nonempty and contain no angle brackets or control characters"
    )]
    InvalidChatName,
    #[error("decoded text byte length overflow")]
    DecodeSizeOverflow,
    #[error("cannot allocate decoded text: {0}")]
    DecodeAllocation(#[source] std::collections::TryReserveError),
    #[error("token ID {0} is outside the model vocabulary")]
    InvalidToken(u32),
    #[error("crate was built without the vulkan feature")]
    VulkanDisabled,
    #[cfg(feature = "vulkan")]
    #[error("could not load Vulkan: {0}")]
    VulkanLoader(#[source] Box<ash::LoadingError>),
    #[error("no Vulkan 1.3 driver available")]
    VulkanDriverUnavailable,
    #[error("no Vulkan device meets the hardware baseline")]
    NoCompatibleVulkanDevice,
    #[error("Vulkan device {0} is not present or does not meet the hardware baseline")]
    VulkanDeviceUnavailable(crate::VulkanDeviceId),
    #[cfg(feature = "vulkan")]
    #[error("Vulkan {operation}: {result:?}")]
    VulkanCall {
        operation: &'static str,
        #[source]
        result: ash::vk::Result,
    },
    /// First diagnostic reported by the Vulkan validation layer for this device.
    #[cfg(all(feature = "vulkan", feature = "lab"))]
    #[error("Vulkan validation: {0}")]
    VulkanValidation(std::sync::Arc<str>),
    /// The requested buffer size is zero or exceeds the device's buffer-size limit.
    #[cfg(feature = "vulkan")]
    #[error("Vulkan buffer size {requested} is outside 1..={maximum} bytes")]
    VulkanBufferSize { requested: u64, maximum: u64 },
    /// The requested or driver-padded allocation exceeds the single-allocation limit.
    #[cfg(feature = "vulkan")]
    #[error("Vulkan buffer requires at least {required} allocation bytes, maximum is {maximum}")]
    VulkanAllocationSize { required: u64, maximum: u64 },
    /// No additional allocations can be made on this logical device.
    #[cfg(feature = "vulkan")]
    #[error("Vulkan memory allocation count limit ({maximum}) reached")]
    VulkanAllocationCount { maximum: u32 },
    #[error("context length {0} is outside 1..={max}", max = crate::MAX_CONTEXT)]
    InvalidContext(usize),
    #[error("invalid sampling settings: {0}")]
    InvalidSampling(&'static str),
    #[error("context full: {len} + {requested} exceeds {capacity}")]
    ContextFull {
        len: usize,
        requested: usize,
        capacity: usize,
    },
    #[error("append a token before requesting logits, generation, or a session checkpoint")]
    EmptySession,
    #[error("expected {expected} output elements, got {actual}")]
    InvalidOutput { expected: usize, actual: usize },
    #[error("vocabulary projection produced a non-finite logit")]
    NonFiniteLogits,
    /// A capability or resource is missing. Fixed diagnostics are borrowed.
    #[error("backend unavailable: {0}")]
    BackendUnavailable(Cow<'static, str>),
    /// An operation failed. Fixed diagnostics are borrowed.
    #[error("backend failure: {0}")]
    BackendFailure(Cow<'static, str>),
    #[error("session is poisoned following a backend error")]
    PoisonedSession,
}

impl From<CheckpointError> for Error {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(Box::new(error))
    }
}

/// Failure to read, verify, or interpret a checkpoint at the caller's path.
#[derive(Debug, Error)]
#[error("checkpoint {path:?}: {failure}")]
pub struct CheckpointError {
    pub path: PathBuf,
    #[source]
    pub failure: CheckpointFailure,
}

impl CheckpointError {
    pub(crate) fn at_path(path: &Path, failure: CheckpointFailure) -> Self {
        Self {
            path: path.to_owned(),
            failure,
        }
    }
}

/// Why checkpoint loading failed.
#[derive(Debug, Error)]
pub enum CheckpointFailure {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("cannot allocate checkpoint data: {0}")]
    Allocation(#[from] std::collections::TryReserveError),
    #[error("cannot allocate the tokenizer vocabulary index: {0}")]
    VocabularyIndexAllocation(#[source] hashbrown::TryReserveError),
    #[error("expected a regular file")]
    NotRegularFile,
    #[error("expected {expected} bytes, found {actual}", expected = crate::CHECKPOINT_BYTES)]
    WrongLength { actual: u64 },
    /// The reader reached EOF before all checkpoint bytes were read.
    #[error("checkpoint ended after {bytes_read} of {expected} bytes", expected = crate::CHECKPOINT_BYTES)]
    Truncated { bytes_read: usize },
    #[error("extra bytes after the checkpoint")]
    TrailingBytes,
    #[error("GGUF header SHA-256 does not match the pinned checkpoint")]
    HeaderDigestMismatch,
    #[error("GGUF SHA-256 does not match the pinned checkpoint")]
    DigestMismatch,
    /// The header or tokenizer metadata is invalid. Fixed diagnostics are borrowed.
    #[error("invalid GGUF metadata: {0}")]
    InvalidMetadata(Cow<'static, str>),
    /// Invalid or incomplete UTF-8 in a GGUF header string.
    #[error("invalid GGUF string UTF-8 at file byte {offset}")]
    InvalidMetadataUtf8 {
        /// Zero-based file offset where the string's valid prefix ends.
        offset: usize,
        #[source]
        source: std::str::Utf8Error,
    },
    #[error("cannot build the checkpoint's added-token matcher: {0}")]
    TokenizerMatcher(#[source] aho_corasick::BuildError),
    #[error("cannot compile the checkpoint's tokenizer split pattern: {0}")]
    TokenizerPattern(#[source] regex::Error),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    #[expect(
        clippy::invalid_regex,
        reason = "exercise propagation of a regex syntax error"
    )]
    fn tokenizer_pattern_failure_preserves_the_regex_error() {
        let syntax_error = regex::Regex::new("(").unwrap_err();
        let error = CheckpointError::at_path(
            Path::new("checkpoint.gguf"),
            CheckpointFailure::TokenizerPattern(syntax_error),
        );
        let source = error.source().unwrap().source().unwrap();
        assert!(matches!(
            source.downcast_ref::<regex::Error>(),
            Some(regex::Error::Syntax(_))
        ));
    }
}
