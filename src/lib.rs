#![doc = include_str!("../README.md")]

#[cfg(not(all(
    target_os = "linux",
    target_endian = "little",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
compile_error!("botpsy supports little-endian Linux on x86_64 and aarch64");

mod api;
mod artifact;
#[doc = include_str!("../docs/chat.md")]
pub mod chat;
mod cpu;
mod error;
#[cfg(feature = "lab")]
#[doc(hidden)]
pub mod lab;
mod model;
mod sampling;
mod session;
mod text;
#[cfg(feature = "vulkan")]
mod vulkan;

pub use api::{Checkpoint, Model, Session, SessionCheckpoint};
pub use artifact::{CHECKPOINT_BYTES, CHECKPOINT_REVISION, CHECKPOINT_SHA256};
pub use cpu::CpuWorkers;
pub use error::{CheckpointError, CheckpointFailure, Error};
pub use session::{
    Backend, BackendInfo, DecodeMode, EncodeMode, Generation, ParseVulkanDeviceIdError,
    RepetitionPenalties, Sampler, SamplingOptions, SessionOptions, Stop, VulkanDevice,
    VulkanDeviceClass, VulkanDeviceId,
};
pub use text::{Decoder, Encoder, TokenPiece, Tokenizer};

pub const VOCAB_SIZE: usize = 248_320;
pub(crate) const ORDINARY_VOCAB_SIZE: usize = 248_044;
pub const MAX_CONTEXT: usize = 262_144;

/// The pinned vocabulary ID for the visible `<tool_call>` delimiter.
pub const TOOL_CALL_START_ID: u32 = 248_058;
/// The pinned vocabulary ID for the visible `</tool_call>` delimiter.
pub const TOOL_CALL_END_ID: u32 = 248_059;
