//! Verification and benchmark entry points; not part of the production API.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

#[cfg(feature = "vulkan")]
use crate::VulkanDevice;
use crate::api::{Engine, Live, PreparedBackend};
use crate::cpu::CpuSession;
use crate::model::HIDDEN;
use crate::session::Logical;
#[cfg(feature = "vulkan")]
use crate::vulkan::VulkanLoadOptions;
use crate::{Backend, Checkpoint, Error, Model, Session, SessionOptions};

pub use crate::cpu::{CpuTrace as Trace, LayerTrace};

pub fn load(
    path: &Path,
    backend: Backend,
    validation: bool,
    variant: Option<VulkanVariant>,
) -> Result<Model, Error> {
    prepare(backend, validation, variant)?.load(path)
}

/// Build a backend from the same verified host snapshot as its comparison model.
pub fn attach(
    checkpoint: Checkpoint,
    backend: Backend,
    validation: bool,
    variant: Option<VulkanVariant>,
) -> Result<Model, Error> {
    prepare(backend, validation, variant)?.attach(checkpoint)
}

fn prepare(
    backend: Backend,
    validation: bool,
    variant: Option<VulkanVariant>,
) -> Result<PreparedBackend, Error> {
    if (validation || variant.is_some()) && !matches!(backend, Backend::Vulkan { .. }) {
        return Err(Error::BackendUnavailable(
            "validation and Vulkan variants require a Vulkan model".into(),
        ));
    }
    PreparedBackend::resolve(
        backend,
        #[cfg(feature = "vulkan")]
        VulkanLoadOptions {
            validation,
            block_major_tied: variant.is_some_and(VulkanVariant::uses_block_major_head),
        },
    )
}

pub struct Reference {
    runtime: CpuSession,
    logical: Logical,
}

/// Create a scalar reference for the first `layer_limit` layers, allocating
/// recurrent state and KV only for that prefix.
pub fn reference(
    model: &Model,
    options: SessionOptions,
    layer_limit: usize,
    f32_cache: bool,
) -> Result<Reference, Error> {
    let cpu = match &model.engine {
        Engine::Cpu(cpu) => cpu,
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(_) => {
            return Err(Error::BackendUnavailable(
                "the scalar oracle requires a CPU model".into(),
            ));
        }
    };
    let logical = Logical::new(options.context_len)?;
    let runtime = CpuSession::new_reference(Arc::clone(cpu), options, layer_limit, f32_cache)?;
    Ok(Reference { runtime, logical })
}

impl Reference {
    pub fn append(&mut self, ids: &[u32]) -> Result<(), Error> {
        self.logical.check_append(ids)?;
        if !ids.is_empty() {
            self.logical.complete(self.runtime.append(ids))?;
            self.logical.appended(ids.len());
        }
        Ok(())
    }

    pub fn clear(&mut self) -> Result<(), Error> {
        self.logical.clear(|| self.runtime.clear())
    }

    /// Write a full vocabulary row without copying the intermediate hidden state.
    pub fn logits(&mut self, logits: &mut [f32]) -> Result<(), Error> {
        self.logical.check_logits(logits.len())?;
        self.logical.complete(self.runtime.logits(logits, false))
    }

    /// Write the hidden state and a prefix of the vocabulary row. On backend
    /// failure the outputs are invalid and the reference session is poisoned.
    pub fn readout(&mut self, hidden: &mut [f32; HIDDEN], logits: &mut [f32]) -> Result<(), Error> {
        self.logical.check_logit_prefix(logits.len())?;
        self.logical.complete(self.runtime.readout(hidden, logits))
    }

    /// Enable tracing for future forwards. Repeated calls preserve the last trace.
    pub fn enable_trace(&mut self) -> Result<(), Error> {
        self.logical.check()?;
        self.runtime.enable_trace()
    }

    pub fn trace(&self) -> Option<&Trace> {
        self.runtime.trace()
    }
}

/// Enable tracing for future forwards. Repeated calls preserve the last trace.
pub fn enable_trace(session: &mut Session) -> Result<(), Error> {
    session.logical.check()?;
    match &mut session.engine {
        Live::Cpu(cpu) => cpu.enable_trace(),
        #[cfg(feature = "vulkan")]
        Live::Vulkan(vk) => vk.enable_trace(),
    }
}

pub fn trace(session: &Session) -> Option<&Trace> {
    match &session.engine {
        Live::Cpu(cpu) => cpu.trace(),
        #[cfg(feature = "vulkan")]
        Live::Vulkan(vk) => vk.trace(),
    }
}

pub fn force_next(session: &mut Session, id: u32) -> Result<u32, Error> {
    session.logical.check_append(&[id])?;
    if session.logical.generation_limit(1)? == 0 {
        return Err(Error::BackendFailure(
            "cannot teacher force after EOS".into(),
        ));
    }
    let selected = match &mut session.engine {
        Live::Cpu(cpu) => cpu.force_next(id),
        #[cfg(feature = "vulkan")]
        Live::Vulkan(vk) => vk.force_next(id),
    };
    let selected = session.logical.complete(selected)?;
    session.logical.emitted(&[id]);
    Ok(selected)
}

/// An explicit int8-activation variant for single-position projections,
/// including the cropped prefill readout and the vocabulary head.
#[derive(Clone, Copy, Debug)]
pub enum CpuInteger {
    Avx2,
    Vnni,
}

pub fn use_integer_decode(session: &mut Session, variant: CpuInteger) -> Result<(), Error> {
    session.logical.check()?;
    if !session.is_empty() {
        return Err(Error::BackendFailure(
            "integer probe requires an empty session".into(),
        ));
    }
    match &mut session.engine {
        #[cfg(target_arch = "x86_64")]
        Live::Cpu(cpu) => cpu.use_integer(matches!(variant, CpuInteger::Vnni)),
        #[cfg(any(not(target_arch = "x86_64"), feature = "vulkan"))]
        _ => {
            let _ = variant;
            Err(Error::BackendUnavailable(
                "integer probe requires x86-64 CPU execution".into(),
            ))
        }
    }
}

/// Open a session using the portable F32-activation plan for comparison.
pub fn f32_session(model: &Model, options: SessionOptions) -> Result<Session, Error> {
    #[cfg(feature = "vulkan")]
    if let Engine::Vulkan(vk) = &model.engine {
        return Ok(Session {
            logical: Logical::new(options.context_len)?,
            engine: Live::Vulkan(crate::vulkan::VulkanSession::new_f32(
                Arc::clone(vk),
                options,
            )?),
        });
    }
    let session = model.new_session(options)?;
    #[cfg(target_arch = "x86_64")]
    {
        let mut session = session;
        match &mut session.engine {
            Live::Cpu(cpu) => cpu.use_f32(),
            #[cfg(feature = "vulkan")]
            Live::Vulkan(_) => {}
        }
        Ok(session)
    }
    #[cfg(not(target_arch = "x86_64"))]
    Ok(session)
}

/// CPU ablations relative to the current sampled plan, or an explicit AVX2
/// control for the VNNI decode-only comparison.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpuVariant {
    Int8Prefill,
    VnniDecode,
    TiledAttention,
}

impl CpuVariant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Int8Prefill => "int8-prefill",
            Self::VnniDecode => "vnni-decode",
            Self::TiledAttention => "tiled-attention",
        }
    }
}

impl std::str::FromStr for CpuVariant {
    type Err = &'static str;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "int8-prefill" => Ok(Self::Int8Prefill),
            "vnni-decode" => Ok(Self::VnniDecode),
            "tiled-attention" => Ok(Self::TiledAttention),
            _ => Err("CPU variant must be int8-prefill, vnni-decode, or tiled-attention"),
        }
    }
}

pub fn cpu_variant_session(
    model: &Model,
    options: SessionOptions,
    variant: CpuVariant,
    baseline: bool,
) -> Result<Session, Error> {
    if !matches!(&model.engine, Engine::Cpu(_)) {
        return Err(Error::BackendUnavailable(
            "CPU comparison requires a CPU model".into(),
        ));
    }
    let mut session = model.new_session(options)?;
    if variant == CpuVariant::VnniDecode {
        use_integer_decode(&mut session, CpuInteger::Avx2)?;
    }
    if !baseline {
        match &mut session.engine {
            Live::Cpu(cpu) => match variant {
                #[cfg(target_arch = "x86_64")]
                CpuVariant::Int8Prefill => cpu.use_integer_prefill()?,
                #[cfg(target_arch = "x86_64")]
                CpuVariant::VnniDecode => cpu.use_vnni_decode_only()?,
                #[cfg(not(target_arch = "x86_64"))]
                CpuVariant::Int8Prefill | CpuVariant::VnniDecode => {
                    return Err(Error::BackendUnavailable(
                        "requested CPU comparison requires x86-64".into(),
                    ));
                }
                CpuVariant::TiledAttention => cpu.use_tiled_attention(),
            },
            #[cfg(feature = "vulkan")]
            Live::Vulkan(_) => unreachable!("model was checked to be a CPU model"),
        }
    }
    Ok(session)
}

/// Explicit Vulkan plans for controlled comparisons; never a consumer API flag.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VulkanVariant {
    Gdn16,
    Gdn32,
    Gdn64,
    PackedDot,
    PackedTuned,
    PackedSkipNarrow,
    PackedPrefillHead,
    PackedSplitPrefill,
    PackedAdaptiveAttention,
    PackedLongAttention,
    PackedResidualNorm,
    PackedGatedPack,
    PackedHeadShuffle,
    PackedHeadBlock,
    PackedHeadBlockShuffle,
    PackedWide,
}

impl VulkanVariant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gdn16 => "gdn16",
            Self::Gdn32 => "gdn32",
            Self::Gdn64 => "gdn64",
            Self::PackedDot => "packed",
            Self::PackedTuned => "packed-tuned",
            Self::PackedSkipNarrow => "packed-skip-narrow",
            Self::PackedPrefillHead => "packed-prefill-head",
            Self::PackedSplitPrefill => "packed-split-prefill",
            Self::PackedAdaptiveAttention => "packed-adaptive-attention",
            Self::PackedLongAttention => "packed-long-attention",
            Self::PackedResidualNorm => "packed-residual-norm",
            Self::PackedGatedPack => "packed-gated-pack",
            Self::PackedHeadShuffle => "packed-head-shuffle",
            Self::PackedHeadBlock => "packed-head-block",
            Self::PackedHeadBlockShuffle => "packed-head-block-shuffle",
            Self::PackedWide => "packed-wide",
        }
    }

    pub fn gdn_chunk(self) -> Option<usize> {
        match self {
            Self::Gdn16 => Some(16),
            Self::Gdn32 => Some(32),
            Self::Gdn64 => Some(64),
            _ => None,
        }
    }

    pub fn uses_block_major_head(self) -> bool {
        matches!(self, Self::PackedHeadBlock | Self::PackedHeadBlockShuffle)
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn uses_shuffle_head(self) -> bool {
        matches!(self, Self::PackedHeadShuffle | Self::PackedHeadBlockShuffle)
    }
}

impl std::str::FromStr for VulkanVariant {
    type Err = &'static str;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        use VulkanVariant::*;
        [
            Gdn16,
            Gdn32,
            Gdn64,
            PackedDot,
            PackedTuned,
            PackedSkipNarrow,
            PackedPrefillHead,
            PackedSplitPrefill,
            PackedAdaptiveAttention,
            PackedLongAttention,
            PackedResidualNorm,
            PackedGatedPack,
            PackedHeadShuffle,
            PackedHeadBlock,
            PackedHeadBlockShuffle,
            PackedWide,
        ]
        .into_iter()
        .find(|variant| variant.name() == name)
        .ok_or("unknown Vulkan comparison variant")
    }
}

pub fn vulkan_session(
    model: &Model,
    options: SessionOptions,
    variant: VulkanVariant,
) -> Result<Session, Error> {
    #[cfg(feature = "vulkan")]
    if let Engine::Vulkan(vk) = &model.engine {
        return Ok(Session {
            logical: Logical::new(options.context_len)?,
            engine: Live::Vulkan(crate::vulkan::VulkanSession::new_variant(
                Arc::clone(vk),
                options,
                variant,
            )?),
        });
    }
    let _ = (model, options, variant);
    Err(Error::BackendUnavailable(
        "this comparison plan requires a Vulkan model".into(),
    ))
}

#[cfg(feature = "vulkan")]
pub struct VulkanDetails<'a> {
    pub device: &'a VulkanDevice,
    pub api_version: [u32; 3],
    pub driver_version: u32,
    pub driver_name: Option<String>,
    pub driver_info: Option<String>,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: ash::vk::PhysicalDeviceType,
    pub timestamp_period_ns: f32,
    pub queue_family: u32,
    pub timestamp_valid_bits: u32,
}

#[cfg(feature = "vulkan")]
pub fn vulkan_details(model: &Model) -> Option<VulkanDetails<'_>> {
    match &model.engine {
        Engine::Cpu(_) => None,
        Engine::Vulkan(vk) => Some(vk.details()),
    }
}

pub fn verify_vulkan_cache_layout(model: &Model) -> Result<(), Error> {
    match &model.engine {
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(vk) => vk.verify_cache_layout(),
        Engine::Cpu(_) => Err(Error::BackendUnavailable(
            "cache layout probe requires Vulkan".into(),
        )),
    }
}

/// Exercise the actual Vulkan vocabulary and sampling shaders on synthetic
/// inputs without opening a checkpoint.
pub fn verify_vulkan_sampling(
    device_uuid: Option<crate::VulkanDeviceId>,
    validation: bool,
) -> Result<crate::VulkanDevice, Error> {
    #[cfg(feature = "vulkan")]
    {
        crate::vulkan::verify_sampling(device_uuid, validation)
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (device_uuid, validation);
        Err(Error::VulkanDisabled)
    }
}

pub struct DispatchTiming {
    pub shader: &'static str,
    pub grid: [u32; 3],
    pub width: u32,
    pub rows: [u32; 4],
    pub block_words: [u32; 4],
    pub dispatches: u32,
    pub samples: Vec<Duration>,
}

pub struct DecodeProfile {
    pub plain: Vec<Duration>,
    pub instrumented: Vec<Duration>,
    pub elapsed_gpu: Vec<Duration>,
    pub tail: Vec<Duration>,
    pub stages: Vec<DispatchTiming>,
}

/// Profile a real pending-token decode without changing ordinary generation.
/// Missing prerequisites and exhaustion of profiling command resources,
/// timing storage, or checkpoint storage do not poison the session.
/// Unavailable or invalid timestamp samples leave the session usable after restoration.
pub fn decode_profile(session: &mut Session, reps: usize) -> Result<DecodeProfile, Error> {
    session.logical.check()?;
    #[cfg(feature = "vulkan")]
    if let Live::Vulkan(vk) = &mut session.engine {
        if session.logical.generation_limit(1)? == 0 {
            return Err(Error::BackendFailure(
                "decode profiling requires room to generate before EOS".into(),
            ));
        }
        vk.check_decode_profile(reps)?;
        let result = vk.decode_profile(reps);
        return session.logical.complete(result)?;
    }
    let _ = reps;
    Err(Error::BackendUnavailable(
        "decode profile requires Vulkan".into(),
    ))
}

pub struct KernelTiming {
    pub stage: &'static str,
    pub variant: &'static str,
    pub shape: &'static str,
    pub samples: Vec<Duration>,
}

macro_rules! projection_shape_labels {
    ($kind:ident, $rows:literal, $width:literal; $($batch:literal),+ $(,)?) => {
        [$(
            ($batch, concat!(
                stringify!($kind), "_K M=", stringify!($rows), " K=", stringify!($width),
                " N=", stringify!($batch)
            ))
        ),+]
    };
}
pub(crate) use projection_shape_labels;

pub fn stream(model: &Model, reps: usize) -> Result<(usize, Vec<Duration>), Error> {
    if reps == 0 {
        return Err(Error::InvalidOutput {
            expected: 1,
            actual: 0,
        });
    }
    match &model.engine {
        Engine::Cpu(cpu) => cpu.stream(reps),
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(vk) => vk.stream(reps),
    }
}

pub fn kernels(model: &Model, reps: usize) -> Result<Vec<KernelTiming>, Error> {
    if reps == 0 {
        return Err(Error::InvalidOutput {
            expected: 1,
            actual: 0,
        });
    }
    match &model.engine {
        Engine::Cpu(cpu) => cpu.kernels(reps),
        #[cfg(feature = "vulkan")]
        Engine::Vulkan(vk) => vk.kernels(reps),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_rejects_vulkan_options_for_cpu_before_opening_checkpoint() {
        for (validation, variant) in [(true, None), (false, Some(VulkanVariant::PackedHeadBlock))] {
            let result = load(
                Path::new(""),
                Backend::Cpu { threads: None },
                validation,
                variant,
            );
            assert!(matches!(
                result,
                Err(Error::BackendUnavailable(std::borrow::Cow::Borrowed(
                    "validation and Vulkan variants require a Vulkan model"
                )))
            ));
        }
    }
}
