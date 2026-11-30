#[cfg(feature = "lab")]
mod bench;
#[cfg(feature = "lab")]
mod cache_probe;
mod device;
mod memory;
mod pipeline;
mod record;
#[cfg(feature = "lab")]
mod sampling_probe;
mod submit;
#[cfg(feature = "lab")]
mod trace;
mod warm;
mod weights;

pub(crate) use device::Device;
#[cfg(feature = "lab")]
pub(crate) use sampling_probe::verify as verify_sampling;
pub(crate) use warm::VulkanWarm;

use std::sync::Arc;

use ash::vk;

use self::memory::{
    Buffer, BufferPlan, MemoryClass, is_memory_map_failure, is_setup_storage_exhaustion,
};
use self::pipeline::{Pipelines, Recorder, Shader};
use self::record::{
    Arena, AttentionGrid, AttentionPosition, PackedProfile, TUNED_DEEP_SPLIT_START,
};
use self::submit::{Commands, barrier};
use self::weights::{PreparedWeights, TiedLayout, Weights};
use crate::artifact;
#[cfg(feature = "lab")]
use crate::lab::VulkanVariant;
use crate::model::Rope;
use crate::sampling::{WINDOW, WideSampler, copy_validated_logits};
use crate::session::{SamplingPlan, SamplingRoute, is_eos};
use crate::{Error, Sampler, SessionOptions, VOCAB_SIZE, VulkanDevice, VulkanDeviceId};

const APPEND_HISTORY_FROM: usize = 10; // shaders/control.comp
const INPUT: usize = 16;
const OUTPUT: usize = 80;
#[cfg(feature = "lab")]
const NATURAL_ID: usize = 88;
const CONTROL_WORDS: usize = 96;
const LOGIT_BYTES: usize = VOCAB_SIZE * size_of::<f32>();
const DEFAULT_BURST: usize = 4;
#[cfg(feature = "lab")]
const VERIFY_BURST: usize = 8;
// The deepest qualified append used 16,384 tokens with room for 128
// generated tokens and the pending-token position.
const PACKED_DOT_MAX_CONTEXT: usize = 16_513;
const NO_PENDING: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Burst {
    steps: usize,
    deep: bool,
    sample_first: bool,
}

#[derive(Clone, Copy)]
struct BurstLayout {
    shallow: usize,
    deep: usize,
    starts: usize,
}

impl BurstLayout {
    // Scratch, up to two start slots (singleton and multi-token), and
    // shallow/deep continuation banks. Lab also reserves teacher singletons.
    #[cfg(feature = "lab")]
    const MAX_SLOTS: usize = 4 + 2 * (VERIFY_BURST.ilog2() as usize + 2);
    #[cfg(not(feature = "lab"))]
    const MAX_SLOTS: usize = 3 + 2 * (DEFAULT_BURST.ilog2() as usize + 1);

    fn new(context: usize, tuned: bool, route: SamplingRoute, limit: usize) -> Self {
        if matches!(route, SamplingRoute::Wide(_)) {
            return Self {
                shallow: 0,
                deep: 0,
                starts: 0,
            };
        }
        let slots = |outputs: usize| {
            // The next power-of-two bucket also serves smaller requests.
            if outputs == 0 {
                0
            } else {
                outputs.next_power_of_two().min(limit).ilog2() as usize + 1
            }
        };
        // A continuation already has a pending token. Its first deep query
        // can reach the cutoff, then sample only if there is space beyond it.
        let deep_outputs = if tuned {
            context.saturating_sub(TUNED_DEEP_SPLIT_START)
        } else {
            0
        };
        Self {
            // Every continuation already occupies a prefix and one pending slot.
            shallow: slots(context.saturating_sub(2)),
            deep: slots(deep_outputs),
            starts: (context - 1).min(2),
        }
    }

    fn bank(self, deep: bool) -> std::ops::Range<usize> {
        let start = 1 + self.starts;
        if deep {
            start + self.shallow..start + self.shallow + self.deep
        } else {
            start..start + self.shallow
        }
    }

    fn ordinary_index(self, deep: bool, steps: usize) -> usize {
        let bank = self.bank(deep);
        let index = bank.start + steps.trailing_zeros() as usize;
        debug_assert!(steps.is_power_of_two() && bank.contains(&index));
        index
    }

    fn start_index(self, outputs: usize) -> usize {
        let index = 1 + usize::from(outputs > 1);
        debug_assert!(outputs != 0 && index <= self.starts);
        index
    }

    #[cfg(feature = "lab")]
    fn forced_index(self, sample_first: bool, deep: bool) -> usize {
        debug_assert!(if sample_first {
            self.starts != 0 && !deep
        } else if deep {
            self.deep != 0
        } else {
            self.shallow != 0
        });
        self.bank(true).end + usize::from(!sample_first) + usize::from(deep)
    }

    fn count(self) -> u32 {
        let count = self.bank(true).end;
        #[cfg(feature = "lab")]
        let count = count
            + usize::from(self.starts != 0)
            + usize::from(self.shallow != 0)
            + usize::from(self.deep != 0);
        count as u32
    }
}

const _: () = assert!(BurstLayout::MAX_SLOTS <= u16::BITS as usize);
// These caches are outside the burst layout. Like burst slots, they allocate
// on first recording and are not overwritten by transient copies or resets.
const APPEND_BODY_COMMAND: usize = BurstLayout::MAX_SLOTS;
const PENDING_READOUT_COMMAND: usize = APPEND_BODY_COMMAND + 1;
const APPEND_SINGLE_COMMAND: usize = PENDING_READOUT_COMMAND + 1;
const RAW_READOUT_COMMAND: usize = APPEND_SINGLE_COMMAND + 1;

fn burst_route(deep_bursts: bool, cached: usize, pending: bool, requested: usize) -> (usize, bool) {
    if !deep_bursts {
        return (requested, false);
    }
    // Position is the number of cached tokens. The next actual query includes
    // its new K/V row; without a pending token the first output is sample-only.
    let shallow_queries = (TUNED_DEEP_SPLIT_START - 1).saturating_sub(cached);
    if shallow_queries == 0 {
        return (requested, pending || requested > 1);
    }
    let shallow_outputs = shallow_queries + usize::from(!pending);
    // Stop before the first deep query so changing the requested burst size
    // cannot change that query's reduction order.
    (requested.min(shallow_outputs), false)
}

fn burst_output(result: &[[u8; 4]], requested: usize, old_len: usize) -> Result<&[[u8; 4]], Error> {
    let word = |i: usize| u32::from_ne_bytes(result[i]);
    // The head shaders set bit 0 of the failure word on a NaN or infinity.
    let failure = word(5);
    if failure == 1 {
        return Err(Error::NonFiniteLogits);
    }
    let invalid = || Error::BackendFailure("invalid Vulkan generation status".into());
    let count = word(2) as usize;
    let stop = word(3);
    let eos = stop == 1;
    if failure != 0 || stop > 1 || count > requested || (!eos && count != requested) {
        return Err(invalid());
    }
    let tokens = result.get(OUTPUT..OUTPUT + count).ok_or_else(invalid)?;
    let (&last, earlier) = tokens.split_last().ok_or_else(invalid)?;
    let last = u32::from_ne_bytes(last);
    if word(0) as usize != old_len + count - 1
        || word(1) != last
        || eos != is_eos(last)
        || last as usize >= VOCAB_SIZE
        || earlier
            .iter()
            .copied()
            .map(u32::from_ne_bytes)
            .any(|id| id as usize >= VOCAB_SIZE || is_eos(id))
    {
        return Err(invalid());
    }
    Ok(tokens)
}

struct BurstResult {
    written: usize,
    eos: bool,
    #[cfg(feature = "lab")]
    natural: Option<u32>,
}

pub(crate) struct Vulkan {
    pipelines: Pipelines,
    weights: Weights,
    device: Arc<Device>,
}

#[cfg(feature = "lab")]
#[derive(Default)]
pub(crate) struct VulkanLoadOptions {
    pub(crate) validation: bool,
    pub(crate) block_major_tied: bool,
}

pub(crate) struct PreparedVulkan {
    device: Arc<Device>,
    weights: PreparedWeights,
    tied_layout: TiedLayout,
}

impl PreparedVulkan {
    pub(crate) fn new(
        uuid: Option<VulkanDeviceId>,
        #[cfg(feature = "lab")] options: VulkanLoadOptions,
    ) -> Result<Self, Error> {
        let device = Device::new(
            uuid,
            #[cfg(feature = "lab")]
            options.validation,
        )?;
        let weights = PreparedWeights::new(&device)?;
        let tied_layout = TiedLayout::RowMajor;
        #[cfg(feature = "lab")]
        let tied_layout = if options.block_major_tied {
            TiedLayout::BlockMajor
        } else {
            tied_layout
        };
        Ok(Self {
            device,
            weights,
            tied_layout,
        })
    }

    pub(crate) fn load(self, source: Arc<artifact::Weights>) -> Result<Vulkan, Error> {
        let Self {
            device,
            weights,
            tied_layout,
        } = self;
        let weights = {
            let rope = Rope::shared()?;
            weights.upload(&device, &source.bytes, source.plan, &rope, tied_layout)?
        };
        drop(source);
        let pipelines = Pipelines::new(&device)?;
        Ok(Vulkan {
            pipelines,
            weights,
            device,
        })
    }
}

impl Vulkan {
    pub(crate) fn info(&self) -> &VulkanDevice {
        &self.device.info
    }

    #[cfg(feature = "lab")]
    pub(crate) fn details(&self) -> crate::lab::VulkanDetails<'_> {
        self.device.details()
    }
}

fn allocate_arena(
    device: &Arc<Device>,
    context: usize,
    sampling: SamplingPlan,
    packed: Option<PackedProfile>,
    #[cfg(feature = "lab")] force_separate: bool,
    #[cfg(feature = "lab")] variant: Option<VulkanVariant>,
) -> Result<(Arena, Buffer, Vec<Buffer>), Error> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    #[cfg(not(feature = "lab"))]
    let force_separate = false;
    if !force_separate {
        let arena = Arena::layout(
            context,
            sampling,
            false,
            packed,
            #[cfg(feature = "lab")]
            variant,
        )?;
        if let Some(buffer) = Buffer::try_device_local(device, arena.size, usage)? {
            return Ok((arena, buffer, Vec::new()));
        }
    }

    let mut arena = Arena::layout(
        context,
        sampling,
        true,
        packed,
        #[cfg(feature = "lab")]
        variant,
    )?;
    let bytes = Arena::kv_buffer_size(context);
    let kv = BufferPlan::new(device, bytes, usage)?;
    let core = BufferPlan::new(device, arena.size, usage)?;
    let (buffer, external_kv) = core.bind_split::<{ record::ATTENTION_LAYERS * 2 }>(&kv)?;
    for (address, bank) in arena
        .kv_addresses
        .as_flattened_mut()
        .iter_mut()
        .zip(&external_kv)
    {
        *address = bank.address;
    }
    Ok((arena, buffer, external_kv))
}

struct WideDecode {
    sampler: WideSampler,
    index: u64,
}

pub(crate) struct VulkanSession {
    commands: Commands<{ RAW_READOUT_COMMAND + 1 }>,
    buffer: Buffer,
    _external_kv: Vec<Buffer>,
    control: Buffer,
    model: Arc<Vulkan>,
    arena: Arena,
    options: SessionOptions,
    position: usize,
    // Only read at position zero: a used arena needs a partial reset rather
    // than the first-use fill that also initializes the device history.
    reuse_arena: bool,
    pending: Option<u32>,
    bursts: BurstLayout,
    recorded_bursts: u16,
    recorded_start: Option<Burst>,
    recorded_append_body: bool,
    recorded_append_single: Option<AttentionGrid>,
    recorded_pending_readout: Option<AttentionGrid>,
    recorded_raw_readout: bool,
    readback: Option<Buffer>,
    // A validated, host-visible row for the forwarded prefix, not its pending token.
    readback_valid: bool,
    wide: Option<WideDecode>,
    #[cfg(feature = "lab")]
    checkpoints: Option<trace::Checkpoints>,
}

fn words_as_bytes(words: &[u32]) -> &[u8] {
    // u32 contains no padding; exposed only for this borrow.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

fn words_as_bytes_mut(words: &mut [u32]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(
            words.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(words),
        )
    }
}

fn logits_readback(dev: &Arc<Device>, shader_readable: bool) -> Result<Buffer, Error> {
    let mut usage = vk::BufferUsageFlags::TRANSFER_DST;
    if shader_readable {
        usage |= vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    }
    Buffer::new(dev, LOGIT_BYTES as u64, usage, MemoryClass::Host)
}

fn ensure_logits_readback(
    slot: &mut Option<Buffer>,
    dev: &Arc<Device>,
    shader_readable: bool,
) -> Result<vk::Buffer, Error> {
    if let Some(buffer) = slot {
        return Ok(buffer.handle);
    }
    let buffer = logits_readback(dev, shader_readable)?;
    let handle = buffer.handle;
    *slot = Some(buffer);
    Ok(handle)
}

fn record_host_to_compute(dev: &Device, cmd: vk::CommandBuffer) {
    barrier(
        dev,
        cmd,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_WRITE,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
    );
}

fn record_compute_readback(
    dev: &Device,
    cmd: vk::CommandBuffer,
    src: vk::Buffer,
    dst: &Buffer,
    copies: &[vk::BufferCopy],
) {
    // The pending forward can also write the persistently mapped control.
    // Order earlier copies into the reusable readback before overwriting it.
    barrier(
        dev,
        cmd,
        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::TRANSFER_READ
            | vk::AccessFlags2::TRANSFER_WRITE
            | vk::AccessFlags2::HOST_READ,
    );
    unsafe { dev.raw.cmd_copy_buffer(cmd, src, dst.handle, copies) };
    let mut stages = vk::PipelineStageFlags2::HOST;
    let mut reads = vk::AccessFlags2::HOST_READ;
    if dst.address != 0 {
        // The native sampler can read this same row in a later submission.
        stages |= vk::PipelineStageFlags2::COMPUTE_SHADER;
        reads |= vk::AccessFlags2::SHADER_READ;
    }
    barrier(
        dev,
        cmd,
        vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        stages,
        reads,
    );
}

fn sync_forward_control(control: &Buffer) -> Result<(), Error> {
    // Modes 0 and 2 write position and pending. After the host dependency and
    // fence, invalidate their atoms so partial host writes cannot flush stale
    // neighbors on noncoherent memory. Coherent memory needs no invalidate.
    unsafe { control.read_mapped(0, 2 * size_of::<u32>(), |_| ()) }
}

/// # Safety
/// The first `count` F32 words must be initialized and synchronized with a
/// completed device write, with no conflicting writes during `inspect`.
/// `cached` also requires previous host visibility, including invalidation
/// on noncoherent memory.
unsafe fn read_logits_row<T>(
    readback: &Buffer,
    count: usize,
    cached: bool,
    inspect: impl FnOnce(&[f32]) -> T,
) -> Result<T, Error> {
    let inspect = |bytes: &[u8]| {
        // Vulkan aligns offset-zero mappings to minMemoryMapAlignment.
        let address = bytes.as_ptr().cast::<f32>();
        if !address.is_aligned() {
            return Err(Error::BackendFailure(
                "Vulkan logit readback was not aligned to f32".into(),
            ));
        }
        // SAFETY: The mapped read exposes exactly count initialized F32
        // words at offset zero, and the alignment was checked above. Every
        // F32 bit pattern is valid; the borrow lasts only for the callback.
        Ok(inspect(unsafe {
            std::slice::from_raw_parts(address, count)
        }))
    };
    let bytes = count * size_of::<f32>();
    unsafe {
        if cached {
            readback.read_visible_mapped(0, bytes, inspect)
        } else {
            readback.read_mapped(0, bytes, inspect)
        }
    }?
}

fn append_history_from(position: usize, pending: bool, appended: usize) -> u32 {
    // A full new window replaces all prior history. Use the absolute
    // position in the forwarded stream, where a pending token comes first.
    appended.checked_sub(WINDOW).map_or(0, |discarded| {
        (position + usize::from(pending) + discarded) as u32
    })
}

fn sampling_plan(sampler: Sampler) -> Result<SamplingPlan, Error> {
    let mut plan = SamplingPlan::new(sampler)?;
    // The host recovers when a positive score offsets an overflowing
    // frequency product. The device's separate operations may saturate it.
    if plan.settings.penalties.frequency > f32::MAX / WINDOW as f32 {
        plan.route = SamplingRoute::Wide(match plan.route {
            SamplingRoute::Argmax => 1,
            SamplingRoute::Bounded(k) | SamplingRoute::Wide(k) => k,
        });
    }
    Ok(plan)
}

impl VulkanSession {
    pub(crate) fn new(model: Arc<Vulkan>, options: SessionOptions) -> Result<Self, Error> {
        Self::new_with_bursts(model, options, DEFAULT_BURST)
    }

    fn new_with_bursts(
        model: Arc<Vulkan>,
        options: SessionOptions,
        burst_limit: usize,
    ) -> Result<Self, Error> {
        let packed = model.device.qualified_packed_dot
            && options.sampler == Sampler::default()
            && options.context_len <= PACKED_DOT_MAX_CONTEXT;
        Self::new_inner(
            model,
            options,
            packed.then_some(PackedProfile { tuned: true }),
            burst_limit,
            #[cfg(feature = "lab")]
            false,
            #[cfg(feature = "lab")]
            None,
        )
    }

    #[cfg(feature = "lab")]
    pub(crate) fn new_f32(model: Arc<Vulkan>, options: SessionOptions) -> Result<Self, Error> {
        Self::new_inner(model, options, None, DEFAULT_BURST, false, None)
    }

    #[cfg(feature = "lab")]
    pub(crate) fn new_variant(
        model: Arc<Vulkan>,
        options: SessionOptions,
        variant: VulkanVariant,
    ) -> Result<Self, Error> {
        let packed = variant.gdn_chunk().is_none();
        if packed && !model.device.packed_dot {
            return Err(Error::BackendUnavailable(
                "packed Vulkan dot requires accelerated mixed-signedness 4×8-bit integer dot"
                    .into(),
            ));
        }
        if variant.uses_shuffle_head() && !model.device.subgroup_head {
            return Err(Error::BackendUnavailable(
                "packed head shuffle requires full compute subgroups and subgroup shuffle".into(),
            ));
        }
        if variant.uses_block_major_head() != model.weights.tied_layout.is_block_major() {
            return Err(Error::BackendUnavailable(
                "open the comparison model with the requested tied-weight layout".into(),
            ));
        }
        let profile = packed.then_some(PackedProfile {
            tuned: variant == VulkanVariant::PackedTuned,
        });
        Self::new_inner(model, options, profile, DEFAULT_BURST, false, Some(variant))
    }

    fn new_inner(
        model: Arc<Vulkan>,
        options: SessionOptions,
        packed: Option<PackedProfile>,
        burst_limit: usize,
        #[cfg(feature = "lab")] force_separate: bool,
        #[cfg(feature = "lab")] variant: Option<VulkanVariant>,
    ) -> Result<Self, Error> {
        let sampling = sampling_plan(options.sampler)?;
        let dev = &model.device;
        let (arena, buffer, external_kv) = allocate_arena(
            dev,
            options.context_len,
            sampling,
            packed,
            #[cfg(feature = "lab")]
            force_separate,
            #[cfg(feature = "lab")]
            variant,
        )?;
        #[cfg(feature = "lab")]
        let arena = {
            let mut arena = arena;
            arena.tied_block_major = model.weights.tied_layout.is_block_major();
            arena
        };
        let bda =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
        let wide = if matches!(sampling.route, SamplingRoute::Wide(_)) {
            Some(WideDecode {
                sampler: WideSampler::new(sampling)?,
                index: 0,
            })
        } else {
            None
        };
        let readback = wide
            .is_some()
            .then(|| logits_readback(dev, false))
            .transpose()?;
        let bursts = BurstLayout::new(
            options.context_len,
            arena.tuned,
            sampling.route,
            burst_limit,
        );
        let commands = Commands::new(dev, bursts.count())?;
        let mut this = Self {
            commands,
            buffer,
            _external_kv: external_kv,
            control,
            model,
            arena,
            options,
            position: 0,
            reuse_arena: false,
            pending: None,
            bursts,
            recorded_bursts: 0,
            recorded_start: None,
            recorded_append_body: false,
            recorded_append_single: None,
            recorded_pending_readout: None,
            recorded_raw_readout: false,
            readback,
            readback_valid: false,
            wide,
            #[cfg(feature = "lab")]
            checkpoints: None,
        };
        this.reset_control()?;
        this.model.device.check_health()?;
        Ok(this)
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn check_health(&self) -> Result<(), Error> {
        self.model.device.check_health()
    }

    fn recorder(&self, cmd: vk::CommandBuffer) -> Recorder<'_> {
        Recorder::new(
            &self.model.pipelines,
            cmd,
            [
                self.model.weights.buffer.address,
                self.buffer.address,
                self.control.address,
            ],
        )
    }

    #[cfg(feature = "lab")]
    fn traced_recorder(&self, cmd: vk::CommandBuffer, capture: bool) -> Recorder<'_> {
        let mut recorder = self.recorder(cmd);
        if capture {
            recorder.capture = self
                .checkpoints
                .as_ref()
                .map(|trace| trace.target(self.buffer.handle));
        }
        recorder
    }

    #[cfg(feature = "lab")]
    pub(crate) fn enable_trace(&mut self) -> Result<(), Error> {
        if self.checkpoints.is_some() {
            return self.model.device.check_health();
        }
        self.checkpoints = Some(trace::Checkpoints::new(&self.model.device)?);
        Ok(())
    }

    #[cfg(feature = "lab")]
    pub(crate) fn trace(&self) -> Option<&crate::lab::Trace> {
        self.checkpoints
            .as_ref()
            .map(|c| &c.trace)
            .filter(|t| t.position.checked_add(1) == Some(self.position))
    }

    #[cfg(feature = "lab")]
    fn capture(&mut self) -> Result<(), Error> {
        if let Some(trace) = &mut self.checkpoints {
            trace.capture(self.position - 1)?;
        }
        Ok(())
    }

    fn reset_control(&mut self) -> Result<(), Error> {
        let mut words = [0; CONTROL_WORDS];
        words[1] = NO_PENDING;
        words[6] = self.options.seed as u32;
        words[7] = (self.options.seed >> 32) as u32;
        words[9] = self.options.context_len as u32;
        self.write_control(0, &words)
    }

    fn write_control(&mut self, word: usize, values: &[u32]) -> Result<(), Error> {
        // Submissions wait for their fence; paths that write mapped control
        // also invalidate device-written atoms before these partial updates.
        unsafe {
            self.control
                .write((4 * word) as u64, words_as_bytes(values))
        }
    }

    fn prepare_burst(
        &mut self,
        count: usize,
        #[cfg(feature = "lab")] teacher: Option<u32>,
    ) -> Result<(), Error> {
        const START: usize = 2;
        let end = 6;
        #[cfg(feature = "lab")]
        let end = if teacher.is_some() { INPUT + 1 } else { end };
        // Previous shader writes were synchronized and invalidated. Leave
        // EOS and all other words unchanged, flushing the touched span once.
        unsafe {
            self.control
                .write_mapped((START * 4) as u64, (end - START) * 4, |bytes| {
                    bytes[..4].write_copy_of_slice(&0_u32.to_ne_bytes());
                    bytes[8..16].write_copy_of_slice(words_as_bytes(&[count as u32, 0]));
                    #[cfg(feature = "lab")]
                    if let Some(id) = teacher {
                        bytes[(INPUT - START) * 4..].write_copy_of_slice(&id.to_ne_bytes());
                    }
                    Ok(())
                })
        }
    }

    fn record_append_start(&self, cmd: vk::CommandBuffer) {
        if self.position != 0 {
            self.from_host(cmd);
            return;
        }
        debug_assert!(self.pending.is_none());
        let dev = &self.model.device;
        let transfer = vk::PipelineStageFlags2::TRANSFER;
        let transfer_write = vk::AccessFlags2::TRANSFER_WRITE;
        let (stages, writes) = if self.reuse_arena {
            // The append commit can read the previous repetition window,
            // including history written by a checkpoint restore.
            (
                transfer | vk::PipelineStageFlags2::COMPUTE_SHADER,
                transfer_write | vk::AccessFlags2::SHADER_WRITE,
            )
        } else if let Some(zero) = self.arena.initial_history_range() {
            unsafe {
                dev.raw.cmd_fill_buffer(
                    cmd,
                    self.buffer.handle,
                    zero.start,
                    zero.end - zero.start,
                    0,
                );
            }
            (transfer, transfer_write)
        } else {
            self.from_host(cmd);
            return;
        };
        barrier(
            dev,
            cmd,
            stages | vk::PipelineStageFlags2::HOST,
            writes | vk::AccessFlags2::HOST_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
    }

    pub(crate) fn clear(&mut self) -> Result<(), Error> {
        self.model.device.check_health()?;
        self.reset_control()?;
        self.reuse_arena |= self.position != 0;
        self.position = 0;
        self.pending = None;
        self.readback_valid = false;
        if let Some(wide) = &mut self.wide {
            wide.index = 0;
            if let Some(history) = &mut wide.sampler.history {
                history.clear();
            }
        }
        Ok(())
    }

    fn from_host(&self, cmd: vk::CommandBuffer) {
        record_host_to_compute(&self.model.device, cmd);
    }

    fn forward(
        &self,
        rec: &Recorder<'_>,
        mode: u32,
        count: usize,
        skip: usize,
        readout: bool,
        position: AttentionPosition,
    ) {
        record::forward(
            rec,
            &self.model.weights.plan,
            &self.arena,
            self.model.weights.rope,
            mode,
            count as u32,
            skip as u32,
            readout,
            position,
        );
    }

    pub(crate) fn append(&mut self, ids: &[u32]) -> Result<(), Error> {
        const EOS_WORD: usize = 3;
        debug_assert!(!ids.is_empty());
        self.readback_valid = false;
        let history_from = append_history_from(self.position, self.pending.is_some(), ids.len());
        let mut start = EOS_WORD;
        let mut remaining = ids;
        while !remaining.is_empty() {
            let skip = usize::from(self.pending.is_some());
            let n = remaining.len().min(self.arena.chunk - skip);
            let (chunk, tail) = remaining.split_at(n);
            remaining = tail;
            let len = skip + n;
            // Only the first chunk resets EOS and publishes the history
            // cutoff. Flush both with the input in the existing mapped write.
            let header_bytes = (INPUT - start) * 4;
            let pending = self.pending;
            // SAFETY: The previous submission is complete, and its device
            // writes were invalidated before modifying any control atoms.
            unsafe {
                self.control
                    .write_mapped((start * 4) as u64, header_bytes + len * 4, |bytes| {
                        let (header, mut input) = bytes.split_at_mut(header_bytes);
                        if !header.is_empty() {
                            header[..4].write_copy_of_slice(&0_u32.to_ne_bytes());
                            let offset = (APPEND_HISTORY_FROM - EOS_WORD) * 4;
                            header[offset..offset + 4]
                                .write_copy_of_slice(&history_from.to_ne_bytes());
                        }
                        if let Some(id) = pending {
                            let (first, rest) = input.split_at_mut(4);
                            first.write_copy_of_slice(&id.to_ne_bytes());
                            input = rest;
                        }
                        input.write_copy_of_slice(words_as_bytes(chunk));
                        Ok(())
                    })?;
            }
            start = INPUT;
            let readout = remaining.is_empty();
            // A nonfinal chunk without a prepended pending token is always
            // full. After initialization, its only dynamic inputs are in control.
            let cached_body = self.position != 0 && skip == 0 && len > 1 && !readout;
            let prefix = self.position + len;
            // A warm singleton reads its token and prefix from control. Its
            // complete recording depends on the prefix only through the grid.
            let singleton = self.position != 0 && skip == 0 && len == 1 && readout;
            // A trace can be replaced or disabled; don't cache its copies.
            #[cfg(feature = "lab")]
            let singleton = singleton && self.checkpoints.is_none();
            let grid = singleton.then(|| record::singleton_attention_grid(&self.arena, prefix, 0));
            let (preferred, cached, position) = if cached_body {
                (
                    APPEND_BODY_COMMAND,
                    self.recorded_append_body,
                    AttentionPosition::PrefillBody,
                )
            } else {
                let (index, cached) = match grid {
                    Some(grid) => (
                        APPEND_SINGLE_COMMAND,
                        self.recorded_append_single == Some(grid),
                    ),
                    None => (0, false),
                };
                (index, cached, AttentionPosition::KnownPrefix(prefix))
            };
            let index = if cached {
                preferred
            } else {
                if grid.is_some() {
                    self.recorded_append_single = None;
                }
                let (index, cmd) = self.commands.begin_preferred(preferred)?;
                self.record_append_start(cmd);
                #[cfg(feature = "lab")]
                let recorder = self.traced_recorder(cmd, readout);
                #[cfg(not(feature = "lab"))]
                let recorder = self.recorder(cmd);
                self.forward(&recorder, 0, len, skip, readout, position);
                self.sync_forward_readback(cmd, &recorder);
                self.commands.end(cmd)?;
                if index != 0 {
                    self.recorded_append_body |= cached_body;
                    if grid.is_some() {
                        self.recorded_append_single = grid;
                    }
                }
                index
            };
            self.commands.run_recorded(index)?;
            sync_forward_control(&self.control)?;
            self.position += len;
            self.pending = None;
            #[cfg(feature = "lab")]
            if readout {
                self.capture()?;
            }
        }
        if let Some(history) = self
            .wide
            .as_mut()
            .and_then(|wide| wide.sampler.history.as_mut())
        {
            history.extend(ids);
        }
        Ok(())
    }

    // The inner result is reserved for first-use readback setup. It fails
    // before recording any work or consuming the pending token.
    pub(crate) fn logits(&mut self, out: &mut [f32]) -> Result<Result<(), Error>, Error> {
        let dev = &self.model.device;
        match ensure_logits_readback(&mut self.readback, dev, self.arena.native_sampling()) {
            Ok(_) => {}
            Err(error) if is_setup_storage_exhaustion(&error) || is_memory_map_failure(&error) => {
                dev.check_health()?;
                return Ok(Err(error));
            }
            Err(error) => return Err(error),
        }
        self.prepare_logits()?;
        let readback = self.readback.as_ref().unwrap();
        // SAFETY: prepare_logits completed the write or reused a visible row.
        if self.readback_valid {
            unsafe { read_logits_row(readback, VOCAB_SIZE, true, |row| out.copy_from_slice(row)) }?;
        } else {
            unsafe {
                read_logits_row(readback, VOCAB_SIZE, false, |row| {
                    copy_validated_logits(out, row)
                })
            }??;
            self.readback_valid = true;
        }
        Ok(Ok(()))
    }

    fn prepare_logits(&mut self) -> Result<(), Error> {
        if self.readback_valid && self.pending.is_none() {
            return self.model.device.check_health();
        }
        self.readback_valid = false;
        self.project_logits()
    }

    fn project_logits(&mut self) -> Result<(), Error> {
        let grid = self
            .pending
            .map(|_| record::singleton_attention_grid(&self.arena, self.position + 1, 2));
        let (preferred, recorded) = match grid {
            // The projection alone binds only session-lifetime buffers.
            None => (RAW_READOUT_COMMAND, self.recorded_raw_readout),
            // A traced forward bakes the trace destination into the command.
            #[cfg(feature = "lab")]
            Some(_) if self.checkpoints.is_some() => (0, false),
            Some(grid) => (
                PENDING_READOUT_COMMAND,
                self.recorded_pending_readout == Some(grid),
            ),
        };
        let index = if recorded {
            preferred
        } else {
            if preferred == PENDING_READOUT_COMMAND {
                self.recorded_pending_readout = None;
            }
            let (index, cmd) = self.commands.begin_preferred(preferred)?;
            // The session never replaces its readback allocation.
            self.record_logits_readout(cmd, grid);
            self.commands.end(cmd)?;
            match index {
                RAW_READOUT_COMMAND => self.recorded_raw_readout = true,
                PENDING_READOUT_COMMAND => self.recorded_pending_readout = grid,
                _ => debug_assert_eq!(index, 0),
            }
            index
        };
        self.commands.run_recorded(index)?;
        if grid.is_some() {
            sync_forward_control(&self.control)?;
            self.pending = None;
            self.position += 1;
            #[cfg(feature = "lab")]
            self.capture()?;
        }
        Ok(())
    }

    fn record_logits_readout(&self, cmd: vk::CommandBuffer, grid: Option<AttentionGrid>) {
        let dev = &self.model.device;
        if grid.is_some() {
            self.from_host(cmd);
        }
        #[cfg(feature = "lab")]
        let recorder = self.traced_recorder(cmd, grid.is_some());
        #[cfg(not(feature = "lab"))]
        let recorder = self.recorder(cmd);
        if let Some(grid) = grid {
            self.forward(
                &recorder,
                2,
                1,
                0,
                true,
                AttentionPosition::PendingReadout(grid),
            );
        }
        record::raw_head(&recorder, &self.model.weights.plan, &self.arena);
        let copies = [vk::BufferCopy::default()
            .src_offset(u64::from(self.arena.logits) * 4)
            .size(LOGIT_BYTES as u64)];
        let readback = self.readback.as_ref().expect("allocated logit readback");
        record_compute_readback(dev, cmd, self.buffer.handle, readback, &copies);
    }

    fn wide_next(&mut self, #[cfg(feature = "lab")] teacher: Option<u32>) -> Result<u32, Error> {
        // Unlike native sampling, this route allocates its readback at setup.
        self.prepare_logits()?;
        let seed = self.options.seed;
        let readback = self.readback.as_ref().unwrap();
        let WideDecode { sampler, index } = self.wide.as_mut().unwrap();
        // SAFETY: prepare_logits completed the write or reused a visible row.
        let selected = unsafe {
            read_logits_row(readback, VOCAB_SIZE, self.readback_valid, |scores| {
                sampler.select(scores, seed, *index)
            })
        }??;
        #[cfg(feature = "lab")]
        let committed = teacher.unwrap_or(selected);
        #[cfg(not(feature = "lab"))]
        let committed = selected;
        // Publish only the pending ID; the next forward will consume it.
        self.write_control(1, &[committed])?;
        self.pending = Some(committed);
        // The sampler validated the raw row; committing a pending ID does not
        // change it, and a checkpoint can still return to this position.
        self.readback_valid = true;
        let wide = self.wide.as_mut().unwrap();
        if let Some(history) = &mut wide.sampler.history {
            history.push(committed);
        }
        wide.index += 1;
        Ok(selected)
    }

    fn record_burst(
        &self,
        cmd: vk::CommandBuffer,
        burst: Burst,
        cached_logits: Option<u64>,
        #[cfg(feature = "lab")] force: bool,
        #[cfg(feature = "lab")] capture: bool,
    ) {
        self.from_host(cmd);
        #[cfg(not(feature = "lab"))]
        let recorder = self.recorder(cmd);
        #[cfg(feature = "lab")]
        let recorder = {
            let mut recorder = self.traced_recorder(cmd, capture);
            recorder.force_sampler = force;
            recorder
        };
        self.record_generation(cmd, &recorder, burst, cached_logits);
    }

    fn record_generation(
        &self,
        cmd: vk::CommandBuffer,
        recorder: &Recorder<'_>,
        burst: Burst,
        cached_logits: Option<u64>,
    ) {
        debug_assert!(self.arena.native_sampling());
        if burst.sample_first {
            record::sample(
                recorder,
                &self.model.weights.plan,
                &self.arena,
                cached_logits,
            );
        }
        for _ in usize::from(burst.sample_first)..burst.steps {
            self.forward(
                recorder,
                1,
                1,
                0,
                true,
                AttentionPosition::DecodeBurst { deep: burst.deep },
            );
            record::sample(recorder, &self.model.weights.plan, &self.arena, None);
        }
        self.sync_forward_readback(cmd, recorder);
    }

    fn sync_forward_readback(&self, cmd: vk::CommandBuffer, recorder: &Recorder<'_>) {
        let stages = vk::PipelineStageFlags2::COMPUTE_SHADER;
        let writes = vk::AccessFlags2::SHADER_WRITE;
        #[cfg(not(feature = "lab"))]
        let _ = recorder;
        #[cfg(feature = "lab")]
        let (stages, writes) = if recorder.capture.is_some() {
            (
                stages | vk::PipelineStageFlags2::TRANSFER,
                writes | vk::AccessFlags2::TRANSFER_WRITE,
            )
        } else {
            (stages, writes)
        };
        barrier(
            &self.model.device,
            cmd,
            stages,
            writes,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
    }

    fn burst_route(&self, requested: usize) -> (usize, bool) {
        burst_route(
            self.bursts.deep != 0,
            self.position,
            self.pending.is_some(),
            requested,
        )
    }

    fn burst(
        &mut self,
        out: &mut [u32],
        #[cfg(feature = "lab")] teacher: Option<u32>,
        #[cfg(feature = "lab")] trace: bool,
    ) -> Result<BurstResult, Error> {
        let requested = out.len();
        let pending = self.pending.is_some();
        #[cfg(feature = "lab")]
        let trace = trace && self.checkpoints.is_some();
        #[cfg(feature = "lab")]
        // A burst may stop early at EOS. With tracing enabled, capture each
        // forwarded token in a singleton so the last trace is always current.
        let requested = if trace { 1 } else { requested };
        #[cfg(feature = "lab")]
        let capture = trace && pending;
        let (n, deep) = self.burst_route(requested);
        let out = &mut out[..n];
        let old_len = self.position + usize::from(pending);
        self.prepare_burst(
            n,
            #[cfg(feature = "lab")]
            teacher,
        )?;
        // A fresh prefix already has a final norm. Start by sampling; only
        // subsequent steps have a pending token to forward. Unlike the
        // continuation bank, the shared start slot records the exact length.
        let sample_first = !pending;
        let cached_logits = (sample_first && self.readback_valid).then(|| {
            self.readback
                .as_ref()
                .expect("valid logit readback")
                .address
        });
        let burst = Burst {
            steps: if sample_first {
                n
            } else {
                n.next_power_of_two()
            },
            deep,
            sample_first,
        };
        #[cfg(feature = "lab")]
        let special = if capture {
            Some(0)
        } else {
            teacher.map(|_| self.bursts.forced_index(sample_first, deep))
        };
        #[cfg(not(feature = "lab"))]
        let special = None;
        // A cached start reads the stable readback allocation, not the
        // aliased arena. Leave the ordinary burst recordings untouched.
        let preferred = if cached_logits.is_some() {
            0
        } else {
            special.unwrap_or_else(|| {
                if sample_first {
                    self.bursts.start_index(n)
                } else {
                    self.bursts.ordinary_index(deep, burst.steps)
                }
            })
        };
        let shared_start = preferred != 0 && sample_first && n > 1;
        let bit = 1 << preferred;
        let recorded = if shared_start {
            self.recorded_start == Some(burst)
        } else {
            self.recorded_bursts & bit != 0
        };
        let index = if recorded {
            preferred
        } else {
            if shared_start {
                self.recorded_start = None;
            }
            let (actual, cmd) = self.commands.begin_preferred(preferred)?;
            self.record_burst(
                cmd,
                burst,
                cached_logits,
                #[cfg(feature = "lab")]
                teacher.is_some(),
                #[cfg(feature = "lab")]
                capture,
            );
            self.commands.end(cmd)?;
            if actual != 0 {
                if shared_start {
                    self.recorded_start = Some(burst);
                } else {
                    self.recorded_bursts |= bit;
                }
            }
            actual
        };
        self.commands.run_recorded(index)?;
        let result = self.finish_burst(
            out,
            old_len,
            #[cfg(feature = "lab")]
            teacher,
        )?;
        #[cfg(feature = "lab")]
        if capture {
            self.capture()?;
        }
        Ok(result)
    }

    fn finish_burst(
        &mut self,
        out: &mut [u32],
        old_len: usize,
        #[cfg(feature = "lab")] teacher: Option<u32>,
    ) -> Result<BurstResult, Error> {
        let end = OUTPUT + out.len();
        #[cfg(feature = "lab")]
        let end = if teacher.is_some() {
            NATURAL_ID + 1
        } else {
            end
        };
        // The completed submission makes the output and status host-visible.
        // Read only the live words from the mapping, not the intervening input.
        let result = unsafe {
            self.control
                .read_mapped(0, end * 4, |bytes| -> Result<BurstResult, Error> {
                    let words = bytes.as_chunks::<4>().0;
                    let tokens = burst_output(words, out.len(), old_len)?;
                    #[cfg(feature = "lab")]
                    let natural = if let Some(teacher) = teacher {
                        let natural = u32::from_ne_bytes(words[NATURAL_ID]);
                        if tokens != [teacher.to_ne_bytes()] || natural as usize >= VOCAB_SIZE {
                            return Err(Error::BackendFailure(
                                "invalid Vulkan teacher-forced generation status".into(),
                            ));
                        }
                        Some(natural)
                    } else {
                        None
                    };
                    words_as_bytes_mut(&mut out[..tokens.len()])
                        .copy_from_slice(tokens.as_flattened());
                    Ok(BurstResult {
                        written: tokens.len(),
                        eos: is_eos(out[tokens.len() - 1]),
                        #[cfg(feature = "lab")]
                        natural,
                    })
                })??
        };
        let position = old_len + result.written - 1;
        self.readback_valid &= position == self.position;
        self.position = position;
        self.pending = Some(out[result.written - 1]);
        Ok(result)
    }

    pub(crate) fn generate(&mut self, out: &mut [u32]) -> Result<usize, Error> {
        self.generate_limited(out, DEFAULT_BURST)
    }

    fn generate_limited(&mut self, out: &mut [u32], burst_limit: usize) -> Result<usize, Error> {
        if self.wide.is_some() {
            for (index, slot) in out.iter_mut().enumerate() {
                let id = self.wide_next(
                    #[cfg(feature = "lab")]
                    None,
                )?;
                *slot = id;
                if is_eos(id) {
                    return Ok(index + 1);
                }
            }
            return Ok(out.len());
        }
        let mut written = 0;
        while written < out.len() {
            let end = out.len().min(written + burst_limit);
            let result = self.burst(
                &mut out[written..end],
                #[cfg(feature = "lab")]
                None,
                #[cfg(feature = "lab")]
                true,
            )?;
            written += result.written;
            if result.eos {
                break;
            }
        }
        Ok(written)
    }

    #[cfg(feature = "lab")]
    pub(crate) fn force_next(&mut self, id: u32) -> Result<u32, Error> {
        if self.wide.is_some() {
            return self.wide_next(Some(id));
        }
        Ok(self
            .burst(&mut [0], Some(id), true)?
            .natural
            .expect("teacher-forced burst"))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BurstLayout, CONTROL_WORDS, DEFAULT_BURST, Error, OUTPUT, SamplingPlan, SamplingRoute,
        TUNED_DEEP_SPLIT_START, VOCAB_SIZE, burst_output, burst_route, words_as_bytes,
    };

    #[test]
    fn burst_status_rejects_nonfinite_scores_and_inconsistent_token_sequences() {
        const EOS: u32 = 248_046;
        let parse = |control: &[u32; CONTROL_WORDS], count| {
            burst_output(words_as_bytes(control).as_chunks::<4>().0, count, 12).map(|tokens| {
                tokens
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect::<Vec<_>>()
            })
        };
        let mut control = [0; CONTROL_WORDS];
        control[..6].copy_from_slice(&[13, EOS, 2, 1, 0, 0]);
        control[OUTPUT..OUTPUT + 2].copy_from_slice(&[42, EOS]);
        assert_eq!(parse(&control, 4).unwrap(), [42, EOS]);

        let mut full = control;
        full[3] = 0;
        assert!(parse(&full, 2).is_err()); // Final EOS disagrees with the flag.
        full[1] = 43;
        full[OUTPUT + 1] = 43;
        assert_eq!(parse(&full, 2).unwrap(), [42, 43]);

        for (slot, value) in [
            (0, 14),
            (1, 42),
            (2, 0),
            (2, u32::MAX),
            (3, 0),
            (3, 2),
            (5, 2),
            (OUTPUT, EOS),
            (OUTPUT, VOCAB_SIZE as u32),
        ] {
            let mut malformed = control;
            malformed[slot] = value;
            assert!(matches!(
                parse(&malformed, 4),
                Err(Error::BackendFailure(_))
            ));
        }
        control[5] = 1;
        assert!(matches!(parse(&control, 4), Err(Error::NonFiniteLogits)));
    }

    #[test]
    fn wide_reserves_only_the_transient_command_slot_at_setup() {
        use std::num::NonZeroUsize;

        use crate::{Sampler, SamplingOptions};

        for top_k in [NonZeroUsize::new(21), None] {
            let sampling = SamplingPlan::new(Sampler::Sample(SamplingOptions {
                top_k,
                ..SamplingOptions::default()
            }))
            .unwrap();
            for context in [1, TUNED_DEEP_SPLIT_START + DEFAULT_BURST] {
                for tuned in [false, true] {
                    let layout = BurstLayout::new(context, tuned, sampling.route, DEFAULT_BURST);
                    assert_eq!(layout.count(), 1);
                    assert_eq!(layout.bank(false), 1..1);
                    assert_eq!(layout.bank(true), 1..1);
                }
            }
        }
    }

    #[test]
    fn tiny_additive_penalties_preserve_native_sampling_width() {
        use super::sampling_plan;
        use crate::{RepetitionPenalties, Sampler, SamplingOptions};
        use std::num::NonZeroUsize;

        let min = f32::MIN_POSITIVE;
        for (presence, frequency) in [(min / 2.0, 0.0), (0.0, min / 2.0), (7.25 * min, min)] {
            for (temperature, k, expected) in [
                (0.0, 20, SamplingRoute::Argmax),
                (min, 1, SamplingRoute::Argmax),
                (min, 2, SamplingRoute::Bounded(2)),
                (min, 20, SamplingRoute::Bounded(20)),
                (min, 21, SamplingRoute::Wide(21)),
            ] {
                let plan = sampling_plan(Sampler::Sample(SamplingOptions {
                    temperature,
                    top_k: NonZeroUsize::new(k),
                    penalties: RepetitionPenalties {
                        presence,
                        frequency,
                        ..RepetitionPenalties::default()
                    },
                    ..SamplingOptions::default()
                }))
                .unwrap();
                assert_eq!(plan.route, expected);
            }
        }
    }

    #[test]
    fn overflowing_frequency_products_keep_the_correct_host_argmax() {
        use super::sampling_plan;
        use crate::sampling::WideSampler;
        use crate::{RepetitionPenalties, Sampler, SamplingOptions};

        let max = f32::MAX;
        let mut scores = vec![-max; VOCAB_SIZE];
        for (penalties, top, expected) in [
            (
                RepetitionPenalties {
                    frequency: max,
                    ..RepetitionPenalties::default()
                },
                [max * 0.5, -max * 0.75],
                1,
            ),
            (
                RepetitionPenalties {
                    frequency: max * 0.75,
                    ..RepetitionPenalties::default()
                },
                [max, -max * 0.75],
                0,
            ),
        ] {
            // Saturating the product before subtraction can reverse the order.
            scores[..2].copy_from_slice(&top);
            let plan = sampling_plan(Sampler::Sample(SamplingOptions {
                temperature: 0.0,
                penalties,
                ..SamplingOptions::default()
            }))
            .unwrap();
            assert_eq!(plan.route, SamplingRoute::Wide(1));
            let mut sampler = WideSampler::new(plan).unwrap();
            sampler.history.as_mut().unwrap().extend(&[0, 0]);
            assert_eq!(sampler.select(&scores, 0, 0).unwrap(), expected);
        }
        let ordinary = sampling_plan(Sampler::Sample(SamplingOptions {
            penalties: RepetitionPenalties {
                frequency: 0.5,
                repeat: 1.25,
                ..RepetitionPenalties::default()
            },
            ..SamplingOptions::default()
        }))
        .unwrap();
        assert_eq!(ordinary.route, SamplingRoute::Bounded(20));
    }

    #[test]
    fn allocates_exactly_the_burst_buckets_reachable_at_capacity() {
        assert_reachable_burst_buckets(DEFAULT_BURST);
        #[cfg(feature = "lab")]
        assert_reachable_burst_buckets(super::VERIFY_BURST);
    }

    #[test]
    #[cfg(feature = "lab")]
    fn ordinary_lab_setup_omits_the_eight_token_buckets() {
        let capacity = TUNED_DEEP_SPLIT_START + 8;
        let route = SamplingRoute::Bounded(20);
        for (tuned, ordinary_count, verify_count) in [(false, 8, 9), (true, 12, 14)] {
            let ordinary = BurstLayout::new(capacity, tuned, route, DEFAULT_BURST);
            let verify = BurstLayout::new(capacity, tuned, route, super::VERIFY_BURST);
            assert_eq!(ordinary.count(), ordinary_count);
            assert_eq!(verify.count(), verify_count);
            for deep in [false, true] {
                if !deep || tuned {
                    assert_eq!(ordinary.bank(deep).len(), 3);
                    let bank = verify.bank(deep);
                    assert_eq!(bank.len(), 4);
                    assert_eq!(verify.ordinary_index(deep, 8), bank.end - 1);
                }
            }
        }
    }

    fn assert_reachable_burst_buckets(maximum: usize) {
        let cutoff = TUNED_DEEP_SPLIT_START;
        for capacity in (1..=maximum + 2).chain(cutoff - 1..=cutoff + maximum + 1) {
            for tuned in [false, true] {
                let layout = BurstLayout::new(capacity, tuned, SamplingRoute::Bounded(20), maximum);
                let mut reached = [0_usize; 2];
                let mut starts = 0_usize;
                let early = 1..capacity.min(maximum + 2);
                let near_cutoff = (cutoff - maximum - 1)..capacity;
                // Check short contexts and both sides of the deep routing
                // boundary for starts and continuations independently.
                for cached in early.chain(near_cutoff) {
                    for pending in [false, true] {
                        let remaining = capacity - cached - usize::from(pending);
                        for requested in 1..=remaining.min(maximum) {
                            let (outputs, deep) =
                                burst_route(tuned && capacity > cutoff, cached, pending, requested);
                            if pending {
                                let bank = layout.bank(deep);
                                let index =
                                    layout.ordinary_index(deep, outputs.next_power_of_two());
                                let slot = index - bank.start;
                                assert!(bank.contains(&index));
                                assert!(1 << slot >= outputs);
                                assert!(slot == 0 || 1 << (slot - 1) < outputs);
                                reached[usize::from(deep)] |= 1 << slot;
                            } else {
                                let start = layout.start_index(outputs);
                                assert!(start < layout.bank(false).start);
                                starts |= 1 << (start - 1);
                            }
                            #[cfg(feature = "lab")]
                            if requested == 1 {
                                assert!(
                                    (layout.bank(true).end..layout.count() as usize)
                                        .contains(&layout.forced_index(!pending, deep))
                                );
                            }
                        }
                    }
                }
                assert_eq!(starts, (1 << layout.starts) - 1);
                for deep in [false, true] {
                    let slots = reached[usize::from(deep)].count_ones() as usize;
                    assert_eq!(layout.bank(deep).len(), slots);
                }
                if capacity == 1 {
                    assert_eq!(layout.count(), 1);
                }
                #[cfg(feature = "lab")]
                if !layout.bank(false).is_empty() {
                    assert_ne!(
                        layout.forced_index(true, false),
                        layout.forced_index(false, false)
                    );
                }
                #[cfg(feature = "lab")]
                if !layout.bank(true).is_empty() {
                    assert_ne!(
                        layout.forced_index(false, false),
                        layout.forced_index(false, true)
                    );
                }
            }
        }
    }

    #[test]
    fn decode_bursts_preserve_the_split_cutoff_for_every_pending_query() {
        let cutoff = TUNED_DEEP_SPLIT_START;
        assert_eq!(burst_route(false, cutoff, true, 8), (8, false));
        assert_eq!(burst_route(true, cutoff - 1, false, 1), (1, false));

        for cached in [cutoff - 2, cutoff - 1] {
            for pending in [false, true] {
                // Model eight successful outputs, leaving one pending after
                // each sample. The sample-only step records no query.
                for limit in [1, 2, 4, 8] {
                    let mut position = cached;
                    let mut has_pending = pending;
                    let mut remaining = 8;
                    while remaining != 0 {
                        let (n, deep) =
                            burst_route(true, position, has_pending, remaining.min(limit));
                        assert!(n > 0);
                        for _ in 0..n {
                            if has_pending {
                                position += 1;
                                assert_eq!(deep, position >= cutoff);
                            }
                            has_pending = true;
                        }
                        remaining -= n;
                    }
                    assert_eq!(position, cached + 7 + usize::from(pending));
                }
            }
        }
    }
}
