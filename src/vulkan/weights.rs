use std::cell::LazyCell;
use std::io;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::Arc;
use std::thread;

use ash::vk;

use super::device::{Device, is_allocation_oom};
use super::memory::{
    Buffer, BufferPlan, MemoryClass, NO_STAGING_BLOCKS, StagingBlocks, compatible_types,
    is_memory_map_failure, is_setup_storage_exhaustion, select_memory, staging_fits,
};
use super::submit::{Commands, barrier};
use crate::Error;
use crate::artifact::{Kind, Mixer, Plan, TENSOR_COUNT, Tensor};
use crate::model::{Rope, reserved};

// Tensors are contiguous; Q6 blocks include their Vulkan alignment padding.
const PACKED_TENSOR_BYTES: usize = 521_166_080;
const BUFFER_BYTES: usize = PACKED_TENSOR_BYTES + Rope::BYTE_LEN;
const MIB: vk::DeviceSize = 1024 * 1024;
const STAGING_SIZES: [vk::DeviceSize; 6] = [32 * MIB, 16 * MIB, 8 * MIB, 4 * MIB, 2 * MIB, MIB];
const MIN_STAGING_BYTES: vk::DeviceSize = STAGING_SIZES[STAGING_SIZES.len() - 1];
const Q6_GGUF_BYTES: usize = Kind::Q6.block_bytes();
const Q6_VULKAN_BYTES: usize = Q6_GGUF_BYTES + 2;

pub(super) fn supports_storage(
    memory: &vk::PhysicalDeviceMemoryProperties,
    max_buffer_size: vk::DeviceSize,
    max_allocation_size: vk::DeviceSize,
    integrated: bool,
) -> bool {
    let size = BUFFER_BYTES as vk::DeviceSize;
    if size > max_buffer_size || size > max_allocation_size {
        return false;
    }
    // Discovery has no logical device, so it only knows the unpadded sizes.
    let requirements = vk::MemoryRequirements::default()
        .size(size)
        .memory_type_bits(u32::MAX);
    supports_direct_upload(memory, requirements, integrated)
        || nominal_staging_capacity(memory, requirements, MIN_STAGING_BYTES) == MIN_STAGING_BYTES
}

fn supports_direct_upload(
    memory: &vk::PhysicalDeviceMemoryProperties,
    requirements: vk::MemoryRequirements,
    integrated: bool,
) -> bool {
    integrated
        && compatible_types(memory, requirements, MemoryClass::Uma)
            .next()
            .is_some()
}

// Return the unpadded staging capacity, clipped to the largest size the
// caller needs. The actual buffer requirements can still rule out a size.
fn nominal_staging_capacity(
    memory: &vk::PhysicalDeviceMemoryProperties,
    weights: vk::MemoryRequirements,
    ceiling: vk::DeviceSize,
) -> vk::DeviceSize {
    let mut destinations = compatible_types(memory, weights, MemoryClass::Device);
    let Some((_, destination)) = destinations.next() else {
        return 0;
    };
    let destination = destination.heap_index;
    let ceiling = ceiling.min(isize::MAX as u64);
    let nominal = vk::MemoryRequirements::default().memory_type_bits(u32::MAX);
    let mut best = 0;
    let mut shared = 0;
    for (_, upload) in compatible_types(memory, nominal, MemoryClass::Host) {
        let size = memory.memory_heaps[upload.heap_index as usize].size;
        let remaining = if upload.heap_index == destination {
            shared = size.min(ceiling);
            size - weights.size
        } else {
            size
        };
        if remaining >= ceiling {
            return ceiling;
        }
        best = best.max(remaining);
    }
    // Only a host type on the first weight heap can improve if we move
    // weights to a different heap; all other host types already use theirs.
    if shared > best && destinations.any(|(_, ty)| ty.heap_index != destination) {
        shared
    } else {
        best
    }
}

fn prepare_staging(
    device: &Arc<Device>,
    weights: vk::MemoryRequirements,
    start: usize,
) -> Result<Option<(usize, BufferPlan)>, Error> {
    let capacity = nominal_staging_capacity(&device.memory, weights, STAGING_SIZES[0]);
    for (index, size) in STAGING_SIZES.into_iter().enumerate().skip(start) {
        if size > capacity {
            continue;
        }
        let Some(staging) = BufferPlan::try_new(device, size, vk::BufferUsageFlags::TRANSFER_SRC)?
        else {
            continue;
        };
        // The driver can round up the allocation and restrict its memory types.
        // Reject incompatible pairs without creating a Vulkan buffer object.
        if staging_fits(&device.memory, [weights, *staging.requirements()]) {
            return Ok(Some((index, staging)));
        }
    }
    Ok(None)
}

pub(super) struct PreparedWeights {
    weights: BufferPlan,
    staging: Option<(usize, BufferPlan)>,
}

impl PreparedWeights {
    pub(super) fn new(device: &Arc<Device>) -> Result<Self, Error> {
        let weights = BufferPlan::new(
            device,
            BUFFER_BYTES as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let requirements = *weights.requirements();
        let integrated = device.is_integrated();
        let staging = if supports_direct_upload(&device.memory, requirements, integrated) {
            None
        } else {
            Some(prepare_staging(device, requirements, 0)?.ok_or_else(|| {
                Error::BackendUnavailable(
                    "no Vulkan heap placement fits weights and at least 1 MiB of staging".into(),
                )
            })?)
        };
        device.check_health()?;
        Ok(Self { weights, staging })
    }
}

#[cfg(any(feature = "lab", test))]
const TIED_TILE_ROWS: usize = 16;
#[cfg(any(feature = "lab", test))]
const TIED_K_BLOCKS: usize = crate::model::HIDDEN / 256;
#[cfg(any(feature = "lab", test))]
const _: () = {
    assert!(TIED_K_BLOCKS == 4);
    assert!(crate::VOCAB_SIZE % TIED_TILE_ROWS == 0);
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TiedLayout {
    RowMajor,
    #[cfg(any(feature = "lab", test))]
    BlockMajor,
}

impl TiedLayout {
    #[cfg(feature = "lab")]
    pub(super) const fn is_block_major(self) -> bool {
        match self {
            Self::RowMajor => false,
            #[cfg(any(feature = "lab", test))]
            Self::BlockMajor => true,
        }
    }

    fn source_block(self, block: usize) -> usize {
        match self {
            Self::RowMajor => block,
            #[cfg(any(feature = "lab", test))]
            Self::BlockMajor => {
                // GPU [row tile][K block][row in tile] -> GGUF [row][K block].
                const TILE_BLOCKS: usize = TIED_TILE_ROWS * TIED_K_BLOCKS;
                let slot = block % TILE_BLOCKS;
                block - slot + slot % TIED_TILE_ROWS * TIED_K_BLOCKS + slot / TIED_TILE_ROWS
            }
        }
    }
}

pub(super) struct Weights {
    pub(super) buffer: Buffer,
    pub(super) plan: Plan,
    pub(super) rope: u32,
    #[cfg(feature = "lab")]
    pub(super) tied_layout: TiedLayout,
}

struct Segment {
    source: Range<usize>,
    target: Range<usize>,
    packing: Packing,
}

enum Packing {
    Copy,
    Q6(TiedLayout),
}

fn repack_plan(
    mut plan: Plan,
    tied_layout: TiedLayout,
) -> Result<(Plan, Vec<Segment>, usize), Error> {
    let mut segments = reserved("Vulkan weight pack segments", TENSOR_COUNT)?;
    let mut cursor = 0;
    let mut add = |tensor: &mut Tensor, layout| -> Result<(), Error> {
        let source = tensor.byte_range();
        let size = source.len();
        let (packed_size, packing) = if tensor.kind == Kind::Q6 {
            (size / Q6_GGUF_BYTES * Q6_VULKAN_BYTES, Packing::Q6(layout))
        } else {
            (size, Packing::Copy)
        };
        let end = cursor + packed_size;
        segments.push(Segment {
            source,
            target: cursor..end,
            packing,
        });
        tensor.set_offset(u32::try_from(cursor).map_err(|_| {
            Error::BackendFailure("Vulkan weight offset exceeds 32-bit byte range".into())
        })?);
        cursor = end;
        Ok(())
    };
    add(&mut plan.embedding, tied_layout)?;
    add(&mut plan.final_norm, TiedLayout::RowMajor)?;
    for l in &mut plan.layers {
        for t in [
            &mut l.input_norm,
            &mut l.post_norm,
            &mut l.gate,
            &mut l.up,
            &mut l.down,
        ] {
            add(t, TiedLayout::RowMajor)?;
        }
        match &mut l.mixer {
            Mixer::Gdn(g) => {
                for t in [
                    &mut g.qkv,
                    &mut g.z,
                    &mut g.alpha,
                    &mut g.beta,
                    &mut g.out,
                    &mut g.conv,
                    &mut g.dt_bias,
                    &mut g.a,
                    &mut g.norm,
                ] {
                    add(t, TiedLayout::RowMajor)?;
                }
            }
            Mixer::Attention(a) => {
                for t in [
                    &mut a.q,
                    &mut a.k,
                    &mut a.v,
                    &mut a.out,
                    &mut a.q_norm,
                    &mut a.k_norm,
                ] {
                    add(t, TiedLayout::RowMajor)?;
                }
            }
        }
    }
    debug_assert_eq!(segments.len(), TENSOR_COUNT);
    Ok((plan, segments, cursor))
}

fn pack_q6(block: &[u8; Q6_GGUF_BYTES], out: &mut [MaybeUninit<u8>; Q6_VULKAN_BYTES]) {
    // GGUF [ql:128,qh:64,scales:16,d:2] -> GPU [d:2,pad:2,scales:16,ql:128,qh:64].
    out[..2].write_copy_of_slice(&block[208..210]);
    out[2..4].fill(MaybeUninit::new(0));
    out[4..20].write_copy_of_slice(&block[192..208]);
    out[20..].write_copy_of_slice(&block[..192]);
}

fn copy_q6_range(src: &[u8], layout: TiedLayout, offset: usize, dst: &mut [MaybeUninit<u8>]) {
    let (source, remainder) = src.as_chunks::<Q6_GGUF_BYTES>();
    debug_assert!(remainder.is_empty());
    let copy_fragment = |block, skip, out: &mut [MaybeUninit<u8>]| {
        let mut packed = [MaybeUninit::uninit(); Q6_VULKAN_BYTES];
        pack_q6(&source[layout.source_block(block)], &mut packed);
        out.copy_from_slice(&packed[skip..skip + out.len()]);
    };

    // Only the two endpoints can need a partial block. Keep their
    // modulo, bounds, and scratch work out of the whole-block loop.
    let mut first = offset / Q6_VULKAN_BYTES;
    let mut rest = dst;
    let skip = offset % Q6_VULKAN_BYTES;
    if skip != 0 {
        let (head, remaining) = rest.split_at_mut((Q6_VULKAN_BYTES - skip).min(rest.len()));
        copy_fragment(first, skip, head);
        rest = remaining;
        first += 1;
    }
    let (blocks, tail) = rest.as_chunks_mut::<Q6_VULKAN_BYTES>();
    let after = first + blocks.len();
    match layout {
        TiedLayout::RowMajor => {
            for (input, output) in source[first..after].iter().zip(blocks) {
                pack_q6(input, output);
            }
        }
        #[cfg(any(feature = "lab", test))]
        TiedLayout::BlockMajor => {
            for (block, output) in (first..after).zip(blocks) {
                pack_q6(&source[layout.source_block(block)], output);
            }
        }
    }
    if !tail.is_empty() {
        copy_fragment(after, 0, tail);
    }
}

fn copy_range(
    src: &[u8],
    segments: &[Segment],
    phases: &[u8],
    rope_begin: usize,
    start: usize,
    dst: &mut [MaybeUninit<u8>],
) {
    let end = start + dst.len();
    // The plan orders segments by packed offset, regardless of GGUF offsets.
    let first = segments.partition_point(|s| s.target.end <= start);
    for s in &segments[first..] {
        if s.target.start >= end {
            break;
        }
        let l = start.max(s.target.start);
        let r = end.min(s.target.end);
        let offset = l - s.target.start;
        let target = &mut dst[l - start..r - start];
        let source = &src[s.source.clone()];
        match s.packing {
            Packing::Copy => {
                target.write_copy_of_slice(&source[offset..offset + target.len()]);
            }
            Packing::Q6(layout) => copy_q6_range(source, layout, offset, target),
        }
    }
    if end > rope_begin {
        let l = start.max(rope_begin);
        dst[l - start..].write_copy_of_slice(&phases[l - rope_begin..end - rope_begin]);
    }
}

fn copy_direct_parallel(
    src: &[u8],
    segments: &[Segment],
    phases: &[u8],
    rope_begin: usize,
    dst: &mut [MaybeUninit<u8>],
) -> io::Result<()> {
    // Split near the midpoint at a tensor boundary so neither writer
    // needs to repack a partial Q6 block.
    let mid = segments.partition_point(|s| s.target.end < dst.len() / 2);
    let split = segments[mid].target.end;
    thread::scope(|scope| {
        let (first, rest) = dst.split_at_mut(split);
        let worker = thread::Builder::new().spawn_scoped(scope, move || {
            copy_range(src, segments, phases, rope_begin, 0, first);
        })?;
        copy_range(src, segments, phases, rope_begin, split, rest);
        // Join before write_mapped can flush (or the caller can unmap).
        worker
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        Ok(())
    })
}

fn copy_direct(
    src: &[u8],
    segments: &[Segment],
    phases: &[u8],
    rope_begin: usize,
    dst: &mut [MaybeUninit<u8>],
) -> Result<(), Error> {
    if thread::available_parallelism().is_ok_and(|count| count.get() > 1) {
        match copy_direct_parallel(src, segments, phases, rope_begin, dst) {
            Ok(()) => return Ok(()),
            // A helper is optional. If it could not start, neither half
            // was written, so the original single-writer path can proceed.
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::OutOfMemory
                ) => {}
            Err(error) => {
                return Err(Error::BackendFailure(
                    format!("start Vulkan weight upload worker: {error}").into(),
                ));
            }
        }
    }
    copy_range(src, segments, phases, rope_begin, 0, dst);
    Ok(())
}

fn copy_staged(
    device: &Arc<Device>,
    buffer: &Buffer,
    stage: &mut Buffer,
    source: &[u8],
    segments: &[Segment],
    phases: &[u8],
    rope_begin: usize,
) -> Result<(), Error> {
    let size = rope_begin + phases.len();
    let mut primary = Commands::<1>::new(device, 1)?;
    let half = stage.size / 2;
    // Use one allocation. Disjoint noncoherent atoms let the host fill
    // the other half while the GPU is still reading this half.
    let mut secondary = if size as u64 > stage.size
        && half >= 4
        && half.is_multiple_of(device.limits.non_coherent_atom_size)
    {
        match Commands::<1>::new(device, 1) {
            Ok(slot) => Some(slot),
            Err(error) if is_setup_storage_exhaustion(&error) => None,
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    let chunk = if secondary.is_some() {
        half
    } else {
        stage.size
    } as usize;
    for (index, start) in (0..size).step_by(chunk).enumerate() {
        let (commands, slot) = match &mut secondary {
            Some(secondary) if index % 2 != 0 => (secondary, half),
            _ => (&mut primary, 0),
        };
        commands.finish()?;
        let n = chunk.min(size - start);
        // SAFETY: The selected slot's fence has completed, and the other
        // slot covers different atoms.
        unsafe {
            stage.write_mapped(slot, n, |dst| {
                copy_range(source, segments, phases, rope_begin, start, dst);
                Ok(())
            })?;
        }
        let cmd = commands.begin(0, true)?;
        let copy = [vk::BufferCopy::default()
            .src_offset(slot)
            .dst_offset(start as u64)
            .size(n as u64)];
        unsafe {
            device
                .raw
                .cmd_copy_buffer(cmd, stage.handle, buffer.handle, &copy);
        }
        if start + n == size {
            // No shader can read the destination during upload. This barrier
            // covers all earlier copies and subsequent compute on this queue.
            barrier(
                device,
                cmd,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }
        commands.end(cmd)?;
        // SAFETY: The command owners drain on every exit, before the caller
        // can free the staging and destination buffers.
        unsafe { commands.submit(cmd) }?;
    }
    primary.finish()?;
    if let Some(mut secondary) = secondary {
        secondary.finish()?;
    }
    Ok(())
}

fn bind_staged_with<P, B>(
    (mut index, mut stage): (usize, P),
    mut weight_types: u32,
    mut select: impl FnMut(&P, Option<usize>, [u32; 2], &StagingBlocks) -> Option<[usize; 2]>,
    same_heap: impl Fn(usize, usize) -> bool,
    mut bind_weights: impl FnMut(usize) -> Result<B, Error>,
    mut bind_staging: impl FnMut(&P, usize) -> Result<B, Error>,
    mut prepare_next: impl FnMut(usize, u32) -> Result<Option<(usize, P)>, Error>,
) -> Result<(B, B), Error> {
    let mut destination: Option<(usize, B)> = None;
    loop {
        let mut staging_types = u32::MAX;
        let mut blocked = NO_STAGING_BLOCKS;
        let mut last_failure = None;
        let error = loop {
            let held_type = destination.as_ref().map(|&(ty, _)| ty);
            let Some([weight_type, stage_type]) =
                select(&stage, held_type, [weight_types, staging_types], &blocked)
            else {
                break last_failure.ok_or_else(|| {
                    Error::BackendUnavailable(
                        "no Vulkan heap placement fits weights and staging together".into(),
                    )
                })?;
            };
            let buffer = match destination.take() {
                Some((ty, buffer)) if ty == weight_type => buffer,
                other => {
                    drop(other);
                    match bind_weights(weight_type) {
                        Ok(buffer) => buffer,
                        Err(error) if is_allocation_oom(&error) => {
                            // Staging is not allocated yet. Shrinking it won't
                            // help this unchanged allocation on the same type.
                            weight_types &= !(1 << weight_type);
                            last_failure = Some(error);
                            continue;
                        }
                        Err(error) => return Err(error),
                    }
                }
            };
            match bind_staging(&stage, stage_type) {
                Ok(stage) => return Ok((buffer, stage)),
                Err(error) if is_allocation_oom(&error) || is_memory_map_failure(&error) => {
                    let failed_type = 1 << stage_type;
                    if is_allocation_oom(&error) && same_heap(weight_type, stage_type) {
                        // A different destination type can leave space that
                        // this stage needs, even if it uses the same heap.
                        blocked[weight_type] |= failed_type;
                    } else {
                        staging_types &= !failed_type;
                    }
                    destination = Some((weight_type, buffer));
                    last_failure = Some(error);
                }
                Err(error) => return Err(error),
            }
        };
        // A smaller stage can open another placement or fit a smaller host
        // mapping. Only staging is mapped here; the destination can be reused.
        (index, stage) = prepare_next(index + 1, weight_types)?.ok_or(error)?;
    }
}

fn bind_direct_with<B>(
    mut select: impl FnMut(u32) -> Option<usize>,
    mut bind: impl FnMut(usize) -> Result<B, Error>,
    staged: impl FnOnce(u32, Error) -> Result<(B, B), Error>,
) -> Result<(B, Option<B>), Error> {
    let mut direct_types = u32::MAX;
    let mut weight_types = u32::MAX;
    let mut ty = select(direct_types).ok_or_else(|| {
        Error::BackendFailure("no compatible Vulkan memory type for Uma buffer".into())
    })?;
    loop {
        let error = match bind(ty) {
            Ok(buffer) => return Ok((buffer, None)),
            Err(error) => error,
        };
        if is_allocation_oom(&error) {
            // Staging does not change the parameters of the destination allocation.
            weight_types &= !(1 << ty);
        } else if !is_memory_map_failure(&error) {
            return Err(error);
        }
        // A failed mapping only rules out direct upload on this type.
        direct_types &= !(1 << ty);
        let Some(next) = select(direct_types) else {
            let (buffer, stage) = staged(weight_types, error)?;
            return Ok((buffer, Some(stage)));
        };
        ty = next;
    }
}

impl PreparedWeights {
    fn bind_staged(
        weights: &BufferPlan,
        device: &Arc<Device>,
        staging: (usize, BufferPlan),
        weight_types: u32,
    ) -> Result<(Buffer, Buffer), Error> {
        // Snapshot before allocating so a retained destination is not
        // counted twice when testing smaller pairs. A single heap has no
        // competing budget placements.
        let budget = (device.memory.memory_heap_count > 1)
            .then(|| device.memory_headroom())
            .flatten();
        bind_staged_with(
            staging,
            weight_types,
            |stage, held_type, types, blocked| {
                weights.staged_types(stage, held_type, types, blocked, budget)
            },
            |a, b| {
                device.memory.memory_types[a].heap_index == device.memory.memory_types[b].heap_index
            },
            |ty| weights.bind_type(ty, MemoryClass::Device),
            |stage, ty| stage.bind_type(ty, MemoryClass::Host),
            |start, weight_types| {
                device.check_health()?;
                let requirements = weights.requirements();
                prepare_staging(
                    device,
                    requirements.memory_type_bits(requirements.memory_type_bits & weight_types),
                    start,
                )
            },
        )
    }

    fn bind_upload(self, device: &Arc<Device>) -> Result<(Buffer, Option<Buffer>), Error> {
        if let Some(staging) = self.staging {
            let (buffer, stage) = Self::bind_staged(&self.weights, device, staging, u32::MAX)?;
            return Ok((buffer, Some(stage)));
        }

        let requirements = self.weights.requirements();
        let budget = LazyCell::new(|| device.memory_headroom());
        bind_direct_with(
            |types| {
                select_memory(
                    &device.memory,
                    requirements.memory_type_bits(requirements.memory_type_bits & types),
                    MemoryClass::Uma,
                    device.is_integrated(),
                    || *budget,
                )
            },
            |ty| self.weights.bind_type(ty, MemoryClass::Uma),
            |weight_types, error| {
                device.check_health()?;
                let staging = prepare_staging(
                    device,
                    requirements.memory_type_bits(requirements.memory_type_bits & weight_types),
                    0,
                )?
                .ok_or(error)?;
                Self::bind_staged(&self.weights, device, staging, weight_types)
            },
        )
    }

    pub(super) fn upload(
        self,
        device: &Arc<Device>,
        source: &[u8],
        plan: Plan,
        rope: &Rope,
        tied_layout: TiedLayout,
    ) -> Result<Weights, Error> {
        let (plan, segments, rope_begin) = repack_plan(plan, tied_layout)?;
        debug_assert_eq!(rope_begin, PACKED_TENSOR_BYTES);
        let phases = rope.as_le_bytes();
        let size = rope_begin + phases.len();
        debug_assert_eq!(size, BUFFER_BYTES);
        let (mut buffer, stage) = self.bind_upload(device)?;
        if let Some(mut stage) = stage {
            copy_staged(
                device, &buffer, &mut stage, source, &segments, phases, rope_begin,
            )?;
        } else {
            unsafe {
                buffer.write_mapped(0, size, |dst| {
                    copy_direct(source, &segments, phases, rope_begin, dst)
                })?;
            }
            buffer.unmap();
        }
        Ok(Weights {
            buffer,
            plan,
            rope: (rope_begin / 4) as u32,
            #[cfg(feature = "lab")]
            tied_layout,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_storage_requires_one_usable_heap_and_upload_path() {
        use vk::{MemoryHeap, MemoryHeapFlags, MemoryPropertyFlags as Flags, MemoryType};

        let size = BUFFER_BYTES as u64;
        let mut memory = vk::PhysicalDeviceMemoryProperties::default();
        memory.memory_heap_count = 2;
        memory.memory_type_count = 2;
        memory.memory_heaps[..2].copy_from_slice(&[
            MemoryHeap::default()
                .flags(MemoryHeapFlags::DEVICE_LOCAL)
                .size(size / 2),
            MemoryHeap::default()
                .flags(MemoryHeapFlags::DEVICE_LOCAL)
                .size(size / 2),
        ]);
        memory.memory_types[..2].copy_from_slice(&[
            MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
            MemoryType::default()
                .heap_index(1)
                .property_flags(Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE | Flags::HOST_COHERENT),
        ]);
        assert!(!supports_storage(&memory, size, size, true));

        memory.memory_heaps[0].size = size;
        assert!(!supports_storage(&memory, size - 1, size, true));
        assert!(!supports_storage(&memory, size, size - 1, true));
        memory.memory_heaps[1].size = MIB - 1;
        assert!(!supports_storage(&memory, size, size, true));
        memory.memory_heaps[1].size += 1;
        assert!(supports_storage(&memory, size, size, true));

        memory.memory_heaps[1].size = size;
        assert!(supports_storage(&memory, size, size, true));
        memory.memory_types[1].property_flags = Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE;
        assert!(supports_storage(&memory, size, size, true));
        assert!(supports_storage(&memory, size, size, false));

        // An integrated device advertises both types, but the weight buffer
        // may exclude the mapped type or require extra allocation padding.
        let mut requirements = vk::MemoryRequirements::default()
            .size(size)
            .memory_type_bits(1);
        assert!(!supports_direct_upload(&memory, requirements, true));
        assert_eq!(
            nominal_staging_capacity(&memory, requirements, MIN_STAGING_BYTES),
            MIN_STAGING_BYTES
        );
        requirements.memory_type_bits = 2;
        assert!(supports_direct_upload(&memory, requirements, true));
        requirements.size += 1;
        assert!(!supports_direct_upload(&memory, requirements, true));
        assert_eq!(
            nominal_staging_capacity(&memory, requirements, MIN_STAGING_BYTES),
            0
        );

        memory.memory_types[1].property_flags = Flags::DEVICE_LOCAL;
        assert!(!supports_storage(&memory, size, size, true));
    }

    #[test]
    fn staged_discovery_accounts_for_live_weights_and_staging_on_the_same_heap() {
        use vk::{MemoryHeap, MemoryHeapFlags, MemoryPropertyFlags as Flags, MemoryType};

        let size = BUFFER_BYTES as u64;
        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[MemoryHeap::default()
                .flags(MemoryHeapFlags::DEVICE_LOCAL)
                .size(size + MIB - 1)])
            .memory_types(&[MemoryType::default()
                .property_flags(Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE | Flags::HOST_COHERENT)]);

        assert!(supports_storage(&memory, size, size, true)); // Direct mapping.
        assert!(!supports_storage(&memory, size, size, false));
        let requirements = vk::MemoryRequirements::default()
            .size(size)
            .memory_type_bits(1);
        for (remaining, expected) in [
            (MIB, MIB),
            (10 * MIB, 8 * MIB),
            (32 * MIB - 1, 16 * MIB),
            (64 * MIB, 32 * MIB),
        ] {
            memory.memory_heaps[0].size = size + remaining;
            assert!(supports_storage(&memory, size, size, false));
            let capacity = nominal_staging_capacity(&memory, requirements, STAGING_SIZES[0]);
            let largest = STAGING_SIZES.into_iter().find(|&bytes| bytes <= capacity);
            assert_eq!(largest, Some(expected));
        }
    }

    #[test]
    fn staging_capacity_can_use_all_of_a_host_heap_when_weights_can_move() {
        use vk::MemoryPropertyFlags as Flags;

        let weight_bytes = BUFFER_BYTES as u64;
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[
                vk::MemoryHeap::default().size(weight_bytes + 2 * MIB),
                vk::MemoryHeap::default().size(weight_bytes),
                vk::MemoryHeap::default().size(4 * MIB),
            ])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(1)
                    .property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(2)
                    .property_flags(Flags::HOST_VISIBLE | Flags::HOST_COHERENT),
                vk::MemoryType::default().property_flags(
                    Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE | Flags::HOST_COHERENT,
                ),
            ]);
        for (types, expected) in [(0, 0), (0b0001, 4 * MIB), (0b0011, 32 * MIB)] {
            let weights = vk::MemoryRequirements::default()
                .size(weight_bytes)
                .memory_type_bits(types);
            assert_eq!(
                nominal_staging_capacity(&memory, weights, 32 * MIB),
                expected
            );
            for bytes in STAGING_SIZES {
                let upload = vk::MemoryRequirements::default()
                    .size(bytes)
                    .memory_type_bits(u32::MAX);
                assert_eq!(bytes <= expected, staging_fits(&memory, [weights, upload]));
            }
        }
    }

    fn allocation_error(result: vk::Result) -> Error {
        Error::VulkanCall {
            operation: "allocate buffer memory",
            result,
        }
    }

    #[test]
    fn direct_upload_retries_another_mapping_when_staging_cannot_fit() {
        use vk::MemoryPropertyFlags as Flags;

        let weight_bytes = BUFFER_BYTES as u64;
        let visible = Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE;
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(weight_bytes)])
            .memory_types(&[
                vk::MemoryType::default().property_flags(visible | Flags::HOST_COHERENT),
                vk::MemoryType::default().property_flags(visible | Flags::HOST_CACHED),
            ]);
        let weights = vk::MemoryRequirements::default().size(weight_bytes);
        assert_eq!(
            nominal_staging_capacity(&memory, weights.memory_type_bits(0b11), MIN_STAGING_BYTES),
            0
        );
        let oom = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        let map = vk::Result::ERROR_MEMORY_MAP_FAILED;
        let lost = vk::Result::ERROR_DEVICE_LOST;
        for (operation, result, available) in [
            ("allocate buffer memory", oom, 0b11),
            ("map buffer memory", map, 0b11),
            ("allocate buffer memory", oom, 0b01),
            ("map buffer memory", lost, 0b11),
        ] {
            let mut attempts = Vec::new();
            let binding = bind_direct_with(
                |types| {
                    select_memory(
                        &memory,
                        weights.memory_type_bits(types & available),
                        MemoryClass::Uma,
                        true,
                        || None,
                    )
                },
                |ty| {
                    attempts.push(ty);
                    if ty == 0 {
                        Err(Error::VulkanCall { operation, result })
                    } else {
                        Ok(ty)
                    }
                },
                |_, error| {
                    assert_eq!(available, 0b01, "all direct types must be tried first");
                    Err(error)
                },
            );
            if available == 0b11 && result != lost {
                assert_eq!(attempts, [0, 1]);
                assert_eq!(binding.unwrap(), (1, None));
            } else {
                assert_eq!(attempts, [0]);
                assert!(matches!(
                    binding,
                    Err(Error::VulkanCall {
                        operation: actual_operation,
                        result: actual_result,
                    }) if actual_operation == operation && actual_result == result
                ));
            }
        }
    }

    #[test]
    fn direct_upload_fallback_excludes_only_the_allocation_oom_types() {
        use super::super::memory::select_staged;
        use vk::MemoryPropertyFlags as Flags;

        let weight_bytes = BUFFER_BYTES as u64;
        let visible = Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE;
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(weight_bytes + MIN_STAGING_BYTES)])
            .memory_types(&[
                vk::MemoryType::default().property_flags(visible | Flags::HOST_COHERENT),
                vk::MemoryType::default().property_flags(visible),
            ]);
        let weights = vk::MemoryRequirements::default().size(weight_bytes);
        let stage = vk::MemoryRequirements::default()
            .size(MIN_STAGING_BYTES)
            .memory_type_bits(0b01);
        let oom = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        let map = vk::Result::ERROR_MEMORY_MAP_FAILED;
        let mut attempts = Vec::new();
        let binding = bind_direct_with(
            |types| {
                select_memory(
                    &memory,
                    weights.memory_type_bits(types),
                    MemoryClass::Uma,
                    true,
                    || None,
                )
            },
            |ty| {
                attempts.push(ty);
                Err(if ty == 0 {
                    allocation_error(oom)
                } else {
                    Error::VulkanCall {
                        operation: "map buffer memory",
                        result: map,
                    }
                })
            },
            |weight_types, error| {
                assert_eq!(weight_types, !1_u32);
                assert!(is_memory_map_failure(&error));
                let weights = weights.memory_type_bits(weight_types);
                let [weight, upload] = select_staged(
                    &memory,
                    [weights, stage],
                    true,
                    None,
                    &NO_STAGING_BLOCKS,
                    || None,
                )
                .ok_or(error)?;
                Ok((weight, upload))
            },
        );
        assert_eq!(attempts, [0, 1]);
        assert_eq!(binding.unwrap(), (1, Some(0)));
    }

    #[test]
    fn staged_bind_retries_weight_oom_on_another_heap_and_reuses_successful_weights() {
        use super::super::memory::select_staged;
        use vk::MemoryPropertyFlags as Flags;

        let weight_bytes = BUFFER_BYTES as u64;
        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[
                vk::MemoryHeap::default().size(weight_bytes),
                vk::MemoryHeap::default().size(weight_bytes + 32 * MIB),
            ])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(1)
                    .property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(1)
                    .property_flags(Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE),
            ]);
        let weights = vk::MemoryRequirements::default()
            .size(weight_bytes)
            .memory_type_bits(0b011);
        let staging = |index: usize| {
            vk::MemoryRequirements::default()
                .size(STAGING_SIZES[index])
                .memory_type_bits(0b100)
        };

        for (weight_oom, other_heap_spare, expected_stage) in
            [(true, 32, 32), (true, 16, 16), (false, 32, 16)]
        {
            memory.memory_heaps[1].size = weight_bytes + other_heap_spare * MIB;
            let mut headroom = [0; vk::MAX_MEMORY_HEAPS];
            headroom[0] = if weight_oom {
                weight_bytes - MIB
            } else {
                weight_bytes
            };
            headroom[1] = weight_bytes + 16 * MIB;
            // Without a budget, static placement would choose the failed type
            // again at every smaller size unless that type is excluded.
            let budget = (other_heap_spare != 32 || !weight_oom).then_some(headroom);
            let mut weight_attempts = Vec::new();
            let mut stage_attempts = Vec::new();
            let mut retry_starts = Vec::new();
            let pair = bind_staged_with(
                (0, staging(0)),
                u32::MAX,
                |stage, held, [weight_types, staging_types], blocked| {
                    let weights = weights.memory_type_bits(weights.memory_type_bits & weight_types);
                    let stage = stage.memory_type_bits(stage.memory_type_bits & staging_types);
                    select_staged(&memory, [weights, stage], false, held, blocked, || budget)
                },
                |a, b| memory.memory_types[a].heap_index == memory.memory_types[b].heap_index,
                |ty| {
                    weight_attempts.push(ty);
                    if weight_oom && ty == 0 {
                        return Err(allocation_error(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
                    }
                    Ok(ty)
                },
                |stage, ty| {
                    stage_attempts.push((stage.size, ty));
                    if !weight_oom && stage.size == 32 * MIB {
                        return Err(allocation_error(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
                    }
                    Ok(ty)
                },
                |start, weight_types| {
                    retry_starts.push(start);
                    let weights = weights.memory_type_bits(weights.memory_type_bits & weight_types);
                    Ok((start..STAGING_SIZES.len())
                        .map(|index| (index, staging(index)))
                        .find(|&(_, stage)| staging_fits(&memory, [weights, stage])))
                },
            )
            .unwrap();
            assert_eq!(
                retry_starts.as_slice(),
                (expected_stage != 32).then_some(1).as_slice()
            );
            if weight_oom {
                assert_eq!(pair, (1, 2));
                assert_eq!(weight_attempts, [0, 1]);
                assert_eq!(stage_attempts, [(expected_stage * MIB, 2)]);
            } else {
                assert_eq!(pair, (0, 2));
                assert_eq!(weight_attempts, [0]);
                assert_eq!(stage_attempts, [(32 * MIB, 2), (16 * MIB, 2)]);
            }
        }
    }

    #[test]
    fn staged_bind_preserves_terminal_weight_allocation_errors() {
        for (result, exhausted) in [
            (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, true),
            (vk::Result::ERROR_OUT_OF_HOST_MEMORY, false),
            (vk::Result::ERROR_DEVICE_LOST, false),
        ] {
            let mut retry_start = None;
            let error = bind_staged_with(
                (STAGING_SIZES.len() - 1, ()),
                u32::MAX,
                |_, _, [weight_types, _], _| (weight_types & 1 != 0).then_some([0, 1]),
                |_, _| panic!("no staging allocation was attempted"),
                |_| Err::<(), _>(allocation_error(result)),
                |_, _| panic!("no destination was allocated"),
                |start, weight_types| {
                    assert_eq!(weight_types, !1_u32);
                    retry_start = Some(start);
                    Ok(None)
                },
            )
            .unwrap_err();
            assert!(matches!(
                error,
                Error::VulkanCall {
                    operation: "allocate buffer memory",
                    result: actual,
                } if actual == result
            ));
            assert_eq!(retry_start, exhausted.then_some(STAGING_SIZES.len()));
        }
    }

    #[test]
    fn staged_upload_retries_another_host_type_even_at_the_minimum_size() {
        use super::super::memory::select_staged;
        use vk::MemoryPropertyFlags as Flags;

        let weight_bytes = BUFFER_BYTES as u64;
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[
                vk::MemoryHeap::default().size(weight_bytes + MIN_STAGING_BYTES),
                vk::MemoryHeap::default().size(MIN_STAGING_BYTES),
            ])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(1)
                    .property_flags(Flags::HOST_VISIBLE | Flags::HOST_COHERENT),
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE),
            ]);
        let weights = vk::MemoryRequirements::default()
            .size(weight_bytes)
            .memory_type_bits(0b001);
        let stage = vk::MemoryRequirements::default()
            .size(MIN_STAGING_BYTES)
            .memory_type_bits(0b110);
        for (operation, result, retry) in [
            (
                "allocate buffer memory",
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                true,
            ),
            (
                "map buffer memory",
                vk::Result::ERROR_MEMORY_MAP_FAILED,
                true,
            ),
            (
                "map buffer memory",
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                false,
            ),
        ] {
            let mut weight_attempts = Vec::new();
            let mut stage_attempts = Vec::new();
            let binding = bind_staged_with(
                (STAGING_SIZES.len() - 1, stage),
                u32::MAX,
                |stage, held, [weight_types, staging_types], blocked| {
                    let weights = weights.memory_type_bits(weights.memory_type_bits & weight_types);
                    let stage = stage.memory_type_bits(stage.memory_type_bits & staging_types);
                    select_staged(&memory, [weights, stage], false, held, blocked, || None)
                },
                |a, b| memory.memory_types[a].heap_index == memory.memory_types[b].heap_index,
                |ty| {
                    weight_attempts.push(ty);
                    Ok(ty)
                },
                |_, ty| {
                    stage_attempts.push(ty);
                    if ty == 1 {
                        return Err(Error::VulkanCall { operation, result });
                    }
                    Ok(ty)
                },
                |_, _| panic!("no smaller stage is available"),
            );
            assert_eq!(weight_attempts, [0]);
            if retry {
                assert_eq!(stage_attempts, [1, 2]);
                assert_eq!(binding.unwrap(), (0, 2));
            } else {
                assert_eq!(stage_attempts, [1]);
                assert!(matches!(
                    binding,
                    Err(Error::VulkanCall {
                        operation: actual_operation,
                        result: actual_result,
                    }) if actual_operation == operation && actual_result == result
                ));
            }
        }
    }

    #[test]
    fn shared_heap_staging_oom_retries_a_different_destination_type() {
        use super::super::memory::select_staged;
        use std::cell::Cell;
        use vk::MemoryPropertyFlags as Flags;

        let weight_bytes = BUFFER_BYTES as u64;
        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[
                vk::MemoryHeap::default().size(weight_bytes + MIN_STAGING_BYTES),
                vk::MemoryHeap::default().size(weight_bytes),
            ])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(1)
                    .property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE),
            ]);
        let weights = vk::MemoryRequirements::default()
            .size(weight_bytes)
            .memory_type_bits(0b011);
        let stage = vk::MemoryRequirements::default()
            .size(MIN_STAGING_BYTES)
            .memory_type_bits(0b100);

        for (alternate_heap, operation, result, expected) in [
            (
                1,
                "allocate buffer memory",
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                Some((1, 2)),
            ),
            (
                0,
                "allocate buffer memory",
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                Some((1, 2)),
            ),
            (
                0,
                "map buffer memory",
                vk::Result::ERROR_MEMORY_MAP_FAILED,
                None,
            ),
        ] {
            memory.memory_types[1].heap_index = alternate_heap;
            memory.memory_heap_count = alternate_heap + 1;
            let held = Cell::new(None);
            let mut attempted = Vec::new();
            let mut smaller = None;
            let first = STAGING_SIZES.len() - 1;
            let binding = bind_staged_with(
                (first, stage),
                u32::MAX,
                |stage, held, [weight_types, staging_types], blocked| {
                    let weights = weights.memory_type_bits(weights.memory_type_bits & weight_types);
                    let stage = stage.memory_type_bits(stage.memory_type_bits & staging_types);
                    select_staged(&memory, [weights, stage], false, held, blocked, || None)
                },
                |a, b| memory.memory_types[a].heap_index == memory.memory_types[b].heap_index,
                |ty| {
                    held.set(Some(ty));
                    Ok(ty)
                },
                |_, ty| {
                    let placement = (held.get().unwrap(), ty);
                    attempted.push(placement);
                    // The advertised capacity cannot account for live pressure on the heap.
                    if placement == (0, 2) {
                        return Err(Error::VulkanCall { operation, result });
                    }
                    Ok(ty)
                },
                |next, _| {
                    smaller = Some(next);
                    Ok(None)
                },
            );
            if let Some(expected) = expected {
                assert_eq!(attempted, [(0, 2), (1, 2)]);
                assert_eq!(smaller, None);
                assert_eq!(binding.unwrap(), expected);
            } else {
                assert_eq!(attempted, [(0, 2)]);
                assert_eq!(smaller, Some(first + 1));
                assert!(matches!(
                    binding,
                    Err(Error::VulkanCall {
                        operation: actual_operation,
                        result: actual_result,
                    }) if actual_operation == operation && actual_result == result
                ));
            }
        }
    }

    #[test]
    fn staged_map_failure_tries_a_smaller_mapping_and_keeps_the_destination() {
        for first in [0, STAGING_SIZES.len() - 1] {
            let mut allocations = 0;
            let mut maps = Vec::new();
            let binding = bind_staged_with(
                (first, first),
                u32::MAX,
                |&index, held, [weight_types, staging_types], blocked| {
                    assert_eq!(weight_types, u32::MAX);
                    assert_eq!(*blocked, NO_STAGING_BLOCKS);
                    assert_eq!(
                        held,
                        (index != first || staging_types != u32::MAX).then_some(0)
                    );
                    (staging_types & (1 << 1) != 0).then_some([0, 1])
                },
                |_, _| panic!("a mapping failure is independent of the destination heap"),
                |ty| {
                    allocations += 1;
                    Ok(ty)
                },
                |&index, _| {
                    maps.push(STAGING_SIZES[index]);
                    if index == first {
                        return Err(Error::VulkanCall {
                            operation: "map buffer memory",
                            result: vk::Result::ERROR_MEMORY_MAP_FAILED,
                        });
                    }
                    Ok(index)
                },
                |next, weight_types| {
                    assert_eq!(weight_types, u32::MAX);
                    assert_eq!(next, first + 1);
                    Ok((next < STAGING_SIZES.len()).then_some((next, next)))
                },
            );
            assert_eq!(allocations, 1);
            if first == 0 {
                assert_eq!(binding.unwrap(), (0, 1));
                assert_eq!(maps, [32 * MIB, 16 * MIB]);
            } else {
                assert!(matches!(
                    binding,
                    Err(Error::VulkanCall {
                        operation: "map buffer memory",
                        result: vk::Result::ERROR_MEMORY_MAP_FAILED,
                    })
                ));
                assert_eq!(maps, [MIN_STAGING_BYTES]);
            }
        }
    }

    fn assert_q6_repacked(src: &[u8], dst: &[u8]) {
        assert_eq!(&src[..192], &dst[20..]);
        assert_eq!(&src[192..208], &dst[4..20]);
        assert_eq!(&src[208..210], &dst[..2]);
        assert_eq!(&[0, 0], &dst[2..4]);
    }

    #[test]
    fn repack_preserves_tensors_and_phases_across_staging_edges() {
        const BLOCKS: usize = 4;
        const Q6_END: usize = 12 + BLOCKS * Q6_GGUF_BYTES;
        const PACKED_END: usize = 8 + BLOCKS * Q6_VULKAN_BYTES;
        const ROPE: usize = PACKED_END + 12;
        let gguf: [u8; Q6_END + 8] = std::array::from_fn(|i| (i * 71) as u8);
        let phases = [0x83; 8];
        let segments = [
            Segment {
                source: Q6_END..gguf.len(),
                target: 0..8,
                packing: Packing::Copy,
            },
            Segment {
                source: 12..Q6_END,
                target: 8..PACKED_END,
                packing: Packing::Q6(TiedLayout::RowMajor),
            },
            Segment {
                source: 0..12,
                target: PACKED_END..ROPE,
                packing: Packing::Copy,
            },
        ];
        let verify = |repacked: [MaybeUninit<u8>; ROPE + 8]| {
            let repacked = repacked.map(|v| unsafe { v.assume_init() });
            assert_eq!(&repacked[..8], &gguf[Q6_END..]);
            for (s, d) in gguf[12..Q6_END]
                .chunks_exact(Q6_GGUF_BYTES)
                .zip(repacked[8..PACKED_END].chunks_exact(Q6_VULKAN_BYTES))
            {
                assert_q6_repacked(s, d);
            }
            assert_eq!(&repacked[PACKED_END..ROPE], &gguf[..12]);
            assert_eq!(&repacked[ROPE..], &phases);
        };
        for chunk in [1, 8, 108, 212, 213, 453, PACKED_END, ROPE, ROPE + 8] {
            let mut repacked = [MaybeUninit::new(0xff); ROPE + 8];
            for (i, piece) in repacked.chunks_mut(chunk).enumerate() {
                copy_range(&gguf, &segments, &phases, ROPE, i * chunk, piece);
            }
            verify(repacked);
        }
        let mut repacked = [MaybeUninit::new(0xff); ROPE + 8];
        copy_direct_parallel(&gguf, &segments, &phases, ROPE, &mut repacked).unwrap();
        verify(repacked);
    }

    #[test]
    fn tied_block_major_preserves_gather_rows_across_tiles_and_staging_edges() {
        const ROWS: usize = 2 * TIED_TILE_ROWS;
        const BLOCKS: usize = ROWS * TIED_K_BLOCKS;
        const SOURCE: usize = 32;
        const TARGET: usize = 12;
        let gguf: [u8; SOURCE + BLOCKS * 210] = std::array::from_fn(|i| {
            let offset = i.saturating_sub(SOURCE);
            (offset / 210) as u8 ^ ((offset % 210) as u8).wrapping_mul(71)
        });
        let segment = Segment {
            source: SOURCE..gguf.len(),
            target: TARGET..TARGET + BLOCKS * 212,
            packing: Packing::Q6(TiedLayout::BlockMajor),
        };
        let mut repacked = [MaybeUninit::new(0xff); BLOCKS * 212];
        for (i, piece) in repacked.chunks_mut(997).enumerate() {
            copy_range(
                &gguf,
                std::slice::from_ref(&segment),
                &[],
                segment.target.end,
                TARGET + i * 997,
                piece,
            );
        }
        let repacked = repacked.map(|v| unsafe { v.assume_init() });
        for row in 0..ROWS {
            for block in 0..4 {
                // Mirror the shader's forward logical row/block addressing;
                // the upload independently uses the inverse permutation.
                let src = SOURCE + (row * 4 + block) * 210;
                let dst = ((row / 16 * 4 + block) * 16 + row % 16) * 212;
                assert_q6_repacked(&gguf[src..src + 210], &repacked[dst..dst + 212]);
            }
        }
    }
}
