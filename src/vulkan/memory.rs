use std::cell::LazyCell;
use std::cmp::{Ordering, Reverse};
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};

use ash::vk;

use super::device::{Device, is_allocation_oom};
use crate::Error;
use crate::model::reserved;
use std::sync::Arc;

const MAP_MEMORY: &str = "map buffer memory";

// One bit per failed upload memory type, indexed by destination memory type.
pub(super) type StagingBlocks = [u32; vk::MAX_MEMORY_TYPES];
pub(super) const NO_STAGING_BLOCKS: StagingBlocks = [0; vk::MAX_MEMORY_TYPES];

pub(super) fn is_memory_map_failure(error: &Error) -> bool {
    matches!(
        error,
        Error::VulkanCall {
            operation: MAP_MEMORY,
            result: vk::Result::ERROR_MEMORY_MAP_FAILED,
        }
    )
}

// Only use before submitting work. The same error from a submission or
// fence wait is not sufficient to establish that the session is unchanged.
pub(super) fn is_setup_storage_exhaustion(error: &Error) -> bool {
    matches!(
        error,
        Error::HostBufferAllocation { .. }
            | Error::VulkanBufferSize { .. }
            | Error::VulkanAllocationSize { .. }
            | Error::VulkanAllocationCount { .. }
            | Error::VulkanCall {
                result: vk::Result::ERROR_OUT_OF_HOST_MEMORY
                    | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                ..
            }
    )
}

#[derive(Clone, Copy, Debug)]
pub(super) enum MemoryClass {
    /// Device-local storage; leave this unmapped even on an integrated GPU.
    Device,
    /// Persistent host-visible control, readback, or staging storage.
    Host,
    /// Direct initialization of device-local weights on integrated hardware.
    Uma,
}

pub(super) struct Buffer {
    pub(super) handle: vk::Buffer,
    pub(super) address: vk::DeviceAddress,
    pub(super) size: vk::DeviceSize,
    memory: vk::DeviceMemory,
    allocation_size: vk::DeviceSize,
    coherent: bool,
    mapping: Option<NonNull<u8>>,
    device: Arc<Device>,
}

/// Checked creation parameters and memory requirements, with no live buffer.
pub(super) struct BufferPlan {
    device: Arc<Device>,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    requirements: vk::MemoryRequirements,
}

fn buffer_info(size: vk::DeviceSize, usage: vk::BufferUsageFlags) -> vk::BufferCreateInfo<'static> {
    vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
}

fn check_buffer_size(size: vk::DeviceSize, maximum: vk::DeviceSize) -> Result<(), Error> {
    if size == 0 || size > maximum {
        return Err(Error::VulkanBufferSize {
            requested: size,
            maximum,
        });
    }
    Ok(())
}

fn check_allocation_size(required: vk::DeviceSize, maximum: vk::DeviceSize) -> Result<(), Error> {
    if required > maximum {
        return Err(Error::VulkanAllocationSize { required, maximum });
    }
    Ok(())
}

fn checked_shader_address(
    address: vk::DeviceAddress,
    size: vk::DeviceSize,
) -> Result<vk::DeviceAddress, Error> {
    if address == 0 || address.checked_add(size - 1).is_none() {
        return Err(Error::BackendFailure(
            "Vulkan driver returned an invalid buffer device address".into(),
        ));
    }
    // common.glsl declares Words with buffer_reference_align=4. Vulkan's
    // address guarantee is based on the device's own buffer requirements.
    if !address.is_multiple_of(4) {
        return Err(Error::BackendFailure(
            "Vulkan buffer device address is not aligned for shader word access".into(),
        ));
    }
    Ok(address)
}

// Moving the owner does not move its mapping. Mutable mapping operations require
// &mut self, and raw GPU accesses and mapped reads require caller synchronization.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl BufferPlan {
    pub(super) fn new(
        device: &Arc<Device>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, Error> {
        device.check_health()?;
        check_buffer_size(size, device.max_buffer_size)?;
        check_allocation_size(size, device.max_allocation_size)?;
        if usage.is_empty() {
            return Err(Error::BackendFailure(
                "Vulkan buffer requires at least one usage flag".into(),
            ));
        }
        let info = buffer_info(size, usage);
        let query = vk::DeviceBufferMemoryRequirements::default().create_info(&info);
        let mut result = vk::MemoryRequirements2::default();
        // The logical device enabled maintenance4: querying these parameters
        // produces the same requirements as querying the resulting buffer.
        unsafe {
            device
                .raw
                .get_device_buffer_memory_requirements(&query, &mut result)
        };
        device.check_health()?;
        let requirements = result.memory_requirements;
        check_allocation_size(requirements.size, device.max_allocation_size)?;
        Ok(Self {
            device: Arc::clone(device),
            size,
            usage,
            requirements,
        })
    }

    // A candidate that exceeds a static limit is not a driver error.
    pub(super) fn try_new(
        device: &Arc<Device>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Option<Self>, Error> {
        match Self::new(device, size, usage) {
            Ok(buffer) => Ok(Some(buffer)),
            Err(Error::VulkanBufferSize { .. } | Error::VulkanAllocationSize { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(super) fn requirements(&self) -> &vk::MemoryRequirements {
        &self.requirements
    }

    fn bind_compatible(&self, class: MemoryClass) -> Result<Option<Buffer>, Error> {
        let device = &self.device;
        bind_compatible(
            &device.memory,
            self.requirements,
            class,
            device.is_integrated(),
            || device.memory_headroom(),
            |index| self.bind_type(index, class),
        )
    }

    pub(super) fn staged_types(
        &self,
        staging: &Self,
        held_type: Option<usize>,
        [weight_types, staging_types]: [u32; 2],
        blocked: &StagingBlocks,
        budget: Option<[vk::DeviceSize; vk::MAX_MEMORY_HEAPS]>,
    ) -> Option<[usize; 2]> {
        assert!(Arc::ptr_eq(&self.device, &staging.device));
        // On retries prefer reusing the destination, but only after comparing
        // budget fit: a smaller staging size may make another pair fit.
        select_staged(
            &self.device.memory,
            [
                self.requirements
                    .memory_type_bits(self.requirements.memory_type_bits & weight_types),
                staging
                    .requirements
                    .memory_type_bits(staging.requirements.memory_type_bits & staging_types),
            ],
            self.device.is_integrated(),
            held_type,
            blocked,
            || budget,
        )
    }

    pub(super) fn bind_split<const BANKS: usize>(
        &self,
        bank: &Self,
    ) -> Result<(Buffer, Vec<Buffer>), Error> {
        assert!(Arc::ptr_eq(&self.device, &bank.device));
        bind_split::<BANKS, _>(
            &self.device.memory,
            [self.requirements, bank.requirements],
            self.device.is_integrated(),
            || self.device.memory_headroom(),
            |part, ty| match part {
                SplitPart::Core => self.bind_type(ty, MemoryClass::Device),
                SplitPart::Bank => bank.bind_type(ty, MemoryClass::Device),
            },
        )
    }

    pub(super) fn bind_type(&self, index: usize, class: MemoryClass) -> Result<Buffer, Error> {
        let device = &self.device;
        device.check_health()?;
        let info = buffer_info(self.size, self.usage);
        let handle = device.check(
            unsafe { device.raw.create_buffer(&info, None) },
            "create buffer",
        )?;
        let mut buffer = Buffer {
            handle,
            address: 0,
            size: self.size,
            memory: vk::DeviceMemory::null(),
            allocation_size: 0,
            coherent: false,
            mapping: None,
            device: Arc::clone(device),
        };
        let addressed = self
            .usage
            .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let host_visible = !matches!(class, MemoryClass::Device);
        let properties = device.memory.memory_types[index].property_flags;
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(handle);
        let mut address_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(self.requirements.size)
            .memory_type_index(index as u32)
            .push_next(&mut dedicated);
        if addressed {
            info = info.push_next(&mut address_flags);
        }
        buffer.memory = unsafe { device.allocate_memory(&info) }?;
        buffer.allocation_size = self.requirements.size;
        buffer.coherent = properties.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        device.check(
            unsafe { device.raw.bind_buffer_memory(handle, buffer.memory, 0) },
            "bind buffer memory",
        )?;
        if addressed {
            let info = vk::BufferDeviceAddressInfo::default().buffer(handle);
            let address = unsafe { device.raw.get_buffer_device_address(&info) };
            buffer.address = checked_shader_address(address, buffer.size)?;
        }
        if host_visible {
            let mapped = device.check(
                unsafe {
                    device.raw.map_memory(
                        buffer.memory,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                    )
                },
                MAP_MEMORY,
            )?;
            let Some(mapped) = NonNull::new(mapped.cast()) else {
                return Err(Error::BackendFailure(
                    "Vulkan driver returned a null mapping".into(),
                ));
            };
            buffer.mapping = Some(mapped);
        }
        device.check_health()?;
        Ok(buffer)
    }
}

impl Buffer {
    pub(super) fn new(
        device: &Arc<Device>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        class: MemoryClass,
    ) -> Result<Self, Error> {
        let plan = BufferPlan::new(device, size, usage)?;
        plan.bind_compatible(class)?.ok_or_else(|| {
            Error::BackendFailure(
                format!("no compatible Vulkan memory type for {class:?} buffer").into(),
            )
        })
    }

    /// `None` permits another layout: a static limit, no compatible memory
    /// type, or device-memory allocation OOM on every compatible type.
    /// A failure in another driver operation still propagates.
    pub(super) fn try_device_local(
        device: &Arc<Device>,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Option<Self>, Error> {
        let Some(plan) = BufferPlan::try_new(device, size, usage)? else {
            return Ok(None);
        };
        let buffer = match plan.bind_compatible(MemoryClass::Device) {
            Err(error) if is_allocation_oom(&error) => None,
            result => result?,
        };
        if buffer.is_none() {
            device.check_health()?;
        }
        Ok(buffer)
    }

    /// # Safety
    /// The destination and, if noncoherent, its entire aligned atom span must
    /// not be in active use by the device or another host access.
    pub(super) unsafe fn write(
        &mut self,
        offset: vk::DeviceSize,
        source: &[u8],
    ) -> Result<(), Error> {
        let (mapped, end) = self.mapped_range(offset, source.len())?;
        if !source.is_empty() {
            unsafe { ptr::copy_nonoverlapping(source.as_ptr(), mapped, source.len()) };
            self.flush(offset, end)?;
        }
        Ok(())
    }

    /// # Safety
    /// As with `write`, the destination atoms must not have concurrent accesses.
    /// Any contents that will subsequently be read must be initialized by `fill`
    /// or already initialized. Do not use the range if `fill` or flushing fails.
    pub(super) unsafe fn write_mapped(
        &mut self,
        offset: vk::DeviceSize,
        size: usize,
        fill: impl FnOnce(&mut [MaybeUninit<u8>]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (mapped, end) = self.mapped_range(offset, size)?;
        // Fresh Vulkan allocations need not contain initialized host bytes.
        fill(unsafe { std::slice::from_raw_parts_mut(mapped.cast(), size) })?;
        if size != 0 {
            self.flush(offset, end)?;
        }
        Ok(())
    }

    /// # Safety
    /// The source range must meet the safety requirements of `read_mapped`.
    #[cfg(feature = "lab")]
    pub(super) unsafe fn read(
        &self,
        offset: vk::DeviceSize,
        destination: &mut [u8],
    ) -> Result<(), Error> {
        unsafe {
            self.read_mapped(offset, destination.len(), |source| {
                destination.copy_from_slice(source);
            })
        }
    }

    /// # Safety
    /// The source bytes must be initialized and device writes made available to
    /// the host with a barrier and a completed fence. The range (whole atoms for
    /// noncoherent memory) may not have conflicting accesses, including through
    /// another alias during `inspect`.
    pub(super) unsafe fn read_mapped<T>(
        &self,
        offset: vk::DeviceSize,
        size: usize,
        inspect: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, Error> {
        let (mapped, end) = self.mapped_range(offset, size)?;
        if size != 0 && !self.coherent {
            let range = self.atom_range(offset, end);
            self.device.check(
                unsafe { self.device.raw.invalidate_mapped_memory_ranges(&[range]) },
                "invalidate mapped buffer range",
            )?;
        }
        // mapped_range checked the span; the caller guarantees initialization
        // and no concurrent writes while the slice is borrowed.
        Ok(inspect(unsafe { std::slice::from_raw_parts(mapped, size) }))
    }

    /// # Safety
    /// As with `read_mapped`, but all writes must already be visible to the
    /// host, including any required invalidation for noncoherent memory.
    pub(super) unsafe fn read_visible_mapped<T>(
        &self,
        offset: vk::DeviceSize,
        size: usize,
        inspect: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, Error> {
        let (mapped, _) = self.mapped_range(offset, size)?;
        Ok(inspect(unsafe { std::slice::from_raw_parts(mapped, size) }))
    }

    pub(super) fn unmap(&mut self) {
        if self.mapping.take().is_some() {
            unsafe { self.device.raw.unmap_memory(self.memory) };
        }
    }

    fn mapped_range(
        &self,
        offset: vk::DeviceSize,
        size: usize,
    ) -> Result<(*mut u8, vk::DeviceSize), Error> {
        let mapping = self
            .mapping
            .ok_or_else(|| Error::BackendFailure("Vulkan buffer is not mapped".into()))?;
        let end = offset
            .checked_add(size as vk::DeviceSize)
            .filter(|&end| end <= self.size)
            .ok_or_else(|| {
                Error::BackendFailure("Vulkan mapped access lies outside the buffer".into())
            })?;
        // The entire dedicated allocation is mapped, with size <= isize::MAX.
        Ok((unsafe { mapping.as_ptr().add(offset as usize) }, end))
    }

    fn flush(&self, offset: vk::DeviceSize, end: vk::DeviceSize) -> Result<(), Error> {
        if self.coherent {
            return Ok(());
        }
        let range = self.atom_range(offset, end);
        self.device.check(
            unsafe { self.device.raw.flush_mapped_memory_ranges(&[range]) },
            "flush mapped buffer range",
        )
    }

    fn atom_range(&self, offset: vk::DeviceSize, end: vk::DeviceSize) -> vk::MappedMemoryRange<'_> {
        let (start, size) = atom_span(
            self.device.limits.non_coherent_atom_size,
            offset,
            end,
            self.allocation_size,
        );
        vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(start)
            .size(size)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // Callers retain the owner until the last GPU use completes.
        unsafe {
            self.device.raw.destroy_buffer(self.handle, None);
            if self.memory != vk::DeviceMemory::null() {
                // vkFreeMemory implicitly unmaps any remaining host mapping.
                self.device.free_memory(self.memory);
            }
        }
    }
}

fn atom_span(atom: u64, offset: u64, end: u64, allocation_size: u64) -> (u64, u64) {
    // Vulkan requires a power-of-two atom size and permits a partial final atom
    // that runs to the allocation end.
    let mask = atom - 1;
    let start = offset & !mask;
    // The mapped allocation is at most isize::MAX bytes, so rounding cannot overflow.
    let stop = ((end + mask) & !mask).min(allocation_size);
    (start, stop - start)
}

pub(super) fn compatible_types(
    memory: &vk::PhysicalDeviceMemoryProperties,
    requirements: vk::MemoryRequirements,
    class: MemoryClass,
) -> impl Iterator<Item = (usize, &vk::MemoryType)> {
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE;
    let required = match class {
        MemoryClass::Device => local,
        MemoryClass::Host => visible,
        MemoryClass::Uma => local | visible,
    };
    let unsupported = vk::MemoryPropertyFlags::PROTECTED
        | vk::MemoryPropertyFlags::LAZILY_ALLOCATED
        | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD;
    let size = requirements.size;
    // A mapped allocation must also be representable as a Rust byte slice.
    let mut mask = if matches!(class, MemoryClass::Device) || size <= isize::MAX as u64 {
        requirements.memory_type_bits & u32::MAX.unbounded_shr(u32::BITS - memory.memory_type_count)
    } else {
        0
    };
    std::iter::from_fn(move || {
        // Clear one set bit per iteration, preserving ascending type order.
        while let Some(index) = mask.lowest_one() {
            mask &= mask - 1;
            let index = index as usize;
            let ty = &memory.memory_types[index];
            if ty.property_flags.contains(required)
                && !ty.property_flags.intersects(unsupported)
                && size <= memory.memory_heaps[ty.heap_index as usize].size
            {
                return Some((index, ty));
            }
        }
        None
    })
}

fn fits_pair(
    space: impl Fn(usize) -> u64,
    [a, b]: [usize; 2],
    [weight, staging]: [u64; 2],
) -> bool {
    let available = space(a);
    weight <= available && staging <= if a == b { available - weight } else { space(b) }
}

/// Check whether staging and weights can coexist without enumerating type pairs.
pub(super) fn staging_fits(
    memory: &vk::PhysicalDeviceMemoryProperties,
    [weights, staging]: [vk::MemoryRequirements; 2],
) -> bool {
    let mut destinations = compatible_types(memory, weights, MemoryClass::Device);
    let Some((_, destination)) = destinations.next() else {
        return false;
    };
    let mut uploads = compatible_types(memory, staging, MemoryClass::Host);
    let Some((_, upload)) = uploads.next() else {
        return false;
    };
    let heap = destination.heap_index;
    // Each type fits on its own. If the first two share a heap and their
    // combined size exceeds it, moving either allocation suffices.
    heap != upload.heap_index
        || staging.size <= memory.memory_heaps[heap as usize].size - weights.size
        || destinations
            .chain(uploads)
            .any(|(_, ty)| ty.heap_index != heap)
}

pub(super) fn select_staged(
    memory: &vk::PhysicalDeviceMemoryProperties,
    requirements: [vk::MemoryRequirements; 2],
    integrated: bool,
    held_type: Option<usize>,
    blocked: &StagingBlocks,
    headroom: impl FnOnce() -> Option<[vk::DeviceSize; vk::MAX_MEMORY_HEAPS]>,
) -> Option<[usize; 2]> {
    let [weights, staging] = requirements;
    let sizes = [weights.size, staging.size];
    let budget = LazyCell::new(headroom);
    let uploads = preferred_by_heap(memory, staging, MemoryClass::Host, integrated);
    let heaps = memory.memory_heap_count as usize;
    let mut best = None;
    for candidate @ (weight_type, ty) in compatible_types(memory, weights, MemoryClass::Device) {
        let destination = ty.heap_index as usize;
        let weight_rank = preference(candidate, MemoryClass::Device, integrated);
        let reuse = held_type == Some(weight_type);
        let blocked_uploads = blocked[weight_type];
        for (upload, &stage_rank) in uploads[..heaps].iter().enumerate() {
            let stage_rank = if destination == upload {
                let nominal = memory.memory_heaps[destination].size;
                if staging.size > nominal - weights.size {
                    continue;
                }
                if stage_rank.is_some_and(|(_, _, _, Reverse(ty))| blocked_uploads & (1 << ty) != 0)
                {
                    // Only a failed pair needs to look beyond the heap's
                    // preferred upload type. Keep other destinations eligible.
                    compatible_types(
                        memory,
                        staging.memory_type_bits(staging.memory_type_bits & !blocked_uploads),
                        MemoryClass::Host,
                    )
                    .filter(|(_, ty)| ty.heap_index as usize == upload)
                    .map(|candidate| preference(candidate, MemoryClass::Host, integrated))
                    .max()
                } else {
                    stage_rank
                }
            } else {
                stage_rank
            };
            let Some(stage_rank) = stage_rank else {
                continue;
            };
            let pair = [destination, upload];
            // Budget fit wins across heaps, then prefer keeping live weights.
            let rank = (reuse, weight_rank, stage_rank);
            let better = best.is_none_or(|(current, current_rank)| {
                let budget_order = if pair != current
                    && let Some(free) = budget.as_ref()
                {
                    let fits = |heaps| fits_pair(|heap| free[heap], heaps, sizes);
                    fits(pair).cmp(&fits(current))
                } else {
                    Ordering::Equal
                };
                budget_order.then_with(|| rank.cmp(&current_rank)).is_gt()
            });
            if better {
                best = Some((pair, rank));
            }
        }
    }
    let (_, (_, (_, _, _, Reverse(weights)), (_, _, _, Reverse(staging)))) = best?;
    Some([usize::from(weights), usize::from(staging)])
}

type Preference = (bool, bool, bool, Reverse<u8>);

fn preferred_by_heap(
    memory: &vk::PhysicalDeviceMemoryProperties,
    requirements: vk::MemoryRequirements,
    class: MemoryClass,
    integrated: bool,
) -> [Option<Preference>; vk::MAX_MEMORY_HEAPS] {
    // Only the best compatible type on each heap can win: the types on a
    // heap all share its nominal capacity and advisory budget.
    let mut preferred = [None; vk::MAX_MEMORY_HEAPS];
    for candidate @ (_, ty) in compatible_types(memory, requirements, class) {
        let rank = preference(candidate, class, integrated);
        let entry = &mut preferred[ty.heap_index as usize];
        if entry.is_none_or(|current| rank > current) {
            *entry = Some(rank);
        }
    }
    preferred
}

fn select_split<const BANKS: usize>(
    memory: &vk::PhysicalDeviceMemoryProperties,
    [core, bank]: [vk::MemoryRequirements; 2],
    integrated: bool,
    budget: Option<[vk::DeviceSize; vk::MAX_MEMORY_HEAPS]>,
) -> Option<(usize, [usize; BANKS])> {
    let [cores, banks] = [core, bank].map(|requirements| {
        preferred_by_heap(memory, requirements, MemoryClass::Device, integrated)
    });
    let mut bank_heaps: [_; vk::MAX_MEMORY_HEAPS] = std::array::from_fn(|heap| (banks[heap], heap));
    let bank_heaps = &mut bank_heaps[..memory.memory_heap_count as usize];
    bank_heaps.sort_unstable_by_key(|&(rank, _)| Reverse(rank));
    let nominal = memory.memory_heaps.map(|heap| heap.size);
    let try_fit = |space: &[vk::DeviceSize; vk::MAX_MEMORY_HEAPS]| {
        let mut best = None;
        for (core_heap, &rank) in cores.iter().enumerate() {
            let Some(rank @ (_, _, _, Reverse(core_type))) = rank else {
                continue;
            };
            if best.is_some_and(|(current, _)| rank <= current) {
                continue;
            }
            let Some(remaining) = space[core_heap]
                .min(nominal[core_heap])
                .checked_sub(core.size)
            else {
                continue;
            };
            let mut assigned = [0; BANKS];
            let mut used = 0;
            for &(bank_rank, heap) in bank_heaps.iter() {
                let Some((_, _, _, Reverse(bank_type))) = bank_rank else {
                    break;
                };
                let available = if heap == core_heap {
                    remaining
                } else {
                    space[heap].min(nominal[heap])
                };
                // Equal-sized banks are interchangeable: taking as many as
                // possible on each preferred heap cannot strand capacity.
                let count = (available / bank.size).min((BANKS - used) as u64) as usize;
                assigned[used..used + count].fill(usize::from(bank_type));
                used += count;
                if used == BANKS {
                    break;
                }
            }
            if used == BANKS {
                best = Some((rank, (usize::from(core_type), assigned)));
            }
        }
        best.map(|(_, placement)| placement)
    };
    budget
        .as_ref()
        .and_then(try_fit)
        .or_else(|| try_fit(&nominal))
}

#[cfg_attr(test, derive(Debug, Eq, PartialEq))]
enum SplitPart {
    Core,
    Bank,
}

fn bind_split<const BANKS: usize, T>(
    memory: &vk::PhysicalDeviceMemoryProperties,
    [mut core, bank]: [vk::MemoryRequirements; 2],
    integrated: bool,
    headroom: impl FnOnce() -> Option<[vk::DeviceSize; vk::MAX_MEMORY_HEAPS]>,
    mut bind: impl FnMut(SplitPart, usize) -> Result<T, Error>,
) -> Result<(T, Vec<T>), Error> {
    // With one heap, advisory headroom cannot change placement.
    let budget = (memory.memory_heap_count > 1).then(headroom).flatten();
    let mut buffers = Vec::new();
    let mut last_failure = None;
    while let Some((core_type, intended)) =
        select_split::<BANKS>(memory, [core, bank], integrated, budget)
    {
        // This core type has already had a chance, including a full retry
        // of its banks. Bank failures don't carry over to a new core.
        core.memory_type_bits &= !(1 << core_type);
        let owner = match bind(SplitPart::Core, core_type) {
            Ok(owner) => owner,
            Err(error) if is_allocation_oom(&error) => {
                last_failure = Some(error);
                continue;
            }
            Err(error) => return Err(error),
        };
        if buffers.capacity() < BANKS {
            buffers = reserved("Vulkan external KV owners", BANKS)?;
        }
        let attempt = intended.into_iter().try_for_each(|ty| {
            let buffer = bind(SplitPart::Bank, ty).map_err(|error| (ty, error))?;
            buffers.push(buffer);
            Ok(())
        });
        let (failed, error) = match attempt {
            Ok(()) => return Ok((owner, buffers)),
            Err((ty, error)) if is_allocation_oom(&error) => (ty, error),
            Err((_, error)) => return Err(error),
        };
        last_failure = Some(error);

        // Preserve successful banks and try the remaining compatible types,
        // accounting for the core and banks already occupying each heap.
        let heap = |ty: usize| memory.memory_types[ty].heap_index as usize;
        let mut held = [0; vk::MAX_MEMORY_HEAPS];
        held[heap(core_type)] = core.size;
        for &ty in &intended[..buffers.len()] {
            held[heap(ty)] += bank.size;
        }
        let mut remaining = bank.memory_type_bits & !(1 << failed);
        while buffers.len() < BANKS {
            let Some((ty, _)) = compatible_types(
                memory,
                bank.memory_type_bits(remaining),
                MemoryClass::Device,
            )
            .filter(|&(ty, _)| {
                let i = heap(ty);
                bank.size <= memory.memory_heaps[i].size - held[i]
            })
            .max_by_key(|&candidate| {
                let i = heap(candidate.0);
                let fits = budget.is_some_and(|free| bank.size <= free[i].saturating_sub(held[i]));
                (fits, preference(candidate, MemoryClass::Device, integrated))
            }) else {
                break;
            };
            match bind(SplitPart::Bank, ty) {
                Ok(buffer) => {
                    held[heap(ty)] += bank.size;
                    buffers.push(buffer);
                }
                Err(error) if is_allocation_oom(&error) => {
                    last_failure = Some(error);
                    remaining &= !(1 << ty);
                }
                Err(error) => return Err(error),
            }
        }
        if buffers.len() == BANKS {
            return Ok((owner, buffers));
        }
        // Release this incomplete placement before applying the next.
        buffers.clear();
    }
    Err(last_failure.unwrap_or_else(|| {
        Error::BackendUnavailable("no Vulkan heap placement fits the split arena".into())
    }))
}

fn preference(
    (index, ty): (usize, &vk::MemoryType),
    class: MemoryClass,
    integrated: bool,
) -> Preference {
    const { assert!(vk::MAX_MEMORY_TYPES <= u8::MAX as usize + 1) };
    let flags = ty.property_flags;
    let location = match class {
        MemoryClass::Device => !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
        MemoryClass::Host => integrated || !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
        MemoryClass::Uma => true,
    };
    (
        location,
        flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT),
        flags.contains(vk::MemoryPropertyFlags::HOST_CACHED),
        Reverse(index as u8),
    )
}

pub(super) fn select_memory(
    memory: &vk::PhysicalDeviceMemoryProperties,
    requirements: vk::MemoryRequirements,
    class: MemoryClass,
    integrated: bool,
    headroom: impl FnOnce() -> Option<[vk::DeviceSize; vk::MAX_MEMORY_HEAPS]>,
) -> Option<usize> {
    // A budget is advisory, and types on the same heap have identical headroom.
    let budget = LazyCell::new(headroom);
    compatible_types(memory, requirements, class)
        .max_by(|&a, &b| {
            let left = a.1.heap_index as usize;
            let right = b.1.heap_index as usize;
            let budget_order = if left != right
                && let Some(free) = budget.as_ref()
            {
                (free[left] >= requirements.size).cmp(&(free[right] >= requirements.size))
            } else {
                Ordering::Equal
            };
            budget_order.then_with(|| {
                preference(a, class, integrated).cmp(&preference(b, class, integrated))
            })
        })
        .map(|(index, _)| index)
}

fn bind_compatible<T>(
    memory: &vk::PhysicalDeviceMemoryProperties,
    mut requirements: vk::MemoryRequirements,
    class: MemoryClass,
    integrated: bool,
    headroom: impl FnOnce() -> Option<[vk::DeviceSize; vk::MAX_MEMORY_HEAPS]>,
    mut bind: impl FnMut(usize) -> Result<T, Error>,
) -> Result<Option<T>, Error> {
    // Reuse the advisory snapshot across retries. Allocation OOM and a
    // mapping failure can depend on the memory type; other errors propagate.
    let budget = LazyCell::new(headroom);
    let mut last_failure = None;
    while let Some(index) = select_memory(memory, requirements, class, integrated, || *budget) {
        match bind(index) {
            Err(error)
                if is_allocation_oom(&error)
                    || (!matches!(class, MemoryClass::Device) && is_memory_map_failure(&error)) =>
            {
                last_failure = Some(error);
                requirements.memory_type_bits &= !(1 << index);
            }
            result => return result.map(Some),
        }
    }
    last_failure.map_or(Ok(None), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_placement_reserves_enough_shared_heap_capacity_for_every_bank() {
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[
                vk::MemoryHeap::default().size(510),
                vk::MemoryHeap::default().size(30),
            ])
            .memory_types(&[
                vk::MemoryType::default().property_flags(local),
                vk::MemoryType::default()
                    .property_flags(local)
                    .heap_index(1),
            ]);
        let core = vk::MemoryRequirements::default()
            .size(30)
            .memory_type_bits(0b11);
        let bank = vk::MemoryRequirements::default()
            .size(40)
            .memory_type_bits(0b01);
        let mut free = [0; vk::MAX_MEMORY_HEAPS];
        free[..2].copy_from_slice(&[480, 30]);
        assert_eq!(
            select_split::<12>(&memory, [core, bank], false, Some(free)),
            Some((1, [0; 12]))
        );

        // When no budget-backed solution exists, use nominal capacity.
        free[1] = 29;
        assert_eq!(
            select_split::<12>(&memory, [core, bank], false, Some(free)),
            Some((0, [0; 12]))
        );
        memory.memory_heaps[0].size = 480;
        assert_eq!(
            select_split::<12>(&memory, [core, bank], false, Some(free)),
            Some((1, [0; 12]))
        );
        memory.memory_heaps[0].size -= 1;
        assert_eq!(select_split::<12>(&memory, [core, bank], false, None), None);

        memory.memory_heaps[1].size = 40;
        let bank = bank.memory_type_bits(0b11);
        let mut expected = [0; 12];
        expected[11] = 1;
        assert_eq!(
            select_split::<12>(&memory, [core, bank], false, None),
            Some((0, expected))
        );
    }

    #[test]
    fn single_heap_split_placement_is_independent_of_advisory_budget() {
        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(30)])
            .memory_types(&[
                vk::MemoryType::default().property_flags(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            ]);
        let requirements = [vk::MemoryRequirements::default()
            .size(10)
            .memory_type_bits(1); 2];
        let mut free = [0; vk::MAX_MEMORY_HEAPS];
        for (capacity, expected) in [(29, None), (30, Some((0, [0; 2])))] {
            memory.memory_heaps[0].size = capacity;
            for headroom in [0, capacity] {
                free[0] = headroom;
                assert_eq!(
                    select_split::<2>(&memory, requirements, false, Some(free)),
                    expected
                );
            }
            assert_eq!(
                select_split::<2>(&memory, requirements, false, None),
                expected
            );
        }
    }

    fn split_allocation_oom() -> Error {
        Error::VulkanCall {
            operation: "allocate buffer memory",
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    }

    #[test]
    fn split_bank_retry_uses_same_heap_alternatives_and_keeps_live_banks() {
        let local = vk::MemoryType::default().property_flags(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(80)])
            .memory_types(&[local; 2]);
        let core = vk::MemoryRequirements::default()
            .size(20)
            .memory_type_bits(1);
        let bank = core.memory_type_bits(0b11);
        let mut first_type_banks = 0;
        let (arena, banks) = bind_split::<3, _>(
            &memory,
            [core, bank],
            true,
            || panic!("one heap needs no budget query"),
            |part, ty| {
                if part == SplitPart::Bank && ty == 0 {
                    first_type_banks += 1;
                    if first_type_banks > 1 {
                        return Err(split_allocation_oom());
                    }
                }
                Ok(ty)
            },
        )
        .unwrap();
        assert_eq!(arena, 0);
        assert_eq!(banks, [0, 1, 1]);
        assert_eq!(first_type_banks, 2);
    }

    #[test]
    fn split_arena_retry_releases_partial_placements_before_moving_core() {
        use std::cell::Cell;

        struct Allocation<'a> {
            heap: &'a Cell<u64>,
            size: u64,
            ty: usize,
        }
        impl Drop for Allocation<'_> {
            fn drop(&mut self) {
                self.heap.set(self.heap.get() - self.size);
            }
        }

        let local = vk::MemoryType::default().property_flags(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[
                vk::MemoryHeap::default().size(40),
                vk::MemoryHeap::default().size(20),
            ])
            .memory_types(&[local, local.heap_index(1)]);
        let core = vk::MemoryRequirements::default()
            .size(20)
            .memory_type_bits(0b11);
        let bank = core.size(10);

        for initial_core_fails in [false, true] {
            let live = [Cell::new(0), Cell::new(0)];
            let mut obtained_on_first_core = false;
            let (arena, banks) = bind_split::<3, _>(
                &memory,
                [core, bank],
                false,
                || None,
                |part, ty| {
                    let size = match part {
                        SplitPart::Core => {
                            assert_eq!(live.each_ref().map(Cell::get), [0, 0]);
                            if ty == 0 && initial_core_fails {
                                return Err(split_allocation_oom());
                            }
                            20
                        }
                        SplitPart::Bank => 10,
                    };
                    let used = live[ty].get() + size;
                    // Heap zero only has 30 bytes free. The second type can
                    // hold the core but the driver refuses the small banks.
                    if used > [30, 20][ty] || (part == SplitPart::Bank && ty == 1) {
                        return Err(split_allocation_oom());
                    }
                    obtained_on_first_core |= part == SplitPart::Bank && live[1].get() == 0;
                    live[ty].set(used);
                    Ok(Allocation {
                        heap: &live[ty],
                        size,
                        ty,
                    })
                },
            )
            .unwrap();
            assert_eq!(arena.ty, 1);
            assert!(banks.iter().all(|bank| bank.ty == 0));
            assert_eq!(live.each_ref().map(Cell::get), [30, 20]);
            assert_eq!(obtained_on_first_core, !initial_core_fails);
        }
    }

    #[test]
    fn split_recovery_propagates_nonallocation_driver_errors() {
        let local = vk::MemoryType::default().property_flags(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(80)])
            .memory_types(&[local; 2]);
        let requirements = vk::MemoryRequirements::default()
            .size(20)
            .memory_type_bits(0b11);
        let mut bank_attempts = 0;
        let outcome = bind_split::<2, _>(
            &memory,
            [requirements; 2],
            false,
            || None,
            |part, _| {
                if part == SplitPart::Core {
                    return Ok(());
                }
                bank_attempts += 1;
                if bank_attempts == 1 {
                    return Err(split_allocation_oom());
                }
                Err(Error::VulkanCall {
                    operation: "bind buffer memory",
                    result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                })
            },
        );
        assert!(matches!(
            outcome,
            Err(Error::VulkanCall {
                operation: "bind buffer memory",
                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            })
        ));
        assert_eq!(bank_attempts, 2);
    }

    #[test]
    fn uma_direct_mapping_accepts_noncoherent_types_but_prefers_coherence() {
        use vk::MemoryPropertyFlags as Flags;

        let visible = Flags::HOST_VISIBLE | Flags::DEVICE_LOCAL;
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(100)])
            .memory_types(&[
                vk::MemoryType::default().property_flags(visible | Flags::HOST_CACHED),
                vk::MemoryType::default().property_flags(visible | Flags::HOST_COHERENT),
                vk::MemoryType::default()
                    .property_flags(Flags::HOST_VISIBLE | Flags::HOST_COHERENT),
            ]);
        let size = vk::MemoryRequirements::default().size(100);
        let choose = |mask| {
            select_memory(
                &memory,
                size.memory_type_bits(mask),
                MemoryClass::Uma,
                true,
                || None,
            )
        };
        assert_eq!(choose(0b101), Some(0));
        assert_eq!(choose(0b111), Some(1));
        assert_eq!(choose(0b100), None);
    }

    #[test]
    fn buffer_and_allocation_limits_report_distinct_bounds() {
        assert!(matches!(
            check_buffer_size(0, 1024),
            Err(Error::VulkanBufferSize {
                requested: 0,
                maximum: 1024
            })
        ));
        assert!(check_buffer_size(1024, 1024).is_ok());
        assert!(matches!(
            check_buffer_size(1025, 1024),
            Err(Error::VulkanBufferSize {
                requested: 1025,
                maximum: 1024
            })
        ));
        assert!(check_allocation_size(1024, 1024).is_ok());
        assert!(matches!(
            check_allocation_size(1088, 1024),
            Err(Error::VulkanAllocationSize {
                required: 1088,
                maximum: 1024
            })
        ));
    }

    #[test]
    fn shader_buffer_address_requires_an_aligned_nonwrapping_span() {
        assert_eq!(checked_shader_address(4, 16).unwrap(), 4);
        assert_eq!(
            checked_shader_address(u64::MAX - 3, 4).unwrap(),
            u64::MAX - 3
        );
        for (address, size) in [(0, 4), (6, 4), (u64::MAX - 3, 5)] {
            assert!(checked_shader_address(address, size).is_err());
        }
    }

    #[test]
    fn atom_span_aligns_and_clips_at_allocation_end() {
        assert_eq!(atom_span(64, 64, 128, 192), (64, 64));
        assert_eq!(atom_span(64, 63, 65, 192), (0, 128));
        assert_eq!(atom_span(64, 136, 137, 140), (128, 12));
    }

    #[test]
    fn smaller_mapping_retry_requires_the_map_failure_result_from_map_memory() {
        for (operation, result, retry) in [
            (MAP_MEMORY, vk::Result::ERROR_MEMORY_MAP_FAILED, true),
            (MAP_MEMORY, vk::Result::ERROR_OUT_OF_HOST_MEMORY, false),
            (MAP_MEMORY, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, false),
            (MAP_MEMORY, vk::Result::ERROR_DEVICE_LOST, false),
            (MAP_MEMORY, vk::Result::ERROR_VALIDATION_FAILED_EXT, false),
            (
                "bind buffer memory",
                vk::Result::ERROR_MEMORY_MAP_FAILED,
                false,
            ),
        ] {
            assert_eq!(
                is_memory_map_failure(&Error::VulkanCall { operation, result }),
                retry
            );
        }
    }

    #[test]
    fn sparse_memory_type_mask_includes_bit_31_only_when_reported() {
        use vk::MemoryPropertyFlags as Flags;

        let local = vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL);
        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(100)])
            .memory_types(&[local; vk::MAX_MEMORY_TYPES]);
        memory.memory_types[1].property_flags |= Flags::HOST_VISIBLE;
        let requirements = vk::MemoryRequirements::default().size(50);
        let select = |memory: &vk::PhysicalDeviceMemoryProperties, bits| {
            select_memory(
                memory,
                requirements.memory_type_bits(bits),
                MemoryClass::Device,
                false,
                || panic!("all types share one heap"),
            )
        };
        assert_eq!(select(&memory, (1 << 31) | (1 << 1)), Some(31));
        assert_eq!(select(&memory, 0), None);
        memory.memory_type_count -= 1;
        assert_eq!(select(&memory, (1 << 31) | (1 << 1)), Some(1));
        memory.memory_type_count = 0;
        assert_eq!(select(&memory, u32::MAX), None);
    }

    #[test]
    fn only_competing_heap_placements_need_a_budget_query() {
        use vk::MemoryPropertyFlags as Flags;

        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(200); 2])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE),
                vk::MemoryType::default()
                    .property_flags(Flags::HOST_VISIBLE | Flags::HOST_COHERENT),
            ]);
        let weights = vk::MemoryRequirements::default()
            .size(100)
            .memory_type_bits(0b011);
        let host = vk::MemoryRequirements::default()
            .size(40)
            .memory_type_bits(0b110);
        let unnecessary = || panic!("heap budget cannot change the choice");
        assert_eq!(
            select_memory(&memory, host, MemoryClass::Host, false, unnecessary),
            Some(2)
        );
        assert_eq!(
            select_staged(
                &memory,
                [weights, host],
                false,
                None,
                &NO_STAGING_BLOCKS,
                unnecessary
            ),
            Some([0, 2])
        );

        memory.memory_types[2].heap_index = 1;
        let mut free = [0; vk::MAX_MEMORY_HEAPS];
        free[0] = 140;
        assert_eq!(
            select_memory(&memory, host, MemoryClass::Host, false, || Some(free)),
            Some(1)
        );
        assert_eq!(
            select_staged(
                &memory,
                [weights, host],
                false,
                None,
                &NO_STAGING_BLOCKS,
                || Some(free)
            ),
            Some([0, 1])
        );
    }

    #[test]
    fn contiguous_arena_retries_only_device_memory_allocation_oom() {
        use vk::MemoryPropertyFlags as Flags;

        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(200); 3])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default().property_flags(Flags::HOST_VISIBLE),
                vk::MemoryType::default()
                    .heap_index(1)
                    .property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(2)
                    .property_flags(Flags::DEVICE_LOCAL),
            ]);
        let requirements = vk::MemoryRequirements::default()
            .size(100)
            .memory_type_bits(0b1111);
        let mut free = [0; vk::MAX_MEMORY_HEAPS];
        free[1..3].fill(100);
        let allocate = "allocate buffer memory";
        let oom = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        for later_error in [
            None,
            Some((allocate, oom)),
            Some(("bind buffer memory", oom)),
            Some((allocate, vk::Result::ERROR_OUT_OF_HOST_MEMORY)),
            Some((allocate, vk::Result::ERROR_DEVICE_LOST)),
        ] {
            let mut attempted = Vec::new();
            let mut budgets = 0;
            let result = bind_compatible(
                &memory,
                requirements,
                MemoryClass::Device,
                false,
                || {
                    budgets += 1;
                    Some(free)
                },
                |index| {
                    attempted.push(index);
                    let failure = if index == 3 {
                        later_error
                    } else {
                        Some((allocate, oom))
                    };
                    match failure {
                        Some((operation, result)) => Err(Error::VulkanCall { operation, result }),
                        None => Ok(index),
                    }
                },
            );
            assert_eq!(budgets, 1);
            match later_error {
                None => assert_eq!(result.unwrap(), Some(3)),
                Some((operation, result_code)) => {
                    assert!(matches!(
                        result,
                        Err(Error::VulkanCall { operation: actual_operation, result: actual_result })
                            if actual_operation == operation && actual_result == result_code
                    ));
                    if operation == allocate && result_code == oom {
                        assert_eq!(attempted, [2, 3, 0]);
                        continue;
                    }
                }
            }
            assert_eq!(attempted, [2, 3]);
        }
    }

    #[test]
    fn host_mapping_tries_another_compatible_type_but_not_nonvisible_memory() {
        use vk::MemoryPropertyFlags as Flags;

        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(200)])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .property_flags(Flags::HOST_VISIBLE | Flags::HOST_COHERENT),
                vk::MemoryType::default().property_flags(Flags::HOST_VISIBLE | Flags::HOST_CACHED),
            ]);
        let requirements = vk::MemoryRequirements::default()
            .size(100)
            .memory_type_bits(0b111);
        for (operation, result, retry) in [
            (MAP_MEMORY, vk::Result::ERROR_MEMORY_MAP_FAILED, true),
            (
                "allocate buffer memory",
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                true,
            ),
            (MAP_MEMORY, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, false),
            (MAP_MEMORY, vk::Result::ERROR_DEVICE_LOST, false),
        ] {
            let mut attempted = Vec::new();
            let got = bind_compatible(
                &memory,
                requirements,
                MemoryClass::Host,
                false,
                || panic!("all types share one heap"),
                |index| {
                    attempted.push(index);
                    match index {
                        1 => Err(Error::VulkanCall { operation, result }),
                        2 => Ok(index),
                        _ => panic!("cannot map nonvisible memory"),
                    }
                },
            );
            if retry {
                assert_eq!(got.unwrap(), Some(2));
                assert_eq!(attempted, [1, 2]);
            } else {
                assert!(matches!(
                    got,
                    Err(Error::VulkanCall { operation: actual_operation, result: actual_result })
                        if actual_operation == operation && actual_result == result
                ));
                assert_eq!(attempted, [1]);
            }
        }
    }

    #[test]
    fn staged_placement_keeps_the_best_compatible_type_on_a_shared_heap() {
        use vk::MemoryPropertyFlags as Flags;

        let coherent = Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
        let local = coherent | Flags::DEVICE_LOCAL;
        let memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[vk::MemoryHeap::default().size(140)])
            .memory_types(&[
                vk::MemoryType::default().property_flags(coherent),
                vk::MemoryType::default().property_flags(local),
                vk::MemoryType::default().property_flags(local | Flags::HOST_CACHED),
            ]);
        let weights = vk::MemoryRequirements::default()
            .size(100)
            .memory_type_bits(0b110);
        let staging = vk::MemoryRequirements::default()
            .size(40)
            .memory_type_bits(0b111);
        let unnecessary = || panic!("all compatible memory types share one heap");
        assert_eq!(
            select_staged(
                &memory,
                [weights, staging],
                false,
                None,
                &NO_STAGING_BLOCKS,
                unnecessary
            ),
            Some([2, 0])
        );
        assert_eq!(
            select_staged(
                &memory,
                [weights, staging],
                true,
                Some(1),
                &NO_STAGING_BLOCKS,
                unnecessary,
            ),
            Some([1, 2])
        );
        let mut blocked = NO_STAGING_BLOCKS;
        blocked[2] = 1;
        assert_eq!(
            select_staged(
                &memory,
                [weights, staging],
                false,
                None,
                &blocked,
                unnecessary
            ),
            Some([2, 2])
        );
    }

    #[test]
    fn staged_placement_uses_a_different_heap_when_the_preferred_pair_does_not_fit() {
        use vk::MemoryPropertyFlags as Flags;

        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[
                vk::MemoryHeap::default().size(139),
                vk::MemoryHeap::default().size(100),
            ])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(1)
                    .property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default().property_flags(
                    Flags::DEVICE_LOCAL | Flags::HOST_VISIBLE | Flags::HOST_COHERENT,
                ),
            ]);
        let requirements = [
            vk::MemoryRequirements::default()
                .size(100)
                .memory_type_bits(0b011),
            vk::MemoryRequirements::default()
                .size(40)
                .memory_type_bits(0b100),
        ];

        assert_eq!(
            select_staged(
                &memory,
                requirements,
                false,
                None,
                &NO_STAGING_BLOCKS,
                || None
            ),
            Some([1, 2])
        );
        let mut restricted = requirements;
        restricted[0].memory_type_bits = 0b001;
        assert_eq!(
            select_staged(&memory, restricted, false, None, &NO_STAGING_BLOCKS, || {
                None
            }),
            None
        );

        // A smaller staging allocation can reuse the existing destination.
        restricted[1].size = 20;
        assert_eq!(
            select_staged(&memory, restricted, false, None, &NO_STAGING_BLOCKS, || {
                None
            }),
            Some([0, 2])
        );

        memory.memory_heaps[0].size = 140;
        assert_eq!(
            select_staged(
                &memory,
                requirements,
                false,
                None,
                &NO_STAGING_BLOCKS,
                || None
            ),
            Some([0, 2])
        );
        let mut free = [0; vk::MAX_MEMORY_HEAPS];
        free[..2].copy_from_slice(&[139, 100]);
        assert_eq!(
            select_staged(
                &memory,
                requirements,
                false,
                Some(0),
                &NO_STAGING_BLOCKS,
                || Some(free)
            ),
            Some([1, 2])
        );

        // Low advisory budgets never disqualify a nominally valid placement.
        free[1] = 99;
        assert_eq!(
            select_staged(
                &memory,
                requirements,
                false,
                Some(0),
                &NO_STAGING_BLOCKS,
                || Some(free)
            ),
            Some([0, 2])
        );
        assert_eq!(
            select_staged(
                &memory,
                requirements,
                false,
                Some(1),
                &NO_STAGING_BLOCKS,
                || Some(free)
            ),
            Some([1, 2]),
            "retain already allocated weights when neither pair fits the advisory budget"
        );
    }

    #[test]
    fn staging_preflight_matches_exhaustive_static_placement() {
        use vk::MemoryPropertyFlags as Flags;

        let mut memory = vk::PhysicalDeviceMemoryProperties::default()
            .memory_heaps(&[
                vk::MemoryHeap::default().size(139),
                vk::MemoryHeap::default().size(100),
                vk::MemoryHeap::default().size(40),
            ])
            .memory_types(&[
                vk::MemoryType::default().property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default()
                    .heap_index(1)
                    .property_flags(Flags::DEVICE_LOCAL),
                vk::MemoryType::default().property_flags(Flags::HOST_VISIBLE),
                vk::MemoryType::default()
                    .heap_index(2)
                    .property_flags(Flags::HOST_VISIBLE),
            ]);
        for shared_size in [99, 100, 139, 140] {
            memory.memory_heaps[0].size = shared_size;
            for weights in 0..16 {
                for staging in 0..16 {
                    let requirements = [
                        vk::MemoryRequirements::default()
                            .size(100)
                            .memory_type_bits(weights),
                        vk::MemoryRequirements::default()
                            .size(40)
                            .memory_type_bits(staging),
                    ];
                    assert_eq!(
                        staging_fits(&memory, requirements),
                        select_staged(
                            &memory,
                            requirements,
                            false,
                            None,
                            &NO_STAGING_BLOCKS,
                            || None
                        )
                        .is_some(),
                        "shared heap: {shared_size}, types: {weights:#06b}/{staging:#06b}",
                    );
                }
            }
        }
    }
}
