use std::cmp::Reverse;
use std::ffi::CStr;
#[cfg(feature = "lab")]
use std::ffi::c_void;
use std::mem::MaybeUninit;
#[cfg(feature = "lab")]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use super::weights;
use crate::model::{filled, reserved};
use crate::{Error, VulkanDevice, VulkanDeviceClass, VulkanDeviceId};

const BASELINE_INVOCATIONS: u32 = 128;
const BASELINE_PUSH_BYTES: u32 = 128;
const BASELINE_SHARED_BYTES: u32 = 16 * 1024;

const ALLOCATE_MEMORY: &str = "allocate buffer memory";

pub(super) fn is_allocation_oom(error: &Error) -> bool {
    matches!(
        error,
        Error::VulkanCall {
            operation: ALLOCATE_MEMORY,
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        }
    )
}

pub(crate) struct Device {
    pub(super) raw: ash::Device,
    pub(super) queue: vk::Queue,
    pub(super) family: u32,
    // Vulkan queues require external synchronization. Acquire this only for queue calls.
    pub(super) queue_lock: Mutex<()>,
    pub(super) memory: vk::PhysicalDeviceMemoryProperties,
    pub(super) limits: vk::PhysicalDeviceLimits,
    #[cfg(feature = "lab")]
    pub(super) timestamp_valid_bits: u32,
    pub(super) max_allocation_size: vk::DeviceSize,
    pub(super) max_buffer_size: vk::DeviceSize,
    pub(super) info: VulkanDevice,
    #[cfg(feature = "lab")]
    pub(super) subgroup_projection: bool,
    #[cfg(feature = "lab")]
    pub(super) subgroup_head: bool,
    pub(super) qualified_packed_dot: bool,
    pub(super) packed_dot: bool,
    lost: AtomicBool,
    allocations: AtomicU32,
    has_memory_budget: bool,
    physical: vk::PhysicalDevice,
    instance: InstanceOwner,
}

impl Device {
    pub(crate) fn discover() -> Result<Vec<VulkanDevice>, Error> {
        let Some(instance) = InstanceOwner::new(
            #[cfg(feature = "lab")]
            false,
        )?
        else {
            return Ok(Vec::new());
        };
        let mut devices = Vec::new();
        for candidate in instance.candidates(Probe::List)? {
            let device = candidate?.info;
            devices
                .try_reserve(1)
                .map_err(|source| Error::HostBufferAllocation {
                    buffer: "compatible Vulkan devices",
                    elements: devices.len() + 1,
                    source,
                })?;
            devices.push(device);
        }
        devices.sort_unstable_by_key(device_order);
        Ok(devices)
    }

    pub(crate) fn new(
        uuid: Option<VulkanDeviceId>,
        #[cfg(feature = "lab")] validation: bool,
    ) -> Result<Arc<Self>, Error> {
        let instance = InstanceOwner::new(
            #[cfg(feature = "lab")]
            validation,
        )?
        .ok_or(Error::VulkanDriverUnavailable)?;
        let mut candidate: Option<Candidate> = None;
        for next in instance.candidates(Probe::Select(uuid))? {
            let next = next?;
            if candidate
                .as_ref()
                .is_none_or(|best| device_order(&next.info) < device_order(&best.info))
            {
                candidate = Some(next);
            }
        }
        instance.check_validation()?;
        let candidate = candidate.ok_or(match uuid {
            Some(uuid) => Error::VulkanDeviceUnavailable(uuid),
            None => Error::NoCompatibleVulkanDevice,
        })?;
        // An advisory budget cannot distinguish placements on a single heap.
        let has_memory_budget = if candidate.memory.memory_heap_count > 1 {
            let query = instance.raw.fp_v1_0().enumerate_device_extension_properties;
            // SAFETY: The physical device belongs to the live instance.
            let extensions = unsafe {
                enumerate_properties(
                    "enumerate device extensions",
                    "Vulkan device extensions",
                    |count, data| query(candidate.physical, std::ptr::null(), count, data),
                )
            }?;
            has_extension(&extensions, ash::ext::memory_budget::NAME)
        } else {
            false
        };
        let budget_extension = [ash::ext::memory_budget::NAME.as_ptr()];
        let extensions = if has_memory_budget {
            &budget_extension[..]
        } else {
            &[]
        };
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(candidate.family)
            .queue_priorities(&[1.0])];
        let packed_dot = candidate.packed_dot;
        let mut addresses =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        let mut sync = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let mut maintenance = vk::PhysicalDeviceMaintenance4Features::default().maintenance4(true);
        let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        #[cfg(feature = "lab")]
        let mut subgroup =
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default().compute_full_subgroups(true);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(extensions)
            .push_next(&mut addresses)
            .push_next(&mut sync)
            .push_next(&mut maintenance);
        if packed_dot {
            info = info.push_next(&mut dot);
        }
        #[cfg(feature = "lab")]
        if candidate.subgroup_head {
            info = info.push_next(&mut subgroup);
        }
        let raw = unsafe { instance.raw.create_device(candidate.physical, &info, None) }
            .map_err(|err| failure("create logical device", err))?;
        let queue = unsafe { raw.get_device_queue(candidate.family, 0) };
        let device = Self {
            raw,
            queue,
            family: candidate.family,
            queue_lock: Mutex::new(()),
            memory: candidate.memory,
            limits: candidate.limits,
            #[cfg(feature = "lab")]
            timestamp_valid_bits: candidate.timestamp_valid_bits,
            max_allocation_size: candidate.max_allocation_size,
            max_buffer_size: candidate.max_buffer_size,
            info: candidate.info,
            #[cfg(feature = "lab")]
            subgroup_projection: candidate.subgroup_projection,
            #[cfg(feature = "lab")]
            subgroup_head: candidate.subgroup_head,
            qualified_packed_dot: candidate.qualified_packed_dot,
            packed_dot,
            lost: AtomicBool::new(false),
            allocations: AtomicU32::new(0),
            has_memory_budget,
            physical: candidate.physical,
            instance,
        };
        device.check_health()?;
        Ok(Arc::new(device))
    }

    pub(super) fn is_integrated(&self) -> bool {
        self.info.class == VulkanDeviceClass::Integrated
    }

    #[cfg(feature = "lab")]
    pub(super) fn details(&self) -> crate::lab::VulkanDetails<'_> {
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // This is the live physical device and instance already selected by the model.
        unsafe {
            self.instance
                .raw
                .get_physical_device_properties2(self.physical, &mut properties)
        };
        let properties = properties.properties;
        let api = properties.api_version;
        crate::lab::VulkanDetails {
            device: &self.info,
            api_version: [
                vk::api_version_major(api),
                vk::api_version_minor(api),
                vk::api_version_patch(api),
            ],
            driver_version: properties.driver_version,
            driver_name: driver
                .driver_name_as_c_str()
                .ok()
                .map(|s| s.to_string_lossy().into_owned()),
            driver_info: driver
                .driver_info_as_c_str()
                .ok()
                .map(|s| s.to_string_lossy().into_owned()),
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            device_type: properties.device_type,
            timestamp_period_ns: self.limits.timestamp_period,
            queue_family: self.family,
            timestamp_valid_bits: self.timestamp_valid_bits,
        }
    }

    // Report validation errors only at boundaries where a successful Vulkan call's
    // effects are already owned (and any submitted work has been waited for).
    pub(super) fn check_health(&self) -> Result<(), Error> {
        self.instance.check_validation()?;
        if self.lost.load(Ordering::Relaxed) {
            return Err(failure(
                "device unavailable after device loss",
                vk::Result::ERROR_DEVICE_LOST,
            ));
        }
        Ok(())
    }

    pub(super) fn check<T>(
        &self,
        result: Result<T, vk::Result>,
        operation: &'static str,
    ) -> Result<T, Error> {
        result.map_err(|err| {
            if err == vk::Result::ERROR_DEVICE_LOST {
                self.lost.store(true, Ordering::Relaxed);
            }
            failure(operation, err)
        })
    }

    /// The `info` chain must describe a valid allocation on this device.
    pub(super) unsafe fn allocate_memory(
        &self,
        info: &vk::MemoryAllocateInfo<'_>,
    ) -> Result<vk::DeviceMemory, Error> {
        let limit = self.limits.max_memory_allocation_count;
        self.allocations
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |count| {
                (count < limit).then(|| count + 1)
            })
            .map_err(|_| Error::VulkanAllocationCount { maximum: limit })?;
        let result = unsafe { self.raw.allocate_memory(info, None) };
        if result.is_err() {
            self.allocations.fetch_sub(1, Ordering::Release);
        }
        self.check(result, ALLOCATE_MEMORY)
    }

    /// `memory` must be an allocation from `allocate_memory`, no longer in use.
    pub(super) unsafe fn free_memory(&self, memory: vk::DeviceMemory) {
        unsafe { self.raw.free_memory(memory, None) };
        self.allocations.fetch_sub(1, Ordering::Release);
    }

    pub(super) fn memory_headroom(&self) -> Option<[vk::DeviceSize; vk::MAX_MEMORY_HEAPS]> {
        if !self.has_memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            self.instance
                .raw
                .get_physical_device_memory_properties2(self.physical, &mut properties)
        };
        Some(std::array::from_fn(|index| {
            budget.heap_budget[index].saturating_sub(budget.heap_usage[index])
        }))
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // Queue submissions retain their owning resources until completion. There is
        // therefore no in-flight work to wait for at the last Device reference.
        unsafe { self.raw.destroy_device(None) };
    }
}

#[derive(Clone, Copy)]
enum Probe {
    List,
    Select(Option<VulkanDeviceId>),
}

struct Candidate {
    info: VulkanDevice,
    physical: vk::PhysicalDevice,
    family: u32,
    #[cfg(feature = "lab")]
    timestamp_valid_bits: u32,
    #[cfg(feature = "lab")]
    subgroup_projection: bool,
    #[cfg(feature = "lab")]
    subgroup_head: bool,
    qualified_packed_dot: bool,
    packed_dot: bool,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    max_allocation_size: vk::DeviceSize,
    max_buffer_size: vk::DeviceSize,
}

fn device_order(device: &VulkanDevice) -> (VulkanDeviceClass, Reverse<u64>, VulkanDeviceId) {
    (
        device.class,
        Reverse(device.device_local_bytes),
        device.uuid,
    )
}

struct InstanceOwner {
    raw: ash::Instance,
    // ash's function tables do not by themselves keep the Vulkan loader open.
    _entry: ash::Entry,
    #[cfg(feature = "lab")]
    validation: Option<Validation>,
}

impl InstanceOwner {
    fn new(#[cfg(feature = "lab")] validation: bool) -> Result<Option<Self>, Error> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|source| Error::VulkanLoader(Box::new(source)))?;
        if unsafe { entry.try_enumerate_instance_version() }
            .map_err(|err| failure("query loader version", err))?
            .is_none_or(|version| !supported_api_version(version))
        {
            return Ok(None);
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"BotPsy")
            .api_version(vk::API_VERSION_1_3);
        #[cfg(feature = "lab")]
        if validation {
            return Self::validated(entry, &app);
        }
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let Some(raw) = create_instance(&entry, &info)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            raw,
            _entry: entry,
            #[cfg(feature = "lab")]
            validation: None,
        }))
    }

    fn candidates(
        &self,
        purpose: Probe,
    ) -> Result<impl Iterator<Item = Result<Candidate, Error>> + '_, Error> {
        let query = self.raw.fp_v1_0().enumerate_physical_devices;
        // SAFETY: The instance stays live, and Vulkan initializes the
        // reported prefix on success.
        let physical = unsafe {
            enumerate_physical_devices(move |written, devices| {
                query(self.raw.handle(), written, devices)
            })
        }?;
        Ok(physical.filter_map(move |device| self.probe(device, purpose).transpose()))
    }

    fn probe(
        &self,
        physical: vk::PhysicalDevice,
        purpose: Probe,
    ) -> Result<Option<Candidate>, Error> {
        let properties = unsafe { self.raw.get_physical_device_properties(physical) };
        let limits = properties.limits;
        if !supported_api_version(properties.api_version)
            || properties.device_type == vk::PhysicalDeviceType::CPU
            || limits.max_compute_work_group_invocations < BASELINE_INVOCATIONS
            || limits.max_compute_work_group_size[0] < BASELINE_INVOCATIONS
            || limits.max_push_constants_size < BASELINE_PUSH_BYTES
            || limits.max_compute_shared_memory_size < BASELINE_SHARED_BYTES
        {
            return Ok(None);
        }
        // Optional execution features do not affect the public device list.
        let select = matches!(purpose, Probe::Select(_));
        let lab_execution = select && cfg!(feature = "lab");
        // Only lab builds can use packed dots outside the qualified Mesa target.
        let packed_target = select
            && cfg!(target_arch = "x86_64")
            && properties.vendor_id == 0x8086
            && properties.device_id == 0xa7a0
            && properties.driver_version == vk::make_api_version(0, 26, 3, 1);
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut maintenance4 = vk::PhysicalDeviceMaintenance4Properties::default();
        #[cfg(feature = "lab")]
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut integer_dot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut id)
            .push_next(&mut driver)
            .push_next(&mut maintenance3)
            .push_next(&mut maintenance4);
        if packed_target || lab_execution {
            properties2 = properties2.push_next(&mut integer_dot);
        }
        #[cfg(feature = "lab")]
        if lab_execution {
            properties2 = properties2.push_next(&mut subgroup);
        }
        unsafe {
            self.raw
                .get_physical_device_properties2(physical, &mut properties2)
        };
        let uuid = VulkanDeviceId::from(id.device_uuid);
        if let Probe::Select(Some(wanted)) = purpose
            && wanted != uuid
        {
            return Ok(None);
        }
        if matches!(
            driver.driver_id,
            vk::DriverId::MESA_LLVMPIPE | vk::DriverId::GOOGLE_SWIFTSHADER
        ) {
            return Ok(None);
        }
        let qualified_driver =
            packed_target && driver.driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA;
        let accelerated_dot = (qualified_driver || lab_execution)
            && integer_dot.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated
                == vk::TRUE;
        let mut addresses = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let mut sync = vk::PhysicalDeviceSynchronization2Features::default();
        let mut maintenance = vk::PhysicalDeviceMaintenance4Features::default();
        let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        #[cfg(feature = "lab")]
        let mut subgroup_control = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut addresses)
            .push_next(&mut sync)
            .push_next(&mut maintenance);
        if accelerated_dot {
            features = features.push_next(&mut dot);
        }
        #[cfg(feature = "lab")]
        if lab_execution {
            features = features.push_next(&mut subgroup_control);
        }
        unsafe {
            self.raw
                .get_physical_device_features2(physical, &mut features)
        };
        if addresses.buffer_device_address != vk::TRUE
            || sync.synchronization2 != vk::TRUE
            || maintenance.maintenance4 != vk::TRUE
        {
            return Ok(None);
        }
        let Some(ComputeQueue {
            family,
            timestamp_valid_bits: _timestamp_valid_bits,
            ..
        }) = query_compute_queue(&self.raw, physical)?
        else {
            return Ok(None);
        };
        let memory = unsafe { self.raw.get_physical_device_memory_properties(physical) };
        let class = match properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => VulkanDeviceClass::Discrete,
            vk::PhysicalDeviceType::INTEGRATED_GPU => VulkanDeviceClass::Integrated,
            _ => VulkanDeviceClass::Other,
        };
        if !weights::supports_storage(
            &memory,
            maintenance4.max_buffer_size,
            maintenance3.max_memory_allocation_size,
            class == VulkanDeviceClass::Integrated,
        ) {
            return Ok(None);
        }
        let device_local_bytes = memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .fold(0u64, |total, heap| total.saturating_add(heap.size));
        let packed_dot = accelerated_dot && dot.shader_integer_dot_product == vk::TRUE;
        let Ok(name) = properties.device_name_as_c_str() else {
            return Ok(None);
        };
        Ok(Some(Candidate {
            info: VulkanDevice {
                uuid,
                name: name.to_string_lossy().into_owned(),
                class,
                device_local_bytes,
            },
            physical,
            family,
            #[cfg(feature = "lab")]
            timestamp_valid_bits: _timestamp_valid_bits,
            #[cfg(feature = "lab")]
            subgroup_projection: supports_subgroup(&subgroup, vk::SubgroupFeatureFlags::ARITHMETIC),
            #[cfg(feature = "lab")]
            subgroup_head: supports_subgroup(&subgroup, vk::SubgroupFeatureFlags::SHUFFLE)
                && subgroup_control.compute_full_subgroups == vk::TRUE
                && matches!(subgroup.subgroup_size, 16 | 32 | 64 | 128),
            qualified_packed_dot: packed_dot && qualified_driver,
            packed_dot,
            memory,
            limits,
            max_allocation_size: maintenance3.max_memory_allocation_size,
            max_buffer_size: maintenance4.max_buffer_size,
        }))
    }

    fn check_validation(&self) -> Result<(), Error> {
        #[cfg(feature = "lab")]
        if let Some(validation) = &self.validation {
            return validation.check();
        }
        Ok(())
    }

    #[cfg(feature = "lab")]
    fn validated(entry: ash::Entry, app: &vk::ApplicationInfo<'_>) -> Result<Option<Self>, Error> {
        let layer = c"VK_LAYER_KHRONOS_validation";
        let has_validation_layer = {
            let query = entry.fp_v1_0().enumerate_instance_layer_properties;
            // SAFETY: The loader stays live for both enumeration calls.
            let layers = unsafe {
                enumerate_properties(
                    "enumerate instance layers",
                    "Vulkan instance layers",
                    |count, data| query(count, data),
                )
            }?;
            layers
                .iter()
                .any(|p| p.layer_name_as_c_str().is_ok_and(|name| name == layer))
        };
        if !has_validation_layer {
            return Err(Error::BackendUnavailable(
                "Vulkan validation layer is not installed".into(),
            ));
        }
        let query = entry.fp_v1_0().enumerate_instance_extension_properties;
        // SAFETY: The loader and requested layer name stay live throughout.
        let extensions = unsafe {
            enumerate_properties(
                "enumerate loader extensions",
                "Vulkan loader extensions",
                |count, data| query(std::ptr::null(), count, data),
            )
        }?;
        let layer_extensions = unsafe {
            enumerate_properties(
                "enumerate validation layer extensions",
                "Vulkan validation layer extensions",
                |count, data| query(layer.as_ptr(), count, data),
            )
        }?;
        let required = [ash::ext::debug_utils::NAME, ash::ext::layer_settings::NAME];
        for name in required {
            if !has_extension(&extensions, name) && !has_extension(&layer_extensions, name) {
                return Err(Error::BackendUnavailable(
                    format!(
                        "required Vulkan validation extension {} is unavailable",
                        name.to_string_lossy()
                    )
                    .into(),
                ));
            }
        }
        let validation = Validation {
            log: Arc::default(),
            messenger: None,
        };
        let layers = [layer.as_ptr()];
        let extensions = required.map(CStr::as_ptr);
        let sync_validation = vk::TRUE;
        let settings = [vk::LayerSettingEXT {
            value_count: 1,
            p_values: std::ptr::from_ref(&sync_validation).cast(),
            ..vk::LayerSettingEXT::default()
                .layer_name(layer)
                .setting_name(c"validate_sync")
                .ty(vk::LayerSettingTypeEXT::BOOL32)
        }];
        let mut settings = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
        let mut callback = validation.callback_info();
        let info = vk::InstanceCreateInfo::default()
            .application_info(app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions)
            .push_next(&mut settings)
            .push_next(&mut callback);
        let Some(raw) = create_instance(&entry, &info)? else {
            return Ok(None);
        };
        let mut instance = Self {
            raw,
            _entry: entry,
            validation: None,
        };
        // Destroying the instance can call back even if messenger creation fails.
        let validation = instance.validation.insert(validation);
        let debug = ash::ext::debug_utils::Instance::new(&instance._entry, &instance.raw);
        // Construct a fresh create info; push_next populated the earlier one's pNext.
        let messenger =
            unsafe { debug.create_debug_utils_messenger(&validation.callback_info(), None) }
                .map_err(|err| failure("create debug messenger", err))?;
        validation.messenger = Some((debug, messenger));
        instance.check_validation()?;
        Ok(Some(instance))
    }
}

impl Drop for InstanceOwner {
    fn drop(&mut self) {
        #[cfg(feature = "lab")]
        if let Some((debug, messenger)) = self
            .validation
            .as_ref()
            .and_then(|state| state.messenger.as_ref())
        {
            unsafe { debug.destroy_debug_utils_messenger(*messenger, None) };
        }
        unsafe { self.raw.destroy_instance(None) };
    }
}

fn create_instance(
    entry: &ash::Entry,
    info: &vk::InstanceCreateInfo<'_>,
) -> Result<Option<ash::Instance>, Error> {
    match unsafe { entry.create_instance(info, None) } {
        Ok(instance) => Ok(Some(instance)),
        Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) => Ok(None),
        Err(err) => Err(failure("create instance", err)),
    }
}

/// The callback follows vkEnumeratePhysicalDevices' count and output contract.
///
/// # Safety
/// With a non-null pointer, the callback must not write past the supplied
/// capacity. On success with an in-bounds count, it must initialize the
/// reported prefix.
unsafe fn enumerate_physical_devices(
    mut query: impl FnMut(&mut u32, *mut vk::PhysicalDevice) -> vk::Result,
) -> Result<impl Iterator<Item = vk::PhysicalDevice>, Error> {
    const OPERATION: &str = "enumerate physical devices";
    let mut inline = [MaybeUninit::<vk::PhysicalDevice>::uninit(); 8];
    let mut written = inline.len() as u32;
    let mut heap = Vec::<vk::PhysicalDevice>::new();
    let inline_count = match query(&mut written, inline.as_mut_ptr().cast()) {
        vk::Result::SUCCESS => checked_enumeration_count(written, inline.len(), OPERATION)?,
        vk::Result::INCOMPLETE => {
            checked_enumeration_count(written, inline.len(), OPERATION)?;
            // SAFETY: The caller guarantees the same contract for the heap query.
            heap = unsafe { enumerate_properties(OPERATION, "Vulkan physical devices", query) }?;
            0
        }
        err => return Err(failure(OPERATION, err)),
    };
    Ok(inline
        .into_iter()
        .take(inline_count)
        // SAFETY: VK_SUCCESS initialized this prefix.
        .map(|handle| unsafe { handle.assume_init() })
        .chain(heap))
}

fn checked_enumeration_count(
    written: u32,
    capacity: usize,
    operation: &'static str,
) -> Result<usize, Error> {
    let count = written as usize;
    if count > capacity {
        return Err(Error::BackendFailure(
            format!("{operation}: Vulkan returned an invalid count").into(),
        ));
    }
    Ok(count)
}

/// Enumerate Vulkan outputs without an infallible allocation.
///
/// # Safety
/// A null output pointer queries the count only. Otherwise the callback must
/// not write past the input count and must initialize the reported prefix on
/// success.
unsafe fn enumerate_properties<T: Copy>(
    operation: &'static str,
    buffer: &'static str,
    mut query: impl FnMut(&mut u32, *mut T) -> vk::Result,
) -> Result<Vec<T>, Error> {
    let mut previous_capacity = 0u32;
    loop {
        let mut count = 0;
        query(&mut count, std::ptr::null_mut())
            .result()
            .map_err(|err| failure(operation, err))?;
        if count == 0 {
            return Ok(Vec::new());
        }
        // INCOMPLETE proved the last capacity insufficient. A fresh count
        // may still underestimate the next data query. Grow by at least
        // half, even when the reported count is inching upward.
        let minimum = previous_capacity.saturating_add((previous_capacity / 2).max(1));
        let capacity = count.max(minimum);
        let mut items = reserved::<T>(buffer, capacity as usize)?;
        count = capacity;
        match query(&mut count, items.as_mut_ptr()) {
            vk::Result::SUCCESS => {
                let count = checked_enumeration_count(count, capacity as usize, operation)?;
                // SAFETY: Vulkan initialized exactly the reported prefix.
                unsafe { items.set_len(count) };
                return Ok(items);
            }
            vk::Result::INCOMPLETE => {
                checked_enumeration_count(count, capacity as usize, operation)?;
                if capacity == u32::MAX {
                    return Err(failure(operation, vk::Result::INCOMPLETE));
                }
                previous_capacity = capacity;
            }
            err => return Err(failure(operation, err)),
        }
    }
}

fn has_extension(extensions: &[vk::ExtensionProperties], name: &CStr) -> bool {
    extensions.iter().any(|p| {
        p.extension_name_as_c_str()
            .is_ok_and(|extension| extension == name)
    })
}

struct ComputeQueue {
    family: u32,
    timestamp_valid_bits: u32,
    dedicated: bool,
}

fn query_compute_queue(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Result<Option<ComputeQueue>, Error> {
    // Only core queue properties are needed; no per-entry pNext chains.
    let query = instance
        .fp_v1_0()
        .get_physical_device_queue_family_properties;
    probe_compute_queue(|families| {
        let (mut written, data) = families.map_or((0, std::ptr::null_mut()), |families| {
            (families.len() as u32, families.as_mut_ptr())
        });
        // SAFETY: The device belongs to the instance. The output is either
        // null for the count query or has space for `written` entries.
        unsafe { query(physical, &mut written, data) };
        written as usize
    })
}

fn probe_compute_queue(
    mut enumerate: impl FnMut(Option<&mut [vk::QueueFamilyProperties]>) -> usize,
) -> Result<Option<ComputeQueue>, Error> {
    let mut inline = [vk::QueueFamilyProperties::default(); 8];
    let invalid_count =
        || Error::BackendFailure("Vulkan returned an invalid queue family count".into());
    let written = enumerate(Some(&mut inline));
    let best = select_compute_queue(inline.get(..written).ok_or_else(invalid_count)?);
    // Vulkan returns a prefix of the queue families. Later entries cannot
    // outrank its first dedicated compute family.
    if best.as_ref().is_some_and(|queue| queue.dedicated) {
        return Ok(best);
    }
    let count = enumerate(None);
    if count <= written {
        return Ok(best);
    }
    let mut heap;
    let families = if count <= inline.len() {
        &mut inline[..count]
    } else {
        heap = filled(
            "Vulkan queue families",
            count,
            vk::QueueFamilyProperties::default(),
        )?;
        &mut heap
    };
    // Only the prefix actually written is meaningful.
    let written = enumerate(Some(families));
    Ok(select_compute_queue(
        families.get(..written).ok_or_else(invalid_count)?,
    ))
}

fn select_compute_queue(families: &[vk::QueueFamilyProperties]) -> Option<ComputeQueue> {
    let mut shared = None;
    for (index, queue) in families.iter().enumerate() {
        if queue.queue_count == 0 || !queue.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            continue;
        }
        let candidate = ComputeQueue {
            family: index as u32,
            timestamp_valid_bits: queue.timestamp_valid_bits,
            dedicated: !queue.queue_flags.contains(vk::QueueFlags::GRAPHICS),
        };
        if candidate.dedicated {
            return Some(candidate);
        }
        shared.get_or_insert(candidate);
    }
    shared
}

fn supported_api_version(version: u32) -> bool {
    vk::api_version_variant(version) == 0 && version >= vk::API_VERSION_1_3
}

fn failure(operation: &'static str, result: vk::Result) -> Error {
    Error::VulkanCall { operation, result }
}

#[cfg(feature = "lab")]
struct Validation {
    // The address given to Vulkan must remain stable through vkDestroyInstance.
    log: Arc<OnceLock<Arc<str>>>,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

#[cfg(feature = "lab")]
impl Validation {
    fn check(&self) -> Result<(), Error> {
        match self.log.get() {
            Some(message) => Err(Error::VulkanValidation(Arc::clone(message))),
            None => Ok(()),
        }
    }

    fn callback_info(&self) -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
        vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(log_validation_error))
            .user_data(Arc::as_ptr(&self.log).cast_mut().cast())
    }
}

#[cfg(feature = "lab")]
unsafe extern "system" fn log_validation_error(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    // Vulkan calls with a live user pointer and callback data valid for this call.
    let log = unsafe { &*user.cast::<OnceLock<Arc<str>>>() };
    log.get_or_init(|| {
        let message = unsafe { (*data).p_message };
        if message.is_null() {
            return Arc::from("error with no callback message");
        }
        let message = unsafe { CStr::from_ptr(message) }.to_string_lossy();
        Arc::from(message.as_ref())
    });
    vk::FALSE
}

#[cfg(feature = "lab")]
fn supports_subgroup(
    subgroup: &vk::PhysicalDeviceSubgroupProperties<'_>,
    operations: vk::SubgroupFeatureFlags,
) -> bool {
    subgroup
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC | operations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_fallback_only_accepts_device_oom_from_allocate() {
        let oom = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        assert!(is_allocation_oom(&failure(ALLOCATE_MEMORY, oom)));
        for operation in ["create buffer", "bind buffer memory", "map buffer memory"] {
            assert!(!is_allocation_oom(&failure(operation, oom)));
        }
        for result in [
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            vk::Result::ERROR_DEVICE_LOST,
        ] {
            assert!(!is_allocation_oom(&failure(ALLOCATE_MEMORY, result)));
        }
        assert!(!is_allocation_oom(&Error::VulkanAllocationCount {
            maximum: 1
        }));
    }

    #[cfg(feature = "lab")]
    #[test]
    fn validation_error_keeps_the_first_callback_message_after_it_expires() {
        let validation = Validation {
            log: Arc::default(),
            messenger: None,
        };
        let info = validation.callback_info();
        assert!(validation.check().is_ok());

        let report = |message: &CStr| {
            let data = vk::DebugUtilsMessengerCallbackDataEXT::default().message(message);
            unsafe {
                log_validation_error(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                    vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
                    &data,
                    info.p_user_data,
                );
            }
        };
        report(&std::ffi::CString::new(b"first \xff").unwrap());
        report(c"second");

        let Err(Error::VulkanValidation(message)) = validation.check() else {
            panic!("expected a Vulkan validation error");
        };
        drop(validation);
        assert_eq!(&*message, "first \u{fffd}");
    }

    #[test]
    fn device_listing_prefers_class_then_capacity_then_uuid() {
        use VulkanDeviceClass::{Discrete, Integrated, Other};

        let device = |class, device_local_bytes, last_byte| {
            let mut uuid = [0; 16];
            uuid[15] = last_byte;
            VulkanDevice {
                uuid: uuid.into(),
                name: String::new(),
                class,
                device_local_bytes,
            }
        };
        let mut devices = [
            device(Other, 32, 0),
            device(Discrete, 2, 1),
            device(Discrete, 4, 4),
            device(Integrated, 16, 2),
            device(Discrete, 4, 3),
        ];
        devices.sort_unstable_by_key(device_order);
        assert_eq!(
            devices.map(|device| device.uuid.as_bytes()[15]),
            [3, 4, 1, 2, 0]
        );
    }

    #[test]
    fn device_enumeration_retries_incomplete_and_keeps_only_reported_handles() {
        use vk::Handle;

        let expected = [
            vk::PhysicalDevice::from_raw(10),
            vk::PhysicalDevice::from_raw(20),
        ];
        let mut calls = 0;
        // SAFETY: The successful data query writes exactly two handles to a
        // buffer with at least two slots. Incomplete queries write nothing.
        let found = unsafe {
            enumerate_physical_devices(|count, devices| {
                calls += 1;
                match calls {
                    1 | 3 => {
                        assert!(!devices.is_null());
                        *count = 0;
                        vk::Result::INCOMPLETE
                    }
                    2 | 4 => {
                        assert!(devices.is_null());
                        *count = if calls == 2 { 10 } else { 13 };
                        vk::Result::SUCCESS
                    }
                    5 => {
                        assert_eq!(*count, 15);
                        for (index, &device) in expected.iter().enumerate() {
                            devices.add(index).write(device);
                        }
                        *count = expected.len() as u32;
                        vk::Result::SUCCESS
                    }
                    _ => panic!("unexpected extra enumeration call"),
                }
            })
        }
        .unwrap();
        assert_eq!(found.collect::<Vec<_>>(), expected);
        assert_eq!(calls, 5);
    }

    #[test]
    fn device_enumeration_grows_when_count_queries_keep_undercounting() {
        use vk::Handle;

        let expected: [_; 13] =
            std::array::from_fn(|i| vk::PhysicalDevice::from_raw((i + 1) as u64));
        for second_count in [9, 10, 11] {
            let mut count_queries = 0;
            // SAFETY: Each data query initializes only the in-bounds prefix.
            let found = unsafe {
                enumerate_physical_devices(|count, devices| {
                    if devices.is_null() {
                        count_queries += 1;
                        *count = match count_queries {
                            1 => 10,
                            2 => second_count,
                            _ => panic!("data query did not gain enough capacity"),
                        };
                        return vk::Result::SUCCESS;
                    }
                    let written = (*count as usize).min(expected.len());
                    for (i, &device) in expected[..written].iter().enumerate() {
                        devices.add(i).write(device);
                    }
                    *count = written as u32;
                    if written == expected.len() {
                        vk::Result::SUCCESS
                    } else {
                        vk::Result::INCOMPLETE
                    }
                })
            }
            .unwrap();
            assert_eq!(found.collect::<Vec<_>>(), expected);
            assert_eq!(count_queries, 2);
        }
    }

    #[test]
    fn device_enumeration_rejects_an_oversized_heap_result() {
        // SAFETY: The callback never writes past the output. Its deliberately
        // invalid count must be rejected before any handle is read.
        let result = unsafe {
            enumerate_physical_devices(|count, devices| {
                if devices.is_null() {
                    *count = 9;
                    vk::Result::SUCCESS
                } else if *count == 8 {
                    *count = 0;
                    vk::Result::INCOMPLETE
                } else {
                    *count += 1;
                    vk::Result::SUCCESS
                }
            })
        };
        assert!(matches!(
            result,
            Err(Error::BackendFailure(message)) if message == "enumerate physical devices: Vulkan returned an invalid count"
        ));
    }

    #[test]
    fn property_enumeration_preserves_errors_without_another_count_query() {
        for fail_in_count_query in [true, false] {
            let mut calls = 0;
            // SAFETY: The callback never writes to the output.
            let result = unsafe {
                enumerate_properties(
                    "enumerate device extensions",
                    "Vulkan device extensions",
                    |count, data: *mut vk::ExtensionProperties| {
                        calls += 1;
                        if data.is_null() && !fail_in_count_query {
                            *count = 2;
                            vk::Result::SUCCESS
                        } else {
                            vk::Result::ERROR_OUT_OF_HOST_MEMORY
                        }
                    },
                )
            };
            assert!(matches!(
                result,
                Err(Error::VulkanCall {
                    operation: "enumerate device extensions",
                    result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                })
            ));
            assert_eq!(calls, if fail_in_count_query { 1 } else { 2 });
        }
    }

    #[test]
    fn queue_selection_prefers_compute_without_graphics_and_preserves_index_order() {
        use vk::QueueFlags as Flags;

        let family = |flags, count, timestamp| {
            vk::QueueFamilyProperties::default()
                .queue_flags(flags)
                .queue_count(count)
                .timestamp_valid_bits(timestamp)
        };
        let families = [
            family(Flags::GRAPHICS, 1, 0),
            family(Flags::COMPUTE, 0, 0),
            family(Flags::GRAPHICS | Flags::COMPUTE, 2, 36),
            family(Flags::GRAPHICS | Flags::COMPUTE, 1, 48),
            family(Flags::COMPUTE | Flags::TRANSFER, 1, 56),
            family(Flags::COMPUTE, 1, 64),
        ];
        let select = |families: &[_]| {
            select_compute_queue(families)
                .map(|queue| (queue.family, queue.timestamp_valid_bits, queue.dedicated))
        };
        assert_eq!(select(&families[..2]), None);
        assert_eq!(select(&families[..4]), Some((2, 36, false)));
        assert_eq!(select(&families[..5]), Some((4, 56, true)));
        assert_eq!(select(&families), Some((4, 56, true)));
    }

    #[test]
    fn queue_probe_finds_a_dedicated_family_after_a_short_inline_result() {
        let queue = probe_compute_queue(|families| {
            let Some(families) = families else {
                return 12;
            };
            families[0] = vk::QueueFamilyProperties::default()
                .queue_count(1)
                .queue_flags(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS);
            if let Some(dedicated) = families.get_mut(8) {
                *dedicated = vk::QueueFamilyProperties::default()
                    .queue_count(1)
                    .queue_flags(vk::QueueFlags::COMPUTE)
                    .timestamp_valid_bits(36);
                9
            } else {
                1
            }
        })
        .unwrap()
        .unwrap();
        assert_eq!(queue.family, 8);
        assert_eq!(queue.timestamp_valid_bits, 36);
        assert!(queue.dedicated);
    }

    #[test]
    fn queue_probe_uses_one_query_for_an_inline_dedicated_family() {
        let mut calls = 0;
        let queue = probe_compute_queue(|families| {
            calls += 1;
            let families = families.expect("dedicated family needs no count query");
            families[0] = vk::QueueFamilyProperties::default()
                .queue_flags(vk::QueueFlags::COMPUTE)
                .queue_count(1)
                .timestamp_valid_bits(36);
            1
        })
        .unwrap()
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(queue.family, 0);
        assert_eq!(queue.timestamp_valid_bits, 36);
        assert!(queue.dedicated);
    }

    #[test]
    fn queue_probe_reports_oversized_results_instead_of_panicking() {
        for overflow_inline in [true, false] {
            let result = probe_compute_queue(|families| {
                let Some(families) = families else {
                    return 12;
                };
                families.len() + usize::from(overflow_inline || families.len() == 12)
            });
            assert!(matches!(
                result,
                Err(Error::BackendFailure(message)) if message == "Vulkan returned an invalid queue family count"
            ));
        }
    }
}
