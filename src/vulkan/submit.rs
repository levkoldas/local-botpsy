use std::sync::Arc;
use std::time::Duration;

use ash::vk;

use super::device::Device;
use super::memory::is_setup_storage_exhaustion;
use crate::Error;

pub(super) struct Commands<const CAPACITY: usize> {
    device: Arc<Device>,
    pool: vk::CommandPool,
    fence: vk::Fence,
    buffers: [vk::CommandBuffer; CAPACITY],
    regular_count: u32,
    state: FenceState,
}

enum FenceState {
    Unsignaled,
    Pending,
    Signaled,
}

impl<const CAPACITY: usize> Commands<CAPACITY> {
    pub(super) fn new(device: &Arc<Device>, count: u32) -> Result<Self, Error> {
        assert!((1..=CAPACITY).contains(&(count as usize)));
        let raw = &device.raw;
        let pool_create = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = device.check(
            unsafe { raw.create_command_pool(&pool_create, None) },
            "create command pool",
        )?;
        let mut this = Self {
            device: Arc::clone(device),
            pool,
            fence: vk::Fence::null(),
            buffers: [vk::CommandBuffer::null(); CAPACITY],
            regular_count: count,
            state: FenceState::Unsignaled,
        };
        this.fence = device.check(
            unsafe { raw.create_fence(&vk::FenceCreateInfo::default(), None) },
            "create fence",
        )?;
        // Keep the transient slot ready; long contexts can reach several
        // burst recordings that a streaming or teacher-forced session never uses.
        this.ensure_buffer(0)?;
        Ok(this)
    }

    fn ensure_buffer(&mut self, index: usize) -> Result<vk::CommandBuffer, Error> {
        acquire_slot(&mut self.buffers[index], || {
            let allocation = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let raw = &self.device.raw;
            let mut cmd = vk::CommandBuffer::null();
            let result = unsafe {
                (raw.fp_v1_0().allocate_command_buffers)(raw.handle(), &allocation, &mut cmd)
            };
            self.device
                .check(result.result(), "allocate command buffers")?;
            Ok(cmd)
        })
    }

    fn buffer(&self, index: usize) -> vk::CommandBuffer {
        let cmd = self.buffers[index];
        assert!(cmd != vk::CommandBuffer::null(), "unallocated command slot");
        cmd
    }

    // Optional caches can use slots outside the regular range. If allocating
    // one fails for lack of memory, record in the preallocated transient slot.
    // Return the actual slot so the caller only remembers reusable recordings.
    pub(super) fn begin_preferred(
        &mut self,
        preferred: usize,
    ) -> Result<(usize, vk::CommandBuffer), Error> {
        self.device.check_health()?;
        let (index, cmd) = match self.ensure_buffer(preferred) {
            Ok(cmd) => (preferred, cmd),
            Err(error) if preferred != 0 && is_setup_storage_exhaustion(&error) => {
                (0, self.buffer(0))
            }
            Err(error) => return Err(error),
        };
        self.begin_recording(cmd, index == 0)?;
        Ok((index, cmd))
    }

    pub(super) fn begin(&mut self, index: usize, once: bool) -> Result<vk::CommandBuffer, Error> {
        assert!(index < self.regular_count as usize);
        self.device.check_health()?;
        let cmd = self.ensure_buffer(index)?;
        self.begin_recording(cmd, once)?;
        Ok(cmd)
    }

    fn begin_recording(&self, cmd: vk::CommandBuffer, once: bool) -> Result<(), Error> {
        debug_assert!(!matches!(self.state, FenceState::Pending));
        let raw = &self.device.raw;
        // RESET_COMMAND_BUFFER lets begin implicitly discard previous
        // recordings. No separate driver call is needed after the fence.
        let flags = if once {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        } else {
            vk::CommandBufferUsageFlags::empty()
        };
        let begin = vk::CommandBufferBeginInfo::default().flags(flags);
        self.device.check(
            unsafe { raw.begin_command_buffer(cmd, &begin) },
            "begin command buffer",
        )
    }

    pub(super) fn end(&mut self, cmd: vk::CommandBuffer) -> Result<(), Error> {
        self.device.check(
            unsafe { self.device.raw.end_command_buffer(cmd) },
            "end command buffer",
        )
    }

    pub(super) fn run_recorded(&mut self, index: usize) -> Result<(), Error> {
        self.run(self.buffer(index))
    }

    pub(super) fn run(&mut self, cmd: vk::CommandBuffer) -> Result<(), Error> {
        // SAFETY: This synchronous path drains the submission before returning.
        if let Err(error) = unsafe { self.submit(cmd) } {
            self.wait_pending();
            return Err(error);
        }
        self.finish()
    }

    /// # Safety
    /// Retain all referenced resources until `finish` returns or this owner is
    /// dropped. This also applies when submission reports device loss.
    pub(super) unsafe fn submit(&mut self, cmd: vk::CommandBuffer) -> Result<(), Error> {
        debug_assert!(!matches!(self.state, FenceState::Pending));
        self.device.check_health()?;
        let raw = &self.device.raw;
        if matches!(self.state, FenceState::Signaled) {
            self.device
                .check(unsafe { raw.reset_fences(&[self.fence]) }, "reset fence")?;
            self.state = FenceState::Unsignaled;
        }
        let buffers = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submits = [vk::SubmitInfo2::default().command_buffer_infos(&buffers)];
        let submission = {
            let _queue = self
                .device
                .queue_lock
                .lock()
                .map_err(|_| Error::BackendFailure("Vulkan queue lock poisoned".into()))?;
            unsafe { raw.queue_submit2(self.device.queue, &submits, self.fence) }
        };
        // Vulkan treats device loss on submit as success for resource lifetime.
        if matches!(submission, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)) {
            self.state = FenceState::Pending;
        }
        self.device.check(submission, "submit compute commands")
    }

    pub(super) fn finish(&mut self) -> Result<(), Error> {
        if matches!(self.state, FenceState::Pending) {
            let result = self.wait();
            // A wait error need not end execution. Drain before permitting
            // callers to reuse command buffers or write staging memory.
            self.wait_pending();
            result?;
        }
        self.device.check_health()
    }

    fn wait(&mut self) -> Result<(), Error> {
        let result = unsafe {
            self.device
                .raw
                .wait_for_fences(&[self.fence], true, u64::MAX)
        };
        self.state = match result {
            Ok(()) => FenceState::Signaled,
            Err(vk::Result::ERROR_DEVICE_LOST) => FenceState::Unsignaled,
            Err(_) => FenceState::Pending,
        };
        self.device.check(result, "wait for compute fence")
    }

    fn wait_pending(&mut self) {
        if !matches!(self.state, FenceState::Pending) {
            return;
        }
        let raw = &self.device.raw;
        let result = drain_pending_fence(
            || unsafe { raw.get_fence_status(self.fence) },
            || unsafe { raw.wait_for_fences(&[self.fence], true, u64::MAX) },
            std::thread::sleep,
        );
        self.state = if result.is_ok() {
            FenceState::Signaled
        } else {
            FenceState::Unsignaled
        };
        // Record device loss for other sessions without replacing the error
        // that caused us to drain this submission.
        drop(self.device.check(result, "drain pending compute fence"));
    }
}

fn acquire_slot(
    slot: &mut vk::CommandBuffer,
    allocate: impl FnOnce() -> Result<vk::CommandBuffer, Error>,
) -> Result<vk::CommandBuffer, Error> {
    if *slot == vk::CommandBuffer::null() {
        *slot = allocate()?;
    }
    Ok(*slot)
}

#[cold]
fn drain_pending_fence(
    mut status: impl FnMut() -> Result<bool, vk::Result>,
    mut wait: impl FnMut() -> Result<(), vk::Result>,
    mut sleep: impl FnMut(Duration),
) -> Result<(), vk::Result> {
    let mut delay = Duration::from_millis(1);
    loop {
        // If vkWaitForFences returned OOM, querying the fence may still
        // establish completion without relying on another successful wait.
        match status() {
            Ok(true) => return Ok(()),
            Err(lost @ vk::Result::ERROR_DEVICE_LOST) => return Err(lost),
            _ => {}
        }
        match wait() {
            result @ (Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)) => return result,
            _ => {}
        }
        // Neither NOT_READY nor a resource error permits destroying the
        // command buffer or its resources. Retry without a tight spin.
        sleep(delay);
        delay = (delay * 2).min(Duration::from_millis(100));
    }
}

impl<const CAPACITY: usize> Drop for Commands<CAPACITY> {
    fn drop(&mut self) {
        // If the host ran out of resources waiting, don't destroy objects still
        // referenced by the queue. Device loss also terminates outstanding work.
        self.wait_pending();
        unsafe {
            self.device.raw.destroy_fence(self.fence, None);
            self.device.raw.destroy_command_pool(self.pool, None);
        }
    }
}

pub(super) fn barrier(
    device: &Device,
    cmd: vk::CommandBuffer,
    src: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let memory = [vk::MemoryBarrier2::default()
        .src_stage_mask(src)
        .src_access_mask(src_access)
        .dst_stage_mask(dst)
        .dst_access_mask(dst_access)];
    let dep = vk::DependencyInfo::default().memory_barriers(&memory);
    unsafe {
        device.raw.cmd_pipeline_barrier2(cmd, &dep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn command_slots_allocate_once_and_retry_failed_allocations() {
        let empty = vk::CommandBuffer::null();
        let mut slots = [empty; 4];
        let transient = vk::CommandBuffer::from_raw(1);
        let cached = vk::CommandBuffer::from_raw(2);
        assert_eq!(
            acquire_slot(&mut slots[0], || Ok(transient)).unwrap(),
            transient
        );
        assert!(
            acquire_slot(&mut slots[3], || {
                Err(Error::BackendFailure("test allocation failure".into()))
            })
            .is_err()
        );
        assert_eq!(slots, [transient, empty, empty, empty]);
        assert_eq!(acquire_slot(&mut slots[3], || Ok(cached)).unwrap(), cached);
        assert_eq!(
            acquire_slot(&mut slots[3], || panic!(
                "a recorded slot must not allocate again"
            ))
            .unwrap(),
            cached
        );
    }

    #[test]
    fn drain_can_confirm_completion_after_repeated_wait_errors() {
        let oom = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        let mut statuses = [Ok(false), Err(oom), Ok(true)].into_iter();
        let mut waits = 0;
        let mut delays = Vec::new();
        assert_eq!(
            drain_pending_fence(
                || statuses.next().unwrap(),
                || {
                    waits += 1;
                    Err(oom)
                },
                |delay| delays.push(delay),
            ),
            Ok(())
        );
        assert_eq!(waits, 2);
        assert_eq!(delays, [Duration::from_millis(1), Duration::from_millis(2)]);
    }

    #[test]
    fn drain_terminates_on_device_loss_from_status_or_wait() {
        let lost = vk::Result::ERROR_DEVICE_LOST;
        for lost_in_status in [true, false] {
            assert_eq!(
                drain_pending_fence(
                    || if lost_in_status { Err(lost) } else { Ok(false) },
                    || {
                        assert!(!lost_in_status, "device loss already ended the drain");
                        Err(lost)
                    },
                    |_| panic!("no backoff after device loss"),
                ),
                Err(lost)
            );
        }
    }
}
