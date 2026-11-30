use ash::vk;

use super::memory::is_setup_storage_exhaustion;
use super::{
    Arena, Buffer, INPUT, MemoryClass, NO_PENDING, VulkanSession, barrier, words_as_bytes_mut,
};
use crate::Error;
use crate::model::HIDDEN;
use crate::sampling::HistoryWindow;

pub(crate) struct VulkanWarm {
    arena: Buffer,
    control: [u32; INPUT],
    wide: Option<(u64, Option<HistoryWindow>)>,
}

fn captured_state_end(arena: &Arena, control: &[u32; INPUT]) -> u64 {
    let len = control[0] + u32::from(control[1] != NO_PENDING);
    // At capacity neither append nor sampling can change history. Logits
    // can still forward the pending token, but it was counted when emitted.
    if len < control[9] {
        arena.state_and_history_bytes()
    } else {
        arena.causal_end
    }
}

// This leading range ends before the KV and scratch allocations. The final
// norm is the only separate arena row that survives between forwards.
fn regions(arena: &Arena, control: &[u32; INPUT]) -> [vk::BufferCopy; 2] {
    let state_end = captured_state_end(arena, control);
    [
        vk::BufferCopy::default().size(state_end),
        vk::BufferCopy::default()
            .src_offset(u64::from(arena.final_norm()) * 4)
            .dst_offset(state_end)
            .size((HIDDEN * 4) as u64),
    ]
}

fn history_region(arena: &Arena, control: &[u32; INPUT]) -> Option<vk::BufferCopy> {
    let start = arena.causal_end;
    let size = captured_state_end(arena, control) - start;
    (size != 0).then(|| {
        vk::BufferCopy::default()
            .src_offset(start)
            .dst_offset(start)
            .size(size)
    })
}

impl VulkanSession {
    // The inner result covers storage exhaustion before submitting the copy.
    pub(crate) fn capture_warm(&mut self) -> Result<Result<VulkanWarm, Error>, Error> {
        // A nonempty processed prefix initializes the final norm. Do not
        // forward a pending token to take the snapshot.
        if self.position == 0 {
            return Err(Error::EmptySession);
        }
        let mut control = [0; INPUT];
        // All mapped control writes were made visible by their own operations.
        // Capture the header, not the per-operation input/output payloads.
        unsafe {
            self.control.read_visible_mapped(0, INPUT * 4, |bytes| {
                words_as_bytes_mut(&mut control).copy_from_slice(bytes);
            })?
        };
        let dev = &self.model.device;
        let copies @ [_, last] = regions(&self.arena, &control);
        let prepared = (|| {
            let arena = Buffer::new(
                dev,
                last.dst_offset + last.size,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                MemoryClass::Device,
            )?;
            let cmd = self.commands.begin(0, true)?;
            // The live state may contain both transfer and compute writes.
            barrier(
                dev,
                cmd,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            unsafe {
                dev.raw
                    .cmd_copy_buffer(cmd, self.buffer.handle, arena.handle, &copies);
            }
            // Order the copy reads before a future generation or reset writes
            // the same arena regions. Snapshot writes are made visible at restore.
            barrier(
                dev,
                cmd,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::empty(),
            );
            self.commands.end(cmd)?;
            Ok((arena, cmd))
        })();
        let (arena, cmd) = match prepared {
            Ok(prepared) => prepared,
            Err(error) if is_setup_storage_exhaustion(&error) => {
                dev.check_health()?;
                return Ok(Err(error));
            }
            Err(error) => return Err(error),
        };
        self.commands.run(cmd)?;
        let wide = self
            .wide
            .as_ref()
            .map(|wide| (wide.index, wide.sampler.history));
        Ok(Ok(VulkanWarm {
            arena,
            control,
            wide,
        }))
    }

    /// Only restore to the originating session without clearing it first.
    /// Its KV prefix remains in place; writes extended only beyond that prefix.
    pub(crate) fn restore_warm(&mut self, warm: &VulkanWarm) -> Result<(), Error> {
        if self.restore_warm_state(warm)? {
            #[cfg(feature = "lab")]
            if let Some(trace) = &mut self.checkpoints {
                trace.trace.position = usize::MAX;
            }
        }
        Ok(())
    }

    // The profiler uses untraced commands, so restoring inference state also
    // restores the meaning of its unchanged trace.
    pub(super) fn restore_warm_state(&mut self, warm: &VulkanWarm) -> Result<bool, Error> {
        if self.position < warm.control[0] as usize {
            return Err(Error::BackendFailure(
                "Vulkan checkpoint prefix is no longer available".into(),
            ));
        }
        if self.position == warm.control[0] as usize {
            // Without a forward, only the pending ID and sampling state
            // may have changed; leave the raw readback and trace current.
            self.model.device.check_health()?;
            if self.pending.unwrap_or(NO_PENDING) != warm.control[1] {
                if let Some(copy) = history_region(&self.arena, &warm.control) {
                    self.restore_arena(warm, &[copy])?;
                }
                self.restore_warm_control(warm)?;
            }
            return Ok(false);
        }
        let copies = regions(&self.arena, &warm.control).map(|region| {
            region
                .src_offset(region.dst_offset)
                .dst_offset(region.src_offset)
        });
        self.restore_arena(warm, &copies)?;
        self.readback_valid = false;
        self.restore_warm_control(warm)?;
        Ok(true)
    }

    fn restore_arena(&mut self, warm: &VulkanWarm, copies: &[vk::BufferCopy]) -> Result<(), Error> {
        let dev = &self.model.device;
        let cmd = self.commands.begin(0, true)?;
        // Make the capture's writes available for the snapshot read and
        // order any intervening inference accesses to the live arena.
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
        );
        unsafe {
            dev.raw
                .cmd_copy_buffer(cmd, warm.arena.handle, self.buffer.handle, copies);
        }
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
        self.commands.end(cmd)?;
        self.commands.run(cmd)
    }

    fn restore_warm_control(&mut self, warm: &VulkanWarm) -> Result<(), Error> {
        // The previous inference operation already synchronized and
        // invalidated any mapped control atoms it wrote. The next forward
        // publishes these restored control words with its host dependency.
        self.write_control(0, &warm.control)?;
        self.position = warm.control[0] as usize;
        self.pending = (warm.control[1] != NO_PENDING).then_some(warm.control[1]);
        if let Some((index, history)) = warm.wide {
            let wide = self.wide.as_mut().unwrap();
            wide.index = index;
            wide.sampler.history = history;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::record::HISTORY_COUNT_WORDS;
    use super::*;
    use crate::sampling::WINDOW;
    use crate::session::SamplingPlan;
    use crate::{MAX_CONTEXT, Sampler, SamplingOptions};

    #[test]
    fn checkpoint_size_is_independent_of_context_and_kv_placement() {
        let wide = Sampler::Sample(SamplingOptions {
            top_k: None,
            ..SamplingOptions::default()
        });
        for (sampler, history_words) in [
            (Sampler::Greedy, 0),
            (Sampler::default(), HISTORY_COUNT_WORDS + WINDOW + 2),
            (wide, 0),
        ] {
            let sampling = SamplingPlan::new(sampler).unwrap();
            for (context, separate_kv) in [(2, false), (MAX_CONTEXT, false), (MAX_CONTEXT, true)] {
                let arena = Arena::layout(
                    context,
                    sampling,
                    separate_kv,
                    None,
                    #[cfg(feature = "lab")]
                    None,
                )
                .unwrap();
                let mut control = [0; INPUT];
                control[0] = 1;
                control[1] = NO_PENDING;
                control[9] = context as u32;
                let [leading, final_norm] = regions(&arena, &control);
                assert_eq!((leading.src_offset, leading.dst_offset), (0, 0));
                assert_eq!(leading.size, arena.causal_end + (4 * history_words) as u64);
                assert_eq!(
                    history_region(&arena, &control).map(|copy| (
                        copy.src_offset,
                        copy.dst_offset,
                        copy.size
                    )),
                    (history_words != 0).then_some((
                        arena.causal_end,
                        arena.causal_end,
                        4 * history_words as u64
                    )),
                );
                assert!(leading.size <= 4 * u64::from(arena.logits));
                assert_eq!(final_norm.src_offset, 4 * u64::from(arena.final_norm()));
                assert_eq!(final_norm.dst_offset, leading.size);
                assert_eq!(final_norm.size, (4 * HIDDEN) as u64);
            }
        }
    }

    #[test]
    fn full_checkpoint_with_a_pending_token_omits_device_history() {
        let arena = Arena::new(3).unwrap();
        let mut control = [0; INPUT];
        control[0] = 1;
        control[1] = 42;
        control[9] = 3;

        let [leading, norm] = regions(&arena, &control);
        assert_eq!(leading.size, arena.state_and_history_bytes());
        assert_eq!(norm.dst_offset, leading.size);
        assert!(history_region(&arena, &control).is_some());

        control[0] = 2;
        let [leading, norm] = regions(&arena, &control);
        assert_eq!(leading.size, arena.causal_end);
        assert_eq!(norm.src_offset, 4 * u64::from(arena.final_norm()));
        assert_eq!(norm.dst_offset, leading.size);
        assert_eq!(norm.size, (4 * HIDDEN) as u64);
        assert!(history_region(&arena, &control).is_none());
    }
}
