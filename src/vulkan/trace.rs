use std::sync::Arc;

use ash::vk;

use super::device::Device;
use super::memory::{Buffer, MemoryClass};
use super::submit::barrier;
use crate::Error;
use crate::lab::{LayerTrace, Trace};
use crate::model::{G_DIM, HIDDEN, LAYERS, filled};

const WORDS: usize = LAYERS * HIDDEN + (LAYERS - LAYERS / 4) * G_DIM;
const WORD_BYTES: usize = size_of::<f32>();
const TRACE_BYTES: usize = WORDS * WORD_BYTES;

fn offset(layer: usize) -> usize {
    layer * HIDDEN + (layer - layer / 4) * G_DIM
}

pub(super) struct Checkpoints {
    buffer: Buffer,
    pub(super) trace: Trace,
}

impl Checkpoints {
    pub(super) fn new(device: &Arc<Device>) -> Result<Self, Error> {
        let buffer = Buffer::new(
            device,
            TRACE_BYTES as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryClass::Host,
        )?;
        let trace = Trace {
            position: usize::MAX,
            layers: filled(
                "Vulkan layer trace",
                LAYERS,
                LayerTrace {
                    hidden: [0.0; HIDDEN],
                    recurrent: None,
                },
            )?,
        };
        Ok(Self { buffer, trace })
    }

    pub(super) fn target(&self, source: vk::Buffer) -> Target {
        Target {
            source,
            dest: self.buffer.handle,
        }
    }

    pub(super) fn capture(&mut self, position: usize) -> Result<(), Error> {
        // Capture only after the trace's transfer-to-host barrier and fence.
        unsafe {
            self.buffer.read_mapped(0, TRACE_BYTES, |bytes| {
                unpack_layers(bytes, &mut self.trace.layers);
            })?;
        }
        self.trace.position = position;
        Ok(())
    }
}

fn unpack_layers(bytes: &[u8], layers: &mut [LayerTrace]) {
    let (words, _) = bytes.as_chunks::<WORD_BYTES>();
    for (i, dst) in layers.iter_mut().enumerate() {
        let (hidden, rest) = words[offset(i)..].split_at(HIDDEN);
        for (value, &word) in dst.hidden.iter_mut().zip(hidden) {
            *value = f32::from_le_bytes(word);
        }
        if i % 4 != 3 {
            dst.recurrent = Some(std::array::from_fn(|j| f32::from_le_bytes(rest[j])));
        }
    }
}

pub(super) struct Target {
    source: vk::Buffer,
    dest: vk::Buffer,
}

impl Target {
    pub(super) fn record(
        &self,
        dev: &Device,
        cmd: vk::CommandBuffer,
        layer: usize,
        hidden: u32,
        recurrent: Option<u32>,
    ) {
        let compute = vk::PipelineStageFlags2::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags2::TRANSFER;
        let write = vk::AccessFlags2::SHADER_WRITE;
        let read = vk::AccessFlags2::TRANSFER_READ;
        let transfer_write = vk::AccessFlags2::TRANSFER_WRITE;
        // Successive captures reuse the same destination. The first copy
        // orders all writes from the last capture; subsequent layers disjointly
        // fill the remaining slots.
        let (stages, source, dest) = if layer == 0 {
            (
                compute | transfer,
                write | transfer_write,
                read | transfer_write,
            )
        } else {
            (compute, write, read)
        };
        barrier(dev, cmd, stages, source, transfer, dest);
        let word = WORD_BYTES as u64;
        let dst = offset(layer) as u64 * word;
        let hidden_bytes = HIDDEN as u64 * word;
        let mut copies = [vk::BufferCopy::default(); 2];
        copies[0] = copies[0]
            .src_offset(u64::from(hidden) * word)
            .dst_offset(dst)
            .size(hidden_bytes);
        let count = if let Some(row) = recurrent {
            copies[1] = copies[1]
                .src_offset(u64::from(row) * word)
                .dst_offset(dst + hidden_bytes)
                .size(G_DIM as u64 * word);
            2
        } else {
            1
        };
        unsafe {
            dev.raw
                .cmd_copy_buffer(cmd, self.source, self.dest, &copies[..count]);
        }
        // Later layers can overwrite the very same hidden scratch (WAR).
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::empty(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_hidden_and_recurrent_rows_in_gpu_record_order() {
        let bits = |i| 0x8000_0000_u32 + i as u32;
        let bytes: Vec<_> = (0..WORDS).flat_map(|i| bits(i).to_le_bytes()).collect();
        let mut layers = vec![
            LayerTrace {
                hidden: [0.0; HIDDEN],
                recurrent: None,
            };
            LAYERS
        ];
        unpack_layers(&bytes, &mut layers);
        let mut expected = (0..WORDS).map(bits);
        for (i, layer) in layers.iter().enumerate() {
            for value in layer.hidden {
                assert_eq!(Some(value.to_bits()), expected.next());
            }
            if i % 4 == 3 {
                assert!(layer.recurrent.is_none());
            } else {
                for value in layer.recurrent.unwrap() {
                    assert_eq!(Some(value.to_bits()), expected.next());
                }
            }
        }
        assert_eq!(expected.next(), None);
    }
}
