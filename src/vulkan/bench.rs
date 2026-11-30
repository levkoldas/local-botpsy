use std::cell::RefCell;
use std::hint::black_box;
use std::mem::MaybeUninit;
use std::time::{Duration, Instant};

use ash::vk;

use super::memory::is_setup_storage_exhaustion;
use super::record::{self, CHUNK, GDN_TRI_WORDS, MAX_CHUNK, PACKED_GROUP_WORDS};
use super::{
    Buffer, CONTROL_WORDS, Commands, Device, MemoryClass, Recorder, Shader, Vulkan, barrier,
    words_as_bytes, words_as_bytes_mut,
};
use crate::artifact::{Kind, Mixer, Tensor};
use crate::lab::{DecodeProfile, DispatchTiming};
use crate::lab::{KernelTiming, projection_shape_labels};
use crate::model::{
    CONV, G_DIM, G_HEADS, HEAD, HIDDEN, KV_HEADS, LINEAR, Q_HEADS, filled, reserved,
};
use crate::session::SamplingPlan;
use crate::{Error, Sampler, VOCAB_SIZE};

const WARMUPS: usize = 2;
const PROJECTION_BATCH_MAX: u32 = 128;
const STREAM_GROUPS: u32 = 4096;
const COPY_BYTES: u64 = 32 * 1024 * 1024;
const STORAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);
const COMPUTE: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::COMPUTE_SHADER;
const TRANSFER: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::TRANSFER;

// One fixed 24-layer decode forward plus head, merge, and sample. Query
// indexing is checked before recording, including the two endpoint stamps.
const PROFILE_QUERIES: u32 = 512;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct DispatchShape {
    shader: &'static str,
    grid: [u32; 3],
    width: u32,
    // Projection siblings can have different quantization formats.
    rows: [u32; 4],
    block_words: [u32; 4],
}

struct DispatchTimings {
    stages: Vec<DispatchTiming>,
    stage_by_dispatch: Vec<usize>,
    totals: Vec<u64>,
}

impl DispatchTimings {
    fn new(shapes: &[DispatchShape], reps: usize) -> Result<Self, Error> {
        // O(D log D) setup for D dispatches; each repetition then takes O(D)
        // without re-comparing shapes. Group indices and scratch use O(D) space.
        let mut order = reserved("Vulkan profile dispatch order", shapes.len())?;
        order.extend(0..shapes.len());
        order.sort_unstable_by_key(|&i| shapes[i]);
        let groups = order.chunk_by(|&a, &b| shapes[a] == shapes[b]);
        let mut stages = reserved("Vulkan profile stages", groups.clone().count())?;
        let mut stage_by_dispatch = filled("Vulkan profile stage indices", shapes.len(), 0)?;
        for group in groups {
            let shape = shapes[group[0]];
            for &dispatch in group {
                stage_by_dispatch[dispatch] = stages.len();
            }
            stages.push(DispatchTiming {
                shader: shape.shader,
                grid: shape.grid,
                width: shape.width,
                rows: shape.rows,
                block_words: shape.block_words,
                // The query pool bounds the number of recorded dispatches.
                dispatches: group.len() as u32,
                samples: sample_vec(reps)?,
            });
        }
        let totals = filled("Vulkan profile stage tick totals", stages.len(), 0)?;
        Ok(Self {
            stages,
            stage_by_dispatch,
            totals,
        })
    }

    fn record(
        &mut self,
        ticks: &[u64],
        mask: u64,
        period_ns: f64,
    ) -> Result<(Duration, Duration), Error> {
        assert_eq!(ticks.len(), self.stage_by_dispatch.len() + 2);
        let origin = ticks[0];
        let end = ticks.len() - 1;
        let total = ticks[end].wrapping_sub(origin) & mask;
        self.totals.fill(0);
        let mut previous = 0;
        for (&stage, &tick) in self.stage_by_dispatch.iter().zip(&ticks[1..end]) {
            // Use offsets from the initial stamp to allow one wrap but reject
            // an interval that runs backward or past the final stamp.
            let offset = tick.wrapping_sub(origin) & mask;
            if offset < previous || offset > total {
                return Err(Error::BackendFailure(
                    "Vulkan decode timestamps are not in dispatch order".into(),
                ));
            }
            // Disjoint intervals within [0, total] cannot overflow a sum.
            self.totals[stage] += offset - previous;
            previous = offset;
        }
        let elapsed = ticks_to_duration(total, period_ns)?;
        let tail = ticks_to_duration(total - previous, period_ns)?;
        for (stage, &count) in self.stages.iter_mut().zip(&self.totals) {
            // Convert once per shape so sub-nanosecond errors do not add up
            // across identical dispatches.
            stage.samples.push(ticks_to_duration(count, period_ns)?);
        }
        Ok((elapsed, tail))
    }
}

pub(super) struct DispatchProfile<'a> {
    query: &'a Timestamps<'a>,
    shapes: RefCell<Vec<DispatchShape>>,
}

impl DispatchProfile<'_> {
    pub(super) fn dispatch(
        &self,
        cmd: vk::CommandBuffer,
        shader: Shader,
        args: [u32; 26],
        grid: [u32; 3],
    ) {
        let projection = matches!(
            shader,
            Shader::Project
                | Shader::ProjectPackedDot
                | Shader::ProjectBatch
                | Shader::ProjectBatchPackedDot
        );
        let mut shapes = self.shapes.borrow_mut();
        let idx = shapes.len() as u32 + 1;
        assert!(idx + 1 < PROFILE_QUERIES);
        shapes.push(DispatchShape {
            shader: shader.name(),
            grid,
            width: if projection || matches!(shader, Shader::ActivationPack) {
                args[4]
            } else {
                0
            },
            rows: if projection {
                std::array::from_fn(|i| args[8 + i * 3])
            } else {
                [0; 4]
            },
            block_words: if projection {
                std::array::from_fn(|i| args[9 + i * 3])
            } else {
                [0; 4]
            },
        });
        self.query
            .stamp(cmd, idx, vk::PipelineStageFlags2::BOTTOM_OF_PIPE);
        // Profiling only: isolate otherwise-overlapping sibling dispatches.
        // Timed intervals include adjacent launch/synchronization work.
        barrier(
            self.query.device,
            cmd,
            COMPUTE,
            vk::AccessFlags2::empty(),
            COMPUTE,
            vk::AccessFlags2::empty(),
        );
    }
}

impl super::VulkanSession {
    pub(crate) fn check_decode_profile(&self, reps: usize) -> Result<(), Error> {
        if reps == 0
            || reps.checked_add(WARMUPS).is_none()
            || std::alloc::Layout::array::<Duration>(reps).is_err()
        {
            return Err(Error::BackendFailure(
                "invalid decode profile repetition count".into(),
            ));
        }
        if !self.arena.native_sampling() {
            return Err(Error::BackendUnavailable(
                "Vulkan dispatch profile requires device-resident sampling".into(),
            ));
        }
        if self.model.device.timestamp_valid_bits == 0 {
            return Err(Error::BackendUnavailable(
                "the selected queue has no Vulkan timestamps".into(),
            ));
        }
        if self.pending.is_none() || self.position + 1 >= self.options.context_len {
            return Err(Error::BackendFailure(
                "decode profiling requires a live pending token and room to generate".into(),
            ));
        }
        Ok(())
    }

    // Only the outer result poisons the session. Resource exhaustion before
    // decode and invalid measurements after restoration use the inner result.
    pub(crate) fn decode_profile(
        &mut self,
        reps: usize,
    ) -> Result<Result<DecodeProfile, Error>, Error> {
        let dev = std::sync::Arc::clone(&self.model.device);
        let setup = || {
            let query = Timestamps::with_count(&dev, PROFILE_QUERIES)?
                .expect("decode profile was checked for timestamp support");
            let shapes = reserved(
                "Vulkan profile dispatch shapes",
                (PROFILE_QUERIES - 2) as usize,
            )?;
            let profile = DispatchProfile {
                query: &query,
                shapes: RefCell::new(shapes),
            };
            // Use a separate command pool: restoring the warm prefix re-records
            // the session's transient command buffer on every reset.
            let mut commands = Commands::<1>::new(&dev, 1)?;
            let cmd = commands.begin(0, false)?;
            query.begin(cmd);
            self.from_host(cmd);
            let mut recorder = self.recorder(cmd);
            recorder.profile = Some(&profile);
            let (_, deep) = self.burst_route(1);
            self.record_generation(
                cmd,
                &recorder,
                super::Burst {
                    steps: 1,
                    deep,
                    sample_first: false,
                },
                None,
            );
            let shapes = profile.shapes.into_inner();
            let endpoint = shapes.len() + 1;
            query.stamp(
                cmd,
                endpoint as u32,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            );
            commands.end(cmd)?;
            let timings = DispatchTimings::new(&shapes, reps)?;
            let ticks = filled("Vulkan profile timestamps", endpoint + 1, 0)?;
            let report = DecodeProfile {
                plain: sample_vec(reps)?,
                instrumented: sample_vec(reps)?,
                elapsed_gpu: sample_vec(reps)?,
                tail: sample_vec(reps)?,
                stages: Vec::new(),
            };
            Ok((query, commands, cmd, timings, ticks, report))
        };
        let (query, mut prof_commands, cmd, mut timings, mut ticks, mut report) = match setup() {
            Ok(setup) => setup,
            Err(error) if is_setup_storage_exhaustion(&error) => {
                // None of these commands has been submitted. Propagate
                // device loss or a validation error in preference to OOM.
                dev.check_health()?;
                return Ok(Err(error));
            }
            Err(error) => return Err(error),
        };
        let warm = match self.capture_warm()? {
            Ok(warm) => warm,
            Err(error) => return Ok(Err(error)),
        };
        let old_len = self.position + 1;
        for rep in 0..reps + WARMUPS {
            let mut ids = [u32::MAX; 2];
            for index in [rep % 2, 1 - rep % 2] {
                self.restore_warm_state(&warm)?;
                let out = &mut ids[index..=index];
                if index == 0 {
                    let start = Instant::now();
                    self.burst(out, None, false)?;
                    if rep >= WARMUPS {
                        report.plain.push(start.elapsed());
                    }
                } else {
                    let start = Instant::now();
                    self.prepare_burst(1, None)?;
                    prof_commands.run(cmd)?;
                    self.finish_burst(out, old_len, None)?;
                    let wall = start.elapsed();
                    if rep >= WARMUPS {
                        report.instrumented.push(wall);
                        let measured = match query.read_ticks(&mut ticks) {
                            Ok(()) if query.within_period(wall) => {
                                timings.record(&ticks, query.mask, query.period_ns)
                            }
                            Ok(()) => Err(Error::BackendFailure(
                                "Vulkan decode timestamp interval may span a full counter period"
                                    .into(),
                            )),
                            // Inference already completed. An unavailable
                            // timing sample does not invalidate model state.
                            Err(
                                error @ Error::VulkanCall {
                                    result:
                                        vk::Result::NOT_READY
                                        | vk::Result::ERROR_OUT_OF_HOST_MEMORY
                                        | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                                    ..
                                },
                            ) => Err(error),
                            Err(error) => return Err(error),
                        };
                        let (elapsed, trailing) = match measured {
                            Ok(interval) => interval,
                            Err(error) => {
                                self.restore_warm_state(&warm)?;
                                return Ok(Err(error));
                            }
                        };
                        report.elapsed_gpu.push(elapsed);
                        report.tail.push(trailing);
                    }
                }
            }
            if ids[0] == u32::MAX || ids[0] != ids[1] {
                return Err(Error::BackendFailure(
                    format!("profiled Vulkan decode changed sampled token: {ids:?}").into(),
                ));
            }
        }
        self.restore_warm_state(&warm)?;
        report.stages = timings.stages;
        Ok(Ok(report))
    }
}

impl Vulkan {
    pub(crate) fn stream(&self, reps: usize) -> Result<(usize, Vec<Duration>), Error> {
        let dev = &self.device;
        // The RoPE table begins immediately after the last packed tensor.
        let words = self.weights.rope;
        let bytes = words as usize * 4;
        let checksum_bytes = u64::from(STREAM_GROUPS) * 4;
        let checksum = Buffer::new(
            dev,
            checksum_bytes,
            STORAGE | vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryClass::Device,
        )?;
        let readback = Buffer::new(
            dev,
            checksum_bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryClass::Host,
        )?;
        let mut commands = Commands::<1>::new(dev, 1)?;
        let cmd = commands.begin(0, false)?;
        self.probe_recorder(cmd, &checksum, &checksum).dispatch(
            Shader::StreamLab,
            args(&[words]),
            [STREAM_GROUPS, 1, 1],
        );
        scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
        commands.end(cmd)?;
        let times = fenced_samples(&mut commands, cmd, None, reps)?;

        // Keep the result observable without adding readback costs to stream samples.
        let cmd = commands.begin(0, true)?;
        copy(dev, cmd, &checksum, &readback, checksum_bytes);
        transfer_to_host(dev, cmd);
        commands.end(cmd)?;
        commands.run(cmd)?;
        let mut sums = [0; STREAM_GROUPS as usize];
        unsafe {
            readback.read(0, words_as_bytes_mut(&mut sums))?;
        }
        if black_box(sums.iter().all(|&sum| sum == 0)) {
            return Err(Error::BackendFailure(
                "empty Vulkan weight-stream checksum".into(),
            ));
        }
        Ok((bytes, times))
    }

    pub(crate) fn kernels(&self, reps: usize) -> Result<Vec<KernelTiming>, Error> {
        let dev = &self.device;
        let mut bench = Bench {
            commands: Commands::new(dev, 3)?,
            timestamps: Timestamps::new(dev)?,
            reps,
            results: Vec::new(),
        };
        bench.measure(
            "launch",
            ["empty_fenced", "empty_device_timestamp"],
            "dispatches=0",
            None,
            |_| {},
        )?;
        let scratch = Buffer::new(dev, 4, STORAGE, MemoryClass::Device)?;
        bench.measure(
            "launch",
            ["one_group_fenced", "one_group_device_timestamp"],
            "1x128 invocations",
            None,
            |cmd| {
                self.probe_recorder(cmd, &scratch, &scratch).dispatch(
                    Shader::StreamLab,
                    [0; 26],
                    [1; 3],
                );
                scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
            },
        )?;
        self.bench_transfer(&mut bench)?;

        let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, STORAGE, MemoryClass::Host)?;
        set_control(&mut control, 0, PROJECTION_BATCH_MAX as usize)?;
        if dev.packed_dot {
            self.check_activation_pack(&mut bench, &mut control)?;
            self.check_packed_projection_extremes(&mut bench, &control)?;
        }
        self.bench_projections(&mut bench, &control)?;
        set_control(&mut control, 0, MAX_CHUNK)?;
        self.bench_head(&mut bench, &control)?;
        set_control(&mut control, 1, MAX_CHUNK + 1)?;
        self.bench_gdn(&mut bench, &control)?;
        self.bench_attention(&mut bench, &mut control)?;
        Ok(bench.results)
    }

    fn probe_recorder(
        &self,
        cmd: vk::CommandBuffer,
        scratch: &Buffer,
        control: &Buffer,
    ) -> Recorder<'_> {
        Recorder::new(
            &self.pipelines,
            cmd,
            [
                self.weights.buffer.address,
                scratch.address,
                control.address,
            ],
        )
    }

    fn bench_transfer(&self, bench: &mut Bench<'_>) -> Result<(), Error> {
        let dev = &self.device;
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let local = Buffer::new(dev, COPY_BYTES, usage, MemoryClass::Device)?;
        let mut host = Buffer::new(dev, COPY_BYTES, usage, MemoryClass::Host)?;
        let tag = [0x6d; 4];
        unsafe {
            host.write_mapped(0, COPY_BYTES as usize, |bytes| {
                bytes.fill(MaybeUninit::new(tag[0]));
                Ok(())
            })?;
        }
        bench.measure(
            "transfer",
            ["host_to_device_fenced", "host_to_device_device_timestamp"],
            "bytes=33554432",
            None,
            |cmd| {
                barrier(
                    dev,
                    cmd,
                    vk::PipelineStageFlags2::HOST,
                    vk::AccessFlags2::HOST_WRITE,
                    TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                );
                copy(dev, cmd, &host, &local, COPY_BYTES);
                scratch_barrier(dev, cmd, TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
            },
        )?;

        for offset in [0, COPY_BYTES - 4] {
            unsafe {
                host.write(offset, &[0; 4])?;
            }
        }
        bench.measure(
            "transfer",
            ["device_to_host_fenced", "device_to_host_device_timestamp"],
            "bytes=33554432",
            None,
            |cmd| {
                copy(dev, cmd, &local, &host, COPY_BYTES);
                transfer_to_host(dev, cmd);
                scratch_barrier(dev, cmd, TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
            },
        )?;
        for offset in [0, COPY_BYTES - 4] {
            let mut got = [0; 4];
            unsafe {
                host.read(offset, &mut got)?;
            }
            if got != tag {
                return Err(Error::BackendFailure(
                    "incorrect Vulkan transfer probe readback".into(),
                ));
            }
        }
        Ok(())
    }

    fn check_activation_pack(
        &self,
        bench: &mut Bench<'_>,
        control: &mut Buffer,
    ) -> Result<(), Error> {
        const WIDTH: usize = 160;
        const PACK_WORDS: usize = WIDTH / 32 * PACKED_GROUP_WORDS;
        const CANARY: u32 = 0xdeadbeef;
        let dev = &self.device;
        let mut words = [CANARY; 2 * (WIDTH + PACK_WORDS)];
        words[WIDTH..2 * WIDTH].fill(0);
        for (i, x) in [127.0f32, 0.5, 1.5, -1.5, -0.5, 2.5, -2.5, -0.0]
            .into_iter()
            .enumerate()
        {
            words[WIDTH + i] = x.to_bits();
        }
        for (i, x) in [-127.0f32, 3.5, -3.5, 126.5, -126.5]
            .into_iter()
            .enumerate()
        {
            words[WIDTH + 16 + i] = x.to_bits();
        }
        words[WIDTH + 32] = (-0.0f32).to_bits();
        words[WIDTH + 64] = f32::NEG_INFINITY.to_bits();
        words[WIDTH + 95] = f32::NAN.to_bits();
        words[WIDTH + 96..WIDTH + 101].copy_from_slice(&[254, 1, 3, 0x8000_0005, 0x8000_0007]);
        words[WIDTH + 128..WIDTH + 130].copy_from_slice(&[1, 0x8000_003f]);
        let mut scratch = Buffer::new(
            dev,
            (size_of_val(&words)) as u64,
            STORAGE,
            MemoryClass::Host,
        )?;
        let mut pack = |guard, error| -> Result<[u32; 2 * PACK_WORDS], Error> {
            unsafe {
                control.write(5 * 4, words_as_bytes(&[error]))?;
                scratch.write(0, words_as_bytes(&words))?;
            }
            bench.prepare(dev, |cmd| {
                super::record_host_to_compute(dev, cmd);
                let rec = self.probe_recorder(cmd, &scratch, control);
                // Pack token 1 only: token 0's output must not be touched.
                let mut push = args(&[0, 2, 1, 0, WIDTH as u32, (2 * WIDTH) as u32]);
                push[19] = guard;
                record::activation_pack(&rec, push);
                barrier(
                    dev,
                    cmd,
                    COMPUTE,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::HOST,
                    vk::AccessFlags2::HOST_READ,
                );
            })?;
            let mut out = [0; 2 * PACK_WORDS];
            unsafe { scratch.read((2 * WIDTH * 4) as u64, words_as_bytes_mut(&mut out))? };
            Ok(out)
        };
        let out = pack(0, 0)?;
        if pack(2, 1)? != [CANARY; 2 * PACK_WORDS] || pack(2, 0)? != out {
            return Err(Error::BackendFailure(
                "Vulkan activation packing did not honor the sampling guard".into(),
            ));
        }
        let [untouched, valid, zero, invalid, tiny, smallest] = [
            &out[..PACK_WORDS],
            &out[PACK_WORDS..PACK_WORDS + PACKED_GROUP_WORDS],
            &out[PACK_WORDS + PACKED_GROUP_WORDS..PACK_WORDS + 2 * PACKED_GROUP_WORDS],
            &out[PACK_WORDS + 2 * PACKED_GROUP_WORDS..PACK_WORDS + 3 * PACKED_GROUP_WORDS],
            &out[PACK_WORDS + 3 * PACKED_GROUP_WORDS..PACK_WORDS + 4 * PACKED_GROUP_WORDS],
            &out[PACK_WORDS + 4 * PACKED_GROUP_WORDS..],
        ];
        if untouched != [CANARY; PACK_WORDS]
            || valid
                != [
                    0xfe02_007f,
                    0x00fe_0200,
                    0,
                    0,
                    0x7efc_0481,
                    0x82,
                    0,
                    0,
                    1.0f32.to_bits(),
                    127,
                    (-127i32) as u32,
                ]
            || zero != [0; PACKED_GROUP_WORDS]
            || invalid[..8] != [0; 8]
            || !f32::from_bits(invalid[8]).is_nan()
            || invalid[9..] != [0; 2]
            || tiny != [0xfe02_007f, 0xfc, 0, 0, 0, 0, 0, 0, 2, 123, 0]
            || smallest != [0xc101, 0, 0, 0, 0, 0, 0, 0, 1, (-62i32) as u32, 0]
        {
            return Err(Error::BackendFailure(
                format!("incorrect Vulkan activation pack readback: {out:08x?}").into(),
            ));
        }
        Ok(())
    }

    fn check_packed_projection_extremes(
        &self,
        bench: &mut Bench<'_>,
        control: &Buffer,
    ) -> Result<(), Error> {
        const WIDTH: usize = 1024;
        const Q4_WORDS: usize = WIDTH / 256 * 36;
        const Q6_WORDS: usize = WIDTH / 256 * 53;
        const PACK: usize = 2 * WIDTH;
        const OUT: usize = PACK + 2 * (WIDTH / 32) * PACKED_GROUP_WORDS;
        const Q4_ROWS: u32 = 4;
        const ROWS: u32 = Q4_ROWS + 3;
        const Q6_START: usize = Q4_ROWS as usize * Q4_WORDS;
        const MAX_COL: usize = 256; // First coefficient of the second block.
        const CANCEL_COL: usize = WIDTH - 128; // First coefficient of the last shared tile.
        const CANCEL_SCALE: u16 = 0x3fff; // F16 value 1.9990234375.
        const Q4_CANCEL_COL: usize = 32;
        let dev = &self.device;
        let mut encoded = [0u32; Q6_START + 3 * Q6_WORDS];
        // One nonzero activation with a nonzero weight per row. The
        // rows with large coefficients read the tiny activation instead.
        encoded[0] = 0x7400;
        encoded[1] = 1;
        encoded[4] = 15;
        encoded[Q6_START] = 0x7400;
        encoded[Q6_START + 1] = 1;
        encoded[Q6_START + 5] = 15;
        encoded[Q6_START + 37] = 3;
        let q4_unit = Q4_WORDS + 36;
        encoded[q4_unit] = 0x3c00;
        encoded[q4_unit + 1] = 1;
        encoded[q4_unit + 4] = 1;
        for (row, (scale, first)) in [(CANCEL_SCALE, 8), (1, 4)].into_iter().enumerate() {
            let start = (2 + row) * Q4_WORDS;
            encoded[start] = u32::from(scale) * 0x0001_0001;
            encoded[start + 1] = 62 << 8;
            encoded[start + 2] = 31 << 8;
            // Reverse the signed residual on the tiny-scale row to also
            // exercise subtraction of a larger magnitude from a smaller one.
            encoded[start + first..start + first + 4].fill(0x1010_1010);
        }
        let q6_unit = Q6_START + Q6_WORDS + 53;
        encoded[q6_unit] = 0x3c00;
        encoded[q6_unit + 1] = 1;
        encoded[q6_unit + 5] = 1;
        encoded[q6_unit + 37] = 2;
        // Two large Q6 half-dots in the last tile cancel to one before
        // their shared block scale: 127 * 52921 - 126 * 53341 = 1.
        let q6_cancel = Q6_START + 2 * Q6_WORDS + (CANCEL_COL / 256) * 53;
        encoded[q6_cancel] = u32::from(CANCEL_SCALE);
        encoded[q6_cancel + 3] = 0x827f; // +127, -126 in group 4
        encoded[q6_cancel + 21..q6_cancel + 29].fill(0x0f0f_0f0f);
        encoded[q6_cancel + 45..q6_cancel + 53].fill(0x0303_0303);
        encoded[q6_cancel + 24] = 0x0f04_0f0f; // code 36 at index 14
        encoded[q6_cancel + 48] = 0x0302_0303;
        encoded[q6_cancel + 28] = 0x0f05_0f0f; // code 53 at index 30

        const CANARY: u32 = 0x7fc0_cafe;
        const SINGLE_WORDS: usize = ROWS as usize + 1;
        const OUTPUT_WORDS: usize = 3 * ROWS as usize + 2;
        let mut init = [0u32; OUT + OUTPUT_WORDS];
        init[OUT..].fill(CANARY);
        init[0] = 254;
        init[WIDTH] = 0x8000_003f;
        init[MAX_COL] = f32::MAX.to_bits();
        init[WIDTH + MAX_COL] = (-f32::MAX).to_bits();
        for (row, sign) in init[..PACK]
            .as_chunks_mut::<WIDTH>()
            .0
            .iter_mut()
            .zip([1.0_f32, -1.0])
        {
            // Group one has weights -31*d in its lower half and +31*d
            // in its upper half. Token zero cancels; token one differs
            // by one code. Rounding the minimum product perturbs both.
            row[Q4_CANCEL_COL..Q4_CANCEL_COL + 32].fill((127.0 * sign).to_bits());
            row[Q4_CANCEL_COL + 15] = (126.0 * sign).to_bits();
            if sign > 0.0 {
                row[Q4_CANCEL_COL + 31] = 126.0_f32.to_bits();
            }
            for (start, last) in [(CANCEL_COL, 56.0), (CANCEL_COL + 16, 69.0)] {
                row[start..start + 13].fill((127.0 * sign).to_bits());
                row[start + 13] = (last * sign).to_bits();
                row[start + 14] = sign.to_bits();
            }
        }
        let mut weights = Buffer::new(
            dev,
            size_of_val(&encoded) as u64,
            STORAGE,
            MemoryClass::Host,
        )?;
        let mut scratch = Buffer::new(dev, size_of_val(&init) as u64, STORAGE, MemoryClass::Host)?;
        unsafe {
            weights.write(0, words_as_bytes(&encoded))?;
            scratch.write(0, words_as_bytes(&init))?;
        }
        bench.prepare(dev, |cmd| {
            let rec = Recorder::new(
                &self.pipelines,
                cmd,
                [weights.address, scratch.address, control.address],
            );
            super::record_host_to_compute(dev, cmd);
            record::activation_pack(&rec, args(&[0, 2, 0, 0, WIDTH as u32, PACK as u32]));
            let mut push = args(&[
                0,
                1,
                0,
                0,
                WIDTH as u32,
                Q4_ROWS,
                OUT as u32,
                0,
                Q4_ROWS,
                36,
                Q6_START as u32,
                3,
                53,
            ]);
            push[19] = ROWS;
            push[20] = PACK as u32;
            push[21] = OUT as u32 + Q4_ROWS + 1;
            rec.dispatch(
                Shader::ProjectPackedDot,
                push,
                record::packed_matvec_groups(ROWS, WIDTH as u32),
            );
            push[1] = 2;
            push[6] += SINGLE_WORDS as u32;
            push[21] = push[6] + 2 * Q4_ROWS + 1;
            rec.dispatch(Shader::ProjectBatchPackedDot, push, [1; 3]);
            barrier(
                dev,
                cmd,
                COMPUTE,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
        })?;
        let mut out = [0u32; OUTPUT_WORDS];
        unsafe { scratch.read((OUT * 4) as u64, words_as_bytes_mut(&mut out))? };
        let (single, batch) = out.split_at(SINGLE_WORDS);
        for (words, inputs) in [
            (single, &[init[0]][..]),
            (batch, &[init[0], init[WIDTH]][..]),
        ] {
            let (q4, guard_and_q6) = words.split_at(Q4_ROWS as usize * inputs.len());
            let Some((&CANARY, q6)) = guard_and_q6.split_first() else {
                return Err(Error::BackendFailure(
                    "packed Vulkan projection overwrote the gap between output banks".into(),
                ));
            };
            for ((front, tail), &input) in q4
                .chunks_exact(Q4_ROWS as usize)
                .zip(q6.chunks_exact((ROWS - Q4_ROWS) as usize))
                .zip(inputs)
            {
                let row = |i: usize| {
                    if i < front.len() {
                        front[i]
                    } else {
                        tail[i - front.len()]
                    }
                };
                let tiny = f32::from_bits(input);
                let cancel = half::f16::from_bits(CANCEL_SCALE)
                    .to_f32_const()
                    .copysign(tiny);
                let q4_cancel = if tiny.is_sign_negative() {
                    31.0 * cancel
                } else {
                    0.0
                };
                let q4_tiny_cancel = if tiny.is_sign_negative() {
                    31.0 * half::f16::from_bits(1).to_f32_const()
                } else {
                    0.0
                };
                // A subnormal scale must not erase a normal product, and a
                // unit coefficient must not overflow at the opposite extreme.
                let unit = |bits| {
                    let got = f32::from_bits(bits);
                    got.is_finite()
                        && got.is_sign_negative() == tiny.is_sign_negative()
                        && got.abs() >= f32::MAX * (1.0 - 1e-6)
                };
                if row(0) != (tiny * (16384.0 * 15.0)).to_bits()
                    || row(2) != q4_cancel.to_bits()
                    || row(3) != q4_tiny_cancel.to_bits()
                    || row(4) != (tiny * (16384.0 * 31.0)).to_bits()
                    || !unit(row(1))
                    || !unit(row(5))
                    || row(6) != cancel.to_bits()
                {
                    return Err(Error::BackendFailure(
                        format!("incorrect packed Vulkan projection at {input:08x}: {front:08x?} {tail:08x?}").into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn bench_projections(&self, bench: &mut Bench<'_>, control: &Buffer) -> Result<(), Error> {
        let [first, _, _, fourth, ..] = self.weights.plan.layers;
        let Mixer::Gdn(gdn) = first.mixer else {
            unreachable!("validated layer 0")
        };
        macro_rules! run {
            ($tensor:expr, $kind:ident, $rows:literal, $width:literal) => {{
                let tensor = $tensor;
                assert_eq!(
                    (tensor.kind, tensor.rows(), tensor.k()),
                    (Kind::$kind, $rows, $width)
                );
                self.bench_projection(
                    bench,
                    control,
                    tensor,
                    &projection_shape_labels!($kind, $rows, $width; 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 64, 128),
                )
            }};
        }
        run!(first.gate, Q4, 3584, 1024)?;
        run!(gdn.qkv, Q6, 6144, 1024)?;
        run!(gdn.out, Q4, 1024, 2048)?;
        run!(fourth.down, Q4, 1024, 3584)?;
        run!(first.down, Q6, 1024, 3584)
    }

    fn bench_projection(
        &self,
        bench: &mut Bench<'_>,
        control: &Buffer,
        matrix: Tensor,
        shapes: &[(u32, &'static str)],
    ) -> Result<(), Error> {
        let dev = &self.device;
        let rows = matrix.rows() as u32;
        let k = matrix.k() as u32;
        let block_words = match matrix.kind {
            Kind::Q4 => 36,
            Kind::Q6 => 53,
            Kind::F32 => unreachable!("validated quantized projection"),
        };
        let max_n = shapes.last().expect("projection sweep has shapes").0;
        assert!(max_n <= PROJECTION_BATCH_MAX);
        let dst = max_n * k;
        let last = dst + max_n * rows - 1;
        let scratch = Buffer::new(
            dev,
            u64::from(last + 1 + max_n * (k / 32) * PACKED_GROUP_WORDS as u32) * 4,
            STORAGE | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryClass::Device,
        )?;
        bench.prepare(dev, |cmd| {
            fill(dev, cmd, &scratch, last, 1, f32::NAN.to_bits());
            // Keep the activation distribution fixed across the shape sweep.
            for token in 0..max_n {
                fill(
                    dev,
                    cmd,
                    &scratch,
                    token * k,
                    k / 2,
                    (0.03125 + token as f32 * 0.002).to_bits(),
                );
                fill(
                    dev,
                    cmd,
                    &scratch,
                    token * k + k / 2,
                    k / 2,
                    (-0.15625f32).to_bits(),
                );
            }
        })?;
        // Projection rows contract in record::Rows::projection, a single real tensor.
        let mut push = args(&[
            0,
            0,
            0,
            0,
            k,
            rows,
            dst,
            record::word(matrix),
            rows,
            block_words,
        ]);
        push[19] = rows;
        for &(n, shape) in shapes {
            let mut push = push;
            push[1] = n;
            let (stage, variants, shader, groups) = if n == 1 {
                (
                    "matvec",
                    ["project_fenced", "project_device_timestamp"],
                    Shader::Project,
                    [rows, 1, 1],
                )
            } else {
                (
                    "gemm",
                    ["project_batch_fenced", "project_batch_device_timestamp"],
                    Shader::ProjectBatch,
                    [rows.div_ceil(32), n.div_ceil(8), 1],
                )
            };
            bench.measure(stage, variants, shape, None, |cmd| {
                self.probe_recorder(cmd, &scratch, control)
                    .dispatch(shader, push, groups);
                scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
            })?;
            if n == 1 && dev.subgroup_projection {
                bench.paired(
                    "matvec",
                    ["project_paired_fenced", "project_subgroup_paired_fenced"],
                    shape,
                    None,
                    |cmd, index| {
                        self.probe_recorder(cmd, &scratch, control).dispatch(
                            [Shader::Project, Shader::ProjectSubgroupLab][index],
                            push,
                            groups,
                        );
                        scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
                    },
                )?;
            }
            if dev.packed_dot {
                let packed = last + 1;
                bench.paired(
                    stage,
                    ["f32_paired", "packed_dot_with_activation_pack"],
                    shape,
                    None,
                    |cmd, index| {
                        let rec = self.probe_recorder(cmd, &scratch, control);
                        if index == 0 {
                            rec.dispatch(shader, push, groups);
                        } else {
                            record::activation_pack(&rec, args(&[0, n, 0, 0, k, packed]));
                            let mut push = push;
                            push[20] = packed;
                            let (shader, groups) = if n == 1 {
                                (
                                    Shader::ProjectPackedDot,
                                    record::packed_matvec_groups(rows, k),
                                )
                            } else {
                                (Shader::ProjectBatchPackedDot, groups)
                            };
                            rec.dispatch(shader, push, groups);
                        }
                        scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
                    },
                )?;
            }
        }
        self.check_projection_tails(bench, control, &scratch, push, last)
    }

    fn check_projection_tails(
        &self,
        bench: &mut Bench<'_>,
        control: &Buffer,
        scratch: &Buffer,
        mut push: [u32; 26],
        last: u32,
    ) -> Result<(), Error> {
        const FIRST: usize = 3;
        const TAIL_ROWS: usize = 35;
        const STRIDE: usize = 64;
        const TOKENS: usize = 16;
        const MIN_N: usize = 2;
        const MAX_N: usize = 9;
        const CANARY: u32 = 0x7fc0_cafe;
        const SLOT_WORDS: usize = TOKENS * STRIDE + 2;
        const TAIL_PROBES: usize = 1 + MAX_N - MIN_N;
        const SPLIT_PROBE: usize = (1 + TAIL_PROBES) * SLOT_WORDS;
        const PROBE_WORDS: usize = SPLIT_PROBE + SLOT_WORDS;
        const FIRST_BANK: usize = 17;
        const SECOND_BANK: usize = TAIL_ROWS - FIRST_BANK;
        const SPLIT_N: usize = 3;

        let dev = &self.device;
        let start = push[6];
        assert!(start + PROBE_WORDS as u32 <= last);
        let probe_bytes = PROBE_WORDS * size_of::<u32>();
        let read_bytes = probe_bytes + size_of::<u32>();
        let readback = Buffer::new(
            dev,
            read_bytes as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryClass::Host,
        )?;
        bench.prepare(dev, |cmd| {
            fill(dev, cmd, scratch, start, PROBE_WORDS as u32, CANARY);
            scratch_barrier(dev, cmd, TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
            let rec = self.probe_recorder(cmd, scratch, control);
            // First dispatch is the bitwise reference: full tiles on both axes
            // from token zero. The other dispatches cross row and token tails.
            for (slot, n) in std::iter::once(TOKENS).chain(MIN_N..=MAX_N).enumerate() {
                let (first, rows) = if slot == 0 {
                    (0, STRIDE)
                } else {
                    (FIRST, TAIL_ROWS)
                };
                push[1] = (first + n) as u32;
                push[2] = first as u32;
                push[5] = STRIDE as u32;
                push[6] = start + (slot * SLOT_WORDS + 1) as u32;
                push[8] = rows as u32;
                push[19] = rows as u32;
                rec.dispatch(
                    Shader::ProjectBatch,
                    push,
                    [rows.div_ceil(32) as u32, n.div_ceil(8) as u32, 1],
                );
            }
            // Split inside a 32-row tile, with unequal token strides and
            // a gap between banks. Both tensors view the same original weights.
            push[1] = (FIRST + SPLIT_N) as u32;
            push[5] = FIRST_BANK as u32;
            push[6] = start + (SPLIT_PROBE + 1) as u32;
            push[8] = FIRST_BANK as u32;
            push[10] = push[7] + FIRST_BANK as u32 * (push[4] / 256) * push[9];
            push[11] = SECOND_BANK as u32;
            push[12] = push[9];
            push[21] = push[6] + (SLOT_WORDS / 2) as u32;
            rec.dispatch(
                Shader::ProjectBatch,
                push,
                [TAIL_ROWS.div_ceil(32) as u32, 1, 1],
            );
            scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
            let regions = [
                vk::BufferCopy::default()
                    .src_offset(u64::from(start) * 4)
                    .size(probe_bytes as u64),
                // Earlier timed shapes cannot reach the final word of the
                // largest shape, and the tail check does not overwrite it.
                vk::BufferCopy::default()
                    .src_offset(u64::from(last) * 4)
                    .dst_offset(probe_bytes as u64)
                    .size(4),
            ];
            unsafe {
                dev.raw
                    .cmd_copy_buffer(cmd, scratch.handle, readback.handle, &regions);
            }
            transfer_to_host(dev, cmd);
        })?;
        // Both regions are initialized, made host-visible and fenced. Check
        // them in the mapping without allocating another host buffer.
        unsafe {
            readback.read_mapped(0, read_bytes, |bytes| {
                let (last, probes) = bytes.as_chunks::<4>().0.split_last().unwrap();
                if !f32::from_le_bytes(*last).is_finite() {
                    return Err(Error::BackendFailure(
                        "largest Vulkan projection probe did not write a finite output".into(),
                    ));
                }
                let (reference, tails) = probes.split_at(SLOT_WORDS);
                let (tails, split) = tails.split_at(TAIL_PROBES * SLOT_WORDS);
                for (case, got) in tails.chunks_exact(SLOT_WORDS).enumerate() {
                    let n = MIN_N + case;
                    for (i, &word) in got.iter().enumerate() {
                        let bits = u32::from_le_bytes(word);
                        let live = (1 + FIRST * STRIDE..1 + (FIRST + n) * STRIDE).contains(&i)
                            && (i - 1) % STRIDE < TAIL_ROWS;
                        let expected = if live { u32::from_le_bytes(reference[i]) } else { CANARY };
                        if bits != expected || (live && !f32::from_bits(expected).is_finite()) {
                            let expected_kind = if live { "finite reference" } else { "canary" };
                            return Err(Error::BackendFailure(
                                format!(
                                    "Vulkan F32 batch projection tail K={} block_words={} N={n} word {i}: got {bits:08x}, expected {expected_kind} {expected:08x}",
                                    push[4], push[9]
                                )
                                .into(),
                            ));
                        }
                    }
                }
                let (front, tail) = split.split_at(SLOT_WORDS / 2);
                for (bank, width, row) in [(front, FIRST_BANK, 0), (tail, SECOND_BANK, FIRST_BANK)] {
                    for (i, &word) in bank.iter().enumerate() {
                        let expected = if (1 + FIRST * width..1 + (FIRST + SPLIT_N) * width).contains(&i) {
                            u32::from_le_bytes(reference[1 + ((i - 1) / width) * STRIDE + row + (i - 1) % width])
                        } else {
                            CANARY
                        };
                        let bits = u32::from_le_bytes(word);
                        if bits != expected {
                            return Err(Error::BackendFailure(
                                format!("Vulkan split projection bank starting at row {row}, word {i}: {bits:08x} != {expected:08x}").into(),
                            ));
                        }
                    }
                }
                Ok(())
            })?
        }
    }

    fn bench_head(&self, bench: &mut Bench<'_>, control: &Buffer) -> Result<(), Error> {
        let dev = &self.device;
        let count = VOCAB_SIZE as u32;
        let dst = HIDDEN as u32;
        let presence = dst + count;
        let history_words = record::HISTORY_COUNT_WORDS as u32;
        let pack = presence + history_words;
        let scratch = scratch_buffer(self, pack + (HIDDEN / 32 * PACKED_GROUP_WORDS) as u32)?;
        bench.prepare(dev, |cmd| {
            fill(dev, cmd, &scratch, 0, dst / 2, (0.0625f32).to_bits());
            fill(dev, cmd, &scratch, dst / 2, dst / 2, (-0.125f32).to_bits());
            // A nonempty, sparse presence window. The tiles do not modify it.
            let live_words = (crate::sampling::WINDOW / size_of::<u32>()) as u32;
            fill(dev, cmd, &scratch, presence, history_words - live_words, 0);
            fill(
                dev,
                cmd,
                &scratch,
                pack - live_words,
                live_words,
                0x0101_0101,
            );
        })?;
        let weight = record::word(self.weights.plan.embedding);
        let greedy = SamplingPlan::new(Sampler::Greedy)?;
        let default = SamplingPlan::new(Sampler::default())?;
        for (raw, top, width, variants) in [
            (1, 0, 8, ["q6_raw_fenced", "q6_raw_device_timestamp"]),
            (
                0,
                1,
                128,
                ["q6_greedy_tiles_fenced", "q6_greedy_tiles_device_timestamp"],
            ),
            (
                0,
                20,
                128,
                ["q6_top20_tiles_fenced", "q6_top20_tiles_device_timestamp"],
            ),
        ] {
            let push = if raw == 1 {
                record::raw_head_args(weight, 0, dst)
            } else {
                let sampling = if top == 1 { greedy } else { default };
                record::ranked_head_args(weight, 0, dst, presence, sampling)
            };
            bench.measure("head", variants, "Q6_K M=248320 K=1024 N=1", None, |cmd| {
                self.probe_recorder(cmd, &scratch, control).dispatch(
                    Shader::Head,
                    push,
                    [count.div_ceil(width), 1, 1],
                );
                scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
            })?;
            if dev.subgroup_head {
                let paired = match top {
                    1 => [
                        "q6_greedy_paired_fenced",
                        "q6_greedy_subgroup_paired_fenced",
                    ],
                    20 => ["q6_top20_paired_fenced", "q6_top20_subgroup_paired_fenced"],
                    _ => ["q6_raw_paired_fenced", "q6_raw_subgroup_paired_fenced"],
                };
                bench.paired(
                    "head",
                    paired,
                    "Q6_K M=248320 K=1024 N=1",
                    None,
                    |cmd, index| {
                        self.probe_recorder(cmd, &scratch, control).dispatch(
                            [Shader::Head, Shader::HeadSubgroupLab][index],
                            push,
                            [count.div_ceil(width), 1, 1],
                        );
                        scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
                    },
                )?;
            }
            if dev.packed_dot {
                let paired = match top {
                    1 => [
                        "greedy_f32_paired",
                        "greedy_packed_dot_with_activation_pack",
                    ],
                    20 => ["top20_f32_paired", "top20_packed_dot_with_activation_pack"],
                    _ => ["raw_f32_paired", "raw_packed_dot_with_activation_pack"],
                };
                bench.paired(
                    "head",
                    paired,
                    "Q6_K M=248320 K=1024 N=1",
                    None,
                    |cmd, index| {
                        let rec = self.probe_recorder(cmd, &scratch, control);
                        let mut push = push;
                        let (shader, groups) = if index == 0 {
                            (Shader::Head, count.div_ceil(width))
                        } else {
                            let mut activation = args(&[0, 1, 0, 0, HIDDEN as u32, pack]);
                            activation[19] = if raw == 1 { 1 } else { 2 };
                            record::activation_pack(&rec, activation);
                            push[20] = pack;
                            (Shader::HeadPackedDot, record::HEAD_GROUPS as u32)
                        };
                        rec.dispatch(shader, push, [groups, 1, 1]);
                        scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
                    },
                )?;
            }
        }
        let cmd = bench.commands.begin(2, true)?;
        barrier(
            dev,
            cmd,
            COMPUTE,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        bench.commands.end(cmd)?;
        bench.commands.run(cmd)?;
        let mut error = [0; 4];
        unsafe {
            control.read(5 * 4, &mut error)?;
        }
        if error != [0; 4] {
            return Err(Error::BackendFailure(
                "nonfinite Vulkan head probe logits".into(),
            ));
        }
        Ok(())
    }

    fn bench_gdn(&self, bench: &mut Bench<'_>, control: &Buffer) -> Result<(), Error> {
        let dev = &self.device;
        let stride = (LINEAR + 2 * G_HEADS) as u32;
        let aux = (MAX_CHUNK * CONV) as u32;
        let logs = aux + MAX_CHUNK as u32 * stride;
        let state = logs + MAX_CHUNK as u32 * stride;
        let state_words = (LINEAR * G_DIM) as u32;
        let out = state + state_words;
        let tri = out + (MAX_CHUNK * LINEAR) as u32;
        let scratch = Buffer::new(
            dev,
            4 * (u64::from(tri) + GDN_TRI_WORDS as u64),
            STORAGE | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryClass::Device,
        )?;
        let readback = Buffer::new(
            dev,
            u64::from(tri - state) * 4,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryClass::Host,
        )?;
        bench.prepare(dev, |cmd| {
            for t in 0..MAX_CHUNK as u32 {
                let q = t * CONV as u32;
                let change = ((t % 5) as f32 - 2.0) * 0.002;
                for (offset, left, right) in [
                    (0, 0.01 + change, -0.017),
                    (LINEAR, -0.05, 0.047 + change),
                    (2 * LINEAR, 0.22 - change, -0.13),
                ] {
                    let pane = q + offset as u32;
                    // Select asymmetric halves within each head.
                    for head in 0..G_HEADS as u32 {
                        let start = pane + head * G_DIM as u32;
                        fill(
                            dev,
                            cmd,
                            &scratch,
                            start,
                            (G_DIM / 2) as u32,
                            left.to_bits(),
                        );
                        fill(
                            dev,
                            cmd,
                            &scratch,
                            start + (G_DIM / 2) as u32,
                            (G_DIM / 2) as u32,
                            right.to_bits(),
                        );
                    }
                }
                // Include one near-zero/underflowing decay; intervals after it
                // must not be recovered by dividing by a cumulative product.
                let g: f32 = if t == 5 { -105.0 } else { -0.035 + change };
                for (base, decay) in [(aux, g.exp()), (logs, g)] {
                    let gates = base + t * stride;
                    fill(
                        dev,
                        cmd,
                        &scratch,
                        gates + LINEAR as u32,
                        G_HEADS as u32,
                        decay.to_bits(),
                    );
                    fill(
                        dev,
                        cmd,
                        &scratch,
                        gates + (LINEAR + G_HEADS) as u32,
                        G_HEADS as u32,
                        (0.28f32 + change).to_bits(),
                    );
                }
            }
        })?;
        // Start every sample from the same nonzero warm state, outside timing.
        let reset = bench.prepare(dev, |cmd| {
            fill(
                dev,
                cmd,
                &scratch,
                state,
                state_words / 2,
                (0.005f32).to_bits(),
            );
            fill(
                dev,
                cmd,
                &scratch,
                state + state_words / 2,
                state_words / 2,
                (-0.007f32).to_bits(),
            );
            fill(dev, cmd, &scratch, out, tri - out, f32::NAN.to_bits());
        })?;
        for (n, shape) in [
            (1, "H=16 K=128 V=128 N=1"),
            (16, "H=16 K=128 V=128 N=16"),
            (32, "H=16 K=128 V=128 N=32"),
            (64, "H=16 K=128 V=128 N=64"),
        ] {
            let push = args(&[0, n, 0, 0, aux, 0, 0, 0, 0, state, out]);
            bench.measure(
                "gdn",
                ["recurrent_slabs_fenced", "recurrent_slabs_device_timestamp"],
                shape,
                Some(reset),
                |cmd| {
                    self.probe_recorder(cmd, &scratch, control).dispatch(
                        Shader::GdnRecur,
                        push,
                        [(LINEAR / 8) as u32, 1, 1],
                    );
                    scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
                },
            )?;
            if n == 1 {
                continue;
            }
            let dispatch = |cmd, index| {
                let rec = self.probe_recorder(cmd, &scratch, control);
                if index == 0 {
                    rec.dispatch(Shader::GdnRecur, push, [(LINEAR / 8) as u32, 1, 1]);
                } else {
                    let mut push = push;
                    push[4] = logs;
                    push[12] = tri;
                    record::gdn_tri_solve(&rec, push);
                }
                scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
            };
            bench.paired(
                "gdn",
                ["recurrent_slabs_paired", "triangular_paired"],
                shape,
                Some(reset),
                dispatch,
            )?;

            let words = (state_words + n * LINEAR as u32) as usize;
            let bytes = (words * 4) as u64;
            let mut expected = filled("Vulkan recurrence probe readback", words, 0u32)?;
            let mut actual = filled("Vulkan recurrence probe readback", words, 0u32)?;
            for (index, output) in [&mut expected, &mut actual].into_iter().enumerate() {
                let cmd = bench.commands.begin(0, true)?;
                dispatch(cmd, index);
                let copies = [vk::BufferCopy::default()
                    .src_offset(u64::from(state) * 4)
                    .size(bytes)];
                unsafe {
                    dev.raw
                        .cmd_copy_buffer(cmd, scratch.handle, readback.handle, &copies);
                }
                transfer_to_host(dev, cmd);
                bench.commands.end(cmd)?;
                bench.commands.run(reset)?;
                bench.commands.run(cmd)?;
                unsafe { readback.read(0, words_as_bytes_mut(output))? };
            }
            for (i, (expected, actual)) in expected.into_iter().zip(actual).enumerate() {
                let (expected, actual) = (f32::from_bits(expected), f32::from_bits(actual));
                if (expected - actual).abs() > 2e-5 + 2e-4 * expected.abs()
                    || !expected.is_finite()
                    || !actual.is_finite()
                {
                    return Err(Error::BackendFailure(
                        format!(
                            "Vulkan triangular GDN {shape} warm state/output word {i}: {actual} != {expected}"
                        )
                        .into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn bench_attention(&self, bench: &mut Bench<'_>, control: &mut Buffer) -> Result<(), Error> {
        const CONTEXT: usize = 16_384;
        const SPLITS: u32 = 8;
        let dev = &self.device;
        let k = (CHUNK * 2 * Q_HEADS * HEAD) as u32;
        let cache_words = (CONTEXT * KV_HEADS * HEAD / 2) as u32;
        let v = k + cache_words;
        let out = v + cache_words;
        let partial = out + (CHUNK * Q_HEADS * HEAD) as u32;
        let scratch = scratch_buffer(self, partial + 32 * (Q_HEADS * (HEAD + 2)) as u32)?;
        bench.prepare(dev, |cmd| {
            for head in 0..(CHUNK * Q_HEADS) as u32 {
                let q = head * (2 * HEAD) as u32;
                fill(dev, cmd, &scratch, q, HEAD as u32, (0.18f32).to_bits());
                fill(
                    dev,
                    cmd,
                    &scratch,
                    q + HEAD as u32,
                    HEAD as u32,
                    (-0.13f32).to_bits(),
                );
            }
            // Alternate finite, nonzero F16 pairs over position blocks in both heads.
            let step = (256 * HEAD / 2) as u32;
            for i in 0..cache_words / step {
                let pair = if i % 2 == 0 { 0x3400_3000 } else { 0xb000_2c00 };
                fill(dev, cmd, &scratch, k + i * step, step, pair);
                fill(dev, cmd, &scratch, v + i * step, step, pair.rotate_left(16));
            }
        })?;
        for (context, n, shape) in [
            (32, 1, "Q=8x256 KV=2x256 T=32 N=1"),
            (257, 1, "Q=8x256 KV=2x256 T=257 N=1"),
            (512, 1, "Q=8x256 KV=2x256 T=512 N=1"),
            (4096, 1, "Q=8x256 KV=2x256 T=4096 N=1"),
            (8192, 1, "Q=8x256 KV=2x256 T=8192 N=1"),
            (16_384, 1, "Q=8x256 KV=2x256 T=16384 N=1"),
            (512, CHUNK, "Q=8x256 KV=2x256 T=512 N=32"),
        ] {
            set_control(control, context - n, CONTEXT)?;
            let control = &*control;
            let tiled = n > 1;
            let mode = if tiled { 0 } else { 2 };
            let dispatch = |cmd, mode, rows_per_split, row_groups, tiles| {
                let rec = self.probe_recorder(cmd, &scratch, control);
                let push = args(&[
                    mode,
                    n as u32,
                    0,
                    0,
                    k,
                    v,
                    rows_per_split,
                    0,
                    out,
                    partial,
                    tiles,
                ]);
                rec.dispatch(
                    Shader::Attention,
                    push,
                    [KV_HEADS as u32, row_groups, tiles],
                );
                if tiles > 1 {
                    rec.compute_barrier();
                    rec.dispatch(Shader::AttentionMerge, push, [Q_HEADS as u32, 1, 1]);
                }
                scratch_barrier(dev, cmd, COMPUTE, vk::AccessFlags2::SHADER_WRITE);
            };
            for tiles in [1, SPLITS]
                .into_iter()
                .take(if tiled || context <= 128 { 1 } else { 2 })
            {
                let variants = match (tiled, tiles) {
                    (true, _) => ["prefill_q4_fenced", "prefill_q4_device_timestamp"],
                    (false, 1) => ["decode_unsplit_fenced", "decode_unsplit_device_timestamp"],
                    (false, _) => [
                        "decode_split8_merge_fenced",
                        "decode_split8_merge_device_timestamp",
                    ],
                };
                bench.measure("attention", variants, shape, None, |cmd| {
                    dispatch(cmd, mode, 0, (n as u32).div_ceil(4), tiles);
                })?;
            }
            if tiled {
                bench.paired(
                    "attention",
                    ["prefill_row_grid", "prefill_query_tile_grid"],
                    shape,
                    None,
                    |cmd, index| {
                        let n = n as u32;
                        dispatch(cmd, 0, 0, [n, n.div_ceil(4)][index], 1);
                    },
                )?;
            } else if context > 128 {
                bench.paired(
                    "attention",
                    ["decode_split8", "decode_adaptive128"],
                    shape,
                    None,
                    |cmd, index| dispatch(cmd, 2, [0, 128][index], 1, SPLITS),
                )?;
                bench.paired(
                    "attention",
                    ["cropped_prefill_unsplit", "cropped_prefill_split8"],
                    shape,
                    None,
                    |cmd, index| dispatch(cmd, 0, 0, 1, [1, SPLITS][index]),
                )?;
            }
            if !tiled && context >= 4096 {
                for (count, names) in [
                    (16, ["decode_split8_vs16", "decode_split16"]),
                    (32, ["decode_split8_vs32", "decode_split32"]),
                ] {
                    bench.paired("attention", names, shape, None, |cmd, index| {
                        dispatch(cmd, 2, 0, 1, [SPLITS, count][index]);
                    })?;
                }
            }
        }
        Ok(())
    }
}

fn args(values: &[u32]) -> [u32; 26] {
    let mut args = [0; 26];
    args[..values.len()].copy_from_slice(values);
    args
}

fn scratch_buffer(model: &Vulkan, words: u32) -> Result<Buffer, Error> {
    Buffer::new(
        &model.device,
        u64::from(words) * 4,
        STORAGE | vk::BufferUsageFlags::TRANSFER_DST,
        MemoryClass::Device,
    )
}

fn set_control(control: &mut Buffer, pos: usize, cap: usize) -> Result<(), Error> {
    let mut words = [0; CONTROL_WORDS];
    words[0] = pos as u32;
    words[1] = 9419; // Nonempty pending token for standalone decode-mode attention.
    words[4] = 1; // Allow the head's tile variants to execute.
    words[9] = cap as u32;
    unsafe { control.write(0, words_as_bytes(&words)) }
}

fn fill(dev: &Device, cmd: vk::CommandBuffer, buf: &Buffer, word: u32, words: u32, value: u32) {
    let offset = u64::from(word) * 4;
    let bytes = u64::from(words) * 4;
    debug_assert!(bytes > 0 && offset + bytes <= buf.size);
    unsafe {
        dev.raw
            .cmd_fill_buffer(cmd, buf.handle, offset, bytes, value);
    }
}

fn copy(dev: &Device, cmd: vk::CommandBuffer, src: &Buffer, dst: &Buffer, bytes: u64) {
    debug_assert!(bytes > 0 && bytes <= src.size.min(dst.size));
    let copies = [vk::BufferCopy::default().size(bytes)];
    unsafe {
        dev.raw
            .cmd_copy_buffer(cmd, src.handle, dst.handle, &copies);
    }
}

fn scratch_barrier(
    dev: &Device,
    cmd: vk::CommandBuffer,
    src: vk::PipelineStageFlags2,
    write: vk::AccessFlags2,
) {
    // Order reset fills, overlapping outputs in repeated submissions, and readback copies.
    barrier(
        dev,
        cmd,
        src,
        write,
        COMPUTE | TRANSFER,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    );
}

fn transfer_to_host(dev: &Device, cmd: vk::CommandBuffer) {
    barrier(
        dev,
        cmd,
        TRANSFER,
        vk::AccessFlags2::TRANSFER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
}

struct Bench<'a> {
    commands: Commands<3>,
    timestamps: Option<Timestamps<'a>>,
    reps: usize,
    results: Vec<KernelTiming>,
}

impl Bench<'_> {
    fn prepare(
        &mut self,
        dev: &Device,
        record: impl FnOnce(vk::CommandBuffer),
    ) -> Result<vk::CommandBuffer, Error> {
        let cmd = self.commands.begin(2, false)?;
        record(cmd);
        scratch_barrier(dev, cmd, TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
        self.commands.end(cmd)?;
        self.commands.run(cmd)?;
        Ok(cmd)
    }

    fn measure(
        &mut self,
        stage: &'static str,
        [wall, gpu]: [&'static str; 2],
        shape: &'static str,
        reset: Option<vk::CommandBuffer>,
        record: impl Fn(vk::CommandBuffer),
    ) -> Result<(), Error> {
        // Wall timings use the real queue/fence path, without query overhead.
        let cmd = self.commands.begin(0, false)?;
        record(cmd);
        self.commands.end(cmd)?;
        let samples = fenced_samples(&mut self.commands, cmd, reset, self.reps)?;
        self.results.push(KernelTiming {
            stage,
            variant: wall,
            shape,
            samples,
        });

        if let Some(query) = &self.timestamps {
            let cmd = self.commands.begin(1, false)?;
            query.begin(cmd);
            record(cmd);
            query.end(cmd);
            self.commands.end(cmd)?;
            warmup(&mut self.commands, cmd, reset)?;
            let mut samples = sample_vec(self.reps)?;
            for _ in 0..self.reps {
                let wall = run_sample(&mut self.commands, cmd, reset)?;
                let Some(elapsed) = query.read(wall)? else {
                    return Ok(());
                };
                samples.push(elapsed);
            }
            self.results.push(KernelTiming {
                stage,
                variant: gpu,
                shape,
                samples,
            });
        }
        Ok(())
    }

    fn paired(
        &mut self,
        stage: &'static str,
        variants: [&'static str; 2],
        shape: &'static str,
        reset: Option<vk::CommandBuffer>,
        record: impl Fn(vk::CommandBuffer, usize),
    ) -> Result<(), Error> {
        let mut cmds = [vk::CommandBuffer::null(); 2];
        for (index, cmd) in cmds.iter_mut().enumerate() {
            *cmd = self.commands.begin(index, false)?;
            record(*cmd, index);
            self.commands.end(*cmd)?;
        }
        let mut samples = [sample_vec(self.reps)?, sample_vec(self.reps)?];
        for rep in 0..self.reps + WARMUPS {
            for index in [rep % 2, 1 - rep % 2] {
                let elapsed = run_sample(&mut self.commands, cmds[index], reset)?;
                if rep >= WARMUPS {
                    samples[index].push(elapsed);
                }
            }
        }
        self.results
            .extend(
                variants
                    .into_iter()
                    .zip(samples)
                    .map(|(variant, samples)| KernelTiming {
                        stage,
                        variant,
                        shape,
                        samples,
                    }),
            );
        Ok(())
    }
}

fn sample_vec(reps: usize) -> Result<Vec<Duration>, Error> {
    reserved("Vulkan timing samples", reps)
}

fn warmup<const N: usize>(
    commands: &mut Commands<N>,
    cmd: vk::CommandBuffer,
    reset: Option<vk::CommandBuffer>,
) -> Result<(), Error> {
    for _ in 0..WARMUPS {
        if let Some(reset) = reset {
            commands.run(reset)?;
        }
        commands.run(cmd)?;
    }
    Ok(())
}

fn run_sample<const N: usize>(
    commands: &mut Commands<N>,
    cmd: vk::CommandBuffer,
    reset: Option<vk::CommandBuffer>,
) -> Result<Duration, Error> {
    if let Some(reset) = reset {
        commands.run(reset)?;
    }
    let begin = Instant::now();
    commands.run(cmd)?;
    Ok(begin.elapsed())
}

fn fenced_samples<const N: usize>(
    commands: &mut Commands<N>,
    cmd: vk::CommandBuffer,
    reset: Option<vk::CommandBuffer>,
    reps: usize,
) -> Result<Vec<Duration>, Error> {
    let mut samples = sample_vec(reps)?;
    warmup(commands, cmd, reset)?;
    for _ in 0..reps {
        samples.push(run_sample(commands, cmd, reset)?);
    }
    Ok(samples)
}

struct Timestamps<'a> {
    device: &'a Device,
    pool: vk::QueryPool,
    count: u32,
    mask: u64,
    period_ns: f64,
}

impl<'a> Timestamps<'a> {
    fn new(device: &'a Device) -> Result<Option<Self>, Error> {
        Self::with_count(device, 2)
    }

    fn with_count(device: &'a Device, count: u32) -> Result<Option<Self>, Error> {
        let bits = device.timestamp_valid_bits;
        if bits == 0 {
            return Ok(None);
        }
        let period_ns = f64::from(device.limits.timestamp_period);
        if bits > 64 || !period_ns.is_finite() || period_ns <= 0.0 {
            return Err(Error::BackendFailure(
                "invalid Vulkan timestamp properties".into(),
            ));
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(count);
        let pool = device.check(
            unsafe { device.raw.create_query_pool(&info, None) },
            "create kernel timestamp pool",
        )?;
        Ok(Some(Self {
            device,
            pool,
            count,
            mask: u64::MAX >> (64 - bits),
            period_ns,
        }))
    }

    fn begin(&self, cmd: vk::CommandBuffer) {
        unsafe {
            self.device
                .raw
                .cmd_reset_query_pool(cmd, self.pool, 0, self.count);
        }
        self.stamp(cmd, 0, vk::PipelineStageFlags2::TOP_OF_PIPE);
    }

    fn end(&self, cmd: vk::CommandBuffer) {
        self.stamp(cmd, 1, vk::PipelineStageFlags2::BOTTOM_OF_PIPE);
    }

    fn stamp(&self, cmd: vk::CommandBuffer, index: u32, stage: vk::PipelineStageFlags2) {
        unsafe {
            self.device
                .raw
                .cmd_write_timestamp2(cmd, stage, self.pool, index)
        };
    }

    fn read(&self, wall: Duration) -> Result<Option<Duration>, Error> {
        let mut ticks = [0; 2];
        self.read_ticks(&mut ticks)?;
        self.within_period(wall)
            .then(|| self.elapsed(ticks[0], ticks[1]))
            .transpose()
    }

    fn read_ticks(&self, ticks: &mut [u64]) -> Result<(), Error> {
        self.device.check(
            unsafe {
                self.device.raw.get_query_pool_results(
                    self.pool,
                    0,
                    ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
            },
            "read kernel timestamps",
        )
    }

    // A longer wall interval cannot rule out more than one timestamp period.
    fn within_period(&self, wall: Duration) -> bool {
        wall.as_secs_f64() * 1e9 < (self.mask as f64 + 1.0) * self.period_ns
    }

    fn elapsed(&self, begin: u64, end: u64) -> Result<Duration, Error> {
        ticks_to_duration(end.wrapping_sub(begin) & self.mask, self.period_ns)
    }
}

fn ticks_to_duration(count: u64, period_ns: f64) -> Result<Duration, Error> {
    Duration::try_from_secs_f64(count as f64 * period_ns * 1e-9)
        .map_err(|_| Error::BackendFailure("invalid Vulkan timestamp interval".into()))
}

impl Drop for Timestamps<'_> {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_query_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(shader: &'static str) -> DispatchShape {
        DispatchShape {
            shader,
            grid: [1, 1, 1],
            width: 0,
            rows: [0; 4],
            block_words: [0; 4],
        }
    }

    #[test]
    fn profile_groups_dispatches_and_converts_fractional_ticks_after_summing() {
        let mut timings = DispatchTimings::new(&[shape("z"), shape("a"), shape("z")], 2).unwrap();
        let (total, tail) = timings.record(&[250, 251, 3, 4, 12], 255, 0.375).unwrap();
        assert_eq!((total.as_nanos(), tail.as_nanos()), (7, 3));
        timings.record(&[17; 5], 255, 0.375).unwrap();
        let stages: Vec<_> = timings
            .stages
            .iter()
            .map(|stage| (stage.shader, stage.dispatches, stage.samples.as_slice()))
            .collect();
        assert_eq!(
            stages,
            [
                ("a", 1, &[Duration::from_nanos(3), Duration::ZERO][..]),
                ("z", 2, &[Duration::from_nanos(1), Duration::ZERO][..]),
            ]
        );
    }

    #[test]
    fn profile_rejects_out_of_order_stamps_even_if_each_interval_is_short() {
        let mut timings = DispatchTimings::new(&[shape("a"), shape("a")], 1).unwrap();
        let err = timings.record(&[0, 160, 100, 220], 255, 1.0).unwrap_err();
        assert!(matches!(
            err,
            Error::BackendFailure(message) if message == "Vulkan decode timestamps are not in dispatch order"
        ));
    }
}
