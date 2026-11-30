use std::sync::Arc;

use ash::vk;

use super::{
    Buffer, CONTROL_WORDS, Commands, DEFAULT_BURST, Device, MemoryClass, Pipelines, Recorder,
    Shader, VERIFY_BURST, Vulkan, VulkanSession, barrier, record, record_host_to_compute,
    words_as_bytes, words_as_bytes_mut,
};
use crate::artifact::Mixer;
use crate::model::{
    CONV, G_DIM, G_HEADS, HEAD, HIDDEN, KV_HEADS, LINEAR, Q_HEADS, ROPE_ANCHORS, ROTARY_PAIRS,
    filled, silu,
};
use crate::{Error, MAX_CONTEXT, Sampler, SessionOptions, VOCAB_SIZE};

impl Vulkan {
    pub(crate) fn verify_cache_layout(self: &Arc<Self>) -> Result<(), Error> {
        check_attention_scores(&self.device, &self.pipelines)?;
        check_attention_merge(&self.device, &self.pipelines)?;
        check_rmsnorm(&self.device, &self.pipelines)?;
        check_attention_norm(&self.device, &self.pipelines)?;
        check_convolution_history(&self.device, &self.pipelines)?;
        check_recurrence_innovation(&self.device, &self.pipelines)?;
        check_gdn_rates(&self.device, &self.pipelines)?;
        check_gdn_gate(&self.device, &self.pipelines)?;
        check_silu_products(&self.device, &self.pipelines)?;
        // Exercise both address encodings through real mixers before probing the
        // maximum capacity without running a quadratic 262k-token prefill.
        let options = SessionOptions {
            context_len: 3,
            sampler: Sampler::Greedy,
            ..SessionOptions::default()
        };
        let mut expected = filled("Vulkan cache probe logits", VOCAB_SIZE, 0.0)?;
        let mut actual = filled("Vulkan cache probe logits", VOCAB_SIZE, 0.0)?;
        for (split, output) in [(false, &mut expected), (true, &mut actual)] {
            let mut s = VulkanSession::new_inner(
                Arc::clone(self),
                options,
                None,
                DEFAULT_BURST,
                split,
                None,
            )?;
            s.append(&[9419, 1814, 198])?;
            s.logits(output)??;
        }
        if expected
            .iter()
            .zip(&actual)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(Error::BackendFailure(
                "partitioned Vulkan KV addresses changed logits".into(),
            ));
        }
        self.verify_bursts(&mut actual)?;
        let mut max = VulkanSession::new(
            Arc::clone(self),
            SessionOptions {
                context_len: MAX_CONTEXT,
                ..options
            },
        )?;
        max.check_last_cache_slot()
    }

    fn verify_bursts(self: &Arc<Self>, row: &mut [f32]) -> Result<(), Error> {
        let opts = SessionOptions {
            context_len: 15,
            ..SessionOptions::default()
        };
        let mut expected = None;
        // Alternate widths to exercise re-recording. Then replay with a
        // capacity that records splits even though every live prefix is short.
        let widths = [1, 2, 3, DEFAULT_BURST, VERIFY_BURST, 3, 3];
        for (context_len, sizes) in [
            (opts.context_len, widths.as_slice()),
            (129, &[VERIFY_BURST]),
        ] {
            let mut s = VulkanSession::new_with_bursts(
                Arc::clone(self),
                SessionOptions {
                    context_len,
                    ..opts
                },
                VERIFY_BURST,
            )?;
            for &size in sizes {
                s.clear()?;
                s.append(&[9419, 1814])?;
                let mut out = [u32::MAX; 13];
                let count = s.generate_limited(&mut out, size)?;
                if let Some(other) = expected {
                    if other != (out, count) {
                        return Err(Error::BackendFailure(
                            format!(
                                "seeded output changed for Vulkan burst size {size} at capacity {context_len}"
                            )
                            .into(),
                        ));
                    }
                } else {
                    expected = Some((out, count));
                }
            }
        }
        // Alternate raw readout and pending-token readout in one session.
        // Reuse the raw recording with a different final norm after clear.
        let mut minimal = VulkanSession::new(
            Arc::clone(self),
            SessionOptions {
                context_len: 2,
                ..opts
            },
        )?;
        for id in [9419, 1814] {
            minimal.clear()?;
            minimal.append(&[id])?;
            minimal.logits(row)??;
            let mut out = [u32::MAX];
            let count = minimal.generate(&mut out)?;
            minimal.logits(row)??;
            minimal.clear()?;
            minimal.append(&[id])?;
            if count != 1 || minimal.force_next(out[0])? != out[0] {
                return Err(Error::BackendFailure(
                    "sample-only Vulkan singleton differs from its teacher-forced replay".into(),
                ));
            }
        }
        Ok(())
    }
}

fn check_attention_scores(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    use half::f16;

    const CAPACITY: usize = 16_384;
    const SHORT: usize = 129;
    const QUERIES: usize = 7;
    const PREFILL_LANES: u32 = 32;
    const HEADS: usize = Q_HEADS / KV_HEADS;
    const WIDTH: usize = Q_HEADS * HEAD;
    // Exercise adjacent-pair reads and writes with only word alignment.
    const Q: usize = 1;
    const K: usize = Q + 2 * QUERIES * WIDTH;
    const V: usize = K + CAPACITY * HEAD / 2;
    const OUT: usize = V + CAPACITY * HEAD / 2;
    const PARTIALS: usize = OUT + QUERIES * WIDTH;
    const SPLITS: usize = 8;
    const WORDS: usize = PARTIALS + SPLITS * Q_HEADS * (HEAD + 2);
    const CANARY: u32 = 0xcafe_babe;
    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(dev, (WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut commands = Commands::<1>::new(dev, 1)?;
    let mut data = filled("Vulkan attention score probe", WORDS, 0_u32)?;
    let mut dispatch = |data: &mut [u32], position, count: usize, splits| -> Result<(), Error> {
        let mut status = [0; CONTROL_WORDS];
        status[0] = position as u32;
        status[9] = CAPACITY as u32;
        data[OUT..PARTIALS].fill(CANARY);
        unsafe {
            let live = (position + count) * HEAD / 2;
            for range in [Q..K, K..K + live, V..V + live, OUT..PARTIALS] {
                arena.write((range.start * 4) as u64, words_as_bytes(&data[range]))?;
            }
            control.write(0, words_as_bytes(&status))?;
        }
        let cmd = commands.begin(0, true)?;
        record_host_to_compute(dev, cmd);
        let rec = Recorder::new(
            pipelines,
            cmd,
            [arena.address, arena.address, control.address],
        );
        let mut args = [0; 26];
        args[1] = count as u32;
        args[3] = Q as u32;
        args[4] = K as u32;
        args[5] = V as u32;
        args[8] = OUT as u32;
        args[9] = PARTIALS as u32;
        args[10] = splits as u32;
        rec.dispatch(
            Shader::Attention,
            args,
            [1, count.div_ceil(4) as u32, splits as u32],
        );
        if splits > 1 {
            rec.compute_barrier();
            rec.dispatch(Shader::AttentionMerge, args, [HEADS as u32, 1, 1]);
        }
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        commands.end(cmd)?;
        commands.run(cmd)?;
        let output = &mut data[OUT..PARTIALS];
        unsafe { arena.read((OUT * 4) as u64, words_as_bytes_mut(output))? };
        if output[count * WIDTH..].iter().any(|&word| word != CANARY) {
            return Err(Error::BackendFailure(
                "Vulkan attention wrote beyond the live query rows".into(),
            ));
        }
        Ok(())
    };
    let tail_gates = [-90.0_f32, -96.0, -98.0, -87.5];
    for token in 0..QUERIES {
        for (head, q) in [1.0, f32::MAX, -f32::MAX, f32::NAN].into_iter().enumerate() {
            data[Q + (token * Q_HEADS + head) * 2 * HEAD] = q.to_bits();
        }
        data[Q + (token * Q_HEADS + 1) * 2 * HEAD + 1] = f32::MAX.to_bits();
        // Give the first head a contribution in every prefill reduction lane.
        for lane in 1..PREFILL_LANES as usize {
            data[Q + token * 2 * WIDTH + 2 * lane] = 1.0_f32.to_bits();
        }
        let base = Q + token * 2 * WIDTH + HEAD;
        data[base..base + tail_gates.len()].copy_from_slice(&tail_gates.map(f32::to_bits));
    }
    let value = u32::from(f16::from_f32(2.0).to_bits());
    let winner = u32::from(f16::from_f32(6.0).to_bits());
    let short_values = V + SHORT * HEAD / 2;
    data[V..short_values].fill(value | (value << 16));
    let extremes = u32::from(f16::MAX.to_bits()) | (u32::from(f16::MIN.to_bits()) << 16);
    for row in data[V..short_values].chunks_exact_mut(HEAD / 2) {
        row[..tail_gates.len() / 2].fill(extremes);
    }
    for (scale, position, count, splits) in [
        (-2.0, 1, 1, 1),
        (-2.0, 7, 1, 1),
        (-2.0, 10, 1, 1),
        (-2.0, 0, 2, 1),
        (-2.0, SHORT - QUERIES, QUERIES, 1),
        (-2.0, SHORT - 1, 1, SPLITS),
        (-32.0, 1, 1, 1),
        (-32.0, 0, 2, 1),
        (-32.0, 1, 4, 1),
        (-32.0, SHORT - 1, 1, SPLITS),
    ] {
        data[K..K + SHORT * HEAD / 2].fill(0);
        let last = position + count - 1;
        // At -2 only the raw terms overflow, including one dot with
        // opposite-signed terms. At -32 the scaled scores are invalid.
        data[K + last * HEAD / 2] =
            u32::from(f16::from_f32(scale).to_bits()) | (u32::from(f16::ONE.to_bits()) << 16);
        for lane in 1..PREFILL_LANES as usize {
            let key = (lane + 1) as f32 / 64.0;
            data[K + last * HEAD / 2 + lane] = u32::from(f16::from_f32(key).to_bits());
        }
        let final_values = V + last * HEAD / 2 + tail_gates.len() / 2..V + (last + 1) * HEAD / 2;
        data[final_values.clone()].fill(winner | (winner << 16));
        dispatch(&mut data, position, count, splits)?;
        data[final_values].fill(value | (value << 16));
        let output = &data[OUT..PARTIALS];
        for (token, row) in output[..count * WIDTH].chunks_exact(WIDTH).enumerate() {
            for (head, values) in row[..HEADS * HEAD].chunks_exact(HEAD).enumerate() {
                let final_key_live = token + 1 == count;
                let invalid = head == 3 || (scale == -32.0 && head != 0 && final_key_live);
                for (col, &bits) in values.iter().enumerate() {
                    let got = f64::from(f32::from_bits(bits));
                    let expected = if col < tail_gates.len() {
                        let value = if col % 2 == 0 { f16::MAX } else { f16::MIN }.to_f64();
                        let gate = if head == 0 {
                            f64::from(tail_gates[col])
                        } else {
                            0.0
                        };
                        value / (1.0 + (-gate).exp())
                    } else if final_key_live && head == 0 {
                        let additional_dot = f64::from((2..=PREFILL_LANES).sum::<u32>()) / 64.0;
                        let weight = ((f64::from(scale) + additional_dot) / 16.0).exp();
                        1.0 + 2.0 * weight / (last as f64 + weight)
                    } else if final_key_live && head == 2 {
                        3.0
                    } else {
                        1.0
                    };
                    let matches = if invalid {
                        got.is_nan()
                    } else {
                        let tolerance = if head == 0 && col < tail_gates.len() {
                            1e-5
                        } else {
                            2e-6
                        };
                        got.is_finite() && (got - expected).abs() <= tolerance * expected.abs()
                    };
                    if !matches {
                        return Err(Error::BackendFailure(
                            format!("Vulkan attention score check failed at position {position}, token {token}, head {head}, component {col}, splits {splits}: {got} != {expected} (expect NaN: {invalid})").into(),
                        ));
                    }
                }
            }
        }
    }
    // At -97, the weight itself is subnormal but the largest F16 values
    // still produce normal outputs. At -103, a unit F16 value rounds to
    // one subnormal unit before the gate; rounding it before halving
    // erases an output whose correctly rounded magnitude is one unit.
    data[Q..K].fill(0);
    for token in 0..QUERIES {
        for (head, q) in [16.0_f32, -16.0, 0.0, 16.0].into_iter().enumerate() {
            data[Q + (token * Q_HEADS + head) * 2 * HEAD] = q.to_bits();
        }
    }
    let positions = [
        (1, 1, 0, 1, 1),
        (1, 1, 1, 0, 1),
        (8, 1, 8, 0, 1),
        (3, 2, 0, 4, 1),
        (3, 2, 4, 0, 1),
        (128, 1, 0, 128, SPLITS),
        (128, 1, 128, 0, SPLITS),
    ];
    for (position, count, winner, contributor, splits) in positions {
        for (gap, values) in [
            (97.0, [f16::MAX, f16::MIN]),
            (103.0, [f16::ONE, f16::NEG_ONE]),
        ] {
            data[K..K + SHORT * HEAD / 2].fill(0);
            data[V..short_values].fill(0);
            data[K + winner * HEAD / 2] = u32::from(f16::from_f32(gap).to_bits());
            data[V + contributor * HEAD / 2] =
                u32::from(values[0].to_bits()) | (u32::from(values[1].to_bits()) << 16);
            dispatch(&mut data, position, count, splits)?;
            let weight = (-f64::from(gap)).exp();
            let others = (position + count - 1) as f64;
            let normalized = [
                weight / (1.0 + others * weight),
                1.0 / (others + weight),
                1.0 / (others + 1.0),
                weight / (1.0 + others * weight),
            ];
            let row = OUT + (count - 1) * WIDTH;
            for (head, weight) in normalized.into_iter().enumerate() {
                for (col, value) in values.into_iter().enumerate() {
                    let bits = data[row + head * HEAD + col];
                    let got = f64::from(f32::from_bits(bits));
                    let expected = 0.5 * weight * value.to_f64();
                    let matches = if expected.abs() < f64::from(f32::MIN_POSITIVE) {
                        bits == (expected as f32).to_bits()
                    } else {
                        got.is_finite() && (got - expected).abs() <= 4e-5 * expected.abs()
                    };
                    if !matches {
                        return Err(Error::BackendFailure(
                            format!("Vulkan attention weight tail at {position}+{count}, gap {gap}, winner {winner}, contributor {contributor}, head {head}, component {col}: {got} != {expected}").into(),
                        ));
                    }
                }
            }
        }
    }

    // Each split contributes less than the smallest normal F32 numerator,
    // but their sum survives both normalization and the 0.5 output gate.
    const SPLIT_GAP: f32 = 102.0;
    let low_key = u32::from(f16::from_f32(-SPLIT_GAP).to_bits());
    let mass = f64::from(-SPLIT_GAP).exp() * (SHORT - 1) as f64;
    for winner in [0, SHORT - 1] {
        for slot in 0..SHORT {
            data[K + slot * HEAD / 2] = if slot == winner { 0 } else { low_key };
            data[V + slot * HEAD / 2] = if slot == winner { 0 } else { extremes };
        }
        dispatch(&mut data, SHORT - 1, 1, SPLITS)?;
        for (col, value) in [f16::MAX, f16::MIN].into_iter().enumerate() {
            let expected = 0.5 * value.to_f64() * mass / (1.0 + mass);
            let got = f64::from(f32::from_bits(data[OUT + col]));
            if !got.is_finite() || (got - expected).abs() > 4e-5 * expected.abs() {
                return Err(Error::BackendFailure(
                    format!("Vulkan split attention lost tiny tile contributions (winner {winner}, component {col}): {got} != {expected}").into(),
                ));
            }
        }
    }
    // Many individually invisible values can produce a nonzero subnormal.
    // Put the peak before the low keys in each split so their per-key
    // exponential cannot be deferred until the split merge.
    for (count, splits, gap) in [(1, 1, 124.0_f32), (2, 1, 124.0), (1, SPLITS, 121.0)] {
        let low = u32::from(f16::from_f32(-gap).to_bits());
        for slot in 0..CAPACITY {
            let peak = slot % (CAPACITY / splits) == 0;
            data[K + slot * HEAD / 2] = if peak { 0 } else { low };
            data[V + slot * HEAD / 2] = if peak { 0 } else { extremes };
        }
        dispatch(&mut data, CAPACITY - count, count, splits)?;
        let weight = f64::from(-gap).exp();
        let mass = (CAPACITY - splits) as f64 * weight;
        let expected = (0.5 * f16::MAX.to_f64() * mass / (splits as f64 + mass)) as f32;
        let row = OUT + (count - 1) * WIDTH;
        let got: [u32; 2] = data[row..row + 2].try_into().unwrap();
        if got != [expected, -expected].map(f32::to_bits) {
            return Err(Error::BackendFailure(
                format!(
                    "Vulkan attention lost long-prefix tail weights (count {count}, splits {splits}): {got:08x?}, expected ±{expected:e}"
                )
                .into(),
            ));
        }
    }
    Ok(())
}

fn check_attention_merge(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    const PREFIX: u32 = 129;
    const MAX_TILES: usize = 32;
    const WIDTH: usize = Q_HEADS * HEAD;
    // Query, output, and tuple bases are word-aligned but not pair-aligned.
    const Q: usize = 1;
    const OUT: usize = Q + 2 * WIDTH + 2;
    const PARTIALS: usize = OUT + WIDTH + 2;
    const TUPLE: usize = HEAD + 2;
    const WORDS: usize = PARTIALS + MAX_TILES * Q_HEADS * TUPLE;
    const CANARY: u32 = 0x3f80_0000;
    const MASS_BOOST: f32 = f32::from_bits((127 + 64) << 23);

    // Seed synthetic split tuples directly: no checkpoint contents are read.
    let mut data = filled("Vulkan split attention probe", WORDS, 0_u32)?;
    for tuple in data[PARTIALS..].chunks_exact_mut(TUPLE) {
        tuple[0] = f32::NEG_INFINITY.to_bits(); // Empty tile: (-Inf, 0, 0).
    }
    for (tile, head, peak, sum, acc) in [
        (0, 0, 0.0, 2.0, 6.0),
        (1, 0, 0.0, 1.0, 3.0),
        (31, 0, -std::f32::consts::LN_2, 2.0, 14.0),
        (0, 1, f32::NEG_INFINITY, f32::NAN, f32::NAN),
        (0, 2, 0.0, 1.0, 1.0),
        (1, 2, f32::NAN, 1.0, 1.0),
        (0, 3, 0.0, f32::INFINITY, 1.0),
        (0, 4, 0.0, f32::NAN, 1.0),
        // An invalid split must not disappear in an otherwise valid reduction.
        (0, 5, 0.0, -1.0, 1.0),
        (1, 5, 0.0, 2.0, 4.0),
        (0, 6, f32::NEG_INFINITY, 1.0, 1.0),
        (1, 6, 0.0, 1.0, 1.0),
        (8, 7, 0.0, 1.0, 4.0),
        // At F32 precision the exponential scale for this live tile is zero.
        (9, 7, -200.0, 1.0, 8.0),
        (16, 7, std::f32::consts::LN_2, 2.0, 12.0),
    ] {
        let start = PARTIALS + (tile * Q_HEADS + head) * TUPLE;
        data[start] = peak.to_bits();
        data[start + 1] = (sum * MASS_BOOST).to_bits();
        data[start + 2..start + TUPLE].fill((acc * MASS_BOOST).to_bits());
    }
    let acc_start = |tile, head| PARTIALS + (tile * Q_HEADS + head) * TUPLE + 2;
    let empty = acc_start(2, 0);
    data[empty..empty + HEAD].fill(f32::NAN.to_bits()); // Empty tiles must stay ignored.
    let underflowed = acc_start(9, 7);
    data[underflowed..underflowed + 3]
        .copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(f32::to_bits));
    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(dev, (WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut status = [0; CONTROL_WORDS];
    status[0] = PREFIX - 1;
    status[9] = PREFIX;
    unsafe {
        arena.write(0, words_as_bytes(&data))?;
        control.write(0, words_as_bytes(&status))?;
    }
    let mut commands = Commands::<1>::new(dev, 1)?;
    for tiles in [2, 8, 9, 17, MAX_TILES] {
        let expected = if tiles == MAX_TILES { 2.0 } else { 1.5 };
        let results = &mut data[OUT - 1..=OUT + WIDTH];
        results.fill(CANARY);
        let offset = ((OUT - 1) * 4) as u64;
        unsafe { arena.write(offset, words_as_bytes(results))? };
        let cmd = commands.begin(0, true)?;
        record_host_to_compute(dev, cmd);
        let rec = Recorder::new(
            pipelines,
            cmd,
            [arena.address, arena.address, control.address],
        );
        let mut args = [0; 26];
        args[1] = 1;
        args[3] = Q as u32;
        args[8] = OUT as u32;
        args[9] = PARTIALS as u32;
        args[10] = tiles as u32;
        rec.dispatch(Shader::AttentionMerge, args, [Q_HEADS as u32, 1, 1]);
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        commands.end(cmd)?;
        commands.run(cmd)?;
        unsafe { arena.read(offset, words_as_bytes_mut(results))? };
        if results[0] != CANARY || results[WIDTH + 1] != CANARY {
            return Err(Error::BackendFailure(
                "Vulkan split attention wrote outside the live query".into(),
            ));
        }
        for (i, &bits) in results[1..=WIDTH].iter().enumerate() {
            let value = f32::from_bits(bits);
            let correct = match i / HEAD {
                0 => (value - expected).abs() <= 2e-6,
                7 if tiles == 9 => (value - 2.0).abs() <= 2e-6,
                7 if tiles >= 17 && i % HEAD >= 3 => (value - 2.8).abs() <= 2e-6,
                _ => value.is_nan(),
            };
            if !correct {
                return Err(Error::BackendFailure(
                    format!(
                        "incorrect Vulkan split attention output for {tiles} tiles at component {i}: {bits:08x}"
                    )
                    .into(),
                ));
            }
        }
    }
    Ok(())
}

fn check_rmsnorm(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    const ROWS: usize = 7;
    const SRC: usize = HIDDEN;
    const RESIDUAL: usize = SRC + ROWS * HIDDEN;
    const OUT: usize = RESIDUAL + ROWS * HIDDEN;
    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(
        dev,
        ((OUT + ROWS * HIDDEN) * 4) as u64,
        bda,
        MemoryClass::Host,
    )?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut commands = Commands::<1>::new(dev, 1)?;
    let mut data = filled("Vulkan RMSNorm probe input", OUT, 0_u32)?;
    let mut output = filled("Vulkan RMSNorm probe output", ROWS * HIDDEN, 0_u32)?;
    for col in 0..HIDDEN {
        data[col] = if col % 2 == 0 { 0.5_f32 } else { -1.5_f32 }.to_bits();
        data[SRC + col] = ((col % 17) as f32 / 4.0 - 2.0).to_bits();
        data[RESIDUAL + col] = ((col % 7) as f32 / 8.0).to_bits();
        // Each square fits, but their sum would overflow.
        data[SRC + HIDDEN + col] = if col % 2 == 0 { 1e19_f32 } else { -1e19_f32 }.to_bits();
        // The inverse of a dense maximum-magnitude row is subnormal.
        data[SRC + 2 * HIDDEN + col] = f32::MAX.to_bits();
    }
    // Its normalized value is normal, but scaling the input first would
    // produce a subnormal intermediate.
    data[SRC + HIDDEN] = 3e-18_f32.to_bits();
    // A single square overflows, even though the other values are small.
    data[SRC + 3 * HIDDEN] = (-f32::MAX).to_bits();
    data[SRC + 3 * HIDDEN + 1] = 3.0_f32.to_bits();
    // A shrinking inverse can zero a component before a large learned gain.
    let gain_col = HIDDEN - 1;
    data[gain_col] = 2.0_f32.powi(126).to_bits();
    data[SRC + 4 * HIDDEN..][..4].fill(2.0_f32.powi(36).to_bits());
    data[SRC + 4 * HIDDEN + gain_col] = f32::MIN_POSITIVE.to_bits();
    // Also lose the same component in the first product of the overflow retry.
    data[SRC + 5 * HIDDEN..][..HIDDEN].fill(f32::MAX.to_bits());
    data[SRC + 5 * HIDDEN + gain_col] = (8.0 * f32::MIN_POSITIVE).to_bits();

    // Flush-to-zero must not erase a normal weighted output when either
    // operand starts subnormal. Reserve a gain column for this case;
    // the other rows keep a zero activation there.
    let tiny_gain_col = HIDDEN - 2;
    data[tiny_gain_col] = 0x0040_0000;
    for row in 0..ROWS - 1 {
        data[SRC + row * HIDDEN + tiny_gain_col] = 0;
        data[RESIDUAL + row * HIDDEN + tiny_gain_col] = 0;
    }
    let last = (ROWS - 1) * HIDDEN;
    data[SRC + last] = 0x0040_0000;
    data[SRC + last + 2] = 0x0060_0000;
    data[SRC + last + tiny_gain_col] = 0.004_f32.to_bits();
    data[SRC + last + gain_col] = f32::MIN_POSITIVE.to_bits();
    // Exercise a subnormal sum, a normal sum from two subnormals, and
    // exact cancellation down to a subnormal with the large gain.
    data[RESIDUAL + last] = 0x0020_0000;
    data[RESIDUAL + last + 2] = 0x0060_0000;
    data[RESIDUAL + last + gain_col] = (-f32::MIN_POSITIVE.next_up()).to_bits();
    let mut status = [0; CONTROL_WORDS];
    status[9] = ROWS as u32;
    unsafe { control.write(0, words_as_bytes(&status))? };
    for shader in [Shader::Norm, Shader::ResidualNormLab, Shader::Element] {
        unsafe { arena.write(0, words_as_bytes(&data))? };
        let cmd = commands.begin(0, true)?;
        record_host_to_compute(dev, cmd);
        let rec = Recorder::new(
            pipelines,
            cmd,
            [arena.address, arena.address, control.address],
        );
        let mut args = [0; 26];
        args[1] = ROWS as u32;
        let norm = if matches!(shader, Shader::Element) {
            // Also exercise the unfused production residual -> norm pair.
            args[4..7].copy_from_slice(&[SRC as u32, RESIDUAL as u32, HIDDEN as u32]);
            rec.dispatch(shader, args, [(HIDDEN / 128) as u32, ROWS as u32, 1]);
            rec.compute_barrier();
            Shader::Norm
        } else {
            shader
        };
        args[3..9].copy_from_slice(&[SRC as u32, OUT as u32, HIDDEN as u32, 0, 0, RESIDUAL as u32]);
        rec.dispatch(norm, args, [1, ROWS as u32, 1]);
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        commands.end(cmd)?;
        commands.run(cmd)?;
        unsafe { arena.read((OUT * 4) as u64, words_as_bytes_mut(&mut output))? };
        for (row, actual) in output.chunks_exact(HIDDEN).enumerate() {
            let value = |col| {
                let i = row * HIDDEN + col;
                let x = f32::from_bits(data[SRC + i]);
                f64::from(if !matches!(shader, Shader::Norm) {
                    x + f32::from_bits(data[RESIDUAL + i])
                } else {
                    x
                })
            };
            let sum = (0..HIDDEN).map(|col| value(col).powi(2)).sum::<f64>();
            let inverse = (sum / HIDDEN as f64 + 1e-6).sqrt().recip();
            for (col, &bits) in actual.iter().enumerate() {
                let got = f64::from(f32::from_bits(bits));
                let expected = value(col) * inverse * f64::from(f32::from_bits(data[col]));
                let tolerance = 4e-6 * expected.abs().max(f64::from(f32::MIN_POSITIVE));
                if !got.is_finite() || (got - expected).abs() > tolerance {
                    return Err(Error::BackendFailure(
                        format!(
                            "Vulkan {} row {row}, component {col}: {got} != {expected}",
                            shader.name()
                        )
                        .into(),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_gdn_gate(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    const HEADS: usize = 3;
    const GATES: usize = G_DIM;
    const OUTPUT: usize = GATES + HEADS * G_DIM;
    let mut gain = [1.0_f32; G_DIM];
    gain[1] = 0.0001;
    gain[2] = f32::from_bits(0x0040_0000);
    gain[4..11].fill(f32::MAX);
    gain[9] = 0.5;
    let mut source = [[0.0; G_DIM]; HEADS];
    let mut gates = [[0.0; G_DIM]; HEADS];
    source[0][1..3].copy_from_slice(&[f32::from_bits(1), 1e-5]);
    gates[0][1..3].fill(f32::MAX);
    source[1][4..8].copy_from_slice(&[1.0, -1.0, 1.0, 1.0]);
    gates[1][4..8].copy_from_slice(&[-10.0, -182.0, f32::from_bits(1), 0.0]);
    source[1][8] = 1.0;
    gates[1][8] = -190.0;
    source[1][10] = 1.0;
    gates[1][10] = f32::MAX;
    source[2][0] = f32::MAX;
    source[2][9] = 4.0 * f32::MIN_POSITIVE;
    gates[2][9] = f32::MAX;
    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(
        dev,
        ((OUTPUT + HEADS * G_DIM) * 4) as u64,
        bda,
        MemoryClass::Host,
    )?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut initial = [0_u32; CONTROL_WORDS];
    initial[9] = 1;
    let gate_data = gates.map(|head| head.map(f32::to_bits));
    let mut input_data = source.map(|head| head.map(f32::to_bits));
    unsafe {
        control.write(0, words_as_bytes(&initial))?;
        arena.write(0, words_as_bytes(&gain.map(f32::to_bits)))?;
        arena.write((GATES * 4) as u64, words_as_bytes(gate_data.as_flattened()))?;
        arena.write(
            (OUTPUT * 4) as u64,
            words_as_bytes(input_data.as_flattened()),
        )?;
    }
    let mut commands = Commands::<1>::new(dev, 1)?;
    let cmd = commands.begin(0, true)?;
    record_host_to_compute(dev, cmd);
    let rec = Recorder::new(
        pipelines,
        cmd,
        [arena.address, arena.address, control.address],
    );
    let mut args = [0; 26];
    args[1] = 1;
    args[4] = GATES as u32;
    args[10] = OUTPUT as u32;
    rec.dispatch(Shader::GdnGate, args, [HEADS as u32, 1, 1]);
    barrier(
        dev,
        cmd,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    commands.end(cmd)?;
    commands.run(cmd)?;
    unsafe {
        arena.read(
            (OUTPUT * 4) as u64,
            words_as_bytes_mut(input_data.as_flattened_mut()),
        )?;
    }
    for (head, got) in input_data.iter().enumerate() {
        let row = &source[head];
        let sum = row.iter().map(|&y| f64::from(y).powi(2)).sum::<f64>();
        let inv = (sum / G_DIM as f64 + 1e-6).sqrt().recip();
        for (lane, &bits) in got.iter().enumerate() {
            let z = f64::from(gates[head][lane]);
            let expected =
                f64::from(row[lane]) * inv * f64::from(gain[lane]) * z / (1.0 + (-z).exp());
            let actual = f32::from_bits(bits);
            let rounded = expected as f32;
            let same = if rounded.is_infinite() {
                actual == rounded
            } else if rounded.is_subnormal() {
                bits.abs_diff(rounded.to_bits()) <= 1
            } else {
                (f64::from(actual) - expected).abs() <= 3e-5 * expected.abs()
            };
            if !same {
                return Err(Error::BackendFailure(
                    format!(
                        "Vulkan gated readout head {head}, lane {lane}: {actual} != {expected}"
                    )
                    .into(),
                ));
            }
        }
    }
    Ok(())
}

fn check_attention_norm(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    const ROTARY_REAL: usize = ROTARY_PAIRS - 1;
    const ROTARY_IMAG: usize = ROTARY_REAL + ROTARY_PAIRS;
    const ROWS: usize = 7;
    // A distinct angle in each slot catches swaps within and between packed words.
    let phase = |row: usize, dim: usize| {
        if dim == ROTARY_REAL && row >= 4 {
            return if row == 6 {
                [1.0, 0.0]
            } else {
                [std::f32::consts::FRAC_1_SQRT_2; 2]
            };
        }
        let (sin, cos) = ((row * ROTARY_PAIRS + dim + 1) as f32 * 0.03125).sin_cos();
        [cos, sin]
    };
    const GAIN_COL: usize = 65;
    const Q_STRIDE: usize = 2 * Q_HEADS * HEAD;
    const KV_STRIDE: usize = 2 * KV_HEADS * HEAD;
    const Q: usize = HEAD;
    const KV: usize = Q + ROWS * Q_STRIDE;
    const KCACHE: usize = KV + ROWS * KV_STRIDE;
    const VCACHE: usize = KCACHE + ROWS * HEAD / 2;
    const ROPE: usize = VCACHE + ROWS * HEAD / 2;
    const WORDS: usize = ROPE + (ROPE_ANCHORS + ROWS) * 2 * ROTARY_PAIRS;
    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(dev, (WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut commands = Commands::<1>::new(dev, 1)?;
    let mut data = filled("Vulkan attention norm probe", WORDS, 0_u32)?;
    // The last three rows isolate finite rotated outputs, cancellation
    // with genuine overflow in the other channel, and a tiny axis partner.
    let value = |row, col| match (row, col) {
        (0..=3, ROTARY_REAL | ROTARY_IMAG) => 0.0,
        (4, ROTARY_REAL) => 4096.0,
        (4, 0) => 3000.0,
        (5, ROTARY_REAL | ROTARY_IMAG) | (6, ROTARY_REAL) => f32::MAX,
        (6, ROTARY_IMAG) => f32::MIN_POSITIVE,
        (4.., _) => 0.0,
        (0..=1, GAIN_COL) => 2.0_f32.powi(-120),
        (2, GAIN_COL) => 8.0 * f32::MIN_POSITIVE,
        (3, 0) => 2.0_f32.powi(36),
        (3, GAIN_COL) => f32::MIN_POSITIVE,
        (3, _) => 0.0,
        (0, _) => (col % 17) as f32 / 4.0 - 2.0,
        (1, 64) => 3e-18,
        (1, _) => {
            if col % 3 == 0 {
                -1e19
            } else {
                1e19
            }
        }
        _ => {
            if col % 5 == 0 {
                -f32::MAX
            } else {
                f32::MAX
            }
        }
    };
    for col in 0..HEAD {
        data[col] = match col {
            ROTARY_REAL | ROTARY_IMAG => f32::MAX / 10.0,
            GAIN_COL => 2.0_f32.powi(126),
            _ if (ROTARY_PAIRS..2 * ROTARY_PAIRS).contains(&col) && col % 2 == 0 => 0.75,
            _ if col % 2 == 0 => 0.5,
            _ => 1.5,
        }
        .to_bits();
        for row in 0..ROWS {
            let x = value(row, col).to_bits();
            data[Q + row * Q_STRIDE + col] = x;
            data[KV + row * KV_STRIDE + col] = x;
        }
    }
    for dim in 0..ROTARY_PAIRS {
        data[ROPE + 2 * dim] = 1.0_f32.to_bits();
        for row in 0..ROWS {
            let i = ROPE + ((ROPE_ANCHORS + row) * ROTARY_PAIRS + dim) * 2;
            data[i..i + 2].copy_from_slice(&phase(row, dim).map(f32::to_bits));
        }
    }
    let mut status = [0; CONTROL_WORDS];
    status[9] = ROWS as u32;
    unsafe {
        control.write(0, words_as_bytes(&status))?;
        arena.write(0, words_as_bytes(&data))?;
    }
    let cmd = commands.begin(0, true)?;
    record_host_to_compute(dev, cmd);
    let rec = Recorder::new(
        pipelines,
        cmd,
        [arena.address, arena.address, control.address],
    );
    let mut args = [0; 26];
    args[1] = ROWS as u32;
    args[7] = ROPE as u32;
    args[3] = Q as u32;
    rec.dispatch(Shader::AttnQuery, args, [1, ROWS as u32, 1]);
    args[3..6].copy_from_slice(&[KV as u32, KCACHE as u32, VCACHE as u32]);
    rec.dispatch(Shader::AttnKv, args, [1, ROWS as u32, 1]);
    barrier(
        dev,
        cmd,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    commands.end(cmd)?;
    commands.run(cmd)?;
    unsafe { arena.read(0, words_as_bytes_mut(&mut data[..ROPE]))? };
    for row in 0..ROWS {
        let total = (0..HEAD)
            .map(|c| f64::from(value(row, c)).powi(2))
            .sum::<f64>();
        let inverse = (total / HEAD as f64 + 1e-6).sqrt().recip();
        let normalized =
            |col| f64::from(value(row, col)) * inverse * f64::from(f32::from_bits(data[col]));
        for col in 0..HEAD {
            let unit = normalized(col);
            let expected = if col < 2 * ROTARY_PAIRS {
                let [cos, sin] = phase(row, col % ROTARY_PAIRS).map(f64::from);
                let partner = normalized(col ^ ROTARY_PAIRS);
                if col < ROTARY_PAIRS {
                    cos * unit - sin * partner
                } else {
                    cos * unit + sin * partner
                }
            } else {
                unit
            };
            let q = f64::from(f32::from_bits(data[Q + row * Q_STRIDE + col]));
            let word = data[KCACHE + (row * HEAD + col) / 2];
            let k = half::f16::from_bits((word >> (16 * (col % 2))) as u16).to_f64();
            let packed = half::f16::from_f64(expected).to_f64();
            let (q_tolerance, k_min, k_max) = if col < 2 * ROTARY_PAIRS {
                // F32 phase composition and cancellation can move a result
                // across a half-precision rounding boundary, even near zero.
                let partner = normalized(col ^ ROTARY_PAIRS);
                let tolerance = 4e-7 * (unit.abs() + partner.abs());
                (
                    tolerance,
                    half::f16::from_f64(expected - tolerance).to_f64(),
                    half::f16::from_f64(expected + tolerance).to_f64(),
                )
            } else {
                let k_tolerance = 0.001 * packed.abs();
                (
                    4e-6 * expected.abs().max(f64::from(f32::MIN_POSITIVE)),
                    packed - k_tolerance,
                    packed + k_tolerance,
                )
            };
            let q_expected = expected as f32;
            let overflow_fixture = row >= 4 && matches!(col, ROTARY_REAL | ROTARY_IMAG);
            let q_tolerance = if overflow_fixture {
                4e-6 * expected.abs()
            } else {
                q_tolerance
            };
            let q_matches = if q_expected.is_infinite() {
                q == f64::from(q_expected)
            } else {
                q.is_finite() && (q - expected).abs() <= q_tolerance
            };
            let k_matches = if overflow_fixture {
                k == packed
            } else {
                k.is_finite() && (k_min..=k_max).contains(&k)
            };
            if !q_matches || !k_matches {
                return Err(Error::BackendFailure(
                    format!("Vulkan attention head norm row {row}, component {col}: Q={q}, K={k}, expected Q={expected}, K={packed}").into(),
                ));
            }
        }
    }
    Ok(())
}

fn check_silu_products(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    const CASES: [(f32, f32); 19] = [
        (1.5, -2.0),
        (-90.0, f32::MAX),
        (-120.0, f32::MAX),
        (-180.0, -f32::MAX),
        (-200.0, f32::MAX),
        (-120.0, f32::INFINITY),
        (f32::from_bits(1), f32::MAX),
        (f32::from_bits(0x8000_0003), -f32::MAX),
        (f32::from_bits(0x0080_0001), 0.125 * f32::MAX),
        (f32::MAX, f32::from_bits(0x8000_0001)),
        // A rounded boosted product lands exactly on a half-unit before
        // the final downscale, even though the exact product is not a tie.
        (f32::from_bits(3), 1.0 / 3.0),
        (f32::from_bits(129), f32::from_bits(0x3bfe_03f9)),
        (f32::from_bits(0x40001), f32::from_bits(0xb67f_ffc1)),
        // Exact halfway points round to an even number of subnormal units.
        (f32::from_bits(0x8000_0001), 1.0),
        (f32::from_bits(3), 1.0),
        (f32::from_bits(5), 1.0),
        (f32::from_bits(1), 16_777_216.0), // Exactly the smallest normal output.
        // A normal gate and subnormal multiplier can also produce a
        // false halfway point in the boosted product: 120.5 or -93.5.
        (120.5 / 3.0, f32::from_bits(3)),
        (93.5 / 3.0, f32::from_bits(0x8000_0003)),
    ];
    // One potentially nonzero result per quantization group lets us compare
    // the reconstructed value. Tiny results use the minimum scale.
    const WIDTH: usize = CASES.len() * 32;
    const OUT: usize = 2 * WIDTH;
    const PACK: usize = OUT + WIDTH;
    const GROUP_WORDS: usize = record::PACKED_GROUP_WORDS;
    const WORDS: usize = PACK + CASES.len() * GROUP_WORDS;
    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(dev, (WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut commands = Commands::<1>::new(dev, 1)?;
    let mut data = [0_u32; WORDS];
    for (group, (gate, factor)) in CASES.into_iter().enumerate() {
        data[group * 32] = gate.to_bits();
        data[WIDTH + group * 32] = factor.to_bits();
    }
    let mut status = [0; CONTROL_WORDS];
    status[9] = 1;
    unsafe {
        arena.write(0, words_as_bytes(&data[..OUT]))?;
        control.write(0, words_as_bytes(&status))?;
    }
    let cmd = commands.begin(0, true)?;
    record_host_to_compute(dev, cmd);
    let rec = Recorder::new(
        pipelines,
        cmd,
        [arena.address, arena.address, control.address],
    );
    let mut args = [0; 26];
    args[1] = 1;
    args[3..7].copy_from_slice(&[1, OUT as u32, 0, WIDTH as u32]);
    rec.dispatch(Shader::Element, args, [(WIDTH as u32).div_ceil(128), 1, 1]);
    let read_end = if dev.packed_dot {
        args[3..7].copy_from_slice(&[0, WIDTH as u32, PACK as u32, 0]);
        rec.dispatch(
            Shader::GatedActivationPackLab,
            args,
            [CASES.len() as u32, 1, 1],
        );
        WORDS
    } else {
        PACK
    };
    barrier(
        dev,
        cmd,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_WRITE,
        vk::PipelineStageFlags2::HOST,
        vk::AccessFlags2::HOST_READ,
    );
    commands.end(cmd)?;
    commands.run(cmd)?;
    unsafe {
        arena.read(
            (OUT * 4) as u64,
            words_as_bytes_mut(&mut data[OUT..read_end]),
        )?
    };
    for (group, (gate, factor)) in CASES.into_iter().enumerate() {
        let gate = f64::from(gate);
        let expected = (gate / (1.0 + (-gate).exp()) * f64::from(factor)) as f32;
        let agrees = |actual: f64| {
            if expected.is_finite() {
                (actual - f64::from(expected)).abs() <= 5e-5 * f64::from(expected.abs())
            } else {
                !actual.is_finite()
            }
        };
        let actual = f32::from_bits(data[OUT + group * 32]);
        let matches = if expected.abs() < f32::MIN_POSITIVE {
            actual.to_bits() == expected.to_bits()
        } else {
            agrees(f64::from(actual))
        };
        if !matches {
            return Err(Error::BackendFailure(
                format!("Vulkan SiLU product case {group}: {actual:?} != {expected:?}").into(),
            ));
        }
        if dev.packed_dot {
            let packed = &data[PACK + group * GROUP_WORDS..][..GROUP_WORDS];
            let code = packed[0] as i8;
            let scale = f32::from_bits(packed[8]);
            if !agrees(f64::from(code) * f64::from(scale)) {
                return Err(Error::BackendFailure(
                    format!(
                        "Vulkan packed SiLU product case {group}: {code} × {scale} != {expected}"
                    )
                    .into(),
                ));
            }
        }
    }
    Ok(())
}

fn check_recurrence_innovation(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    const COUNT: usize = 2;
    // Use all sixteen key lanes while keeping both K·K and Q·K equal to one.
    const ACTIVE: usize = 16;
    const COMPONENT: f32 = 0.25;
    const WIDE_KEYS: [f32; 5] = [0.375, 0.375, 0.375, 0.375, 0.5];
    const WIDE: [(f32, f32); 4] = [(1.0, 0.0), (1.0, -1.0), (0.25, -1.0), (0.0, 0.125)];
    const SMALL: f32 = f32::from_bits(245 << 23); // 2^118, below the lane bound.
    const TINY_HEAD: usize = 2 * G_DIM;
    const TINY: f32 = f32::from_bits(0x0380_0001); // Rounds if scaled down by 256.
    const LARGE_INHERITED: f32 = f32::from_bits(247 << 23); // 2^120.
    const QUERY: f32 = 0.0625;
    // The shader lays out each lane at a 16-column stride. Put the small
    // active component in the high dot, with the large ones in the low dot.
    const LANE_STRIDE: usize = 16;
    const ACTIVE_COLUMN: usize = G_DIM / 2 + 1;
    const LARGE_COLUMNS: [[usize; 2]; 2] = [[1, 1 + LANE_STRIDE], [0, LANE_STRIDE]];
    const WEAK_KEY: f32 = 1.0 / 65536.0;
    const CANCEL_HEAD: usize = 3 * G_DIM;
    const BIG: f32 = f32::from_bits(249 << 23); // 2^122
    const HUGE: f32 = 3.0 * f32::from_bits(253 << 23); // 3 * 2^126
    const TINY_TAIL: f32 = f32::from_bits(0x0400_0001);
    const SCALED_PAIR: f32 = f32::from_bits(247 << 23); // 2^120
    // (inherited state, input value, residual) for four key components of 0.5.
    const CANCELLATIONS: [([f32; 4], f32, f32); 3] = [
        // The value cancels the scaled partial on either side of the restore bound.
        ([BIG, 0.125, 0.0, 0.0], BIG * 0.5, -0.0625),
        ([HUGE, TINY_TAIL, 0.0, 0.0], HUGE * 0.5, -TINY_TAIL * 0.5),
        // The two key partials cancel each other, leaving the input value.
        (
            [SCALED_PAIR, -SCALED_PAIR * 0.5, -SCALED_PAIR * 0.5, 0.0],
            0.25,
            0.25,
        ),
    ];
    const CANCEL_QUERY: f32 = 0.0625;
    const AUX: usize = COUNT * CONV;
    const STATE: usize = AUX + COUNT * (LINEAR + 2 * G_HEADS);
    const OUT: usize = STATE + LINEAR * G_DIM;
    const SCRATCH: usize = OUT + COUNT * LINEAR;
    const WORDS: usize = SCRATCH + record::GDN_TRI_WORDS;
    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(dev, (WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut commands = Commands::<1>::new(dev, 1)?;
    let mut data = filled("Vulkan recurrence innovation probe", SCRATCH, 0_u32)?;
    let mut status = [0; CONTROL_WORDS];
    let large = 3.0 * 2.0_f32.powi(126);
    for (triangular, cold) in [(true, false), (false, true), (true, true), (false, false)] {
        status[0] = u32::from(!cold);
        status[9] = status[0] + COUNT as u32;
        unsafe { control.write(0, words_as_bytes(&status))? };
        // A new or cleared session must ignore every old matrix word.
        data[STATE..OUT].fill(if cold { 7.0_f32.to_bits() } else { 0 });
        for (row, start) in [-large, large].into_iter().enumerate() {
            if !cold {
                data[STATE + row * G_DIM..][..ACTIVE].fill((start * COMPONENT).to_bits());
            }
            data[2 * LINEAR + row] = start.to_bits();
            data[CONV + 2 * LINEAR + row] = (-start).to_bits();
        }
        for token in 0..COUNT {
            let q = token * CONV;
            data[q..][..ACTIVE].fill(COMPONENT.to_bits());
            data[q + LINEAR..][..ACTIVE].fill(COMPONENT.to_bits());
            let rate = AUX + token * (LINEAR + 2 * G_HEADS) + LINEAR;
            data[rate] = if triangular { 0 } else { 1.0_f32.to_bits() };
            data[rate + G_HEADS] = 0.25_f32.to_bits();
        }
        // A second head checks an overflowing key projection and a row
        // whose innovation itself overflows but whose state update fits.
        // The fifth key lane contributes at the original scale.
        if !triangular && !cold {
            for (row, (inherited, _)) in WIDE.into_iter().enumerate() {
                let state = &mut data[STATE + (G_DIM + row) * G_DIM..][..WIDE_KEYS.len()];
                state[..4].fill((large * inherited).to_bits());
                state[4] = if inherited != 0.0 { SMALL.to_bits() } else { 0 };
            }
            for token in 0..COUNT {
                let q = token * CONV + G_DIM;
                data[q] = 0.0625_f32.to_bits();
                data[q + LINEAR..][..WIDE_KEYS.len()].copy_from_slice(&WIDE_KEYS.map(f32::to_bits));
                for (row, (_, value)) in WIDE.into_iter().enumerate() {
                    data[q + 2 * LINEAR + row] = (large * value).to_bits();
                }
                let rate = AUX + token * (LINEAR + 2 * G_HEADS) + LINEAR + 1;
                data[rate] = 1.0_f32.to_bits();
                data[rate + G_HEADS] = 0.75_f32.to_bits();
            }
            // On the first row, large inherited components share the
            // lane with the small update. Their nonzero key products fit
            // and cancel. On the second row they sit in another lane and
            // have zero key weights.
            for (row, [positive, negative]) in LARGE_COLUMNS.into_iter().enumerate() {
                let start = STATE + (TINY_HEAD + row) * G_DIM;
                data[start + positive] = LARGE_INHERITED.to_bits();
                data[start + negative] = (-LARGE_INHERITED).to_bits();
            }
            for token in 0..COUNT {
                let q = token * CONV + TINY_HEAD;
                data[q + ACTIVE_COLUMN] = QUERY.to_bits();
                data[q + LINEAR + ACTIVE_COLUMN] = 1.0_f32.to_bits();
                for col in LARGE_COLUMNS[0] {
                    data[q + LINEAR + col] = WEAK_KEY.to_bits();
                }
                let values = if token == 0 {
                    [TINY, -TINY]
                } else {
                    [-TINY, TINY]
                };
                data[q + 2 * LINEAR..][..2].copy_from_slice(&values.map(f32::to_bits));
                let rate = AUX + token * (LINEAR + 2 * G_HEADS) + LINEAR + 2;
                data[rate] = 1.0_f32.to_bits();
                data[rate + G_HEADS] = 1.0_f32.to_bits();
            }

            for (row, (inherited, _, _)) in CANCELLATIONS.into_iter().enumerate() {
                let start = STATE + (CANCEL_HEAD + row) * G_DIM;
                data[start..][..4].copy_from_slice(&inherited.map(f32::to_bits));
            }
            for token in 0..COUNT {
                let q = token * CONV + CANCEL_HEAD;
                data[q + 3] = CANCEL_QUERY.to_bits();
                data[q + LINEAR..][..4].fill(0.5_f32.to_bits());
                for (row, (_, value, _)) in CANCELLATIONS.into_iter().enumerate() {
                    data[q + 2 * LINEAR + row] = value.to_bits();
                }
                let rate = AUX + token * (LINEAR + 2 * G_HEADS) + LINEAR + 3;
                data[rate] = 1.0_f32.to_bits();
                data[rate + G_HEADS] = if token == 0 { 1.0_f32.to_bits() } else { 0 };
            }
        }
        unsafe { arena.write(0, words_as_bytes(&data))? };
        let cmd = commands.begin(0, true)?;
        record_host_to_compute(dev, cmd);
        let rec = Recorder::new(
            pipelines,
            cmd,
            [arena.address, arena.address, control.address],
        );
        let mut args = [0; 26];
        args[1] = COUNT as u32;
        args[4] = AUX as u32;
        args[9] = STATE as u32;
        args[10] = OUT as u32;
        if triangular {
            args[12] = SCRATCH as u32;
            record::gdn_tri_solve(&rec, args);
        } else {
            rec.dispatch(Shader::GdnRecur, args, [(LINEAR / 8) as u32, 1, 1]);
        }
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        commands.end(cmd)?;
        commands.run(cmd)?;
        unsafe { arena.read((STATE * 4) as u64, words_as_bytes_mut(&mut data[STATE..]))? };
        if cold
            && data[STATE..OUT]
                .chunks_exact(G_DIM)
                .enumerate()
                .any(|(row, matrix)| {
                    let untouched = if row < 2 { &matrix[ACTIVE..] } else { matrix };
                    untouched.iter().any(|&word| f32::from_bits(word) != 0.0)
                })
        {
            return Err(Error::BackendFailure(
                format!("Vulkan cold GDN (triangular={triangular}) retained stale matrix state")
                    .into(),
            ));
        }
        for (row, start) in [-large, large].into_iter().enumerate() {
            let first = f32::from_bits(data[OUT + row]);
            let second = f32::from_bits(data[OUT + LINEAR + row]);
            let (expected_first, expected_second) = if cold {
                (start * 0.25, -start * 0.0625)
            } else {
                (start, start * 0.5)
            };
            let state = &data[STATE + row * G_DIM..][..ACTIVE];
            let expected_state = expected_second * COMPONENT;
            let bad_column = state
                .iter()
                .position(|&word| f32::from_bits(word) != expected_state);
            if first != expected_first || second != expected_second || bad_column.is_some() {
                return Err(Error::BackendFailure(
                    format!("Vulkan GDN innovation (triangular={triangular}, cold={cold}) row {row}: outputs {first}, {second}, expected {expected_first}, {expected_second}; mismatching matrix column {bad_column:?}").into(),
                ));
            }
        }
        if !triangular && !cold {
            for (row, (inherited, value)) in WIDE.into_iter().enumerate() {
                let v = f64::from(large) * f64::from(value);
                let mut state = [f64::from(large) * f64::from(inherited); WIDE_KEYS.len()];
                state[4] = if inherited != 0.0 {
                    f64::from(SMALL)
                } else {
                    0.0
                };
                let close = |bits, expected: f64| {
                    (f64::from(f32::from_bits(bits)) - expected).abs() <= 2e-6 * expected.abs()
                };
                for token in 0..COUNT {
                    let projection = state
                        .iter()
                        .zip(WIDE_KEYS)
                        .map(|(&s, k)| s * f64::from(k))
                        .sum::<f64>();
                    let delta = 0.75 * (v - projection);
                    for (s, k) in state.iter_mut().zip(WIDE_KEYS) {
                        *s += delta * f64::from(k);
                    }
                    let expected = state[0] * 0.0625;
                    let word = OUT + token * LINEAR + G_DIM + row;
                    if !close(data[word], expected) {
                        return Err(Error::BackendFailure(
                            format!("Vulkan GDN wide innovation row {row}, token {token}: {} != {expected}", f32::from_bits(data[word])).into(),
                        ));
                    }
                }
                let words = &data[STATE + (G_DIM + row) * G_DIM..][..G_DIM];
                let (active, rest) = words.split_at(state.len());
                if !active.iter().zip(state).all(|(&word, s)| close(word, s))
                    || !rest.iter().all(|&word| f32::from_bits(word) == 0.0)
                {
                    return Err(Error::BackendFailure(
                        format!("Vulkan GDN wide innovation corrupted state row {row}").into(),
                    ));
                }
            }
            for (row, value) in [TINY, -TINY].into_iter().enumerate() {
                let lane = TINY_HEAD + row;
                let state = &data[STATE + lane * G_DIM..][..G_DIM];
                let got = [data[OUT + lane], data[OUT + LINEAR + lane]].map(f32::from_bits);
                let expected = [value * QUERY, -value * QUERY];
                let [positive, negative] = LARGE_COLUMNS[row];
                let columns = [positive, negative, ACTIVE_COLUMN];
                let words = columns.map(|col| state[col]);
                if got != expected
                    || words != [LARGE_INHERITED, -LARGE_INHERITED, -value].map(f32::to_bits)
                {
                    return Err(Error::BackendFailure(
                        format!("Vulkan GDN small innovation row {row}: outputs {got:?}, expected {expected:?}, final state {words:x?}").into(),
                    ));
                }
            }
            for (row, (inherited, _, residual)) in CANCELLATIONS.into_iter().enumerate() {
                let lane = CANCEL_HEAD + row;
                let state = &data[STATE + lane * G_DIM..][..4];
                let got = [data[OUT + lane], data[OUT + LINEAR + lane]].map(f32::from_bits);
                let step = residual * 0.5;
                let expected_state = inherited.map(|before| (before + step).to_bits());
                let expected = [step * CANCEL_QUERY; COUNT];
                if got != expected || state != expected_state {
                    return Err(Error::BackendFailure(
                        format!(
                            "Vulkan GDN cross-scale cancellation row {row}: outputs {got:?}, expected {expected:?}, final state {state:x?}"
                        )
                        .into(),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_gdn_rates(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    const AUX: usize = 2 * CONV;
    const HISTORY: usize = AUX + 2 * (LINEAR + 2 * G_HEADS);
    const TAPS: usize = HISTORY + 3 * CONV;
    const A: usize = TAPS + 4 * CONV;
    const BIAS: usize = A + G_HEADS;
    const STATE: usize = BIAS + G_HEADS;
    const OUT: usize = STATE + LINEAR * G_DIM;
    const SCRATCH: usize = OUT + 2 * LINEAR;
    const WORDS: usize = SCRATCH + record::GDN_TRI_WORDS;
    let cases = [
        (88.0_f32, 2.0_f32.powi(20)),
        (112.0, -2.0_f32.powi(48)),
        (173.0, f32::MAX),
        (175.0, f32::MAX),
    ];
    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(dev, (WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut commands = Commands::<1>::new(dev, 1)?;
    let mut data = filled("Vulkan GDN rate probe", SCRATCH, 0_u32)?;
    for (head, (alpha, _)) in cases.into_iter().enumerate() {
        let row = head * G_DIM;
        // Pass the first query lane through the last tap. Keys and values
        // are zero, so the warm state can change only through its decay.
        data[row] = 1.0_f32.to_bits();
        data[TAPS + 4 * row + 3] = 1.0_f32.to_bits();
        data[A + head] = (-1.0_f32).to_bits();
        data[AUX + LINEAR + head] = alpha.to_bits();
    }
    let beta_cases = [
        (-88.0_f32, 0.0, 2.0_f32.powi(20)),
        (-112.0, 0.0, 2.0_f32.powi(48)),
        (-160.0, -f32::MAX, 3.0 * 2.0_f32.powi(126)),
    ];
    for (index, (beta, _, value)) in beta_cases.into_iter().enumerate() {
        let head = cases.len() + index;
        let row = head * G_DIM;
        // Read the initially zero second state lane. A large projection on
        // lane zero can make the unscaled residual overflow.
        for (channel, x) in [
            (row + 1, 1.0_f32),
            (LINEAR + row, 1.0),
            (LINEAR + row + 1, 1.0),
            (2 * LINEAR + row, value),
        ] {
            data[channel] = x.to_bits();
            data[TAPS + 4 * channel + 3] = 1.0_f32.to_bits();
        }
        data[AUX + LINEAR + G_HEADS + head] = beta.to_bits();
    }
    let mut status = [0; CONTROL_WORDS];
    status[0] = 1;
    let mut args = [0; 26];
    args[4..11].copy_from_slice(&[AUX, HISTORY, TAPS, A, BIAS, STATE, OUT].map(|n| n as u32));
    let q = f64::from(silu(1.0));
    let normalized_q = q / ((q * q + 1e-6) * G_DIM as f64).sqrt();
    let agrees = |observed: f64, expected: f64| {
        observed.is_finite() && (observed - expected).abs() <= 4e-5 * expected.abs()
    };
    let normalized_k = q / (2.0 * q * q + 1e-6).sqrt();
    for (count, triangular) in [(1, None), (2, Some(SCRATCH as u32))] {
        data[STATE..OUT].fill(0);
        for (head, (_, state)) in cases.into_iter().enumerate() {
            data[STATE + head * G_DIM * G_DIM] = state.to_bits();
        }
        for (index, (_, inherited, _)) in beta_cases.into_iter().enumerate() {
            data[STATE + (cases.len() + index) * G_DIM * G_DIM] = inherited.to_bits();
        }
        status[9] = 1 + count;
        unsafe {
            arena.write(0, words_as_bytes(&data[..OUT]))?;
            control.write(0, words_as_bytes(&status))?;
        }
        let cmd = commands.begin(0, true)?;
        record_host_to_compute(dev, cmd);
        let rec = Recorder::new(
            pipelines,
            cmd,
            [arena.address, arena.address, control.address],
        );
        args[1] = count;
        record::gdn_recurrence(&rec, args, triangular, count);
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        commands.end(cmd)?;
        commands.run(cmd)?;
        let end = OUT + count as usize * LINEAR;
        unsafe {
            arena.read(
                (STATE * 4) as u64,
                words_as_bytes_mut(&mut data[STATE..end]),
            )?
        };
        if triangular.is_none() {
            for (head, (alpha, state)) in cases.into_iter().enumerate() {
                let row = head * G_DIM;
                let expected = f64::from(state) * f64::from(-alpha).exp();
                let actual = f64::from(f32::from_bits(data[STATE + row * G_DIM]));
                let out = f64::from(f32::from_bits(data[OUT + row]));
                let expected_out = expected * normalized_q;
                // Shader arithmetic may flush a final subnormal readout,
                // but the inherited state must be normal and accurate.
                if !agrees(actual, expected)
                    || !out.is_finite()
                    || ((expected_out as f32).is_normal() && !agrees(out, expected_out))
                {
                    return Err(Error::BackendFailure(
                        format!("Vulkan GDN alpha {alpha}: inherited {actual}, output {out}, expected {expected}, {expected_out}").into(),
                    ));
                }
            }
        }
        for (index, (beta, inherited, value)) in beta_cases.into_iter().enumerate() {
            let row = (cases.len() + index) * G_DIM;
            // Only the first token has any Q, K, or V. The second token in
            // the triangular route has identity decay and leaves state intact.
            let expected =
                (f64::from(value) - f64::from(inherited) * normalized_k) * f64::from(beta).exp();
            let expected_state = expected * normalized_k;
            let expected_out = expected_state * normalized_q;
            let state = f64::from(f32::from_bits(data[STATE + row * G_DIM + 1]));
            let out = f64::from(f32::from_bits(data[OUT + row]));
            if !agrees(state, expected_state) || !agrees(out, expected_out) {
                return Err(Error::BackendFailure(
                    format!("Vulkan GDN beta logit {beta} (count {count}): state {state}, output {out}, expected {expected_state}, {expected_out}").into(),
                ));
            }
        }
    }
    Ok(())
}

fn check_convolution_history(dev: &Arc<Device>, pipelines: &Pipelines) -> Result<(), Error> {
    const HISTORY: usize = 1;
    const QKV: usize = HISTORY + 3 * CONV + 1;
    const AUX: usize = QKV + 4 * CONV;
    // Deliberately not a multiple of four words: taps need only word alignment.
    const TAPS: usize = AUX + 4 * (LINEAR + 2 * G_HEADS);
    const A: usize = TAPS + 4 * CONV;
    const BIAS: usize = A + G_HEADS;
    const GATE_WEIGHTS: usize = BIAS + G_HEADS;
    const GATE_OUT: usize = GATE_WEIGHTS + G_DIM;
    const WORDS: usize = GATE_OUT + 4 * LINEAR;
    const CHANNEL: usize = 2 * LINEAR;
    const TAIL_CHANNEL: usize = CHANNEL + 1;
    const EXTREME_START: usize = TAIL_CHANNEL + 1;
    const COEFFICIENTS: [f32; 4] = [1.0, -0.5, 0.25, -0.125];
    const CANARY: u32 = 0xcafe_babe;
    const BETA_TAIL: f32 = -194.25;

    let bda = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let mut arena = Buffer::new(dev, (WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut control = Buffer::new(dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?;
    let mut commands = Commands::<1>::new(dev, 1)?;
    let mut data = filled("Vulkan convolution history probe", WORDS, 0_u32)?;
    data[HISTORY - 1] = CANARY;
    data[QKV - 1] = CANARY;
    let expected_beta_tail = -(0.5 * f64::from(BETA_TAIL)).exp() * 65_536.0;
    // Distinct weights check all four tap positions across wrap and zero
    // padding. The V channel does not go through Q/K normalization.
    let taps = TAPS + 4 * CHANNEL;
    data[taps..taps + 4].copy_from_slice(&COEFFICIENTS.map(f32::to_bits));
    data[TAPS + 4 * TAIL_CHANNEL + 3] = 1.0_f32.to_bits();
    // Test finite cancellation after product or partial-sum overflow, both
    // overflow signs, a subnormal tap, and a genuinely nonfinite input.
    let hi = f32::MAX;
    let binary_gain = f32::from_bits(253 << 23); // 2^126
    let subnormal = 0.5 * f32::MIN_POSITIVE;
    let lift = 2.0_f32.powi(20);
    let normal_base = 2.0_f32.powi(-115);
    let half_subnormal_factor = 2.0_f32.powi(-75);
    let midpoint_base = 4.0 * f32::MIN_POSITIVE;
    let extreme = [
        ([2.0, 1.0, 2.0, 1.0], [hi, 1.0, -hi, 1.0], silu(2.0)),
        ([1.0; 4], [hi, hi, -hi, 1.0], hi),
        ([2.0; 4], [-hi; 4], -0.0),
        ([2.0; 4], [hi; 4], f32::INFINITY),
        (
            [2.0, f32::from_bits(1), 2.0, 1.0],
            [hi, binary_gain, -hi, 0.0],
            silu(1.0 / (1 << 23) as f32),
        ),
        ([2.0; 4], [hi, hi, -hi, -hi], 0.0),
        ([2.0, 1.0, 2.0, 1.0], [hi, f32::NAN, -hi, 1.0], f32::NAN),
        // All four products are subnormal, but together they can give a
        // normal value after SiLU. Also exercise signed subnormal storage.
        ([0.75; 4], [f32::MIN_POSITIVE; 4], 1.5 * f32::MIN_POSITIVE),
        ([0.5; 4], [f32::from_bits(1); 4], f32::from_bits(1)),
        ([0.75; 4], [-f32::from_bits(1); 4], -f32::from_bits(2)),
        // The ordinary sum is already normal without the flushed term,
        // so inspecting only the result cannot detect either lost operand.
        (
            [subnormal, 0.0, 0.0, normal_base],
            [lift, 0.0, 0.0, 1.0],
            0.5 * (lift * subnormal + normal_base),
        ),
        (
            [lift, 0.0, 0.0, normal_base],
            [-subnormal, 0.0, 0.0, 1.0],
            0.5 * (-lift * subnormal + normal_base),
        ),
        // All nonzero operands are normal. Losing the first half-unit
        // moves the dot from above the midpoint to an even tie.
        (
            [
                half_subnormal_factor,
                4.0 * half_subnormal_factor,
                0.0,
                midpoint_base,
            ],
            [half_subnormal_factor, half_subnormal_factor, 0.0, 1.0],
            0.5 * midpoint_base.next_up(),
        ),
        // A device that flushes the initial product loses a visible
        // fraction of this normal result even without an exact tie.
        (
            [0.75, 0.0, 0.0, 8.0 * f32::MIN_POSITIVE],
            [f32::MIN_POSITIVE, 0.0, 0.0, 1.0],
            4.375 * f32::MIN_POSITIVE,
        ),
    ];
    for (i, &(taps, _, _)) in extreme.iter().enumerate() {
        let base = TAPS + 4 * (EXTREME_START + i);
        data[base..base + 4].copy_from_slice(&taps.map(f32::to_bits));
    }
    let gate_weight = |col| if col == 1 { 1e38_f32 } else { 1.25 };
    let gate_input = |col| if col == 1 { -176.0_f32 } else { 1.0 };
    let qk_tap = |col| if col == 4 { 0.25_f32 } else { 1.0 };
    for col in 0..G_DIM {
        data[TAPS + 4 * col + 3] = qk_tap(col).to_bits();
        data[TAPS + 4 * (LINEAR + col) + 3] = qk_tap(col).to_bits();
        data[GATE_WEIGHTS + col] = gate_weight(col).to_bits();
    }
    let decay = [
        (-0.75_f32, 0.125_f32, [-2.0, 0.0, 0.5, 3.0]),
        (-f32::MIN_POSITIVE, f32::MAX, [f32::MAX; 4]),
        (-f32::MAX, 0.0, [-90.0, -104.0, -175.0, -80.0]),
        (0.0, f32::MAX, [f32::MAX; 4]),
        (
            -f32::from_bits(0x007f_ffff),
            0.0,
            [f32::MAX, 2.0, 3.0, f32::MAX / 16.0],
        ),
        (
            -f32::from_bits(0x0040_0000),
            f32::MAX * 0.75,
            [f32::MAX, -f32::MAX / 2.0, 0.0, f32::MAX * 0.75],
        ),
    ];
    for (head, &(a, bias, _)) in decay.iter().enumerate() {
        data[A + head] = a.to_bits();
        data[BIAS + head] = bias.to_bits();
    }
    let input = |token: usize| (token + 1) as f32 * (1.0 / 16.0);
    let tail = |token| [-90.0_f32, -91.0, -90.5, -87.5][token % 4];
    let qk = |token, col| {
        let regular = (col % 13) as f32 / 8.0;
        match token % 4 {
            0 => [f32::MAX, regular],
            1 => [regular, if col % 5 == 0 { 6e-18 } else { 2e19 }],
            2 => match col {
                // SiLU alone is subnormal, but the L2 output is normal.
                0 => [-94.0, -98.0],
                1 => [f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
                2 => [-96.0, -92.0],
                // A convolution operand is already subnormal before SiLU.
                3 => [f32::from_bits(0x0040_0000), -f32::from_bits(0x0020_0000)],
                // Two normal operands can also produce a subnormal convolution.
                4 => [f32::MIN_POSITIVE, -f32::MIN_POSITIVE],
                _ => [0.0, 0.0],
            },
            _ => [f32::MAX, 1e19],
        }
    };
    let gate = |token, col| match token % 3 {
        0 => {
            if col % 3 == 0 {
                -f32::MAX
            } else {
                f32::MAX
            }
        }
        1 => {
            if col == 0 {
                3e-18
            } else {
                -1e19
            }
        }
        _ => (col % 15) as f32 / 4.0 - 1.75,
    };
    let mut slots = [0.0_f32; 3];
    let mut position = 0usize;
    for (restart, count) in [
        (true, 1),
        (false, 2),
        (false, 2),
        (false, 4),
        (false, 1),
        (false, 3),
        (true, 2),
        (false, 1),
        (true, 3),
        (false, 1),
        (true, 4),
        (false, 1),
    ] {
        if restart {
            position = 0;
            slots.fill(0.0);
            data[HISTORY..QKV - 1].fill(f32::NAN.to_bits());
        }
        for t in 0..count {
            data[QKV + t * CONV + CHANNEL] = input(position + t).to_bits();
            data[QKV + t * CONV + TAIL_CHANNEL] = tail(position + t).to_bits();
            for (i, &(_, inputs, _)) in extreme.iter().enumerate() {
                data[QKV + t * CONV + EXTREME_START + i] = inputs[(position + t) % 4].to_bits();
            }
            let alpha = AUX + t * (LINEAR + 2 * G_HEADS) + LINEAR;
            for (head, &(_, _, inputs)) in decay.iter().enumerate() {
                data[alpha + head] = inputs[(position + t) % inputs.len()].to_bits();
            }
            data[alpha + G_HEADS] = BETA_TAIL.to_bits();
            for col in 0..G_DIM {
                let [q, k] = qk(position + t, col);
                data[QKV + t * CONV + col] = q.to_bits();
                data[QKV + t * CONV + LINEAR + col] = k.to_bits();
                data[AUX + t * (LINEAR + 2 * G_HEADS) + col] = gate_input(col).to_bits();
                data[GATE_OUT + t * LINEAR + col] = gate(position + t, col).to_bits();
            }
        }
        let mut status = [0; CONTROL_WORDS];
        status[0] = position as u32;
        status[9] = (position + count) as u32;
        unsafe {
            arena.write(0, words_as_bytes(&data))?;
            control.write(0, words_as_bytes(&status))?;
        }
        let cmd = commands.begin(0, true)?;
        record_host_to_compute(dev, cmd);
        let rec = Recorder::new(
            pipelines,
            cmd,
            [arena.address, arena.address, control.address],
        );
        let mut args = [0; 26];
        args[1] = count as u32;
        args[3..9].copy_from_slice(&[
            QKV as u32,
            AUX as u32,
            HISTORY as u32,
            TAPS as u32,
            A as u32,
            BIAS as u32,
        ]);
        rec.dispatch(
            if count == 2 {
                Shader::GdnPrepareLogLab
            } else {
                Shader::GdnPrepare
            },
            args,
            [decay.len() as u32, 1, 1],
        );
        args[10] = GATE_OUT as u32;
        args[11] = GATE_WEIGHTS as u32;
        rec.dispatch(Shader::GdnGate, args, [1, count as u32, 1]);
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        commands.end(cmd)?;
        commands.run(cmd)?;
        unsafe { arena.read(0, words_as_bytes_mut(&mut data[..TAPS]))? };
        unsafe {
            arena.read(
                (GATE_OUT * 4) as u64,
                words_as_bytes_mut(&mut data[GATE_OUT..]),
            )?
        };

        for t in 0..count {
            let token = position + t;
            let alpha = AUX + t * (LINEAR + 2 * G_HEADS) + LINEAR;
            for (head, &(a, bias, inputs)) in decay.iter().enumerate() {
                let x = f64::from(inputs[token % inputs.len()]) + f64::from(bias);
                let log_decay = f64::from(a) * (x.max(0.0) + (-x.abs()).exp().ln_1p());
                let expected = if count == 2 {
                    log_decay
                } else {
                    log_decay.exp()
                };
                let got = f64::from(f32::from_bits(data[alpha + head]));
                if !got.is_finite() || (got - expected).abs() > 8e-6 * expected.abs() {
                    return Err(Error::BackendFailure(
                        format!("Vulkan GDN decay token {token}, head {head}: {got} != {expected}")
                            .into(),
                    ));
                }
            }
            let beta_tail = f64::from(f32::from_bits(data[alpha + G_HEADS]));
            if !beta_tail.is_finite()
                || (beta_tail - expected_beta_tail).abs() > 8e-6 * expected_beta_tail.abs()
            {
                return Err(Error::BackendFailure(
                    format!(
                        "Vulkan GDN beta tail at token {token}: {beta_tail} != {expected_beta_tail}"
                    )
                    .into(),
                ));
            }
            let qk_value = |i, c| {
                let x = f64::from(qk(token, c)[i]) * f64::from(qk_tap(c));
                x / (1.0 + (-x).exp())
            };
            let qk_inverse = [0, 1].map(|i| {
                let sum = (0..G_DIM).map(|c| qk_value(i, c).powi(2)).sum::<f64>();
                (sum + 1e-6).sqrt().recip()
            });
            let gate_sum = (0..G_DIM)
                .map(|c| f64::from(gate(token, c)).powi(2))
                .sum::<f64>();
            let gate_inverse = (gate_sum / G_DIM as f64 + 1e-6).sqrt().recip();
            for col in 0..G_DIM {
                let z = f64::from(gate_input(col));
                let gated = (z / (1.0 + (-z).exp())) * f64::from(gate_weight(col));
                for (name, word, expected) in [
                    (
                        "query L2",
                        QKV + t * CONV + col,
                        qk_value(0, col) * qk_inverse[0] / (G_DIM as f64).sqrt(),
                    ),
                    (
                        "key L2",
                        QKV + t * CONV + LINEAR + col,
                        qk_value(1, col) * qk_inverse[1],
                    ),
                    (
                        "gate RMS",
                        GATE_OUT + t * LINEAR + col,
                        f64::from(gate(token, col)) * gate_inverse * gated,
                    ),
                ] {
                    let got = f64::from(f32::from_bits(data[word]));
                    let [q, k] = qk(token, col);
                    // Vulkan exp(x) allows 3 + 2|x| ULP, and the SiLU tail
                    // raises its quarter-exponent to the fourth power.
                    let tolerance = match name {
                        "query L2" if q < crate::model::SIGMOID_TAIL_THRESHOLD => 5e-5,
                        "key L2" if k < crate::model::SIGMOID_TAIL_THRESHOLD => 5e-5,
                        "gate RMS" if col == 1 => 5e-5,
                        _ => 4e-6,
                    };
                    if !got.is_finite()
                        || (got - expected).abs() > tolerance * expected.abs().max(1e-37)
                    {
                        return Err(Error::BackendFailure(
                            format!("Vulkan GDN {name} token {token}, component {col}: {got} != {expected}").into(),
                        ));
                    }
                }
            }
            let expected = silu(
                COEFFICIENTS
                    .into_iter()
                    .zip((0..4).rev())
                    .map(|(w, lag)| w * token.checked_sub(lag).map_or(0.0, input))
                    .sum(),
            );
            let got = f32::from_bits(data[QKV + t * CONV + CHANNEL]);
            if !got.is_finite() || (got - expected).abs() > 1e-6 {
                return Err(Error::BackendFailure(
                    format!(
                        "incorrect Vulkan convolution tap at token {token}: {got} != {expected}"
                    )
                    .into(),
                ));
            }
            // The inner sigmoid is subnormal, but this SiLU value is normal.
            let x = f64::from(tail(token));
            let expected = x / (1.0 + (-x).exp());
            let got = f64::from(f32::from_bits(data[QKV + t * CONV + TAIL_CHANNEL]));
            if !got.is_finite() || (got - expected).abs() > 1e-5 * expected.abs() {
                return Err(Error::BackendFailure(
                    format!("Vulkan convolution SiLU tail at token {token}: {got} != {expected}")
                        .into(),
                ));
            }
            if token % 4 == 3 {
                for (i, &(_, _, expected)) in extreme.iter().enumerate() {
                    let got = f32::from_bits(data[QKV + t * CONV + EXTREME_START + i]);
                    let matches = if expected.is_nan() {
                        got.is_nan()
                    } else if expected.is_infinite() || expected == 0.0 {
                        got == expected
                    } else if expected.abs() <= 8.0 * f32::MIN_POSITIVE {
                        got.to_bits() == expected.to_bits()
                    } else {
                        (got - expected).abs() <= 4e-6 * expected.abs()
                    };
                    if !matches {
                        return Err(Error::BackendFailure(
                            format!(
                                "Vulkan convolution extreme case {i} at token {token}: {got} != {expected}"
                            )
                            .into(),
                        ));
                    }
                }
            }
            slots[token % 3] = input(token);
        }
        if data[HISTORY - 1] != CANARY
            || data[QKV - 1] != CANARY
            || slots.iter().enumerate().any(|(slot, value)| {
                slot < position + count && data[HISTORY + slot * CONV + CHANNEL] != value.to_bits()
            })
        {
            return Err(Error::BackendFailure(
                format!("incorrect Vulkan convolution history after chunk {position}+{count}")
                    .into(),
            ));
        }
        position += count;
    }
    Ok(())
}

impl VulkanSession {
    fn check_last_cache_slot(&mut self) -> Result<(), Error> {
        const GROUPS: usize = record::ATTENTION_LAYERS * KV_HEADS;
        const PROJECTION_WORDS: u32 = (KV_HEADS * HEAD) as u32;
        let pos = (self.options.context_len - 1) as u32;
        self.write_control(0, &[pos])?;
        let dev = &self.model.device;
        let results = Buffer::new(
            dev,
            (4 * GROUPS) as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryClass::Host,
        )?;
        let cmd = self.commands.begin(0, true)?;
        let rec = self.recorder(cmd);
        let test = [0.75f32, -0.375f32];
        let projection = self.arena.logits;
        let base_bytes = u64::from(projection) * 4;
        let mut regions = [(vk::Buffer::null(), 0); GROUPS];

        unsafe {
            dev.raw.cmd_fill_buffer(
                cmd,
                self.buffer.handle,
                base_bytes,
                u64::from(PROJECTION_WORDS) * 4,
                0.125f32.to_bits(),
            );
            for (head, value) in test.into_iter().enumerate() {
                dev.raw.cmd_fill_buffer(
                    cmd,
                    self.buffer.handle,
                    base_bytes + (u64::from(PROJECTION_WORDS) + (head * HEAD) as u64) * 4,
                    (HEAD * 4) as u64,
                    value.to_bits(),
                );
            }
        }
        for layer in 0..record::ATTENTION_LAYERS {
            let [_, v] = self.arena.cache_offsets(layer);
            let buffer = if self._external_kv.is_empty() {
                self.buffer.handle
            } else {
                self._external_kv[layer * 2 + 1].handle
            };
            for head in 0..KV_HEADS {
                let last =
                    (head * self.options.context_len + pos as usize) * (HEAD / 2) + (HEAD / 2 - 1);
                let offset = (u64::from(v) + last as u64) * 4;
                regions[layer * KV_HEADS + head] = (buffer, offset);
                unsafe {
                    dev.raw.cmd_fill_buffer(cmd, buffer, offset, 4, 0);
                }
            }
        }
        self.from_host(cmd);
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
        for layer in 0..record::ATTENTION_LAYERS {
            let Mixer::Attention(attn) = self.model.weights.plan.layers[layer * 4 + 3].mixer else {
                unreachable!("validated layer order");
            };
            let args = record::cache_store_args(
                &self.arena,
                layer,
                projection,
                record::word(attn.k_norm),
                self.model.weights.rope,
                0,
                1,
            );
            rec.dispatch(Shader::AttnKv, args, [KV_HEADS as u32, 1, 1]);
        }
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        for (i, (source, offset)) in regions.into_iter().enumerate() {
            let copy = [vk::BufferCopy::default()
                .src_offset(offset)
                .dst_offset((i * 4) as u64)
                .size(4)];
            unsafe {
                dev.raw.cmd_copy_buffer(cmd, source, results.handle, &copy);
            }
        }
        barrier(
            dev,
            cmd,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        self.commands.end(cmd)?;
        self.commands.run(cmd)?;
        let mut words = [0; GROUPS];
        unsafe {
            results.read(0, words_as_bytes_mut(&mut words))?;
        }
        for (i, w) in words.into_iter().enumerate() {
            let half = u32::from(half::f16::from_f32(test[i % KV_HEADS]).to_bits());
            if w != half | (half << 16) {
                return Err(Error::BackendFailure(
                    format!("incorrect last Vulkan cache word in bank {i}: {w:08x}").into(),
                ));
            }
        }
        Ok(())
    }
}
