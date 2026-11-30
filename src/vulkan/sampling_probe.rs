use std::{num::NonZeroUsize, sync::Arc};

use ash::vk;

use super::{
    APPEND_HISTORY_FROM, Buffer, CONTROL_WORDS, Commands, Device, INPUT, MemoryClass, NATURAL_ID,
    NO_PENDING, OUTPUT, Pipelines, Recorder, Shader, append_history_from, burst_output,
    ensure_logits_readback, read_logits_row, record, record_compute_readback,
    record_host_to_compute, sync_forward_control, words_as_bytes, words_as_bytes_mut,
};
use crate::model::{HIDDEN, filled};
use crate::sampling::{TOP, WINDOW};
use crate::session::{HistoryMode, SamplingPlan, SamplingRoute, is_eos};
use crate::{
    Error, RepetitionPenalties, Sampler, SamplingOptions, VOCAB_SIZE, VulkanDevice, VulkanDeviceId,
};

const GROUPS: u32 = 9;
const TILE: u32 = 128;
const ROWS: u32 = GROUPS * TILE;
const WEIGHT_WORDS: usize = 4 * 53;
const BANK0: u32 = HIDDEN as u32 + 1;
const BANK1: u32 = BANK0 + 2 * GROUPS * TOP as u32 + 3;
const RAW: u32 = BANK1 + 2 * 2 * TOP as u32 + 3;
const COUNTS: u32 = RAW + ROWS + 3;
const RING: u32 = COUNTS + record::HISTORY_COUNT_WORDS as u32 + 1;
const WORDS: usize = RING as usize + 2 + WINDOW + 1;
const CANARY: u32 = 0xcafe_babe;
const POSITION: u32 = 7;
const EOS: u32 = 248_046;
const EVICT: u32 = 1030;

fn code(id: u32) -> i32 {
    match id {
        2 | 1029 => 8,
        71 => 7,
        129 => 6,
        260 => 4,
        515 => 2,
        8 => 0,
        5 => -3,
        _ => -24,
    }
}

fn raw_score(id: u32) -> f32 {
    code(id) as f32 * 0.25
}

fn score_key(score: f32) -> u32 {
    let bits = if score == 0.0 { 0 } else { score.to_bits() };
    if bits >> 31 == 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    }
}

fn count(history: &[u32], id: u32) -> u8 {
    let id = id as usize;
    history[id / 4].to_le_bytes()[id % 4]
}

fn change_count(history: &mut [u32], id: u32, delta: i8) {
    let id = id as usize;
    let word = &mut history[id / 4];
    let mut counts = word.to_le_bytes();
    counts[id % 4] = counts[id % 4].checked_add_signed(delta).unwrap();
    *word = u32::from_le_bytes(counts);
}

fn check(ok: bool, detail: impl FnOnce() -> String) -> Result<(), Error> {
    if ok {
        Ok(())
    } else {
        Err(Error::BackendFailure(
            format!("Vulkan sampling probe: {}", detail()).into(),
        ))
    }
}

struct Probe {
    commands: Commands<2>,
    pipelines: Pipelines,
    weights: Buffer,
    arena: Buffer,
    control: Buffer,
    readback: Buffer,
    dev: Arc<Device>,
    snapshot: Vec<u32>,
    status: [u32; CONTROL_WORDS],
    history: Vec<u32>,
}

impl Probe {
    fn new(dev: Arc<Device>) -> Result<Self, Error> {
        let bda =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let mut weights = Buffer::new(
            &dev,
            (ROWS as usize * WEIGHT_WORDS * 4) as u64,
            bda,
            MemoryClass::Host,
        )?;
        let mut encoded = filled(
            "Vulkan sampling probe Q6_K",
            ROWS as usize * WEIGHT_WORDS,
            0_u32,
        )?;
        for (id, row) in encoded.chunks_exact_mut(WEIGHT_WORDS).enumerate() {
            // GPU Q6_K: first block has a unit F16 scale and group scales of 1.
            // Only coefficient zero is paired with a nonzero activation.
            let biased = (code(id as u32) + 32) as u32;
            row[0] = 0x3c00;
            row[1..5].fill(0x0101_0101);
            row[5] = biased & 15;
            row[37] = biased >> 4;
        }
        unsafe {
            weights.write(0, words_as_bytes(&encoded))?;
        }
        let mut history = filled(
            "Vulkan sampling probe history",
            record::HISTORY_COUNT_WORDS + 1 + 2 + WINDOW,
            0_u32,
        )?;
        history[record::HISTORY_COUNT_WORDS] = CANARY; // count/ring separator
        let (counts, ring) = history.split_at_mut(record::HISTORY_COUNT_WORDS + 1);
        ring[1] = WINDOW as u32;
        ring[2..].fill(EVICT);
        // This count shares a word with the evicted ID and a sampled ID.
        // Updating either byte must leave this one unchanged.
        ring[4] = EVICT + 1;
        ring[WINDOW - 4..].copy_from_slice(&[2, 2, 5, 5, 8, 8]);
        for &id in &ring[2..] {
            change_count(counts, id, 1);
        }
        Ok(Self {
            commands: Commands::new(&dev, 2)?,
            pipelines: Pipelines::sampling_probe(&dev)?,
            weights,
            arena: Buffer::new(
                &dev,
                (WORDS * 4) as u64,
                bda | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryClass::Host,
            )?,
            control: Buffer::new(&dev, (CONTROL_WORDS * 4) as u64, bda, MemoryClass::Host)?,
            readback: Buffer::new(
                &dev,
                (WORDS * 4) as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                MemoryClass::Host,
            )?,
            dev,
            snapshot: filled("Vulkan sampling probe readback", WORDS, 0_u32)?,
            status: [0; CONTROL_WORDS],
            history,
        })
    }

    fn seed_arena(&mut self) -> Result<(), Error> {
        self.snapshot.fill(CANARY);
        self.snapshot[..HIDDEN].fill(0);
        self.snapshot[0] = 0.25_f32.to_bits();
        self.snapshot[COUNTS as usize..WORDS - 1].copy_from_slice(&self.history);
        unsafe { self.arena.write(0, words_as_bytes(&self.snapshot)) }
    }

    fn seed_control(
        &mut self,
        index: u32,
        teacher: Option<u32>,
    ) -> Result<[u32; CONTROL_WORDS], Error> {
        let mut words = [CANARY; CONTROL_WORDS];
        words[..10].copy_from_slice(&[POSITION, NO_PENDING, 0, 0, 1, 0, 0, 0, index, 32]);
        words[APPEND_HISTORY_FROM] = append_history_from(POSITION as usize, false, 1);
        if let Some(id) = teacher {
            words[INPUT] = id;
        }
        unsafe {
            self.control.write(0, words_as_bytes(&words))?;
        }
        Ok(words)
    }

    fn submit(&mut self, teacher: bool, encode: impl FnOnce(&Recorder<'_>)) -> Result<(), Error> {
        let cmd = self.commands.begin(0, true)?;
        record_host_to_compute(&self.dev, cmd);
        let mut rec = Recorder::new(
            &self.pipelines,
            cmd,
            [
                self.weights.address,
                self.arena.address,
                self.control.address,
            ],
        );
        rec.force_sampler = teacher;
        encode(&rec);
        record_compute_readback(
            &self.dev,
            cmd,
            self.arena.handle,
            &self.readback,
            &[vk::BufferCopy::default().size((WORDS * 4) as u64)],
        );
        self.commands.end(cmd)?;
        self.commands.run(cmd)
    }

    fn run(&mut self, teacher: bool, encode: impl FnOnce(&Recorder<'_>)) -> Result<(), Error> {
        self.submit(teacher, encode)?;
        unsafe {
            self.readback
                .read(0, words_as_bytes_mut(&mut self.snapshot))?;
            self.control.read(0, words_as_bytes_mut(&mut self.status))?;
        }
        Ok(())
    }

    fn raw(&mut self) -> Result<(), Error> {
        self.seed_arena()?;
        let mut control = self.seed_control(0, None)?;
        control[4] = 0; // A raw head must run even when native sampling is disabled.
        unsafe {
            self.control.write(4 * 4, words_as_bytes(&[0]))?;
        }
        self.run(false, |rec| {
            rec.dispatch(
                Shader::Head,
                record::raw_head_args(0, 0, RAW),
                [ROWS / 8, 1, 1],
            );
        })?;
        check(
            self.status == control
                && self.snapshot[RAW as usize - 1] == CANARY
                && self.snapshot[(RAW + ROWS) as usize] == CANARY,
            || "raw head changed control or wrote outside its output".into(),
        )?;
        check(
            (0..ROWS).all(|id| self.snapshot[(RAW + id) as usize] == raw_score(id).to_bits()),
            || "raw head changed by nonzero history or disagrees with the Q6_K fixture".into(),
        )
    }

    fn reused_logits_readback(&mut self) -> Result<Buffer, Error> {
        self.seed_arena()?;
        let mut control = self.seed_control(0, None)?;
        let mut readback = None;
        let handle = ensure_logits_readback(&mut readback, &self.dev, true)?;
        let cmd = self.commands.begin(1, false)?;
        record_host_to_compute(&self.dev, cmd);
        let rec = Recorder::new(
            &self.pipelines,
            cmd,
            [
                self.weights.address,
                self.arena.address,
                self.control.address,
            ],
        );
        rec.dispatch(Shader::Control, record::advance_args(2, 1, 0, None), [1; 3]);
        rec.compute_barrier();
        rec.dispatch(
            Shader::Head,
            record::raw_head_args(0, 0, RAW),
            [ROWS / 8, 1, 1],
        );
        record_compute_readback(
            &self.dev,
            cmd,
            self.arena.handle,
            readback.as_ref().unwrap(),
            &[vk::BufferCopy::default()
                .src_offset(u64::from(RAW) * 4)
                .size(u64::from(ROWS) * 4)],
        );
        self.commands.end(cmd)?;
        for (pending, scale) in [(2, 0.5_f32), (1029, 0.25)] {
            check(
                ensure_logits_readback(&mut readback, &self.dev, true)? == handle,
                || "logits readback allocation changed across calls".into(),
            )?;
            unsafe {
                self.control.write(4, words_as_bytes(&[pending]))?;
                self.arena.write(0, words_as_bytes(&[scale.to_bits()]))?;
            }
            self.commands.run_recorded(1)?;
            sync_forward_control(&self.control)?;
            control[0] += 1;
            // SAFETY: The fence completed the copy of the synthetic prefix.
            let matches = unsafe {
                read_logits_row(readback.as_ref().unwrap(), ROWS as usize, false, |row| {
                    (0..ROWS)
                        .zip(row)
                        .all(|(id, &score)| score == code(id) as f32 * scale)
                })
            }?;
            check(matches, || {
                format!("stale or incorrect logits after reading activation {scale}")
            })?;
        }
        unsafe { self.control.read(0, words_as_bytes_mut(&mut self.status))? };
        check(self.status == control, || {
            "reused mode-2 submission did not retire both pending IDs exactly once".into()
        })?;
        Ok(readback.unwrap())
    }

    fn list(
        &self,
        start: u32,
        ids: std::ops::Range<u32>,
        top: u32,
        plan: SamplingPlan,
    ) -> Result<(), Error> {
        let p = plan.settings.penalties;
        let mut ranked: Vec<_> = ids
            .map(|id| {
                let raw = raw_score(id);
                let count = f32::from(count(&self.history, id));
                let score = if plan.history == HistoryMode::None || count == 0.0 {
                    raw
                } else {
                    let repeated = if raw >= 0.0 {
                        raw / p.repeat
                    } else {
                        raw * p.repeat
                    };
                    repeated - p.presence - p.frequency * count
                };
                (score, id)
            })
            .collect();
        ranked.sort_unstable_by(|(a, i), (b, j)| b.partial_cmp(a).unwrap().then(i.cmp(j)));
        for (i, &(score, id)) in ranked[..top as usize].iter().enumerate() {
            let at = start as usize + 2 * i;
            check(self.snapshot[at..at + 2] == [score_key(score), id], || {
                format!(
                    "k={top} list at {start} rank {i}: expected ({score}, {id}), got (key {:#010x}, ID {})",
                    self.snapshot[at],
                    self.snapshot[at + 1]
                )
            })?;
        }
        Ok(())
    }

    fn expect_commit(
        &self,
        mut initial: [u32; CONTROL_WORDS],
        natural: u32,
        active: bool,
        teacher: Option<u32>,
    ) -> Result<(), Error> {
        let id = teacher.unwrap_or(natural);
        initial[1] = id;
        initial[2] += 1;
        initial[3] = u32::from(is_eos(id));
        initial[8] += 1;
        initial[OUTPUT] = id;
        if teacher.is_some() {
            initial[NATURAL_ID] = natural;
        }
        check(self.status == initial, || {
            format!(
                "expected natural ID {natural}, committed ID {id} and unchanged neighbors; got pending={}, output={}, natural={}, index={}, EOS={}",
                self.status[1],
                self.status[OUTPUT],
                self.status[NATURAL_ID],
                self.status[8],
                self.status[3]
            )
        })?;
        let mut history = self.history.clone();
        if active {
            change_count(&mut history, EVICT, -1);
            change_count(&mut history, id, 1);
            let ring = (RING - COUNTS) as usize;
            history[ring] = 1;
            history[ring + 2] = id;
        }
        check(
            self.snapshot[COUNTS as usize..WORDS - 1] == history
                && self.snapshot[WORDS - 1] == CANARY,
            || format!("incorrect history/count update for ID {id}, active={active}"),
        )
    }

    fn ranked(
        &mut self,
        logits: u64,
        sampler: Sampler,
        top: u32,
        draws: &[(u32, u32, Option<u32>)],
    ) -> Result<(), Error> {
        let plan = SamplingPlan::new(sampler)?;
        let history = plan.history != HistoryMode::None;
        for cached in [false, true] {
            self.seed_arena()?;
            self.seed_control(0, None)?;
            if cached {
                // The retained row must win over both the arena's raw scratch
                // and a fresh projection of its changed activation.
                unsafe { self.arena.write(0, words_as_bytes(&[0]))? };
            }
            self.run(false, |rec| {
                if cached {
                    record::rank_logits(rec, logits, BANK0, COUNTS, plan, GROUPS);
                } else {
                    rec.dispatch(
                        Shader::Head,
                        record::ranked_head_args(0, 0, BANK0, COUNTS, plan),
                        [GROUPS, 1, 1],
                    );
                }
            })?;
            for group in 0..GROUPS {
                self.list(
                    BANK0 + 2 * top * group,
                    group * TILE..(group + 1) * TILE,
                    top,
                    plan,
                )?;
            }
            check(
                self.snapshot[BANK0 as usize - 1] == CANARY
                    && self.snapshot[(BANK0 + 2 * top * GROUPS) as usize] == CANARY
                    && self.snapshot[BANK1 as usize] == CANARY,
                || format!("k={top} ranked head (cached={cached}) overran its bank"),
            )?;
        }
        let mut candidates = [0; 2];
        let mut complete = 0;
        self.run(false, |rec| {
            candidates = record::merge_candidates(rec, [BANK0, BANK1], GROUPS, plan);
            if top != 1 {
                complete = complete_prefix(rec, candidates, RAW, top);
            }
        })?;
        let expected = match top {
            1 => [BANK1, 1],
            2 => [BANK0, 1],
            _ => [BANK1, 2],
        };
        check(candidates == expected, || {
            format!("k={top}: nine ranked lists produced unexpected sampler inputs")
        })?;
        let first_bank_lists = if top == 1 {
            self.list(BANK1, 0..ROWS, top, plan)?;
            1
        } else {
            self.list(complete, 0..ROWS, top, plan)?;
            self.list(BANK1, 0..8 * TILE, top, plan)?;
            self.list(BANK1 + 2 * top, 8 * TILE..ROWS, top, plan)?;
            2
        };
        check(
            self.snapshot[BANK1 as usize - 1] == CANARY
                && self.snapshot[(BANK1 + 2 * top * first_bank_lists) as usize] == CANARY,
            || format!("k={top} ranked merge overran its bank"),
        )?;
        for &(index, natural, teacher) in draws {
            unsafe {
                self.arena
                    .write(u64::from(COUNTS) * 4, words_as_bytes(&self.history))?;
            }
            let initial = self.seed_control(index, teacher)?;
            self.run(teacher.is_some(), |rec| {
                record::dispatch_sample(rec, candidates, RING, COUNTS, plan);
            })?;
            self.expect_commit(initial, natural, history, teacher)?;
        }
        Ok(())
    }

    fn repeat_subnormals(&mut self, neutral: SamplingOptions) -> Result<(), Error> {
        // ID 1 is absent. The other scores are penalized before ranking.
        let ids = [1, 2, 5, 8];
        for (repeat, scores, order) in [
            (
                4.0,
                [0x0020_0000, 0x0060_0003, 0x0080_0000, 0x8000_0001],
                [0, 2, 1, 3],
            ),
            // 7 / 2.8 is just above 2.5 units. The boosted F32 quotient
            // rounds to 2.5 and would give the tie to the absent ID.
            (
                f32::from_bits(0x4033_3333),
                [2, 7, 1, 0x8000_0003],
                [1, 0, 2, 3],
            ),
            // The product is just below 3.5 units, not an exact tie.
            (
                f32::from_bits(0x3f95_5555),
                [0x8000_0004, 0x8000_0003, 0, 0x8000_0001],
                [2, 3, 1, 0],
            ),
            // Division from a normal input to the smallest subnormal.
            (
                f32::from_bits(0x4aaa_aaab),
                [2, 0x0080_0000, 1, 0x8000_0001],
                [0, 1, 2, 3],
            ),
            // An exact halfway quotient can round back up to MIN_POSITIVE.
            (
                2.0,
                [0x007f_ffff, 0x00ff_ffff, 5, 0x8000_0001],
                [1, 0, 2, 3],
            ),
            // With a negative exponent shift, the significands distinguish
            // a tie at half a unit from a quotient just above it.
            (
                16_777_216.0,
                [0, 0x0080_0001, 0x0080_0000, 0x8000_0001],
                [1, 0, 2, 3],
            ),
        ] {
            self.seed_arena()?;
            self.seed_control(0, None)?;
            let mut row = [(-1.0_f32).to_bits(); TILE as usize];
            for (id, score) in ids.into_iter().zip(scores) {
                row[id as usize] = score;
            }
            unsafe { self.arena.write(u64::from(RAW) * 4, words_as_bytes(&row))? };
            let plan = SamplingPlan::new(Sampler::Sample(SamplingOptions {
                top_k: NonZeroUsize::new(ids.len()),
                penalties: RepetitionPenalties {
                    repeat,
                    ..RepetitionPenalties::default()
                },
                ..neutral
            }))?;
            let logits = self.arena.address + u64::from(RAW) * 4;
            self.run(false, |rec| {
                record::rank_logits(rec, logits, BANK0, COUNTS, plan, 1);
            })?;
            let expected = order.map(|i| {
                let score = f32::from_bits(scores[i]);
                let adjusted = if i == 0 {
                    score
                } else if score > 0.0 {
                    score / repeat
                } else {
                    score * repeat
                };
                [score_key(adjusted), ids[i]]
            });
            let actual = self.snapshot[BANK0 as usize..][..8].as_chunks::<2>().0;
            check(actual == expected, || {
                format!("subnormal repeat={repeat}: {actual:x?} != {expected:x?}")
            })?;
        }
        Ok(())
    }

    fn additive_subnormals(&mut self, neutral: SamplingOptions) -> Result<(), Error> {
        let min = f32::MIN_POSITIVE;
        let unit = f32::from_bits(1);
        for (presence, frequency, repeat, scores, order) in [
            (
                0.5 * min,
                0.0,
                1.0,
                [0.0, (0.5 * min).next_up(), min, -unit],
                [2, 1, 0, 3],
            ),
            (
                min,
                (0.5 * min).next_up(),
                4.0,
                [0.0, 8.0 * min, 8.0 * min + 16.0 * unit, -unit],
                [2, 0, 1, 3],
            ),
            (
                0.0,
                unit,
                4.0,
                [0.0, 16.0 * unit, 4.0 * unit, -unit],
                [1, 0, 2, 3],
            ),
        ] {
            self.seed_arena()?;
            self.seed_control(0, None)?;
            let ids = [1, 2, 5, 8];
            let mut row = [(-1.0_f32).to_bits(); TILE as usize];
            for (id, score) in ids.into_iter().zip(scores) {
                row[id as usize] = score.to_bits();
            }
            unsafe { self.arena.write(u64::from(RAW) * 4, words_as_bytes(&row))? };
            let plan = super::sampling_plan(Sampler::Sample(SamplingOptions {
                top_k: NonZeroUsize::new(ids.len()),
                penalties: RepetitionPenalties {
                    presence,
                    frequency,
                    repeat,
                },
                ..neutral
            }))?;
            let logits = self.arena.address + u64::from(RAW) * 4;
            self.run(false, |rec| {
                record::rank_logits(rec, logits, BANK0, COUNTS, plan, 1);
            })?;
            let expected = order.map(|i| {
                let score = scores[i];
                let adjusted = if i == 0 {
                    score // ID 1 is absent; each other ID occurs twice.
                } else {
                    let repeated = if score > 0.0 {
                        score / repeat
                    } else {
                        score * repeat
                    };
                    repeated - presence - 2.0 * frequency
                };
                [score_key(adjusted), ids[i]]
            });
            let actual = self.snapshot[BANK0 as usize..][..8].as_chunks::<2>().0;
            check(actual == expected, || {
                format!("additive penalties lost score bits: {actual:x?} != {expected:x?}")
            })?;
        }
        Ok(())
    }

    fn merge_full_argmax(&mut self) -> Result<(), Error> {
        use std::cmp::Reverse;

        const LISTS: usize = record::HEAD_GROUPS;
        const FAN_IN: usize = record::ARGMAX_MERGE_FAN_IN;
        const WINNERS: usize = LISTS.div_ceil(FAN_IN);
        // Use the inactive history storage for a full vocabulary's tile
        // winners. Fill the tail with canaries that would win if read.
        const SRC: usize = COUNTS as usize;
        const DST: usize = SRC + 2 * WINNERS * FAN_IN + 1;
        let plan = SamplingPlan::new(Sampler::Greedy)?;
        self.seed_arena()?;
        self.seed_control(0, None)?;
        let scratch = &mut self.snapshot[SRC..DST + 2 * WINNERS + 1];
        scratch.fill(CANARY);
        let input = scratch[..2 * LISTS].as_chunks_mut::<2>().0;
        for (i, entry) in input.iter_mut().enumerate() {
            // The second half of each group can beat its first on a tie.
            // The smallest tied ID is the last entry of the partial group.
            let score = if matches!(i % FAN_IN, 3 | 131) || i + 1 == LISTS {
                f32::from_bits(1)
            } else {
                -f32::MAX
            };
            *entry = [score_key(score), (LISTS - 1 - i) as u32 * TILE];
        }
        let expected: Vec<_> = input
            .chunks(FAN_IN)
            .map(|group| {
                *group
                    .iter()
                    .max_by_key(|[key, id]| (*key, Reverse(*id)))
                    .unwrap()
            })
            .collect();
        unsafe { self.arena.write(SRC as u64 * 4, words_as_bytes(scratch))? };
        let mut candidates = [0; 2];
        self.run(false, |rec| {
            candidates =
                record::merge_candidates(rec, [SRC as u32, DST as u32], LISTS as u32, plan);
            record::dispatch_sample(rec, candidates, RING, COUNTS, plan);
        })?;
        check(
            candidates == [DST as u32, WINNERS as u32]
                && self.snapshot[DST..DST + 2 * WINNERS].as_chunks::<2>().0 == expected
                && self.snapshot[DST - 1] == CANARY
                && self.snapshot[DST + 2 * WINNERS] == CANARY
                && self.status[OUTPUT] == expected[WINNERS - 1][1],
            || {
                "full argmax merge misordered winners, overran its bank, or chose the wrong ID"
                    .into()
            },
        )
    }

    fn merge_extremes(&mut self, neutral: SamplingOptions) -> Result<(), Error> {
        const FAN_IN: u32 = record::HEAD_FAN_IN as u32;
        let cmp = |(left, i): &(f32, u32), (right, j): &(f32, u32)| {
            right.partial_cmp(left).unwrap().then_with(|| i.cmp(j))
        };
        for top in 1..=TOP {
            let slot_words = (2 * top + 1) as u32;
            self.seed_arena()?;
            let initial = self.seed_control(0, None)?;
            let plan = SamplingPlan::new(Sampler::Sample(SamplingOptions {
                top_k: NonZeroUsize::new(top),
                ..neutral
            }))?;
            let mut entries: Vec<_> = (0..GROUPS)
                .flat_map(|group| {
                    (0..top).map(move |i| {
                        let score = if i == 0 {
                            match group {
                                0 => -0.0,
                                1 => 0.0,
                                2 => f32::from_bits(0x8000_0001),
                                g if g + 1 == GROUPS => f32::from_bits(1),
                                _ => -f32::MIN_POSITIVE,
                            }
                        } else {
                            -(i as f32)
                        };
                        (score, group * TILE + i as u32)
                    })
                })
                .collect();
            for list in entries.chunks_exact_mut(top) {
                list.sort_unstable_by(cmp);
            }
            let input: Vec<_> = entries
                .iter()
                .flat_map(|&(score, id)| [score_key(score), id])
                .collect();
            unsafe {
                self.arena
                    .write(u64::from(BANK0) * 4, words_as_bytes(&input))?
            };
            let mut candidates = [0; 2];
            let mut complete = 0;
            self.run(false, |rec| {
                // Independently check every live fan-in before the
                // hierarchical merge can overwrite the first input bank.
                for lists in 1..=FAN_IN {
                    let dst = RAW + (lists - 1) * slot_words;
                    rec.dispatch(
                        Shader::HeadMerge,
                        record::head_merge_args(BANK0, dst, lists, top as u32),
                        [1; 3],
                    );
                }
                rec.compute_barrier();
                candidates = record::merge_candidates(rec, [BANK0, BANK1], GROUPS, plan);
                if top == 1 {
                    record::dispatch_sample(rec, candidates, RING, COUNTS, plan);
                } else {
                    complete =
                        complete_prefix(rec, candidates, RAW + FAN_IN * slot_words, top as u32);
                }
            })?;
            entries.sort_unstable_by(cmp);
            for lists in 1..=FAN_IN {
                let start = (RAW + (lists - 1) * slot_words) as usize;
                let (ranked, tail) = self.snapshot[start..].split_at(2 * top);
                let expected = entries.iter().filter(|&&(_, id)| id / TILE < lists);
                let exact = ranked
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(expected)
                    .all(|(&actual, &(score, id))| actual == [score_key(score), id]);
                check(exact && tail[0] == CANARY, || {
                    format!("k={top}, lists={lists}: merge changed rank order or overran its list")
                })?;
            }
            let written = if top == 1 { 2 } else { 4 * top };
            check(self.snapshot[BANK1 as usize + written] == CANARY, || {
                format!("k={top} merge overwrote a canary")
            })?;
            if top == 1 {
                // The winner is beyond the first eight input lists. Its
                // subnormal score must be compared without FP flushing.
                self.expect_commit(initial, entries[0].1, false, None)?;
            } else {
                let exact = self.snapshot[complete as usize..][..2 * top]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(entries)
                    .all(|(&actual, (score, id))| actual == [score_key(score), id]);
                check(exact, || {
                    format!("k={top} merge misordered finite extremes")
                })?;
            }
        }
        Ok(())
    }

    fn fused_draws(&mut self, neutral: SamplingOptions) -> Result<(), Error> {
        // Seed-zero Philox indices strictly inside each of the 20 equal-mass intervals.
        let draws = [
            7, 59, 50, 37, 77, 11, 9, 5, 13, 70, 58, 36, 33, 22, 2, 12, 26, 1, 16, 4,
        ];
        let plan = SamplingPlan::new(Sampler::Sample(SamplingOptions {
            top_k: NonZeroUsize::new(TOP),
            ..neutral
        }))?;
        for lists in [3, 4] {
            self.seed_arena()?;
            // All scores tie; IDs interleave in reverse list order. The
            // correct prefix visits every list and has IDs 0 through TOP - 1.
            let input: Vec<_> = (0..lists)
                .rev()
                .flat_map(|list| {
                    (0..TOP as u32).flat_map(move |i| [score_key(0.0), i * lists + list])
                })
                .collect();
            unsafe {
                self.arena
                    .write(u64::from(BANK0) * 4, words_as_bytes(&input))?;
            }
            for (id, index) in (0_u32..).zip(draws) {
                let initial = self.seed_control(index, None)?;
                self.run(false, |rec| {
                    record::dispatch_sample(rec, [BANK0, lists], RING, COUNTS, plan);
                })?;
                self.expect_commit(initial, id, false, None)?;
            }
            let base = BANK0 as usize;
            check(
                self.snapshot[base..base + input.len()] == input
                    && self.snapshot[base + input.len()] == CANARY,
                || format!("fused merge modified its {lists} input lists"),
            )?;
        }
        Ok(())
    }

    fn scripted(
        &mut self,
        options: SamplingOptions,
        scores: &[f32],
        index: u32,
        expected: u32,
    ) -> Result<(), Error> {
        self.seed_arena()?;
        let plan = SamplingPlan::new(Sampler::Sample(options))?;
        check(plan.route == SamplingRoute::Bounded(scores.len()), || {
            "scripted width disagrees with test row".into()
        })?;
        let candidates: Vec<_> = scores
            .iter()
            .enumerate()
            .flat_map(|(id, &score)| [score_key(score), id as u32])
            .collect();
        unsafe {
            self.arena
                .write(u64::from(BANK0) * 4, words_as_bytes(&candidates))?;
        }
        let initial = self.seed_control(index, None)?;
        self.run(false, |rec| {
            record::dispatch_sample(rec, [BANK0, 1], RING, COUNTS, plan);
        })?;
        self.expect_commit(initial, expected, false, None)
    }

    fn pending(&mut self) -> Result<(), Error> {
        self.seed_arena()?;
        let mut expected = self.seed_control(17, None)?;
        expected[2..5].copy_from_slice(&[9, 1, 0]);
        // First write position and clear a host-provided pending ID on the
        // device. Do not read the whole control buffer after this submission.
        unsafe {
            self.control.write(4, words_as_bytes(&[71]))?;
            self.control.write(2 * 4, words_as_bytes(&expected[2..5]))?;
        }
        let forward = |rec: &Recorder<'_>| {
            // Mode 2 ignores the EOS/burst words and reads the host-written ID.
            let mut args = [0; 26];
            args[0] = 2;
            args[1] = 1;
            args[4] = RAW; // Deliberately not aligned to four words.
            rec.dispatch(Shader::Embed, args, [record::EMBED_GROUPS, 1, 1]);
            rec.compute_barrier();
            rec.dispatch(Shader::Control, record::advance_args(2, 1, 0, None), [1; 3]);
        };
        self.submit(false, forward)?;
        // Publish a new pending ID using the same invalidate/partial-write
        // sequence as wide generation, without resetting the position.
        sync_forward_control(&self.control)?;
        unsafe { self.control.write(4, words_as_bytes(&[1029]))? };
        self.run(false, forward)?;
        expected[0] += 2;
        check(
            self.status == expected
                && self.snapshot[RAW as usize - 1] == CANARY
                && self.snapshot[RAW as usize + HIDDEN] == CANARY
                && self.snapshot[RAW as usize] == 8.0_f32.to_bits()
                && self.snapshot[RAW as usize + 1..RAW as usize + 256]
                    .iter()
                    .all(|&word| word == (-32.0_f32).to_bits())
                && self.snapshot[RAW as usize + 256..RAW as usize + HIDDEN]
                    .iter()
                    .all(|&word| f32::from_bits(word) == 0.0),
            || {
                "mode-2 embedding changed control, selected the wrong row, or wrote outside it"
                    .into()
            },
        )
    }

    fn append_commit(&mut self) -> Result<(), Error> {
        let last = (WINDOW - 1) as u32;
        let ring = (RING - COUNTS) as usize;
        let retained = self.history[ring + 2 + last as usize];
        for occupied in [last, WINDOW as u32] {
            self.seed_arena()?;
            let mut expected = self.seed_control(17, None)?;
            // The pending ID was already counted. The first new token either
            // fills a free slot containing stale bytes or replaces itself.
            expected[1] = 2;
            // The two new IDs update different bytes of the same word.
            expected[INPUT..INPUT + 4].copy_from_slice(&[2, retained, 129, 131]);
            unsafe {
                self.control.write(0, words_as_bytes(&expected))?;
                self.arena
                    .write(u64::from(RING) * 4, words_as_bytes(&[last, occupied]))?;
                if occupied == last {
                    let word = retained / 4;
                    let mut counts = self.history[word as usize].to_le_bytes();
                    counts[(retained % 4) as usize] -= 1;
                    self.arena.write(
                        u64::from(COUNTS + word) * 4,
                        words_as_bytes(&[u32::from_le_bytes(counts)]),
                    )?;
                }
            }
            self.run(false, |rec| {
                rec.dispatch(
                    Shader::Control,
                    record::advance_args(0, 4, 1, Some([RING, COUNTS])),
                    [1; 3],
                );
            })?;
            expected[0] += 4;
            expected[1] = NO_PENDING;
            check(self.status == expected, || {
                "append did not retire the pending token or changed other control words".into()
            })?;

            let mut expected_history = self.history.clone();
            change_count(&mut expected_history, EVICT, -2);
            change_count(&mut expected_history, 129, 1);
            change_count(&mut expected_history, 131, 1);
            expected_history[ring..ring + 4].copy_from_slice(&[2, WINDOW as u32, 129, 131]);
            check(
                self.snapshot[COUNTS as usize..WORDS - 1] == expected_history
                    && self.snapshot[COUNTS as usize - 1] == CANARY
                    && self.snapshot[WORDS - 1] == CANARY,
                || {
                    format!(
                        "append from {occupied} live entries miscounted history across wraparound"
                    )
                },
            )?;
        }
        Ok(())
    }

    fn append_after_clear(&mut self) -> Result<(), Error> {
        self.seed_arena()?; // Keep the dirty repetition window of the old prefix.
        let mut expected = self.seed_control(0, None)?;
        expected[0] = 0;
        // Exercise the high byte of the last count word and its neighbor.
        const LAST: u32 = VOCAB_SIZE as u32 - 1;
        expected[INPUT..INPUT + 4].copy_from_slice(&[LAST, LAST - 1, LAST, 2]);
        unsafe { self.control.write(0, words_as_bytes(&expected))? };
        self.run(false, |rec| {
            rec.dispatch(
                Shader::Control,
                record::advance_args(0, 4, 0, Some([RING, COUNTS])),
                [1; 3],
            );
        })?;
        expected[0] = 4;
        check(self.status == expected, || {
            "first append after clear changed unrelated control words".into()
        })?;

        let counts = &self.snapshot[COUNTS as usize..COUNTS as usize + record::HISTORY_COUNT_WORDS];
        let ring = RING as usize;
        check(
            (0..VOCAB_SIZE as u32).all(|id| {
                count(counts, id)
                    == if id == LAST {
                        2
                    } else {
                        u8::from(id == 2 || id == LAST - 1)
                    }
            }) && self.snapshot[ring..ring + 6] == [4, 4, LAST, LAST - 1, LAST, 2]
                && self.snapshot[COUNTS as usize - 1] == CANARY
                && self.snapshot[ring - 1] == CANARY
                && self.snapshot[WORDS - 1] == CANARY,
            || "first append kept stale repetition counts or overwrote a canary".into(),
        )
    }

    fn long_append_commit(&mut self) -> Result<(), Error> {
        let recent: [u32; WINDOW] = std::array::from_fn(|i| 248_300 + (i % 20) as u32);
        let mut counts = filled("Vulkan long append counts", record::HISTORY_COUNT_WORDS, 0)?;
        for &id in &recent {
            change_count(&mut counts, id, 1);
        }
        for (position, pending, dropped) in [
            (0, None, 32),
            (81, Some(2), 35),
            (93, None, 1),
            (81, Some(2), 0),
        ] {
            self.seed_arena()?;
            let mut expected = self.seed_control(0, None)?;
            let skipped = dropped + usize::from(pending.is_some());
            let total = skipped + WINDOW;
            expected[0] = position;
            expected[1] = pending.unwrap_or(NO_PENDING);
            expected[9] = position + total as u32;
            expected[APPEND_HISTORY_FROM] =
                append_history_from(position as usize, pending.is_some(), dropped + WINDOW);
            for start in (0..total).step_by(record::CHUNK) {
                let len = (total - start).min(record::CHUNK);
                for (i, slot) in expected[INPUT..INPUT + len].iter_mut().enumerate() {
                    let index = start + i;
                    *slot = if let Some(id) = pending.filter(|_| index == 0) {
                        id
                    } else if index < skipped {
                        3500 + (i % 4) as u32
                    } else {
                        recent[index - skipped]
                    };
                }
                let word = if start == 0 { 0 } else { INPUT };
                unsafe {
                    self.control.write(
                        (word * 4) as u64,
                        words_as_bytes(&expected[word..INPUT + len]),
                    )?;
                }
                let skip = u32::from(start == 0 && pending.is_some());
                self.run(false, |rec| {
                    rec.dispatch(
                        Shader::Control,
                        record::advance_args(0, len as u32, skip, Some([RING, COUNTS])),
                        [1; 3],
                    );
                })?;
                expected[0] += len as u32;
                expected[1] = NO_PENDING;
                check(self.status == expected, || {
                    "long append committed the wrong position or changed unrelated control".into()
                })?;
                if start + len <= skipped {
                    check(
                        self.snapshot[COUNTS as usize..WORDS - 1] == self.history,
                        || "a chunk outside the append's final history window rewrote it".into(),
                    )?;
                }
            }
            let ring = RING as usize;
            let cursor = self.snapshot[ring] as usize;
            check(
                self.snapshot[COUNTS as usize..COUNTS as usize + counts.len()] == counts
                    && self.snapshot[ring + 1] == WINDOW as u32
                    && recent
                        .iter()
                        .enumerate()
                        .all(|(i, &id)| self.snapshot[ring + 2 + (cursor + i) % WINDOW] == id)
                    && self.snapshot[COUNTS as usize - 1] == CANARY
                    && self.snapshot[ring - 1] == CANARY
                    && self.snapshot[WORDS - 1] == CANARY,
                || "long append did not preserve the exact last 64 IDs and counts".into(),
            )?;
        }
        Ok(())
    }

    fn bad_tail(&mut self, sampler: Sampler) -> Result<(), Error> {
        self.seed_arena()?;
        let plan = SamplingPlan::new(sampler)?;
        let mut initial = self.seed_control(0, None)?;
        // Inject a QNaN F16 base scale in a row that previously missed top-k.
        let word = (ROWS as usize - 1) * WEIGHT_WORDS;
        unsafe {
            self.weights
                .write((word * 4) as u64, words_as_bytes(&[0x7e00]))?;
        }
        self.run(false, |rec| {
            rec.dispatch(
                Shader::Head,
                record::ranked_head_args(0, 0, BANK0, COUNTS, plan),
                [GROUPS, 1, 1],
            );
            rec.compute_barrier();
            let candidates = record::merge_candidates(rec, [BANK0, BANK1], GROUPS, plan);
            record::dispatch_sample(rec, candidates, RING, COUNTS, plan);
        })?;
        initial[5] = 1;
        check(
            self.status == initial
                && matches!(
                    burst_output(
                        words_as_bytes(&self.status).as_chunks::<4>().0,
                        1,
                        POSITION as usize
                    ),
                    Err(Error::NonFiniteLogits)
                ),
            || "nonfinite tail did not report NonFiniteLogits without committing output".into(),
        )
    }

    fn ranked_head_preserves_partial_sum_order(&mut self) -> Result<(), Error> {
        self.seed_arena()?;
        let initial = self.seed_control(0, None)?;
        let mut tail = [0_u32; WEIGHT_WORDS];
        let block = &mut tail[3 * 53..];
        // Weight 31 for the last 16 columns, all in the final scale group.
        block[0] = 0x3c00;
        block[4] = 0x0100_0000;
        block[33..37].fill(0xf0f0_f0f0);
        block[49..53].fill(0xc0c0_c0c0);
        let mut input = [0.0_f32; HIDDEN];
        input[0] = 0.25;
        // The original tree pairs lanes 3 and 11 before combining their
        // sum with lanes 7 and 15. A linear sum would lose the small term.
        input[HIDDEN - 13] = 1_073_741_824.0;
        input[HIDDEN - 9] = -0.25;
        input[HIDDEN - 5] = -1_073_741_824.0;
        input[HIDDEN - 1] = 0.5;
        let id = ROWS - 1;
        unsafe {
            self.weights.write(
                u64::from(id) * (WEIGHT_WORDS * 4) as u64,
                words_as_bytes(&tail),
            )?;
            self.arena
                .write(u64::from(RAW) * 4, words_as_bytes(&input.map(f32::to_bits)))?;
        }
        let plan = SamplingPlan::new(Sampler::Greedy)?;
        self.run(false, |rec| {
            rec.dispatch(
                Shader::Head,
                record::ranked_head_args(0, RAW, BANK0, COUNTS, plan),
                [GROUPS, 1, 1],
            );
        })?;
        let last = (BANK0 + 2 * (GROUPS - 1)) as usize;
        check(
            self.status == initial && self.snapshot[last..last + 2] == [score_key(7.75), id],
            || "ranked head changed the partial-sum order for an offset input".into(),
        )
    }
}

// Materialize the full prefix for independent rank checks when the production
// sampler would keep it in invocation-local memory instead.
fn complete_prefix(rec: &Recorder<'_>, [src, lists]: [u32; 2], dst: u32, top: u32) -> u32 {
    if lists == 1 {
        return src;
    }
    rec.dispatch(
        Shader::HeadMerge,
        record::head_merge_args(src, dst, lists, top),
        [1; 3],
    );
    dst
}

pub(crate) fn verify(
    device_uuid: Option<VulkanDeviceId>,
    validation: bool,
) -> Result<VulkanDevice, Error> {
    let dev = Device::new(device_uuid, validation)?;
    let mut probe = Probe::new(dev)?;
    let neutral = SamplingOptions {
        temperature: 1.0,
        top_k: NonZeroUsize::new(2),
        top_p: 1.0,
        min_p: 0.0,
        penalties: RepetitionPenalties::default(),
    };
    let general = SamplingOptions {
        temperature: 0.25,
        top_k: NonZeroUsize::new(20),
        top_p: 0.5,
        min_p: 0.5,
        penalties: RepetitionPenalties {
            presence: 0.5,
            frequency: 0.25,
            repeat: 2.0,
        },
    };
    probe.raw()?;
    let readback = probe.reused_logits_readback()?;
    probe.ranked(readback.address, Sampler::Greedy, 1, &[(0, 2, None)])?;
    probe.ranked(
        readback.address,
        Sampler::Sample(SamplingOptions {
            temperature: 0.0,
            ..general
        }),
        1,
        &[(0, 1029, Some(EOS))],
    )?;
    // Philox seed zero: [0.399, 0.881, 0.736, 0.605] selects by the exact half split.
    probe.ranked(
        readback.address,
        Sampler::Sample(neutral),
        2,
        &[
            (0, 2, None),
            (1, 1029, None),
            (2, 1029, None),
            (3, 1029, None),
        ],
    )?;
    probe.repeat_subnormals(neutral)?;
    probe.additive_subnormals(neutral)?;
    probe.merge_extremes(neutral)?;
    probe.merge_full_argmax()?;
    probe.fused_draws(neutral)?;
    probe.ranked(readback.address, Sampler::default(), 20, &[(0, 1029, None)])?;
    probe.ranked(
        readback.address,
        Sampler::Sample(general),
        20,
        &[(0, 1029, None), (1, 71, Some(EOS))],
    )?;
    // Equal masses make the nucleus budget exactly one or two. The
    // high draw distinguishes an accidental extra survivor at the boundary.
    for (top_p, id) in [(0.25, 0), (0.5, 1)] {
        probe.scripted(
            SamplingOptions {
                top_k: NonZeroUsize::new(4),
                top_p,
                min_p: 1.0,
                ..neutral
            },
            &[0.0; 4],
            1,
            id,
        )?;
    }
    probe.scripted(
        SamplingOptions {
            top_k: NonZeroUsize::new(5),
            top_p: 0.5,
            min_p: 0.5,
            ..neutral
        },
        &[1.0_f32, 0.65, 0.2, 0.2, 0.2].map(f32::ln),
        1,
        1,
    )?;
    // The second rank fails untempered min-p, even though high temperature
    // and a high draw would ordinarily select a tail token.
    probe.scripted(
        SamplingOptions {
            temperature: 10.0,
            top_k: NonZeroUsize::new(20),
            top_p: 0.95,
            min_p: 0.5,
            ..neutral
        },
        &std::array::from_fn::<_, 20, _>(|i| if i == 0 { 0.0 } else { -2.0 }),
        1,
        0,
    )?;
    // With only min-p enabled, the third token is rejected at both
    // temperatures. Draw two lies between the two resulting peak probabilities.
    for (temperature, id) in [(1.0, 0), (2.0, 1)] {
        probe.scripted(
            SamplingOptions {
                temperature,
                top_k: NonZeroUsize::new(3),
                min_p: 0.2,
                ..neutral
            },
            &[1.0_f32, 0.25, 0.125].map(f32::ln),
            2,
            id,
        )?;
    }
    // A subnormal score gap can yield a normal exponent after temperature.
    // Seed zero's fourth draw (0.605) distinguishes exp(-0.5) from exp(0).
    let min = f32::MIN_POSITIVE;
    for scores in [[1.5 * min, min], [0.0, -0.5 * min]] {
        probe.scripted(
            SamplingOptions {
                temperature: min,
                ..neutral
            },
            &scores,
            3,
            0,
        )?;
    }
    // A normal gap can still depend on a subnormal operand. At this draw,
    // exp(-2) selects the peak, but exp(-1) would select the second candidate.
    for scores in [
        [f32::from_bits(0x007f_ffff), -min],
        [min, -f32::from_bits(0x007f_ffff)],
    ] {
        probe.scripted(
            SamplingOptions {
                temperature: min,
                ..neutral
            },
            &scores,
            2,
            0,
        )?;
    }
    probe.scripted(
        SamplingOptions {
            temperature: min,
            ..neutral
        },
        &[f32::MAX, -f32::MAX],
        4,
        0,
    )?;
    // The overflowed F32 delta recovers exp(-2), giving the peak about
    // 0.881 total probability, strictly between the two scripted draws.
    for (index, id) in [(2, 0), (4, 1)] {
        probe.scripted(
            SamplingOptions {
                temperature: f32::MAX,
                ..neutral
            },
            &[f32::MAX, -f32::MAX],
            index,
            id,
        )?;
    }
    // An exactly representable -MAX gap remains exp(-1) after scaling.
    probe.scripted(
        SamplingOptions {
            temperature: f32::MAX,
            ..neutral
        },
        &[f32::MAX, 0.0],
        2,
        1,
    )?;
    probe.pending()?;
    probe.append_commit()?;
    probe.append_after_clear()?;
    probe.long_append_commit()?;
    probe.bad_tail(Sampler::Sample(neutral))?;
    probe.bad_tail(Sampler::default())?;
    probe.ranked_head_preserves_partial_sum_order()?;
    probe.dev.check_health()?;
    Ok(probe.dev.info.clone())
}
