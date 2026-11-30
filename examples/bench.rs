use std::{
    alloc::{GlobalAlloc, Layout, System},
    env, fs,
    hint::black_box,
    io::{self, BufRead, BufReader, Read, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[cfg(feature = "vulkan")]
use botpsy::Checkpoint;
use botpsy::{
    Backend, BackendInfo, CHECKPOINT_BYTES, CHECKPOINT_REVISION, CHECKPOINT_SHA256, DecodeMode,
    EncodeMode, Generation, Model, Sampler, Session, SessionOptions, Stop, VOCAB_SIZE, lab,
};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

mod support;
use support::{
    IntegerVariant, check_generation_count, check_generation_output, hex, is_stop_token,
};

#[path = "support/cli.rs"]
mod cli;

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

const WEIGHT_BYTES: u64 = 518_335_744;
const GDN_STATE_BYTES: u64 = 18_874_368;
const KV_BYTES_PER_POSITION: u64 = 12_288;
const WARMUPS: usize = 2;
const PROMOTION_REPETITIONS: usize = 9;
const MIN_BUCKET_RATIO: f64 = 0.97;
const MAX_STREAM_P95_RATIO: f64 = 1.05;
const STEPS: usize = 128;
const SCREEN_STEPS: usize = 16;
const PROMPT_LENGTHS: [usize; 5] = [32, 128, 512, 2048, 8192];
const DECODE_DEPTHS: [usize; 4] = [32, 512, 4096, 8192];
const CONTEXT: usize = 8192 + STEPS + 1;
const WIDE_DEPTH: usize = 16_384;
const CHAT_START: &str = "<|im_start|>user\n";
const CHAT_END: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n";

#[derive(Clone, Copy, ValueEnum)]
enum Mode {
    Suite,
    Kernels,
    DecodeProfile,
}

#[derive(Clone, Copy, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Copy)]
enum Compare {
    Cpu(lab::CpuInteger),
    CpuVariant(lab::CpuVariant),
    Vulkan(lab::VulkanVariant),
}

impl Compare {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu(lab::CpuInteger::Avx2) => "avx2-int8",
            Self::Cpu(lab::CpuInteger::Vnni) => "avx-vnni-int8",
            Self::CpuVariant(variant) => variant.name(),
            Self::Vulkan(variant) => variant.name(),
        }
    }

    fn new_candidate(self, model: &Model, options: SessionOptions) -> Result<Session> {
        Ok(match self {
            Self::Cpu(variant) => {
                let mut session = model.new_session(options)?;
                lab::use_integer_decode(&mut session, variant)?;
                session
            }
            Self::CpuVariant(variant) => lab::cpu_variant_session(model, options, variant, false)?,
            Self::Vulkan(variant) => lab::vulkan_session(model, options, variant)?,
        })
    }

    fn score(
        self,
        generation: f64,
        prefill: f64,
        combined: f64,
        warm_append: Option<f64>,
    ) -> Result<(&'static str, f64)> {
        Ok(match self {
            Self::Cpu(_) | Self::CpuVariant(lab::CpuVariant::VnniDecode) => ("decode", generation),
            Self::CpuVariant(_) => ("prefill", prefill),
            Self::Vulkan(v) if v.gdn_chunk().is_some() => ("prefill", prefill),
            Self::Vulkan(lab::VulkanVariant::PackedSplitPrefill) => (
                "warm_append",
                warm_append.ok_or_else(|| invalid("missing scored singleton append buckets"))?,
            ),
            Self::Vulkan(
                lab::VulkanVariant::PackedHeadShuffle
                | lab::VulkanVariant::PackedHeadBlock
                | lab::VulkanVariant::PackedHeadBlockShuffle
                | lab::VulkanVariant::PackedPrefillHead,
            ) => ("decode", generation),
            Self::Vulkan(_) => ("weighted", combined),
        })
    }

    fn warm_append(self, phase: Option<Phase>, depth: usize) -> bool {
        use lab::VulkanVariant::*;
        match self {
            Self::Vulkan(PackedSplitPrefill) => phase != Some(Phase::Decode),
            Self::Vulkan(PackedAdaptiveAttention | PackedLongAttention | PackedTuned) => {
                phase != Some(Phase::Prefill) && depth >= 4096
            }
            _ => false,
        }
    }

    fn wide(self) -> bool {
        matches!(
            self,
            Self::Vulkan(
                lab::VulkanVariant::PackedWide
                    | lab::VulkanVariant::PackedLongAttention
                    | lab::VulkanVariant::PackedTuned
            )
        )
    }
}

#[derive(Parser)]
#[command(name = "bench")]
struct Cli {
    /// Model checkpoint
    #[arg(long = "model", value_name = "PATH")]
    path: PathBuf,
    #[command(flatten)]
    backend: cli::BackendArgs,
    /// Benchmark to run
    #[arg(long, value_enum)]
    mode: Mode,
    /// Measured repetitions per case
    #[arg(
        long,
        value_name = "N",
        default_value_t = NonZeroUsize::new(PROMOTION_REPETITIONS).unwrap()
    )]
    repetitions: NonZeroUsize,
    /// Restrict the benchmark to a single prompt length or decode depth
    #[arg(long, value_name = "N")]
    depth: Option<NonZeroUsize>,
    /// CPU integer decode comparison
    #[arg(long, value_enum, group = "comparison")]
    compare_int8: Option<IntegerVariant>,
    /// CPU suite comparison
    #[arg(long, value_name = "VARIANT", group = "comparison")]
    compare_cpu: Option<lab::CpuVariant>,
    /// Vulkan suite or decode profile comparison
    #[arg(long, value_name = "VARIANT", group = "comparison")]
    compare_vulkan: Option<lab::VulkanVariant>,
    /// Restrict a paired suite to one phase
    #[arg(long, value_enum)]
    phase: Option<Phase>,
    /// Limit generation to 16 tokens in a paired suite at one decode depth
    #[arg(long)]
    screen: bool,
}

struct Options {
    path: PathBuf,
    backend: Backend,
    mode: Mode,
    repetitions: usize,
    depth: Option<usize>,
    compare: Option<Compare>,
    phase: Option<Phase>,
    screen: bool,
}

fn invalid(message: impl Into<String>) -> Box<dyn std::error::Error> {
    io::Error::other(message.into()).into()
}

impl Cli {
    fn resolve(self) -> Result<Options, clap::Error> {
        self.validate().map_err(cli::usage_error::<Self>)
    }

    fn validate(self) -> Result<Options, &'static str> {
        let backend = self.backend.resolve()?;
        let mode = self.mode;
        let phase = self.phase;
        let screen = self.screen;
        let depth = self.depth.map(NonZeroUsize::get);
        let compare = self
            .compare_int8
            .map(|variant| Compare::Cpu(variant.into()))
            .or(self.compare_cpu.map(Compare::CpuVariant))
            .or(self.compare_vulkan.map(Compare::Vulkan));
        if matches!(mode, Mode::DecodeProfile) && !matches!(backend, Backend::Vulkan { .. }) {
            return Err("--mode decode-profile requires Vulkan");
        }
        match compare {
            Some(Compare::Cpu(_) | Compare::CpuVariant(_))
                if !matches!((backend, mode), (Backend::Cpu { .. }, Mode::Suite)) =>
            {
                return Err("CPU comparisons require the CPU suite");
            }
            Some(Compare::Vulkan(_))
                if !matches!(
                    (backend, mode),
                    (Backend::Vulkan { .. }, Mode::Suite | Mode::DecodeProfile)
                ) =>
            {
                return Err("--compare-vulkan requires the Vulkan suite or decode profile");
            }
            _ => {}
        }
        let prompt_depth = phase != Some(Phase::Decode)
            && depth.is_some_and(|depth| {
                PROMPT_LENGTHS.contains(&depth)
                    || (depth == WIDE_DEPTH && compare.is_some_and(Compare::wide))
            });
        let decode_depth = phase != Some(Phase::Prefill)
            && depth.is_some_and(|depth| {
                DECODE_DEPTHS.contains(&depth)
                    || (depth == WIDE_DEPTH && compare.is_some_and(Compare::wide))
            });
        let warm_append_depth = depth.is_some_and(|depth| {
            DECODE_DEPTHS.contains(&depth)
                && compare.is_some_and(|variant| variant.warm_append(phase, depth))
        });
        if screen && (!matches!(mode, Mode::Suite) || compare.is_none() || !decode_depth) {
            return Err("--screen requires a depth-filtered paired suite with decode cases");
        }
        if phase.is_some() && (!matches!(mode, Mode::Suite) || compare.is_none()) {
            return Err("--phase requires a paired suite");
        }
        if let Some(depth) = depth {
            let valid = match mode {
                Mode::Suite => prompt_depth || decode_depth || warm_append_depth,
                Mode::DecodeProfile => [32, 8192].contains(&depth),
                Mode::Kernels => false,
            };
            if !valid {
                return Err("no case at the requested --depth for this --mode");
            }
        }
        let repetitions = self.repetitions.get();
        repetitions
            .checked_add(WARMUPS)
            .ok_or("repetition count overflows with warmups")?;
        Ok(Options {
            path: self.path,
            backend,
            mode,
            repetitions,
            depth,
            compare,
            phase,
            screen,
        })
    }
}

#[derive(Clone, Copy, Serialize)]
struct Allocations {
    alloc_calls: u64,
    realloc_calls: u64,
    free_calls: u64,
    bytes_requested: u64,
}

static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static REALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static FREE_CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES_REQUESTED: AtomicU64 = AtomicU64::new(0);

struct MeasuredAllocator;

// The counters do not touch or wrap the allocated memory. Every call forwards the
// original layout and pointer to System with the caller's allocator preconditions.
unsafe impl GlobalAlloc for MeasuredAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Relaxed);
        BYTES_REQUESTED.fetch_add(layout.size() as u64, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Relaxed);
        BYTES_REQUESTED.fetch_add(layout.size() as u64, Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        REALLOC_CALLS.fetch_add(1, Relaxed);
        BYTES_REQUESTED.fetch_add(size as u64, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        FREE_CALLS.fetch_add(1, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: MeasuredAllocator = MeasuredAllocator;

impl Allocations {
    fn current() -> Self {
        Self {
            alloc_calls: ALLOC_CALLS.load(Relaxed),
            realloc_calls: REALLOC_CALLS.load(Relaxed),
            free_calls: FREE_CALLS.load(Relaxed),
            bytes_requested: BYTES_REQUESTED.load(Relaxed),
        }
    }

    fn delta(self, before: Self) -> Self {
        Self {
            alloc_calls: self.alloc_calls.wrapping_sub(before.alloc_calls),
            realloc_calls: self.realloc_calls.wrapping_sub(before.realloc_calls),
            free_calls: self.free_calls.wrapping_sub(before.free_calls),
            bytes_requested: self.bytes_requested.wrapping_sub(before.bytes_requested),
        }
    }

    fn plus(self, other: Self) -> Self {
        Self {
            alloc_calls: self.alloc_calls + other.alloc_calls,
            realloc_calls: self.realloc_calls + other.realloc_calls,
            free_calls: self.free_calls + other.free_calls,
            bytes_requested: self.bytes_requested + other.bytes_requested,
        }
    }
}

fn read_proc_fields<const N: usize>(
    mut reader: impl BufRead,
    keys: [&[&str]; N],
) -> io::Result<[Option<String>; N]> {
    let mut values = [const { None }; N];
    let mut limits = keys.map(|names| names.len());
    let mut line = Vec::new();
    while limits.iter().any(|&limit| limit != 0) && reader.read_until(b'\n', &mut line)? != 0 {
        if let Ok(text) = str::from_utf8(&line)
            && let Some((key, value)) = text.split_once(':')
        {
            let key = key.trim();
            for i in 0..N {
                // Keep the first value at each priority. A more preferred
                // name can still replace a fallback found earlier in the file.
                if let Some(priority) = keys[i][..limits[i]].iter().position(|&name| name == key) {
                    let slot = values[i].get_or_insert_with(String::new);
                    slot.clear();
                    slot.push_str(value.trim());
                    limits[i] = priority;
                }
            }
        }
        line.clear();
    }
    Ok(values)
}

fn proc_fields<const N: usize>(path: &str, keys: [&[&str]; N]) -> [Option<String>; N] {
    // Unavailable environment telemetry is reported as null, not a run failure.
    fs::File::open(path)
        .and_then(|file| read_proc_fields(BufReader::new(file), keys))
        .unwrap_or([const { None }; N])
}

#[derive(Clone, Copy, Default, Serialize)]
struct Memory {
    rss_kib: Option<u64>,
    process_high_water_kib: Option<u64>,
}

impl Memory {
    fn current() -> Self {
        // Telemetry is optional: an unavailable procfs reports JSON nulls.
        fs::File::open("/proc/self/status")
            .and_then(Self::read)
            .unwrap_or_default()
    }

    fn read(mut reader: impl Read) -> io::Result<Self> {
        let mut buffer = [0; 1024];
        let mut carried = 0;
        let mut skipping = false;
        let mut memory = Self::default();
        loop {
            let count = match reader.read(&mut buffer[carried..]) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => result?,
            };
            if count == 0 {
                if !skipping {
                    memory.read_line(&buffer[..carried]);
                }
                return Ok(memory);
            }

            let end = carried + count;
            let mut start = 0;
            // The carried bytes contain no newline. Only search newly read bytes.
            for (index, &byte) in buffer[carried..end].iter().enumerate() {
                if byte != b'\n' {
                    continue;
                }
                let newline = carried + index;
                if !std::mem::take(&mut skipping) {
                    memory.read_line(&buffer[start..newline]);
                    if memory.rss_kib.is_some() && memory.process_high_water_kib.is_some() {
                        return Ok(memory);
                    }
                }
                start = newline + 1;
            }

            carried = end - start;
            // Linux emits VmRSS/VmHWM as short decimal fields; other lines,
            // notably Groups, can span any number of buffers.
            if skipping || carried == buffer.len() {
                skipping = true;
                carried = 0;
            } else if start != 0 {
                buffer.copy_within(start..end, 0);
            }
        }
    }

    fn read_line(&mut self, line: &[u8]) {
        let (field, raw) = if let Some(raw) = line.strip_prefix(b"VmRSS:") {
            (&mut self.rss_kib, raw)
        } else if let Some(raw) = line.strip_prefix(b"VmHWM:") {
            (&mut self.process_high_water_kib, raw)
        } else {
            return;
        };
        *field = raw
            .trim_ascii()
            .strip_suffix(b"kB")
            .and_then(|value| str::from_utf8(value.trim_ascii_end()).ok())
            .and_then(|value| value.parse().ok());
    }
}

#[derive(Serialize)]
struct Rep {
    elapsed_ns: u128,
    units: usize,
    units_per_second: f64,
    rss_before: Memory,
    rss_after: Memory,
    rust_allocator: Allocations,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    call_ns: Vec<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<&'static str>,
}

impl Rep {
    fn set_units(&mut self, units: usize) {
        self.units = units;
        self.units_per_second = units as f64 * 1e9 / self.elapsed_ns.max(1) as f64;
    }

    fn then(&self, second: &Self) -> Self {
        let mut combined = Self {
            elapsed_ns: self.elapsed_ns + second.elapsed_ns,
            units: 0,
            units_per_second: 0.0,
            rss_before: self.rss_before,
            rss_after: second.rss_after,
            rust_allocator: self.rust_allocator.plus(second.rust_allocator),
            call_ns: Vec::new(),
            stop: second.stop,
        };
        combined.set_units(second.units);
        combined
    }
}

fn measure<T>(units: usize, action: impl FnOnce() -> Result<T>) -> Result<(T, Rep)> {
    let rss_before = Memory::current();
    let before = Allocations::current();
    let start = Instant::now();
    let value = action()?;
    let elapsed_ns = start.elapsed().as_nanos();
    let rust_allocator = Allocations::current().delta(before);
    let mut rep = Rep {
        elapsed_ns,
        units: 0,
        units_per_second: 0.0,
        rss_before,
        rss_after: Memory::current(),
        rust_allocator,
        call_ns: Vec::new(),
        stop: None,
    };
    rep.set_units(units);
    Ok((value, rep))
}

fn measure_if<T>(
    measured: bool,
    units: usize,
    action: impl FnOnce() -> Result<T>,
) -> Result<(T, Option<Rep>)> {
    if measured {
        let (value, rep) = measure(units, action)?;
        Ok((value, Some(rep)))
    } else {
        Ok((action()?, None))
    }
}

fn measure_call<T>(
    samples: &mut Option<Vec<u128>>,
    action: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some(samples) = samples {
        let start = Instant::now();
        let value = action()?;
        samples.push(start.elapsed().as_nanos());
        Ok(value)
    } else {
        action()
    }
}

#[derive(Serialize)]
struct Quantiles {
    median: f64,
    p95: u128,
    p99: u128,
}

fn latency_midpoint(low: u128, high: u128) -> f64 {
    let (sum, carry) = low.overflowing_add(high);
    if carry {
        // Shift the 129-bit sum to divide by two, preserving a sticky bit.
        // At this magnitude, it matters only when rounding just above an f64 tie.
        ((1_u128 << 127) | (sum >> 1) | (sum & 1)) as f64
    } else {
        sum as f64 / 2.0
    }
}

fn quantiles(values: impl IntoIterator<Item = u128>) -> Option<Quantiles> {
    select_quantiles(&mut values.into_iter().collect::<Vec<_>>())
}

fn select_quantiles(samples: &mut [u128]) -> Option<Quantiles> {
    let len = samples.len();
    if len == 0 {
        return None;
    }
    let middle = len / 2;
    // Zero-based nearest rank, widening before multiplying the sample count.
    let rank = |percent: u128| ((len as u128 * percent).div_ceil(100) - 1) as usize;
    let (p95_index, p99_index) = (rank(95), rank(99));

    // A fixed number of in-place O(n) selections, shrinking to the upper
    // partition for each successive rank instead of sorting all samples.
    let (lower, upper_middle, upper) = samples.select_nth_unstable(middle);
    let median = if len.is_multiple_of(2) {
        latency_midpoint(*lower.iter().max().unwrap(), *upper_middle)
    } else {
        *upper_middle as f64
    };
    let (p95, above_p95) = if p95_index == middle {
        (*upper_middle, upper)
    } else {
        let (_, p95, above_p95) = upper.select_nth_unstable(p95_index - middle - 1);
        (*p95, above_p95)
    };
    let p99 = if p99_index == p95_index {
        p95
    } else {
        *above_p95.select_nth_unstable(p99_index - p95_index - 1).1
    };
    Some(Quantiles { median, p95, p99 })
}

fn median_f64(values: &mut [f64]) -> f64 {
    let len = values.len();
    let (lower, upper_middle, _) = values.select_nth_unstable_by(len / 2, f64::total_cmp);
    if len.is_multiple_of(2) {
        lower
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .unwrap()
            .midpoint(*upper_middle)
    } else {
        *upper_middle
    }
}

fn paired_throughput_ratio([base, candidate]: [&[Rep]; 2], pairs: usize) -> Result<f64> {
    if pairs == 0 || base.len() != pairs || candidate.len() != pairs {
        return Err(invalid(format!(
            "expected {pairs} complete measured pairs, got {} baseline and {} candidate measurements",
            base.len(),
            candidate.len()
        )));
    }
    // Alternation puts adjacent measurements at the same index, not at the
    // same rank. Take their ratios before reducing to a bucket statistic.
    let mut ratios = Vec::with_capacity(pairs);
    for (base, candidate) in base.iter().zip(candidate) {
        let ratio = candidate.units_per_second / base.units_per_second;
        if base.elapsed_ns == 0 || candidate.elapsed_ns == 0 || !ratio.is_finite() || ratio <= 0.0 {
            return Err(invalid(
                "paired throughput requires positive measured rates",
            ));
        }
        ratios.push(ratio);
    }
    Ok(median_f64(&mut ratios))
}

#[derive(Serialize)]
struct SuiteMeasurements<'a> {
    raw_reps: &'a [Rep],
    latency_ns: Option<Quantiles>,
    call_latency_ns: Option<Quantiles>,
    first_call_latency_ns: Option<Quantiles>,
    call_latency_after_first_ns: Option<Quantiles>,
    median_units_per_second: f64,
}

impl<'a> SuiteMeasurements<'a> {
    fn new(reps: &'a [Rep]) -> Self {
        let call_count = reps.iter().map(|rep| rep.call_ns.len()).sum::<usize>();
        let mut scratch = Vec::with_capacity(call_count.max(reps.len()));
        let mut rates: Vec<_> = reps.iter().map(|rep| rep.units_per_second).collect();
        Self {
            raw_reps: reps,
            latency_ns: refill_quantiles(&mut scratch, reps.iter().map(|rep| rep.elapsed_ns)),
            call_latency_ns: refill_quantiles(
                &mut scratch,
                reps.iter().flat_map(|rep| rep.call_ns.iter().copied()),
            ),
            first_call_latency_ns: refill_quantiles(
                &mut scratch,
                reps.iter().filter_map(|rep| rep.call_ns.first().copied()),
            ),
            call_latency_after_first_ns: refill_quantiles(
                &mut scratch,
                reps.iter()
                    .flat_map(|rep| rep.call_ns.iter().skip(1).copied()),
            ),
            median_units_per_second: median_f64(&mut rates),
        }
    }
}

fn refill_quantiles(
    scratch: &mut Vec<u128>,
    values: impl Iterator<Item = u128>,
) -> Option<Quantiles> {
    scratch.clear();
    scratch.extend(values);
    select_quantiles(scratch)
}

fn paired_stream_p95_ratio(measurements: [&SuiteMeasurements<'_>; 2]) -> Option<f64> {
    let [base, candidate] =
        measurements.map(|stats| stats.call_latency_after_first_ns.as_ref().map(|q| q.p95));
    let (base, candidate) = (base?, candidate?);
    // Zero means the clock did not resolve the p95, not infinite speed.
    (base != 0 && candidate != 0).then(|| candidate as f64 / base as f64)
}

#[derive(Serialize)]
struct SuiteRow<'a> {
    run_id: &'a str,
    kind: &'static str,
    case: &'a str,
    shape: Value,
    unit: &'a str,
    variant: &'a str,
    #[serde(flatten)]
    measurements: SuiteMeasurements<'a>,
}

struct Reporter<W> {
    out: W,
    run_id: String,
}

impl<W: Write> Reporter<W> {
    fn emit(&mut self, mut row: Value) -> Result<()> {
        row["run_id"] = json!(self.run_id);
        Self::write_row(&mut self.out, &row)
    }

    fn write_row(out: &mut W, row: &impl Serialize) -> Result<()> {
        serde_json::to_writer(&mut *out, row)?;
        writeln!(out)?;
        out.flush()?;
        Ok(())
    }

    fn suite_case(&mut self, case: &str, shape: Value, units: &str, reps: &[Rep]) -> Result<()> {
        self.variant_case(
            case,
            shape,
            units,
            "selected_production_baseline",
            SuiteMeasurements::new(reps),
        )
    }

    fn variant_case(
        &mut self,
        case: &str,
        shape: Value,
        units: &str,
        variant: &str,
        measurements: SuiteMeasurements<'_>,
    ) -> Result<()> {
        Self::write_row(
            &mut self.out,
            &SuiteRow {
                run_id: &self.run_id,
                kind: "suite",
                case,
                shape,
                unit: units,
                variant,
                measurements,
            },
        )
    }
}

fn read_value(path: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|contents| contents.trim().to_owned())
}

fn linux_dirs(path: &str, prefix: &str) -> Vec<PathBuf> {
    let mut entries = fs::read_dir(path)
        .into_iter()
        .flatten()
        .filter_map(std::result::Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .as_encoded_bytes()
                .starts_with(prefix.as_bytes())
        })
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    entries.sort_unstable();
    entries
}

fn command(executable: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(executable)
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn thermal() -> Vec<Value> {
    linux_dirs("/sys/class/thermal", "thermal_zone").into_iter().map(|path| json!({
        "zone": path.file_name().map(|part| part.to_string_lossy()),
        "type": read_value(path.join("type")),
        "millidegrees_c": read_value(path.join("temp")).and_then(|value| value.parse::<i64>().ok()),
    })).collect()
}

fn environment() -> Value {
    let [cpu, cpu_flags] = proc_fields(
        "/proc/cpuinfo",
        [
            &["model name", "Hardware", "Processor"],
            &["flags", "Features"],
        ],
    );
    let [allowed_cpus] = proc_fields("/proc/thread-self/status", [&["Cpus_allowed_list"]]);
    let cpu_topology = linux_dirs("/sys/devices/system/cpu", "cpu")
        .into_iter()
        .filter_map(|path| {
            let id = path
                .file_name()?
                .to_str()?
                .strip_prefix("cpu")?
                .parse::<usize>()
                .ok()?;
            let topology = path.join("topology");
            Some(json!({
                "cpu": id, "core_id": read_value(topology.join("core_id")),
                "package_id": read_value(topology.join("physical_package_id")),
                "core_cpus": read_value(topology.join("core_cpus_list")),
                "kernel_core_type": read_value(topology.join("core_type")),
                "capacity": read_value(path.join("cpu_capacity")),
            }))
        })
        .collect::<Vec<_>>();
    let cpufreq = linux_dirs("/sys/devices/system/cpu/cpufreq", "policy").into_iter().map(|path| json!({
        "cpus": read_value(path.join("affected_cpus")), "governor": read_value(path.join("scaling_governor")),
        "energy_preference": read_value(path.join("energy_performance_preference")),
        "scaling_max_khz": read_value(path.join("scaling_max_freq")),
        "hardware_max_khz": read_value(path.join("cpuinfo_max_freq")),
    })).collect::<Vec<_>>();
    let power = linux_dirs("/sys/class/power_supply", "")
        .into_iter()
        .map(|path| {
            json!({
                "supply": path.file_name().map(|name| name.to_string_lossy()),
                "type": read_value(path.join("type")), "online": read_value(path.join("online")),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "arch": env::consts::ARCH, "kernel": read_value("/proc/sys/kernel/osrelease"),
        "cpu": cpu, "cpu_flags_first_logical": cpu_flags, "allowed_cpus": allowed_cpus,
        "cpu_topology": cpu_topology, "cpufreq": cpufreq, "power_supplies": power,
        "intel_p_core_cpus": read_value("/sys/bus/event_source/devices/cpu_core/cpus"),
        "intel_e_core_cpus": read_value("/sys/bus/event_source/devices/cpu_atom/cpus"),
        "platform_profile": read_value("/sys/firmware/acpi/platform_profile"),
        "thermal_start": thermal(),
        "perf_event_paranoid": read_value("/proc/sys/kernel/perf_event_paranoid"),
        "perf_counters": "not collected; use external perf stat if permitted",
        "runtime_git_head": command("git", &["rev-parse", "HEAD"]),
        "runtime_git_dirty": command("git", &[
            "--no-optional-locks", "status", "--porcelain", "--no-branch", "--no-show-stash",
            "--untracked-files=normal",
        ]).map(|changes| !changes.is_empty()),
        "rustc_on_path": command("rustc", &["--version"]),
    })
}

fn run_header(
    report: &mut Reporter<impl Write>,
    opts: &Options,
    model: &Model,
    env: &Value,
) -> Result<()> {
    let (backend, requested) = match opts.backend {
        Backend::Cpu { threads } => ("cpu", json!({"threads": threads.map(NonZeroUsize::get)})),
        Backend::Vulkan { device_uuid } => (
            "vulkan",
            json!({"device_uuid": device_uuid.map(|id| id.to_string())}),
        ),
    };
    let selected_workers = match model.backend() {
        BackendInfo::Cpu { threads } => Some(threads.get()),
        BackendInfo::Vulkan { .. } => None,
    };
    #[cfg(feature = "vulkan")]
    let device = lab::vulkan_details(model).map(|details| {
        let [major, minor, patch] = details.api_version;
        json!({
            "name": details.device.name,
            "uuid": details.device.uuid.to_string(),
            "properties": {
                "api": format!("{major}.{minor}.{patch}"),
                "driver_version_raw": details.driver_version,
                "driver_name": details.driver_name,
                "driver_info": details.driver_info,
                "vendor_id": details.vendor_id,
                "device_id": details.device_id,
                "physical_device_type": details.device_type.as_raw(),
                "timestamp_period_ns": details.timestamp_period_ns,
                "selected_compute_queue": {
                    "family": details.queue_family,
                    "timestamp_valid_bits": details.timestamp_valid_bits,
                },
            },
        })
    });
    #[cfg(not(feature = "vulkan"))]
    let device = Value::Null;
    let paired_suite = matches!(opts.mode, Mode::Suite) && opts.compare.is_some();
    report.emit(json!({
        "kind": "run", "schema_version": 5,
        "mode": match opts.mode { Mode::Suite => "suite", Mode::Kernels => "kernels", Mode::DecodeProfile => "decode-profile" },
        "backend": backend, "requested": requested, "selected_cpu_workers": selected_workers, "device": device,
        "crate_version": env!("CARGO_PKG_VERSION"), "debug_assertions": cfg!(debug_assertions),
        "artifact": {"path": opts.path.to_string_lossy(), "bytes": CHECKPOINT_BYTES,
            "sha256": hex(&CHECKPOINT_SHA256), "revision": CHECKPOINT_REVISION},
        "repetitions": opts.repetitions, "warmups_per_case": WARMUPS,
        "depth_filter": opts.depth, "phase_filter": opts.phase, "screen": opts.screen,
        "paired_suite": paired_suite.then(|| json!({
            "raw_reps_order": "pair index; alternate execution order, baseline first in pair zero",
            "throughput_statistic": "median of candidate / baseline rates within each pair",
        })),
        "seed": SessionOptions::default().seed, "kv_dtype": "f16",
        "context_capacity": if opts.compare.is_some_and(Compare::wide) && matches!(opts.mode, Mode::Suite) { WIDE_DEPTH + STEPS + 1 } else { CONTEXT },
        "environment": env,
        "compare": opts.compare.map(Compare::name),
        "limits": [
            "Wall time is authoritative; RSS is process-wide, not device memory.",
            "Rust allocator counts process-wide allocation traffic, not retained bytes or native driver allocations; instrumentation is enabled during timings.",
            "Cold startup creates a fresh model, not a cold OS page cache; OS/device caches, clocks and thermal state are not controlled.",
            "Long prompts repeat fixed text within the exact rendered chat template; each depth has one fixed workload.",
            "Missing OS metadata is null; affinity and CPU power settings are never changed by the harness.",
            "runtime_git_* and rustc_on_path are queried at run time and do not identify the benchmark binary's build.",
            "Kernel probes and suite comparisons alternate variant order; llama-bench is reported separately.",
        ]
    }))
}

struct Workload {
    name: &'static str,
    request: &'static str,
    body: &'static str,
}

const WORKLOADS: [Workload; 4] = [
    Workload {
        name: "natural_text",
        request: "Explain what the harbor crew saw that morning.",
        body: "At low tide the crew found long ribbons of kelp across the harbor entrance. The early ferry waited beside the red buoy while a small boat checked the depth. By noon, the wind had turned, and they could follow the usual route again.",
    },
    Workload {
        name: "code",
        request: "Review the Rust snippet and explain the invariant.",
        body: "```rust\nfn running_sum(values: &[i32]) -> Vec<i64> {\n    let mut total = 0i64;\n    values.iter().map(|&next| { total += i64::from(next); total }).collect()\n}\n```\nThe result should contain one prefix sum per input value; discuss empty and negative inputs as well.",
    },
    Workload {
        name: "tool_and_copy",
        request: "Summarize the lookup results and preserve the identifiers.",
        body: "<tool_call>\n<function=lookup>\n<parameter=query>\nKestrel 14 east gate\n</parameter>\n</function>\n</tool_call>\nRecord 7201: Kestrel 14 east gate. Record 7202: Kestrel 22 west gate. Record 7201: Kestrel 14 east gate. Record 7203: Kestrel 07 north gate.",
    },
    Workload {
        name: "multilingual",
        request: "请用中文总结以下资料。",
        body: "山地站点每天记录气温和风速。昨晚的风来自北方，河谷的观测结果不同。\nEn la estación alta, el viento cambió antes del amanecer. La estación del valle registró lluvia durante la tarde.\nشرح الفريق الفرق بين القياسات في المحطتين.",
    },
];

fn prefill_cases(only: Option<usize>) -> impl Iterator<Item = (usize, &'static Workload)> {
    PROMPT_LENGTHS
        .into_iter()
        .zip(WORKLOADS.iter().cycle())
        .filter(move |&(depth, _)| only.is_none_or(|wanted| wanted == depth))
}

fn decode_cases(only: Option<usize>) -> impl Iterator<Item = (usize, &'static Workload)> {
    DECODE_DEPTHS
        .into_iter()
        .zip(&WORKLOADS)
        .filter(move |&(depth, _)| only.is_none_or(|wanted| wanted == depth))
}

fn split_prefill_scored_append(prefix: usize, width: usize, has_pending: bool) -> bool {
    // Vulkan mode 0 prepends the pending ID to the suffix. Only a physical
    // singleton beyond record::SINGLE_TILE_PREFIX exercises split-KV at every
    // attention layer. Batches can still split at the cropped final layer.
    width == 1 && !has_pending && prefix + width > 128
}

fn render(out: &mut String, message: &str) {
    out.clear();
    out.push_str(CHAT_START);
    out.push_str(message.trim());
    out.push_str(CHAT_END);
}

fn prompt(model: &Model, workload: &Workload, depth: usize) -> Result<Vec<u32>> {
    // Keep the publisher's one-user thinking template intact. Cut only the user
    // body, then re-encode the actual rendered prompt (including Unicode edges).
    let tokenizer = model.tokenizer();
    let mut encoder = tokenizer.encoder();
    let mut prefix = Vec::new();
    let mut suffix = Vec::new();
    encoder.encode_into(CHAT_START, EncodeMode::Rendered, &mut prefix)?;
    encoder.encode_into(CHAT_END, EncodeMode::Rendered, &mut suffix)?;
    let budget = depth
        .checked_sub(suffix.len())
        .filter(|&end| end > prefix.len())
        .ok_or_else(|| invalid("prompt length cannot fit the chat template"))?;
    let mut message = workload.request.to_owned();
    let mut rendered = String::new();
    let mut tokens = Vec::new();
    loop {
        render(&mut rendered, &message);
        tokens.clear();
        encoder.encode_into(&rendered, EncodeMode::Rendered, &mut tokens)?;
        if tokens.len() >= depth {
            break;
        }
        // Double the growing body rather than repeatedly tokenizing one extra paragraph.
        if message == workload.request {
            message.push('\n');
            message.push_str(workload.body);
        } else {
            message.extend_from_within(workload.request.len()..);
        }
    }
    if !tokens.starts_with(&prefix) || !tokens.ends_with(&suffix) {
        return Err(invalid("unexpected chat boundary tokenization"));
    }
    let mut candidate = Vec::new();
    let mut body_text = String::new();
    for end in (prefix.len() + 1..=budget).rev() {
        tokenizer.decode_into(&tokens[prefix.len()..end], DecodeMode::All, &mut body_text)?;
        let body = body_text.trim();
        if body.is_empty() || body.ends_with('\u{fffd}') {
            continue;
        }
        render(&mut rendered, body);
        candidate.clear();
        encoder.encode_into(&rendered, EncodeMode::Rendered, &mut candidate)?;
        if candidate.len() < depth {
            // A cut at a whitespace or UTF-8 boundary may leave a few slots.
            message.clear();
            message.push_str(body);
            for _ in candidate.len()..depth {
                message.push_str(" x");
            }
            render(&mut rendered, &message);
            candidate.clear();
            encoder.encode_into(&rendered, EncodeMode::Rendered, &mut candidate)?;
        }
        if candidate.len() == depth
            && candidate.starts_with(&prefix)
            && candidate.ends_with(&suffix)
        {
            return Ok(candidate);
        }
    }
    Err(invalid(format!(
        "could not construct {} prompt at {depth} tokens",
        workload.name
    )))
}

fn teacher(model: &Model, workload: &Workload) -> Result<Vec<u32>> {
    let mut encoder = model.tokenizer().encoder();
    let mut message = workload.body.to_owned();
    let mut tokens = Vec::new();
    loop {
        tokens.clear();
        encoder.encode_into(&message, EncodeMode::Rendered, &mut tokens)?;
        if tokens.len() >= STEPS {
            tokens.truncate(STEPS);
            if tokens.iter().copied().any(is_stop_token) {
                return Err(invalid("teacher continuation contains a generation stop"));
            }
            return Ok(tokens);
        }
        message.push('\n');
        message.push_str(workload.body);
    }
}

fn token_hash(ids: &[u32]) -> String {
    // SAFETY: u32 has no padding, all of these bytes are initialized, and
    // BotPsy only builds on little-endian hosts. The view borrows the ID slice.
    let bytes = unsafe { std::slice::from_raw_parts(ids.as_ptr().cast(), size_of_val(ids)) };
    hex(&Sha256::digest(bytes))
}

fn session_options(sampler: Sampler) -> SessionOptions {
    SessionOptions {
        sampler,
        context_len: CONTEXT,
        ..SessionOptions::default()
    }
}

fn stop_name(stop: Stop) -> &'static str {
    match stop {
        Stop::OutputFull => "output_full",
        Stop::EndOfSequence => "eos",
        Stop::ContextFull => "context_full",
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FirstToken {
    prompt_tokens: usize,
    stop: Stop,
    id: u32,
}

fn first_token(model: &Model, rendered: &str) -> Result<(Session, FirstToken)> {
    let tokens = model.tokenizer().encode(rendered, EncodeMode::Rendered)?;
    let mut session = model.new_session(session_options(Sampler::default()))?;
    session.append(&tokens)?;
    let mut out = [u32::MAX];
    let result = session.generate(&mut out)?;
    check_generation_output(&out, out.len(), result).map_err(invalid)?;
    if session.len() != tokens.len() + result.written {
        return Err(invalid("first-token case did not commit its output"));
    }
    Ok((
        session,
        FirstToken {
            prompt_tokens: tokens.len(),
            stop: result.stop,
            id: out[0],
        },
    ))
}

fn startup(report: &mut Reporter<impl Write>, opts: &Options, env: &Value) -> Result<Model> {
    let mut rendered = String::new();
    render(&mut rendered, WORKLOADS[0].request);
    let (mut open, mut cold, mut warm) = (Vec::new(), Vec::new(), Vec::new());
    let mut index = 0;
    let mut expected = None;
    let (model, first) = loop {
        let measured = index >= WARMUPS;
        let (model, opened) =
            measure_if(measured, 1, || Ok(Model::load(&opts.path, opts.backend)?))?;
        let ((session, first), first_rep) =
            measure_if(measured, 1, || first_token(&model, &rendered))?;
        drop(session);
        let ((session, again), warm_rep) =
            measure_if(measured, 1, || first_token(&model, &rendered))?;
        drop(session);
        if first != again || expected.is_some_and(|expected| first != expected) {
            return Err(invalid(
                "first-token output changed with fixed seed and prompt",
            ));
        }
        expected = Some(first);
        if let (Some(opened), Some(mut first_rep), Some(mut warm_rep)) =
            (opened, first_rep, warm_rep)
        {
            first_rep.stop = Some(stop_name(first.stop));
            warm_rep.stop = Some(stop_name(again.stop));
            cold.push(opened.then(&first_rep));
            open.push(opened);
            warm.push(warm_rep);
        }
        index += 1;
        if index == WARMUPS + opts.repetitions {
            break (model, first);
        }
    };
    run_header(report, opts, &model, env)?;
    report.suite_case(
        "fresh_verified_open",
        json!({"cache_policy": "OS and driver caches uncontrolled"}),
        "models",
        &open,
    )?;
    let shape = json!({
        "workload": WORKLOADS[0].name, "prompt_tokens": first.prompt_tokens, "sampler": "botpsy",
        "first_token_id": first.id,
        "timed": "tokenization, session creation, append and generation through one token; excludes detokenization and teardown",
    });
    let mut cold_shape = shape.clone();
    cold_shape["timed"] = json!(
        "sum of fresh verified open and the warm-model case's stages, excluding probes between stages"
    );
    report.suite_case("first_token_fresh_model", cold_shape, "tokens", &cold)?;
    report.suite_case("first_token_warm_model", shape, "tokens", &warm)?;
    Ok(model)
}

fn suite(report: &mut Reporter<impl Write>, opts: &Options, env: &Value) -> Result<()> {
    let model = if opts.depth.is_some() {
        let model = Model::load(&opts.path, opts.backend)?;
        run_header(report, opts, &model, env)?;
        model
    } else {
        startup(report, opts, env)?
    };
    let iterations = WARMUPS + opts.repetitions;
    let mut prefill = prefill_cases(opts.depth).peekable();
    if prefill.peek().is_some() {
        let mut session = model.new_session(session_options(Sampler::default()))?;
        for (depth, workload) in prefill {
            let prompt = prompt(&model, workload, depth)?;
            let mut reps = Vec::new();
            for rep in 0..iterations {
                session.clear()?;
                let (_, measurement) =
                    measure_if(rep >= WARMUPS, depth, || Ok(session.append(&prompt)?))?;
                if session.len() != depth {
                    return Err(invalid("append did not commit the full prompt"));
                }
                if let Some(measurement) = measurement {
                    reps.push(measurement);
                }
            }
            report.suite_case("prefill", json!({
                "workload": workload.name, "prompt_tokens": depth, "prompt_sha256_le_u32": token_hash(&prompt),
                "timed": "append only; does not project vocabulary logits",
            }), "prompt_tokens", &reps)?;
        }
    }
    for (depth, workload) in decode_cases(opts.depth) {
        let prompt = prompt(&model, workload, depth)?;
        let continuation = teacher(&model, workload)?;
        let shape = json!({"workload": workload.name, "prefix_tokens": depth, "requested_tokens": STEPS,
            "prompt_sha256_le_u32": token_hash(&prompt)});
        let forced = {
            let mut reps = Vec::new();
            let mut session = model.new_session(session_options(Sampler::default()))?;
            session.append(&prompt)?;
            let mut warm = session.checkpoint()?;
            for rep in 0..iterations {
                warm.reset()?;
                let measured = rep >= WARMUPS;
                let mut call_ns = measured.then(|| Vec::with_capacity(STEPS));
                let (_, measurement) = measure_if(measured, STEPS, || {
                    for &teacher in &continuation {
                        black_box(measure_call(
                            &mut call_ns,
                            || Ok(warm.force_next(teacher)?),
                        )?);
                    }
                    Ok(())
                })?;
                if warm.len() != depth + STEPS {
                    return Err(invalid(
                        "forced decode did not advance by the teacher continuation length",
                    ));
                }
                if let (Some(mut measurement), Some(call_ns)) = (measurement, call_ns) {
                    measurement.call_ns = call_ns;
                    reps.push(measurement);
                }
            }
            reps
        };
        let mut forced_shape = shape.clone();
        forced_shape["teacher_sha256_le_u32"] = json!(token_hash(&continuation));
        forced_shape["sampler"] = json!("botpsy");
        forced_shape["timed"] = json!(
            "full tied-head projection and normal selection, commit teacher ID; not user-visible generation"
        );
        report.suite_case("forced_decode", forced_shape, "teacher_steps", &forced)?;
        for (sampler, label) in [(Sampler::Greedy, "greedy"), (Sampler::default(), "botpsy")] {
            let mut generation = model.new_session(session_options(sampler))?;
            generation.append(&prompt)?;
            let mut warm = generation.checkpoint()?;
            let mut expected = None;
            let mut measurements = [Vec::new(), Vec::new()];
            for rep in 0..iterations {
                // Alternate the public single-token/full-slice calls within every pair.
                for index in [rep % 2, (rep + 1) % 2] {
                    warm.reset()?;
                    let (measurement, outcome) =
                        generate(&mut warm, index == 0, STEPS, rep >= WARMUPS)?;
                    if !outcome.matches_or_record(&mut expected) {
                        return Err(invalid(format!(
                            "generation replay differs for {label} at depth {depth}"
                        )));
                    }
                    if let Some(measurement) = measurement {
                        measurements[index].push(measurement);
                    }
                }
            }
            let outcome = expected.ok_or_else(|| invalid("missing generation results"))?;
            let output_hash = token_hash(outcome.ids());
            for (index, reps) in measurements.iter().enumerate() {
                let mut gen_shape = shape.clone();
                gen_shape["sampler"] = json!(label);
                gen_shape["max_caller_output_slice"] = json!(if index == 0 { 1 } else { STEPS });
                gen_shape["call_latency_scope"] = json!(if index == 0 {
                    "one token per call"
                } else {
                    "one full-slice request using the production internal burst policy; not inter-token latency"
                });
                gen_shape["generated_sha256_le_u32"] = json!(output_hash);
                report.suite_case(
                    if index == 0 {
                        "generate_streaming"
                    } else {
                        "generate_burst"
                    },
                    gen_shape,
                    "generated_tokens",
                    reps,
                )?;
            }
        }
    }
    Ok(())
}

fn compare_variant(
    report: &mut Reporter<impl Write>,
    opts: &Options,
    env: &Value,
    variant: Compare,
) -> Result<()> {
    let (model, block_model) = match variant {
        #[cfg(feature = "vulkan")]
        Compare::Vulkan(v) if v.uses_block_major_head() => {
            let checkpoint = Checkpoint::open(&opts.path)?;
            let base = checkpoint.clone().into_model(opts.backend)?;
            let candidate = lab::attach(checkpoint, opts.backend, false, Some(v))?;
            (base, Some(candidate))
        }
        _ => (Model::load(&opts.path, opts.backend)?, None),
    };
    run_header(report, opts, &model, env)?;
    let name = variant.name();
    let iterations = WARMUPS + opts.repetitions;
    let mut options = session_options(Sampler::default());
    if variant.wide() {
        options.context_len = WIDE_DEPTH + STEPS + 1;
    }
    let (base_name, base) = match variant {
        Compare::Vulkan(v)
            if v.gdn_chunk().is_none()
                && !matches!(
                    v,
                    lab::VulkanVariant::PackedDot | lab::VulkanVariant::PackedWide
                ) =>
        {
            (
                "packed",
                lab::vulkan_session(&model, options, lab::VulkanVariant::PackedDot)?,
            )
        }
        Compare::CpuVariant(v) => (
            if v == lab::CpuVariant::VnniDecode {
                "avx2-int8"
            } else {
                "selected_production_baseline"
            },
            lab::cpu_variant_session(&model, options, v, true)?,
        ),
        _ => ("f32", lab::f32_session(&model, options)?),
    };
    let mut sessions = [
        base,
        variant.new_candidate(block_model.as_ref().unwrap_or(&model), options)?,
    ];
    let extra_depth = variant
        .wide()
        .then_some((WIDE_DEPTH, &WORKLOADS[3]))
        .filter(|(depth, _)| opts.depth.is_none_or(|wanted| *depth == wanted));
    let (mut prefill_log, mut generation_log) = (0.0, 0.0);
    let (mut warm_append_log, mut warm_append_buckets) = (0.0, 0);
    let split_prefill = matches!(
        variant,
        Compare::Vulkan(lab::VulkanVariant::PackedSplitPrefill)
    );
    let mut all_buckets_pass = true;
    let steps = if opts.screen { SCREEN_STEPS } else { STEPS };
    for (depth, workload) in prefill_cases(opts.depth)
        .chain(extra_depth)
        .filter(|_| opts.phase != Some(Phase::Decode))
    {
        let ids = prompt(&model, workload, depth)?;
        let mut timings = [Vec::new(), Vec::new()];
        for rep in 0..iterations {
            for index in [rep % 2, 1 - rep % 2] {
                sessions[index].clear()?;
                let (_, result) =
                    measure_if(rep >= WARMUPS, depth, || Ok(sessions[index].append(&ids)?))?;
                if sessions[index].len() != depth {
                    return Err(invalid("paired append did not commit the full prompt"));
                }
                if let Some(result) = result {
                    timings[index].push(result);
                }
            }
        }
        let reps = timings.each_ref().map(Vec::as_slice);
        let ratio = paired_throughput_ratio(reps, opts.repetitions)?;
        prefill_log += ratio.ln();
        all_buckets_pass &= ratio >= MIN_BUCKET_RATIO;
        let digest = token_hash(&ids);
        for (variant, reps) in [base_name, name].into_iter().zip(reps) {
            report.variant_case("paired_prefill", json!({
                "workload": workload.name, "prompt_tokens": depth, "prompt_sha256_le_u32": digest,
                "candidate_over_base": ratio,
            }), "prompt_tokens", variant, SuiteMeasurements::new(reps))?;
        }
    }
    let run_decode = opts.phase != Some(Phase::Prefill);
    for (depth, workload) in decode_cases(opts.depth)
        .chain(extra_depth)
        .filter(|&(depth, _)| run_decode || variant.warm_append(opts.phase, depth))
    {
        let ids = prompt(&model, workload, depth)?;
        let prompt_digest = token_hash(&ids);
        for session in &mut sessions {
            session.clear()?;
            session.append(&ids)?;
        }
        let [base, candidate] = &mut sessions;
        let mut warm = [base.checkpoint()?, candidate.checkpoint()?];
        if variant.warm_append(opts.phase, depth) {
            let mut measure_suffixes =
                |states: &mut [botpsy::SessionCheckpoint<'_>; 2],
                 pending: Option<u32>|
                 -> Result<()> {
                    let prefix = depth + usize::from(pending.is_some());
                    for width in [1, 32] {
                        let suffix = &ids[depth - width..];
                        let mut timings = [Vec::new(), Vec::new()];
                        for rep in 0..iterations {
                            for index in [rep % 2, 1 - rep % 2] {
                                states[index].reset()?;
                                let (_, timing) = measure_if(rep >= WARMUPS, width, || {
                                    Ok(states[index].append(suffix)?)
                                })?;
                                if states[index].len() != prefix + width {
                                    return Err(invalid(
                                        "warm append did not preserve the prefix length",
                                    ));
                                }
                                if let Some(timing) = timing {
                                    timings[index].push(timing);
                                }
                            }
                        }
                        let reps = timings.each_ref().map(Vec::as_slice);
                        let ratio = paired_throughput_ratio(reps, opts.repetitions)?;
                        let scored = split_prefill
                            && split_prefill_scored_append(prefix, width, pending.is_some());
                        if scored {
                            warm_append_log += ratio.ln();
                            warm_append_buckets += 1;
                        }
                        let protected = split_prefill
                            || matches!(variant, Compare::Vulkan(lab::VulkanVariant::PackedTuned));
                        if protected {
                            all_buckets_pass &= ratio >= MIN_BUCKET_RATIO;
                        }
                        let suffix_digest = token_hash(suffix);
                        for (plan, reps) in [base_name, name].into_iter().zip(reps) {
                            report.variant_case("paired_warm_append", json!({
                                "workload": workload.name, "prefix_tokens": prefix,
                                "cached_prefix_tokens": depth, "pending_token_id": pending,
                                "suffix_tokens": width, "prompt_sha256_le_u32": prompt_digest,
                                "suffix_sha256_le_u32": suffix_digest, "candidate_over_base": ratio,
                                "scope": if scored {
                                    "warm singleton append without pending; scored and protected"
                                } else if split_prefill {
                                    "warm turn append; protected bucket, not scored"
                                } else if protected {
                                    "warm turn append; protected bucket, not in the weighted score"
                                } else {
                                    "warm turn append; diagnostic, not in the standard paired score"
                                },
                            }), "prompt_tokens", plan, SuiteMeasurements::new(reps))?;
                        }
                    }
                    Ok(())
                };
            measure_suffixes(&mut warm, None)?;
            let pending = ids[0]; // Both plans process the same teacher-committed token.
            for state in &mut warm {
                state.reset()?;
                state.force_next(pending)?;
            }
            let [base, candidate] = &mut warm;
            let mut with_pending = [base.checkpoint()?, candidate.checkpoint()?];
            measure_suffixes(&mut with_pending, Some(pending))?;
        }
        if !run_decode {
            continue;
        }
        let mut outcomes = [None, None];
        for streaming in [true, false] {
            let mut timings = [Vec::new(), Vec::new()];
            for rep in 0..iterations {
                for index in [rep % 2, 1 - rep % 2] {
                    warm[index].reset()?;
                    let (result, outcome) =
                        generate(&mut warm[index], streaming, steps, rep >= WARMUPS)?;
                    if !outcome.matches_or_record(&mut outcomes[index]) {
                        let plan = [base_name, name][index];
                        let mode = if streaming { "streaming" } else { "burst" };
                        return Err(invalid(format!(
                            "generation replay differs for {plan} at depth {depth} in {mode} mode"
                        )));
                    }
                    if let Some(result) = result {
                        timings[index].push(result);
                    }
                }
            }
            let reps = timings.each_ref().map(Vec::as_slice);
            let ratio = paired_throughput_ratio(reps, opts.repetitions)?;
            let measurements = reps.map(SuiteMeasurements::new);
            let p95_ratio = if streaming {
                paired_stream_p95_ratio(measurements.each_ref())
            } else {
                None
            };
            let [Some(base), Some(candidate)] = &outcomes else {
                return Err(invalid("missing paired generation results"));
            };
            let same_count = base.written == candidate.written;
            let same_stop = base.stop == candidate.stop;
            generation_log += ratio.ln();
            all_buckets_pass &= ratio >= MIN_BUCKET_RATIO
                && same_count
                && same_stop
                && (!streaming || p95_ratio.is_some_and(|ratio| ratio <= MAX_STREAM_P95_RATIO));
            for ((variant, stats), outcome) in [base_name, name]
                .into_iter()
                .zip(measurements)
                .zip([base, candidate])
            {
                report.variant_case(if streaming { "paired_streaming" } else { "paired_burst" }, json!({
                    "workload": workload.name, "prefix_tokens": depth, "prompt_sha256_le_u32": prompt_digest,
                    "sampler": "botpsy", "requested_tokens": steps, "generated_sha256_le_u32": token_hash(outcome.ids()),
                    "same_output_count": same_count, "same_output_stop": same_stop,
                    "candidate_over_base": ratio,
                    "candidate_over_base_p95_inter_token_latency": p95_ratio,
                }), "generated_tokens", variant, stats)?;
            }
        }
    }
    if opts.depth.is_some() || opts.phase.is_some() {
        return Ok(());
    }
    let extra = usize::from(variant.wide());
    let generation = (generation_log / (2 * (DECODE_DEPTHS.len() + extra)) as f64).exp();
    let prefill = (prefill_log / (PROMPT_LENGTHS.len() + extra) as f64).exp();
    let combined = (generation.ln() * 0.7 + prefill.ln() * 0.3).exp();
    let warm_append = (warm_append_buckets != 0)
        .then(|| (warm_append_log / f64::from(warm_append_buckets)).exp());
    let (phase, score) = variant.score(generation, prefill, combined, warm_append)?;
    report.emit(json!({
        "kind": "paired_gate", "candidate": name, "baseline": base_name, "context_capacity": options.context_len,
        "generation_geometric_ratio": generation, "prefill_geometric_ratio": prefill, "weighted_ratio": combined,
        "fixed_bucket_and_tail_protection": all_buckets_pass,
        "minimum_repetitions_for_promotion": PROMOTION_REPETITIONS,
        "scored_phase": phase,
        "scored_ratio": score,
        "passed_performance_gate":
            opts.repetitions >= PROMOTION_REPETITIONS && all_buckets_pass && score > 1.0,
        "scope": "Performance gate only; numerical and hardware qualification are independent.",
    }))
}

#[derive(PartialEq)]
struct Generated {
    output: [u32; STEPS],
    written: usize,
    stop: Stop,
}

impl Generated {
    fn ids(&self) -> &[u32] {
        &self.output[..self.written]
    }

    fn matches_or_record(self, expected: &mut Option<Self>) -> bool {
        if let Some(expected) = expected {
            self == *expected
        } else {
            *expected = Some(self);
            true
        }
    }
}

fn generate(
    session: &mut botpsy::SessionCheckpoint<'_>,
    streaming: bool,
    steps: usize,
    measured: bool,
) -> Result<(Option<Rep>, Generated)> {
    let prefix = session.len();
    let mut output = [u32::MAX; STEPS];
    let mut call_ns = (streaming && measured).then(|| Vec::with_capacity(steps));
    let (generation, rep) = if streaming {
        measure_if(measured, 0, || {
            for (i, slot) in output[..steps].iter_mut().enumerate() {
                let generation = measure_call(&mut call_ns, || {
                    Ok(session.generate(std::slice::from_mut(slot))?)
                })?;
                check_generation_count(generation, 1).map_err(invalid)?;
                if generation.stop == Stop::EndOfSequence {
                    return Ok(Generation {
                        written: i + 1,
                        stop: generation.stop,
                    });
                }
            }
            Ok(Generation {
                written: steps,
                stop: Stop::OutputFull,
            })
        })?
    } else {
        measure_if(measured, 0, || Ok(session.generate(&mut output[..steps])?))?
    };
    check_generation_output(&output, steps, generation).map_err(invalid)?;
    let Generation {
        written: used,
        stop,
    } = generation;
    if session.len() != prefix + used {
        return Err(invalid("generate did not commit its full output"));
    }
    let generated = Generated {
        output,
        written: used,
        stop,
    };
    let rep = rep.map(|mut rep| {
        rep.set_units(used);
        rep.call_ns = call_ns.unwrap_or_else(|| vec![rep.elapsed_ns]);
        rep.stop = Some(stop_name(stop));
        rep
    });
    Ok((rep, generated))
}

fn kernel_times(samples: &[Duration], reps: usize) -> Result<Vec<u128>> {
    check_sample_count(samples, reps)?;
    Ok(samples.iter().map(Duration::as_nanos).collect())
}

fn check_sample_count(samples: &[Duration], reps: usize) -> Result<()> {
    if samples.len() != reps {
        return Err(invalid(format!(
            "kernel returned {} samples; expected {reps}",
            samples.len()
        )));
    }
    Ok(())
}

fn kernels(report: &mut Reporter<impl Write>, opts: &Options, env: &Value) -> Result<()> {
    let model = Model::load(&opts.path, opts.backend)?;
    run_header(report, opts, &model, env)?;
    let iterations = WARMUPS + opts.repetitions;
    let ((bytes, samples), stream_probe) =
        measure(1, || Ok(lab::stream(&model, opts.repetitions)?))?;
    let times = kernel_times(&samples, opts.repetitions)?;
    if bytes == 0 || times.contains(&0) {
        return Err(invalid(
            "tensor stream requires a nonzero byte count and sample durations",
        ));
    }
    let summary =
        quantiles(times.iter().copied()).ok_or_else(|| invalid("missing tensor stream samples"))?;
    let gb_per_s = bytes as f64 / summary.median;
    let estimated = DECODE_DEPTHS.map(|context| {
        let traffic = WEIGHT_BYTES + 2 * GDN_STATE_BYTES + KV_BYTES_PER_POSITION * context as u64;
        json!({"context": context, "traffic_bytes_per_token": traffic, "traffic_adjusted_tps": 1e9 * gb_per_s / traffic as f64})
    });
    report.emit(json!({
        "kind": "kernel", "stage": "compressed_tensor_stream", "variant": "selected_backend_arena",
        "shape": {"bytes_per_read": bytes}, "clock": "wall", "raw_ns": times, "latency_ns": summary,
        "raw_gb_per_second": times.iter().map(|&ns| bytes as f64 / ns as f64).collect::<Vec<_>>(),
        "gb_per_second_at_median_latency": gb_per_s, "weights_only_tps": 1e9 * gb_per_s / WEIGHT_BYTES as f64,
        "traffic_adjusted_roofs": estimated,
        "weights_only_decode_bytes": WEIGHT_BYTES,
        "decode_traffic_basis": "source compressed weight payload and F32 recurrence/F16 KV; actual packed layout and cache residency may differ",
        "scope": "bandwidth roof estimates, not end-to-end throughput",
        "whole_probe_with_setup_warmups_and_reps": stream_probe,
    }))?;
    let (timings, kernel_probe) = measure(1, || Ok(lab::kernels(&model, opts.repetitions)?))?;
    let stage_count = timings.len();
    for timing in timings {
        let times = kernel_times(&timing.samples, opts.repetitions)?;
        let summary =
            quantiles(times.iter().copied()).ok_or_else(|| invalid("missing lab stage samples"))?;
        let clock = if timing.variant.ends_with("_device_timestamp") {
            "vulkan_device_timestamp"
        } else {
            "wall"
        };
        let scope = match timing.stage {
            "head_logits" => {
                "CPU tied-head projection to raw logits from normalized input; no ranking or sampling"
            }
            "head_greedy" => {
                "CPU tied-head projection and production argmax from normalized input; no session update"
            }
            "head_top20_sample" => {
                "CPU tied-head projection, production top-20 ranking with fixed history, and default sampling from normalized input; no session update"
            }
            "head" => match (
                timing.variant.contains("raw"),
                timing.variant.ends_with("_with_activation_pack"),
            ) {
                (true, false) => {
                    "Vulkan raw tied-head projection to device scratch; no host readback or sampling"
                }
                (true, true) => {
                    "Vulkan activation packing and raw tied-head projection to device scratch; no host readback or sampling"
                }
                (false, false) => {
                    "Vulkan tied-head projection and per-workgroup ranking; no cross-workgroup merge or final token selection"
                }
                (false, true) => {
                    "Vulkan activation packing, tied-head projection and per-workgroup ranking; no cross-workgroup merge or final token selection"
                }
            },
            "matvec" | "gemm" if timing.variant.ends_with("_with_activation_pack") => {
                "Vulkan activation packing and projection; no layer forward"
            }
            "gdn" => "Vulkan recurrent update from warm state; excludes state reset and readback",
            "transfer" => {
                "Vulkan buffer copy; excludes allocation, CPU initialization and mapped validation"
            }
            _ => "isolated lab probe; not end-to-end inference",
        };
        let mut row = json!({
            "kind": "kernel", "stage": timing.stage, "variant": timing.variant, "shape": timing.shape,
            "clock": clock, "raw_ns": times, "latency_ns": summary,
            "scope": scope,
        });
        if timing.stage == "transfer" {
            let bytes = timing
                .shape
                .strip_prefix("bytes=")
                .ok_or_else(|| invalid("transfer timing omitted byte count"))?
                .parse::<NonZeroUsize>()?
                .get();
            // One byte/ns is one decimal GB/s. Unresolvable timer values have
            // no bandwidth estimate; keep the original nanosecond samples.
            let bandwidth = |ns: f64| (ns > 0.0).then(|| bytes as f64 / ns);
            row["transfer_bytes"] = json!(bytes);
            row["raw_gb_per_second"] = json!(
                times
                    .iter()
                    .map(|&ns| bandwidth(ns as f64))
                    .collect::<Vec<_>>()
            );
            row["gb_per_second_at_median_latency"] = json!(bandwidth(summary.median));
        }
        report.emit(row)?;
    }
    report.emit(json!({
        "kind": "kernel_probe_observation", "stages_reported": stage_count,
        "scope": "all lab stage probes, including setup and warmups; unlisted stages or variants were not measured",
        "measurement": kernel_probe,
    }))?;

    let prompt = prompt(&model, &WORKLOADS[0], 32)?;
    let gpu_readback = matches!(opts.backend, Backend::Vulkan { .. });
    let mut options = session_options(Sampler::Greedy);
    if !gpu_readback {
        // At full capacity CPU logits project without fusing a greedy pick.
        options.context_len = prompt.len();
    }
    let mut session = model.new_session(options)?;
    session.append(&prompt)?;
    let mut warm = session.checkpoint()?;
    let mut logits = vec![f32::NAN; VOCAB_SIZE];
    let mut samples = Vec::with_capacity(opts.repetitions);
    for rep in 0..iterations {
        if rep != 0 {
            // A reused finite row would hide a partial write.
            logits.fill(f32::NAN);
            if gpu_readback {
                // A reset without a forward retains the Vulkan readback cache.
                // Advance and restore the same prefix outside the timed call.
                warm.append(&prompt[..1])?;
                warm.reset()?;
            }
        }
        let (_, measurement) = measure_if(rep >= WARMUPS, 1, || {
            Ok(warm.logits(black_box(&mut logits))?)
        })?;
        if let Some(id) = logits.iter().position(|logit| !logit.is_finite()) {
            return Err(invalid(format!(
                "public head readout left logit {id} nonfinite in repetition {}",
                rep + 1
            )));
        }
        if let Some(measurement) = measurement {
            samples.push(measurement);
        }
    }
    report.emit(json!({
        "kind": "kernel", "stage": "public_tied_head_readout", "variant": "full_raw_logits",
        "shape": {"prompt_tokens": 32, "rows": VOCAB_SIZE, "columns": 1024}, "clock": "wall",
        "scope": "uncached vocabulary projection from cached hidden; includes public call and Vulkan submit/sync/readback, not setup or sampling",
        "raw_reps": samples, "latency_ns": quantiles(samples.iter().map(|rep| rep.elapsed_ns)),
    }))
}

const PROFILE_PENDING_TOKEN: u32 = 198;

#[derive(Serialize)]
struct ProfileRow<'a> {
    run_id: &'a str,
    kind: &'static str,
    stage: &'a str,
    shape: Value,
    prefix_tokens: usize,
    prompt_sha256_le_u32: &'a str,
    pending_token: u32,
    variant: &'a str,
    #[serde(serialize_with = "serialize_sample_nanos")]
    raw_ns: &'a [Duration],
    latency_ns: Option<Quantiles>,
}

fn serialize_sample_nanos<S: serde::Serializer>(
    samples: &&[Duration],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(samples.iter().map(Duration::as_nanos))
}

fn report_profile(
    report: &mut Reporter<impl Write>,
    profile: lab::DecodeProfile,
    ids: &[u32],
    variant: &str,
    reps: usize,
) -> Result<()> {
    let prompt_digest = token_hash(ids);
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(reps)?;
    let mut emit = |stage, shape, samples: &[Duration]| -> Result<()> {
        check_sample_count(samples, reps)?;
        let latency_ns = refill_quantiles(&mut scratch, samples.iter().map(Duration::as_nanos));
        Reporter::write_row(
            &mut report.out,
            &ProfileRow {
                run_id: &report.run_id,
                kind: "decode_profile",
                stage,
                shape,
                prefix_tokens: ids.len() + 1,
                prompt_sha256_le_u32: &prompt_digest,
                pending_token: PROFILE_PENDING_TOKEN,
                variant,
                raw_ns: samples,
                latency_ns,
            },
        )
    };
    emit("ordinary_wall", Value::Null, &profile.plain)?;
    emit("instrumented_wall", Value::Null, &profile.instrumented)?;
    emit("instrumented_device", Value::Null, &profile.elapsed_gpu)?;
    emit("trailing_synchronization", Value::Null, &profile.tail)?;
    for stage in profile.stages {
        emit(
            stage.shader,
            json!({
                "grid": stage.grid, "input_width": stage.width,
                "tensor_rows": stage.rows, "tensor_block_words": stage.block_words,
                "dispatches": stage.dispatches,
                "scope": "summed device intervals, includes profiling serialization and adjacent synchronization",
            }),
            &stage.samples,
        )?;
    }
    Ok(())
}

fn decode_profile(report: &mut Reporter<impl Write>, opts: &Options, env: &Value) -> Result<()> {
    let forced = match opts.compare {
        Some(Compare::Vulkan(variant)) => Some(variant),
        _ => None,
    };
    let model = lab::load(&opts.path, opts.backend, false, forced)?;
    run_header(report, opts, &model, env)?;
    let options = session_options(Sampler::default());
    let mut session = match forced {
        Some(variant) => lab::vulkan_session(&model, options, variant)?,
        None => model.new_session(options)?,
    };
    let profile_name = forced.map_or("automatic", lab::VulkanVariant::name);
    // Force a known valid, non-EOS pending token without changing the timed
    // decode shader or the ordinary sampling on the step being profiled.
    for depth in [32, 8192]
        .into_iter()
        .filter(|&depth| opts.depth.is_none_or(|d| d == depth))
    {
        let workload = decode_cases(Some(depth))
            .next()
            .expect("profile workload")
            .1;
        session.clear()?;
        let ids = prompt(&model, workload, depth - 1)?;
        session.append(&ids)?;
        lab::force_next(&mut session, PROFILE_PENDING_TOKEN)?;
        let profile = lab::decode_profile(&mut session, opts.repetitions)?;
        report_profile(report, profile, &ids, profile_name, opts.repetitions)?;
    }
    Ok(())
}

fn run(opts: Options) -> Result<()> {
    let env = environment();
    let run_id = format!(
        "{}-{}",
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
        std::process::id()
    );
    let mut report = Reporter {
        out: io::stdout().lock(),
        run_id,
    };
    match (opts.mode, opts.compare) {
        (Mode::Suite, Some(variant)) => compare_variant(&mut report, &opts, &env, variant)?,
        (Mode::Suite, None) => suite(&mut report, &opts, &env)?,
        (Mode::Kernels, _) => kernels(&mut report, &opts, &env)?,
        (Mode::DecodeProfile, _) => decode_profile(&mut report, &opts, &env)?,
    }
    report.emit(json!({"kind": "run_end", "thermal_end": thermal(), "memory": Memory::current()}))
}

fn main() -> ExitCode {
    let opts = match Cli::parse().resolve() {
        Ok(opts) => opts,
        Err(err) => err.exit(),
    };
    match run(opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("bench: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoEofRead<'a>(&'a [u8]);

    impl Read for NoEofRead<'_> {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            assert!(!self.0.is_empty(), "unexpected read past fields");
            self.0.read(out)
        }
    }

    #[test]
    fn proc_fields_stop_after_preferred_values_and_ignore_unrelated_invalid_bytes() {
        let input = b"Name:\tnon-UTF-8\xff\n\
                      Processor : fallback\nFeatures : fallback flags\n\
                      model name\t: First CPU\nflags\t: one two\n";
        let [cpu, flags] = read_proc_fields(
            BufReader::with_capacity(7, NoEofRead(input)),
            [&["model name", "Processor"], &["flags", "Features"]],
        )
        .unwrap();
        assert_eq!(cpu.as_deref(), Some("First CPU"));
        assert_eq!(flags.as_deref(), Some("one two"));
    }

    #[test]
    fn proc_fields_keep_the_first_highest_priority_fallback_at_eof() {
        let input = b"Processor: generic\nHardware ID: 123\n\
                      Hardware: board\nHardware: other\nFeatures: neon aes";
        let [cpu, flags, missing] = read_proc_fields(
            input.as_slice(),
            [
                &["model name", "Hardware", "Processor"],
                &["flags", "Features"],
                &["absent"],
            ],
        )
        .unwrap();
        assert_eq!(cpu.as_deref(), Some("board"));
        assert_eq!(flags.as_deref(), Some("neon aes"));
        assert_eq!(missing, None);
    }

    #[test]
    fn memory_sample_stops_after_both_complete_fields() {
        let fields = b"VmHWM:\t98765 kB\nVmRSS:\t45678 kB\n";
        let mut long = b"Groups:".to_vec();
        long.resize(3 * 1024, b'0');
        // A chunk starting with this text is still part of the Groups line.
        long.extend(b"VmRSS:\t1 kB\n");
        long.extend(fields);
        let short = b"Name:\tbad\xffname\nVmHWM:\t98765 kB\nVmRSS:\t45678 kB\n";
        for source in [short.as_slice(), long.as_slice()] {
            let memory = Memory::read(NoEofRead(source)).unwrap();
            assert_eq!(memory.rss_kib, Some(45678));
            assert_eq!(memory.process_high_water_kib, Some(98765));
        }
    }

    #[test]
    fn memory_sample_keeps_reading_if_the_first_read_ends_inside_a_field() {
        let prefix = b"VmHWM:\t500 kB\nVmRSS:\t3";
        let memory = Memory::read(prefix.as_slice().chain(&b"20 kB"[..])).unwrap();
        assert_eq!(memory.rss_kib, Some(320));
        assert_eq!(memory.process_high_water_kib, Some(500));

        let mut long = b"Groups:".to_vec();
        long.extend(b" 12345".repeat(300));
        long.extend(b"\nVmRSS:\t1234 kB\nVmHWM:\tbroken kB\n");
        let memory = Memory::read(long.as_slice()).unwrap();
        assert_eq!(memory.rss_kib, Some(1234));
        assert_eq!(memory.process_high_water_kib, None);
    }

    #[test]
    fn generation_replay_requires_identical_tokens_count_and_stop() {
        let generated = |id, written, stop| {
            let mut output = [0; STEPS];
            output[0] = id;
            Generated {
                output,
                written,
                stop,
            }
        };
        let mut expected = None;
        assert!(generated(42, 1, Stop::OutputFull).matches_or_record(&mut expected));
        assert!(!generated(43, 1, Stop::OutputFull).matches_or_record(&mut expected));
        assert!(!generated(42, 2, Stop::OutputFull).matches_or_record(&mut expected));
        assert!(!generated(42, 1, Stop::EndOfSequence).matches_or_record(&mut expected));
        assert!(generated(42, 1, Stop::OutputFull).matches_or_record(&mut expected));
    }

    #[test]
    fn generation_checks_output_even_when_replays_agree() {
        let mut output = [u32::MAX; STEPS];
        let check = |output: &[_], written, stop| {
            check_generation_output(output, 2, Generation { written, stop })
        };
        assert!(check(&output, 1, Stop::EndOfSequence).is_err());
        output[0] = 248_046;
        assert!(check(&output, 1, Stop::EndOfSequence).is_ok());
        output[1] = 0;
        assert!(check(&output, 1, Stop::EndOfSequence).is_err());
        assert!(check(&output, 2, Stop::OutputFull).is_err()); // Generated past an EOS.
        output[0] = 0;
        assert!(check(&output, 2, Stop::OutputFull).is_ok());
        assert!(check(&output, 2, Stop::EndOfSequence).is_err()); // Stopped without an EOS.
        output[2] = 0;
        assert!(check(&output, 2, Stop::OutputFull).is_err()); // Overwrite beyond the request.
    }

    #[test]
    fn warmup_runs_the_action_without_recording_a_sample() {
        let mut calls = 0;
        for measured in [false, true] {
            let mut samples = measured.then(|| Vec::with_capacity(1));
            let (value, rep) = measure_if(measured, 1, || {
                measure_call(&mut samples, || {
                    calls += 1;
                    Ok(42)
                })
            })
            .unwrap();
            assert_eq!(value, 42);
            assert_eq!(rep.map(|rep| rep.units), measured.then_some(1));
            assert_eq!(samples.map(|samples| samples.len()), measured.then_some(1));
        }
        assert_eq!(calls, 2);
    }

    fn options(args: &[&str]) -> Result<Options, clap::Error> {
        Cli::try_parse_from(std::iter::once("bench").chain(args.iter().copied()))?.resolve()
    }

    #[test]
    fn cli_validates_backend_specific_overrides() {
        let cpu = options(&[
            "--model",
            "model.gguf",
            "--backend",
            "cpu",
            "--mode",
            "suite",
            "--threads",
            "4",
        ])
        .unwrap();
        assert_eq!(cpu.repetitions, 9);
        assert!(
            matches!(cpu.backend, Backend::Cpu { threads: Some(threads) } if threads.get() == 4)
        );

        let vulkan = options(&[
            "--model",
            "model.gguf",
            "--backend",
            "vulkan",
            "--mode",
            "kernels",
            "--device-uuid",
            "00112233445566778899aabbccddeeff",
            "--repetitions",
            "1",
        ])
        .unwrap();
        assert_eq!(vulkan.repetitions, 1);
        assert!(
            matches!(vulkan.backend, Backend::Vulkan { device_uuid: Some(uuid) } if uuid.as_bytes()[15] == 0xff)
        );

        let base = [
            "--model",
            "model.gguf",
            "--backend",
            "cpu",
            "--mode",
            "suite",
        ];
        for extra in [
            ["--repetitions", "0"],
            ["--repetitions", "x"],
            ["--threads", "0"],
            ["--mode", "kernels"],
            ["--compare-int8", "invalid"],
            ["--device-uuid", "00112233445566778899aabbccddeeff"],
        ] {
            let args: Vec<_> = base.into_iter().chain(extra).collect();
            assert!(options(&args).is_err());
        }
        assert!(
            options(&[
                "--model",
                "model.gguf",
                "--backend",
                "vulkan",
                "--mode",
                "kernels",
                "--threads",
                "4"
            ])
            .is_err()
        );
        assert!(
            options(&[
                "--model",
                "model.gguf",
                "--backend",
                "vulkan",
                "--mode",
                "kernels",
                "--device-uuid",
                "00112233445566778899aabbccddeeFG"
            ])
            .is_err()
        );
        assert!(options(&["--model", "--backend", "cpu", "--mode", "suite"]).is_err());
        assert!(matches!(
            options(&["--help"]),
            Err(err) if err.kind() == clap::error::ErrorKind::DisplayHelp
        ));
        assert!(options(&["--unknown"]).is_err());
    }

    #[test]
    fn cli_accepts_attached_values_and_rejects_multiple_comparisons() {
        let args = [
            "--model=model.gguf",
            "--backend=cpu",
            "--mode=suite",
            "--compare-cpu=int8-prefill",
            "--phase=prefill",
            "--depth=128",
        ];
        let opts = options(&args).unwrap();
        assert_eq!(opts.path, Path::new("model.gguf"));
        assert_eq!(opts.depth, Some(128));
        assert!(matches!(
            opts.compare,
            Some(Compare::CpuVariant(lab::CpuVariant::Int8Prefill))
        ));

        let mut args = args.to_vec();
        args.push("--compare-int8=avx2");
        assert!(matches!(
            options(&args),
            Err(err) if err.kind() == clap::error::ErrorKind::ArgumentConflict
        ));
    }

    #[test]
    fn screen_requires_a_selected_decode_case() {
        let check = |tail: &[&str]| {
            let mut args = vec![
                "--model=model.gguf",
                "--backend=cpu",
                "--mode=suite",
                "--compare-cpu=int8-prefill",
                "--screen",
            ];
            args.extend_from_slice(tail);
            options(&args)
        };
        assert!(check(&["--depth=32", "--phase=prefill"]).is_err());
        assert!(check(&["--depth=128"]).is_err());
        assert!(check(&["--depth=32"]).unwrap().screen);
        assert!(check(&["--depth=4096", "--phase=decode"]).unwrap().screen);
    }

    #[test]
    fn vulkan_candidate_scoring_uses_the_affected_phase() {
        let options_for = |variant| {
            options(&[
                "--model",
                "model.gguf",
                "--backend",
                "vulkan",
                "--mode",
                "suite",
                "--compare-vulkan",
                variant,
            ])
            .unwrap()
            .compare
            .unwrap()
        };
        assert_eq!(
            options_for("gdn64").score(1.1, 0.9, 1.03, None).unwrap(),
            ("prefill", 0.9)
        );
        assert_eq!(
            options_for("packed").score(1.1, 0.9, 1.03, None).unwrap(),
            ("weighted", 1.03)
        );
        assert!(
            options(&[
                "--model",
                "model.gguf",
                "--backend",
                "cpu",
                "--mode",
                "suite",
                "--compare-vulkan",
                "packed",
            ])
            .is_err()
        );
        assert!(
            options(&[
                "--model",
                "model.gguf",
                "--backend",
                "vulkan",
                "--mode",
                "kernels",
                "--compare-vulkan",
                "gdn32",
            ])
            .is_err()
        );
    }

    #[test]
    fn split_prefill_scores_only_eligible_singleton_appends() {
        let opts = options(&[
            "--model=model.gguf",
            "--backend=vulkan",
            "--mode=suite",
            "--compare-vulkan=packed-split-prefill",
            "--phase=prefill",
            "--depth=4096",
        ])
        .unwrap();
        let variant = opts.compare.unwrap();
        assert!(variant.warm_append(opts.phase, opts.depth.unwrap()));
        assert!(!variant.warm_append(Some(Phase::Decode), 4096));
        for (prefix, width, pending, scored) in [
            (127, 1, false, false),
            (128, 1, false, true),
            (4096, 1, false, true),
            (4097, 1, true, false),
            (4096, 32, false, false),
            (4097, 32, true, false),
        ] {
            assert_eq!(split_prefill_scored_append(prefix, width, pending), scored);
        }
        assert!(variant.score(1.2, 1.2, 1.2, None).is_err());
        assert_eq!(
            variant.score(1.2, 1.2, 1.2, Some(0.99)).unwrap(),
            ("warm_append", 0.99)
        );
    }

    #[test]
    fn prefill_schedule_keeps_the_longest_bucket_after_workload_rotation() {
        let cases: Vec<_> = prefill_cases(None)
            .map(|(depth, workload)| (depth, workload.name))
            .collect();
        assert_eq!(
            cases,
            [
                (32, "natural_text"),
                (128, "code"),
                (512, "tool_and_copy"),
                (2048, "multilingual"),
                (8192, "natural_text"),
            ],
        );
    }

    #[test]
    fn inter_token_tail_excludes_every_first_call() {
        let reps = [[10_000, 20, 30].as_slice(), &[20_000, 40], &[30_000]].map(|calls| Rep {
            call_ns: calls.to_vec(),
            ..test_rep(1.0)
        });
        let stats = SuiteMeasurements::new(&reps);
        assert_eq!(stats.call_latency_after_first_ns.as_ref().unwrap().p95, 40);
        let first_only = SuiteMeasurements::new(&reps[2..]);
        let slower = [Rep {
            call_ns: vec![20_000, 50],
            ..test_rep(1.0)
        }];
        assert_eq!(
            paired_stream_p95_ratio([&stats, &SuiteMeasurements::new(&slower)]),
            Some(1.25)
        );
        assert_eq!(paired_stream_p95_ratio([&stats, &first_only]), None);
        let resolution_limited = [Rep {
            call_ns: vec![10_000, 0, 0],
            ..test_rep(1.0)
        }];
        let zero = SuiteMeasurements::new(&resolution_limited);
        assert_eq!(paired_stream_p95_ratio([&stats, &zero]), None);
        assert_eq!(paired_stream_p95_ratio([&zero, &stats]), None);
        assert!(first_only.call_latency_after_first_ns.is_none());
    }

    #[test]
    fn reports_nearest_rank_tail_quantiles() {
        let summary = quantiles((1..=100).rev()).unwrap();
        assert_eq!((summary.median, summary.p95, summary.p99), (50.5, 95, 99));
        assert!(quantiles([]).is_none());
    }

    #[test]
    fn latency_selection_matches_sorted_oracle() {
        for len in 1..=256 {
            let values = (0..len).map(|i| ((i * 193 + len * 31) % 127) as u128);
            let summary = quantiles(values.clone()).unwrap();
            let mut sorted: Vec<_> = values.collect();
            sorted.sort_unstable();
            let median = (sorted[(len - 1) / 2] + sorted[len / 2]) as f64 / 2.0;
            let nearest = |percent| {
                let rank = (1..=len).find(|rank| rank * 100 >= len * percent).unwrap();
                sorted[rank - 1]
            };
            assert_eq!(
                (summary.median, summary.p95, summary.p99),
                (median, nearest(95), nearest(99)),
                "sample count {len}",
            );
        }
    }

    #[test]
    fn latency_midpoint_preserves_half_nanoseconds_and_handles_wide_sums() {
        assert_eq!(quantiles([1, 0]).unwrap().median, 0.5);
        let summary = quantiles([u128::MAX, u128::MAX - 2]).unwrap();
        assert_eq!(summary.median, u128::MAX as f64);
        assert_eq!((summary.p95, summary.p99), (u128::MAX, u128::MAX));
        // Halfway between two f64 values, then just past halfway.
        let tie = (1_u128 << 127) + (1_u128 << 74);
        assert_eq!(quantiles([tie, tie]).unwrap().median, tie as f64);
        assert_eq!(quantiles([tie, tie + 1]).unwrap().median, (tie + 1) as f64);
    }

    fn test_rep(rate: f64) -> Rep {
        let memory = Memory {
            rss_kib: None,
            process_high_water_kib: None,
        };
        Rep {
            elapsed_ns: 1,
            units: 1,
            units_per_second: rate,
            rss_before: memory,
            rss_after: memory,
            rust_allocator: Allocations {
                alloc_calls: 0,
                realloc_calls: 0,
                free_calls: 0,
                bytes_requested: 0,
            },
            call_ns: Vec::new(),
            stop: None,
        }
    }

    #[test]
    fn throughput_selection_matches_sorted_oracle() {
        for len in 1..=64 {
            let mut rates: Vec<_> = (0..len).map(|i| ((i * 47 + len) % 29) as f64).collect();
            let actual = median_f64(&mut rates);
            rates.sort_unstable_by(f64::total_cmp);
            let median = (rates[(len - 1) / 2] + rates[len / 2]) / 2.0;
            assert_eq!(actual, median, "sample count {len}");
        }
    }

    #[test]
    fn paired_throughput_uses_aligned_repetitions_in_gate_and_jsonl() {
        let reps = |durations: [u128; 3]| {
            durations
                .into_iter()
                .cycle()
                .take(PROMOTION_REPETITIONS)
                .map(|elapsed_ns| {
                    let mut rep = Rep {
                        elapsed_ns,
                        ..test_rep(0.0)
                    };
                    rep.set_units(1);
                    rep
                })
                .collect::<Vec<_>>()
        };
        let base = reps([100, 1_000, 10_000]);
        let candidate = reps([200, 2_000, 100]);
        let stats = [&base[..], &candidate[..]].map(SuiteMeasurements::new);
        assert_eq!(
            stats[1].median_units_per_second / stats[0].median_units_per_second,
            5.0
        );
        // Six of nine adjacent pairs are twice as slow for the candidate.
        let ratio = paired_throughput_ratio([&base, &candidate], PROMOTION_REPETITIONS).unwrap();
        assert_eq!(ratio, 0.5);
        assert!(ratio < MIN_BUCKET_RATIO);

        let mut report = Reporter {
            out: Vec::new(),
            run_id: "paired".into(),
        };
        for (plan, stats) in ["base", "candidate"].into_iter().zip(stats) {
            report
                .variant_case(
                    "paired_prefill",
                    json!({"candidate_over_base": ratio}),
                    "prompt_tokens",
                    plan,
                    stats,
                )
                .unwrap();
        }
        let rows: Vec<Value> = report
            .out
            .strip_suffix(b"\n")
            .unwrap()
            .split(|&byte| byte == b'\n')
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        for (row, reps) in rows.iter().zip([&base, &candidate]) {
            assert_eq!(row["shape"]["candidate_over_base"], ratio);
            let raw_reps = row["raw_reps"].as_array().unwrap();
            assert_eq!(raw_reps.len(), PROMOTION_REPETITIONS);
            for (raw, rep) in raw_reps.iter().zip(reps) {
                assert_eq!(raw["elapsed_ns"], json!(rep.elapsed_ns));
            }
        }
    }

    #[test]
    fn paired_throughput_rejects_missing_pairs_and_unresolved_timing() {
        let base = [test_rep(1.0), test_rep(2.0)];
        let candidate = [test_rep(1.0), test_rep(2.0)];
        assert!(paired_throughput_ratio([&base[..1], &candidate], 2).is_err());
        assert!(paired_throughput_ratio([&base[..1], &candidate[..1]], 2).is_err());
        let unresolved = [Rep {
            elapsed_ns: 0,
            ..test_rep(1.0)
        }];
        assert!(paired_throughput_ratio([&base[..1], &unresolved], 1).is_err());
    }

    #[test]
    fn suite_jsonl_keeps_ordered_reps_and_optional_fields() {
        let mut reps = [test_rep(4.0), test_rep(2.0)];
        reps[0].call_ns = vec![100, 20];
        reps[0].stop = Some("output_full");
        let mut report = Reporter {
            out: Vec::new(),
            run_id: "test-run".into(),
        };
        report
            .suite_case("streaming", json!({"prefix_tokens": 32}), "tokens", &reps)
            .unwrap();
        assert_eq!(report.out.last(), Some(&b'\n'));
        let row: Value = serde_json::from_slice(&report.out).unwrap();
        assert_eq!(row["run_id"], "test-run");
        assert_eq!(row["kind"], "suite");
        assert_eq!(row["case"], "streaming");
        assert_eq!(row["shape"], json!({"prefix_tokens": 32}));
        assert_eq!(row["unit"], "tokens");
        assert_eq!(row["variant"], "selected_production_baseline");
        assert_eq!(row["raw_reps"][0]["units_per_second"], 4.0);
        assert_eq!(row["raw_reps"][0]["call_ns"], json!([100, 20]));
        assert_eq!(row["raw_reps"][0]["stop"], "output_full");
        assert_eq!(row["raw_reps"][1]["units_per_second"], 2.0);
        assert!(row["raw_reps"][1].get("call_ns").is_none());
        assert!(row["raw_reps"][1].get("stop").is_none());
        assert_eq!(
            row["latency_ns"],
            json!({"median": 1.0, "p95": 1, "p99": 1})
        );
        assert_eq!(row["call_latency_ns"]["median"], 60.0);
        assert_eq!(row["first_call_latency_ns"]["median"], 100.0);
        assert_eq!(row["call_latency_after_first_ns"]["median"], 20.0);
        assert_eq!(row["median_units_per_second"], 3.0);
    }

    #[test]
    fn profile_jsonl_keeps_raw_sample_order_and_identifies_the_prompt() {
        let samples = || [9, 1, 5].map(Duration::from_nanos).to_vec();
        let profile = lab::DecodeProfile {
            plain: samples(),
            instrumented: samples(),
            elapsed_gpu: samples(),
            tail: samples(),
            stages: vec![lab::DispatchTiming {
                shader: "project",
                grid: [8, 1, 1],
                width: 1024,
                rows: [128, 0, 0, 0],
                block_words: [36, 0, 0, 0],
                dispatches: 2,
                samples: [20, 40, 10].map(Duration::from_nanos).to_vec(),
            }],
        };
        let mut report = Reporter {
            out: Vec::new(),
            run_id: "profile-run".into(),
        };
        report_profile(
            &mut report,
            profile,
            &[0x0102_0304, 256, 0x90ab_cdef],
            "packed",
            3,
        )
        .unwrap();
        let rows: Vec<Value> = report
            .out
            .strip_suffix(b"\n")
            .unwrap()
            .split(|&byte| byte == b'\n')
            .map(|line| serde_json::from_slice(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 5);
        for row in &rows {
            assert_eq!(row["kind"], "decode_profile");
            assert_eq!(row["run_id"], "profile-run");
            assert_eq!(row["variant"], "packed");
            assert_eq!(row["prefix_tokens"], 4);
            assert_eq!(row["pending_token"], PROFILE_PENDING_TOKEN);
            assert_eq!(
                row["prompt_sha256_le_u32"],
                "bd31adbcfde94c3d2729be9f3579162b0afafb4b8a5be1f4ac514dd27da74451"
            );
        }
        assert_eq!(rows[0]["raw_ns"], json!([9, 1, 5]));
        assert_eq!(
            rows[0]["latency_ns"],
            json!({"median": 5.0, "p95": 9, "p99": 9})
        );
        assert!(rows[0]["shape"].is_null());
        assert_eq!(rows[4]["stage"], "project");
        assert_eq!(rows[4]["shape"]["grid"], json!([8, 1, 1]));
        assert_eq!(rows[4]["raw_ns"], json!([20, 40, 10]));
        assert_eq!(
            rows[4]["latency_ns"],
            json!({"median": 20.0, "p95": 40, "p99": 40})
        );
    }
}
