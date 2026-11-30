//! Tokenizer, inference, and sampling verification. See `verify --help`.

use std::error::Error;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, Write};
use std::os::fd::FromRawFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use botpsy::{
    Backend, DecodeMode, EncodeMode, Generation, MAX_CONTEXT, Model, Sampler, Session,
    SessionOptions, Stop, TOOL_CALL_END_ID, TOOL_CALL_START_ID, Tokenizer, VOCAB_SIZE, lab,
};
use clap::{Parser, Subcommand};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[path = "support/chat_fixture.rs"]
mod chat_fixture;
#[path = "support/cli.rs"]
mod cli;
#[path = "support/oracle.rs"]
mod oracle;
#[path = "support/sampling_model.rs"]
mod sampling_model;
mod support;

use support::{IntegerVariant, hex};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

macro_rules! require {
    ($check:expr, $($arg:tt)*) => {
        if !$check { return Err(format!($($arg)*).into()); }
    };
}

struct Args {
    model: PathBuf,
    oracle: Option<PathBuf>,
    backend: Backend,
    validation: bool,
    quick: bool,
    long_context: bool,
    cpu_integer: Option<lab::CpuInteger>,
    cpu_variant: Option<lab::CpuVariant>,
    vulkan_variant: Option<lab::VulkanVariant>,
    layout_only: bool,
}

#[derive(Parser)]
#[command(
    name = "verify",
    about = "Verify BotPsy tokenization, inference, or sampling"
)]
struct Cli {
    #[command(subcommand)]
    command: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Verify inference against numerical references or probe a specific plan
    Inference(InferenceArgs),
    /// Verify sampling with synthetic Vulkan inputs and optional model checks
    Sampling(SamplingArgs),
    /// Verify the tokenizer and chat template without loading an inference backend
    Tokenizer {
        #[arg(value_name = "PATH")]
        model: PathBuf,
    },
}

#[derive(clap::Args)]
struct InferenceArgs {
    /// BotPsy checkpoint
    #[arg(long, value_name = "PATH")]
    model: PathBuf,
    /// Independent executable oracle (required for full and quick runs without a probe)
    #[arg(long, value_name = "PATH")]
    oracle: Option<PathBuf>,
    #[command(flatten)]
    backend: cli::BackendArgs,
    /// Enable Vulkan validation
    #[arg(long)]
    validation: bool,
    /// Run the reduced verification corpus
    #[arg(long)]
    quick: bool,
    /// Include long-context Vulkan checks
    #[arg(long)]
    long_context: bool,
    /// Compare CPU int8 single-position projections
    #[arg(long = "cpu-int8", value_enum)]
    cpu_integer: Option<IntegerVariant>,
    /// Compare a CPU plan: int8-prefill, vnni-decode, or tiled-attention
    #[arg(long, value_name = "VARIANT")]
    cpu_variant: Option<lab::CpuVariant>,
    /// Compare an explicit Vulkan plan
    #[arg(long, value_name = "VARIANT")]
    vulkan_variant: Option<lab::VulkanVariant>,
    /// Run only the Vulkan cache-layout probe
    #[arg(long)]
    layout_only: bool,
}

impl InferenceArgs {
    fn resolve(self) -> Result<Args> {
        let Self {
            model,
            oracle,
            backend,
            validation,
            quick,
            long_context,
            cpu_integer,
            cpu_variant,
            vulkan_variant,
            layout_only,
        } = self;
        let backend = backend.resolve()?;
        let cpu_integer = cpu_integer.map(Into::into);
        require!(
            matches!(backend, Backend::Vulkan { .. }) || (!validation && !long_context),
            "--validation and --long-context require Vulkan"
        );
        require!(
            cpu_integer.is_none() || matches!(backend, Backend::Cpu { .. }),
            "--cpu-int8 requires CPU execution"
        );
        require!(
            cpu_variant.is_none()
                || (cpu_integer.is_none() && matches!(backend, Backend::Cpu { .. })),
            "--cpu-variant requires CPU execution and excludes --cpu-int8"
        );
        require!(
            vulkan_variant.is_none()
                || (matches!(backend, Backend::Vulkan { .. })
                    && !layout_only
                    && (!long_context
                        || matches!(
                            vulkan_variant,
                            Some(
                                lab::VulkanVariant::PackedWide
                                    | lab::VulkanVariant::PackedLongAttention
                                    | lab::VulkanVariant::PackedSplitPrefill
                                    | lab::VulkanVariant::PackedTuned
                            )
                        ))),
            "--vulkan-variant requires a Vulkan numerical comparison"
        );
        require!(
            !(quick && long_context && vulkan_variant.is_some()),
            "--quick cannot reduce the packed Vulkan long-context comparison"
        );
        require!(
            !layout_only || (matches!(backend, Backend::Vulkan { .. }) && !quick && !long_context),
            "--layout-only is a standalone Vulkan probe"
        );
        let uses_oracle = !(layout_only
            || cpu_integer.is_some()
            || cpu_variant.is_some()
            || vulkan_variant.is_some());
        let oracle = match (uses_oracle, oracle) {
            (true, Some(path)) => {
                use std::os::unix::fs::PermissionsExt;
                // Command treats a relative executable name as a lookup on PATH.
                let path = path
                    .canonicalize()
                    .map_err(|e| format!("--oracle {}: {e}", path.display()))?;
                let metadata = path.metadata()?;
                require!(
                    metadata.is_file() && metadata.permissions().mode() & 0o111 != 0,
                    "oracle is not an executable regular file: {}",
                    path.display()
                );
                Some(path)
            }
            (true, None) => return Err("--oracle PATH is required".into()),
            (false, Some(_)) => {
                return Err("--oracle is not used by layout or variant probes".into());
            }
            (false, None) => None,
        };
        Ok(Args {
            // The oracle's other mode takes the single argument `--check-cases`.
            // Pass an absolute filename without resolving symlinks or opening it.
            model: if uses_oracle && model.is_relative() {
                std::path::absolute(model)?
            } else {
                model
            },
            oracle,
            backend,
            validation,
            quick,
            long_context,
            cpu_integer,
            cpu_variant,
            vulkan_variant,
            layout_only,
        })
    }
}

#[derive(clap::Args)]
struct SamplingArgs {
    #[command(flatten)]
    backend: cli::BackendArgs,
    /// Enable Vulkan validation
    #[arg(long)]
    validation: bool,
    /// Check the sampler with this BotPsy checkpoint (required for CPU)
    #[arg(long, value_name = "PATH")]
    model: Option<PathBuf>,
}

impl SamplingArgs {
    fn resolve(&self) -> Result<Backend> {
        let backend = self.backend.resolve()?;
        if matches!(backend, Backend::Cpu { .. }) {
            require!(!self.validation, "--validation requires --backend vulkan");
            require!(
                self.model.is_some(),
                "--model PATH is required for CPU sampling"
            );
        }
        Ok(backend)
    }

    fn run(self, backend: Backend) -> Result {
        let backend = if let Backend::Vulkan { device_uuid } = backend {
            let device = lab::verify_vulkan_sampling(device_uuid, self.validation)?;
            eprintln!(
                "Synthetic Vulkan sampling verification passed on {} ({})",
                device.name, device.uuid
            );
            Backend::Vulkan {
                device_uuid: Some(device.uuid),
            }
        } else {
            backend
        };
        if let Some(path) = self.model {
            sampling_model::run(&path, backend, self.validation)?;
        }
        Ok(())
    }
}

fn options(context_len: usize, sampler: Sampler) -> SessionOptions {
    SessionOptions {
        context_len,
        sampler,
        ..SessionOptions::default()
    }
}

#[derive(Deserialize)]
struct TokenizerFixture {
    chat_template_sha256: String,
    two_turn: chat_fixture::Fixture,
    tool_round_trip: chat_fixture::ToolRoundTrip,
    cases: Vec<TokenCase>,
}

#[derive(Deserialize)]
struct TokenCase {
    text: String,
    mode: String,
    ids: Vec<u32>,
    decoded: Option<String>,
}

fn check_tokenizer(tokenizer: &Tokenizer) -> Result {
    let fixture: TokenizerFixture =
        serde_json::from_str(include_str!("../tests/fixtures/tokenizer.json"))?;
    require!(
        hex(Sha256::digest(tokenizer.chat_template()).as_slice()) == fixture.chat_template_sha256,
        "chat template SHA-256 mismatch"
    );
    let mut encoder = tokenizer.encoder();
    let mut ids = Vec::new();
    let mut decoded = String::new();
    for case in fixture.cases {
        let mode = match case.mode.as_str() {
            "ordinary" => EncodeMode::Ordinary,
            "rendered" => EncodeMode::Rendered,
            other => return Err(format!("unrecognized fixture encode mode {other}").into()),
        };
        ids.clear();
        encoder.encode_into(&case.text, mode, &mut ids)?;
        require!(
            ids == case.ids,
            "tokenizer mismatch for {:?}: {ids:?} != {:?}",
            case.text,
            case.ids
        );
        tokenizer.decode_into(&ids, DecodeMode::All, &mut decoded)?;
        require!(
            decoded == case.decoded.as_deref().unwrap_or(&case.text),
            "decode mismatch for {:?}",
            case.text
        );
    }
    for (marker, id, hidden) in [
        ("<|im_start|>", 248_045, true),
        ("<tool_call>", TOOL_CALL_START_ID, false),
        ("</tool_call>", TOOL_CALL_END_ID, false),
    ] {
        ids.clear();
        encoder.encode_into(marker, EncodeMode::Ordinary, &mut ids)?;
        require!(
            !ids.contains(&id),
            "ordinary text produced the {marker} marker ID"
        );
        tokenizer.decode_into(&ids, DecodeMode::SkipSpecial, &mut decoded)?;
        require!(decoded == marker, "ordinary {marker} did not round-trip");

        ids.clear();
        encoder.encode_into(marker, EncodeMode::Rendered, &mut ids)?;
        require!(ids == [id], "rendered {marker} ID mismatch: {ids:?}");
        require!(
            tokenizer.is_hidden_control(id)? == hidden,
            "{marker} visibility mismatch"
        );
        tokenizer.decode_into(&ids, DecodeMode::SkipSpecial, &mut decoded)?;
        require!(
            decoded == if hidden { "" } else { marker },
            "decoded {marker} visibility mismatch"
        );
    }
    chat_fixture::check_fixture(tokenizer, fixture.two_turn)?;
    chat_fixture::check_tools(tokenizer, fixture.tool_round_trip)
}

#[derive(Deserialize)]
struct BrowserFixture {
    hidden: Vec<f32>,
    tokens: Vec<usize>,
    logits: Vec<f32>,
}

fn ranked(scores: &[f32], count: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    let order = |&a: &usize, &b: &usize| {
        scores[b]
            .partial_cmp(&scores[a])
            .expect("finite scores")
            .then(a.cmp(&b))
    };
    ids.select_nth_unstable_by(count - 1, order);
    ids.truncate(count);
    ids.sort_unstable_by(order);
    ids
}

fn browser(model: &Model) -> Result {
    let fixture: BrowserFixture =
        serde_json::from_str(include_str!("../tests/fixtures/q4-expected.json"))?;
    require!(
        fixture.hidden.len() == 1024 && fixture.tokens.len() == 20 && fixture.logits.len() == 20,
        "browser fixture dimensions mismatch"
    );
    let mut reference = lab::reference(model, options(1, Sampler::Greedy), 4, true)?;
    reference.append(&[248045])?;
    let (mut hidden, mut logits) = ([0.; 1024], [0.; 64]);
    reference.readout(&mut hidden, &mut logits)?;
    for (i, (&actual, &expected)) in hidden.iter().zip(&fixture.hidden).enumerate() {
        require!(
            (actual - expected).abs() <= 2e-4,
            "browser hidden[{i}]: {actual} != {expected}"
        );
    }
    require!(
        logits.iter().all(|x| x.is_finite()),
        "nonfinite browser reference logits"
    );
    require!(
        ranked(&logits, 20) == fixture.tokens,
        "browser fixture top-20 mismatch"
    );
    for (&id, &expected) in fixture.tokens.iter().zip(&fixture.logits) {
        require!(
            (logits[id] - expected).abs() <= 5e-4,
            "browser logit[{id}]: {} != {expected}",
            logits[id]
        );
    }
    Ok(())
}

// Two best finite logits, maintaining ascending token ID for score ties.
struct TopTwo {
    ids: [usize; 2],
    scores: [f32; 2],
}

impl TopTwo {
    fn new() -> Self {
        Self {
            ids: [0; 2],
            scores: [f32::NEG_INFINITY; 2],
        }
    }

    fn extend(&mut self, base: usize, scores: &[f32]) -> Result {
        const GROUP: usize = 8;
        let (groups, tail) = scores.as_chunks::<GROUP>();
        for (index, group) in groups.iter().enumerate() {
            let cutoff = self.scores[1];
            // IDs arrive in ascending order, so ties cannot displace either
            // winner. Still check finiteness, including negative infinity.
            if group.iter().fold(true, |skip, &score| {
                skip & (score <= cutoff) & score.is_finite()
            }) {
                continue;
            }
            for (lane, &score) in group.iter().enumerate() {
                self.consider(base + index * GROUP + lane, score)?;
            }
        }
        let tail_base = base + groups.len() * GROUP;
        for (lane, &score) in tail.iter().enumerate() {
            self.consider(tail_base + lane, score)?;
        }
        Ok(())
    }

    fn consider(&mut self, id: usize, score: f32) -> Result {
        require!(score.is_finite(), "nonfinite logit for token {id}");
        if score > self.scores[0] {
            self.scores = [score, self.scores[0]];
            self.ids = [id, self.ids[0]];
        } else if score > self.scores[1] {
            self.scores[1] = score;
            self.ids[1] = id;
        }
        Ok(())
    }

    fn finish(&self) -> Result<([usize; 2], f64)> {
        let [first, second] = self.scores;
        require!(second.is_finite(), "expected at least two logits");
        Ok((self.ids, f64::from(first) - f64::from(second)))
    }
}

fn top(scores: &[f32]) -> Result<([usize; 2], f64)> {
    let mut top = TopTwo::new();
    top.extend(0, scores)?;
    top.finish()
}

struct PairedRanks {
    reference: usize,
    candidate: usize,
    margin: f64,
    equal: bool,
}

fn compare_ranks(reference: &[f32], candidate: &[f32]) -> Result<PairedRanks> {
    require!(
        reference.len() == candidate.len(),
        "logit row length mismatch: {} reference, {} candidate",
        reference.len(),
        candidate.len()
    );
    let ([r, _], margin) = top(reference)?;
    let equal = logits_match(reference, candidate, |a, b| a == b);
    // Equality to a validated row also proves finiteness and tie order.
    let c = if equal { r } else { top(candidate)?.0[0] };
    Ok(PairedRanks {
        reference: r,
        candidate: c,
        margin,
        equal,
    })
}

fn f32_gate(reference: &[f32], candidate: &[f32], label: &str) -> Result<f64> {
    let ranks = compare_ranks(reference, candidate)?;
    let (r, c, margin) = (ranks.reference, ranks.candidate, ranks.margin);
    require!(
        margin <= 0.04 || r == c,
        "{label}: argmax flip {r} -> {c} at margin {margin}"
    );
    Ok(distribution(reference, candidate, ranks).kl)
}

struct Distribution {
    reference_peak: f64,
    candidate_peak: f64,
    log_scaled_partition_delta: f64,
    kl: f64,
}

impl Distribution {
    fn nll_delta(&self, expected: f32, actual: f32) -> f64 {
        // Sum both teacher logits and both peaks together. Centering the
        // logits separately can round away the entire teacher difference.
        let mut sum: f64 = 0.0;
        let mut correction = 0.0;
        for term in [
            f64::from(expected),
            -f64::from(actual),
            self.candidate_peak,
            -self.reference_peak,
            self.log_scaled_partition_delta,
        ] {
            let next = sum + term;
            // Neumaier compensation keeps the rounding residual even when
            // the new term is larger than the running sum.
            correction += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
            sum = next;
        }
        sum + correction
    }
}

fn logits_match(left: &[f32], right: &[f32], same_lane: impl Fn(f32, f32) -> bool) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let (left, left_tail) = left.as_chunks::<16>();
    let (right, right_tail) = right.as_chunks::<16>();
    left_tail
        .iter()
        .zip(right_tail)
        .all(|(&a, &b)| same_lane(a, b))
        && left.iter().zip(right).all(|(left, right)| {
            // Compare all lanes within each block so LLVM can vectorize the check.
            left.iter()
                .zip(right)
                .fold(true, |equal, (&a, &b)| equal & same_lane(a, b))
        })
}

fn same_finite_logit_bits(left: &[f32], right: &[f32]) -> bool {
    logits_match(left, right, |a, b| {
        a.is_finite() & (a.to_bits() == b.to_bits())
    })
}

fn distribution(reference: &[f32], candidate: &[f32], ranks: PairedRanks) -> Distribution {
    let (r, c) = (ranks.reference, ranks.candidate);
    let (rm, cm) = (f64::from(reference[r]), f64::from(candidate[c]));
    if ranks.equal {
        return Distribution {
            reference_peak: rm,
            candidate_peak: cm,
            log_scaled_partition_delta: 0.0,
            kl: 0.0,
        };
    }
    let (mut r_tail, mut c_tail, mut delta) = (0., 0., 0.);
    for (id, (&expected, &actual)) in reference.iter().zip(candidate).enumerate() {
        let expected = f64::from(expected) - rm;
        let actual = f64::from(actual) - cm;
        let weight = if id == r {
            1.
        } else {
            let weight = expected.exp();
            r_tail += weight;
            weight
        };
        if id != c {
            c_tail += actual.exp();
        }
        delta += weight * (expected - actual);
    }
    // Keep the unit weight separate so small tails survive the log partition.
    let log_scaled_partition_delta = c_tail.ln_1p() - r_tail.ln_1p();
    Distribution {
        reference_peak: rm,
        candidate_peak: cm,
        log_scaled_partition_delta,
        kl: (delta / (1. + r_tail) + log_scaled_partition_delta).max(0.),
    }
}

fn hello(scores: &[f32], label: &str) -> Result {
    let (ids, _) = top(scores)?;
    require!(
        ids == [198, 11] && (scores[198] - 13.01159).abs() <= 0.04,
        "{label}: Hello world ranks {ids:?}, logit[198] = {}",
        scores[198]
    );
    Ok(())
}

fn compare_partition(a: &[f32], b: &[f32], label: &str) -> Result {
    let kl = f32_gate(a, b, label)?;
    require!(kl <= 2e-4, "{label}: KL {kl} exceeds 2e-4");
    Ok(())
}

fn public_api(model: &Model, cpu: &Model) -> Result {
    use botpsy::Error;
    let opts = options(64, Sampler::Greedy);
    let ids = model
        .tokenizer()
        .encode("Hello world", EncodeMode::Ordinary)?;
    require!(ids == [9419, 1814], "Hello world IDs mismatch: {ids:?}");
    let mut a = model.new_session(opts)?;
    let mut b = model.new_session(opts)?;
    let (mut actual, mut other) = (vec![0.; VOCAB_SIZE], vec![0.; VOCAB_SIZE]);
    let mut output = [u32::MAX; 2];
    require!(
        a.is_empty() && matches!(a.generate(&mut output), Err(Error::EmptySession)),
        "new session was not empty"
    );
    require!(
        matches!(a.logits(&mut actual), Err(Error::EmptySession)),
        "new session allowed logits"
    );
    a.append(&ids)?;
    require!(
        a.len() == 2 && !a.is_empty(),
        "append failed to update length"
    );
    require!(
        matches!(a.append(&[198, VOCAB_SIZE as u32]), Err(Error::InvalidToken(id)) if id as usize == VOCAB_SIZE)
            && a.len() == 2,
        "invalid append mutated prefix or returned the wrong error"
    );
    require!(
        matches!(
            a.logits(&mut []),
            Err(Error::InvalidOutput {
                expected: VOCAB_SIZE,
                actual: 0
            })
        ),
        "invalid logit destination accepted or returned the wrong error"
    );
    let empty = a.generate(&mut [])?;
    require!(
        empty.written == 0 && empty.stop == Stop::OutputFull && a.len() == 2,
        "empty output advanced nonfull session"
    );
    a.logits(&mut actual)?;
    hello(&actual, "backend")?;
    let mut reference = lab::reference(cpu, opts, 24, false)?;
    reference.append(&ids)?;
    reference.logits(&mut other)?;
    hello(&other, "scalar")?;
    compare_partition(&other, &actual, "Hello world scalar/backend")?;
    b.append(&ids[..1])?;
    let step = a.generate(&mut output[..1])?;
    require!(
        step.written == 1
            && step.stop == Stop::OutputFull
            && output == [198, u32::MAX]
            && model.tokenizer().decode(&output[..1], DecodeMode::All)? == "\n"
            && a.len() == 3,
        "Hello world greedy sample mismatch"
    );
    b.append(&ids[1..])?;
    b.logits(&mut other)?;
    compare_partition(&actual, &other, "interleaved sessions")?;
    a.logits(&mut actual)?;
    b.clear()?;
    require!(b.is_empty(), "clear failed to reset length");
    b.append(&[9419, 1814, 198])?;
    b.logits(&mut other)?;
    compare_partition(&actual, &other, "pending emission versus explicit append")?;

    for eos in [248044, 248046] {
        a.clear()?;
        a.append(&ids)?;
        require!(
            lab::force_next(&mut a, eos)? == 198 && a.len() == 3,
            "forcing EOS did not commit the teacher token"
        );
        for append_empty in [false, true] {
            if append_empty {
                a.append(&[])?;
            }
            let mut canary = [u32::MAX; 8];
            let result = a.generate(&mut canary)?;
            require!(
                result.written == 0
                    && result.stop == Stop::EndOfSequence
                    && canary == [u32::MAX; 8],
                "EOS {eos} did not persist without touching output"
            );
        }
        a.logits(&mut actual)?;
        b.clear()?;
        b.append(&[9419, 1814, eos])?;
        b.logits(&mut other)?;
        compare_partition(&actual, &other, "logits after EOS")?;
        a.append(&[198])?;
        b.append(&[198])?;
        a.logits(&mut actual)?;
        b.logits(&mut other)?;
        compare_partition(&actual, &other, "append after EOS")?;
        let resumed = a.generate(&mut output[..1])?;
        require!(
            resumed.written == 1,
            "nonempty append did not resume generation after EOS {eos}"
        );
    }

    let mut session = model.new_session(options(3, Sampler::Greedy))?;
    session.append(&ids)?;
    lab::force_next(&mut session, 248046)?;
    let terminal = session.generate(&mut [])?;
    require!(
        terminal.written == 0 && terminal.stop == Stop::EndOfSequence,
        "EOS did not take precedence over capacity and an empty output"
    );
    session.clear()?;
    session.append(&ids)?;
    let mut canary = [u32::MAX; 8];
    let step = session.generate(&mut canary)?;
    require!(
        step.written == 1
            && step.stop == Stop::ContextFull
            && canary[0] == 198
            && canary[1..] == [u32::MAX; 7],
        "a partial output burst did not respect capacity"
    );

    for depth in [1, 2] {
        let mut session = model.new_session(options(depth, Sampler::Greedy))?;
        session.append(&ids[..depth])?;
        require!(
            matches!(session.append(&[198]), Err(Error::ContextFull { len, requested: 1, capacity }) if len == depth && capacity == depth)
                && session.len() == depth,
            "overflow append mutated prefix or returned the wrong error"
        );
        for dst in [&mut output[..0], &mut [u32::MAX; 2][..]] {
            let step = session.generate(dst)?;
            require!(
                step.written == 0
                    && step.stop == Stop::ContextFull
                    && dst.iter().all(|&id| id == u32::MAX),
                "capacity {depth}: failed to stop without touching output"
            );
        }
        session.logits(&mut actual)?;
        top(&actual)?;
    }
    for depth in [0, MAX_CONTEXT + 1] {
        require!(
            matches!(model.new_session(options(depth, Sampler::Greedy)), Err(Error::InvalidContext(len)) if len == depth),
            "invalid capacity {depth} accepted or returned the wrong error"
        );
    }
    Ok(())
}

struct TextCase {
    name: &'static str,
    ids: Vec<u32>,
}

// Repeating natural and structured passages gives reproducible teacher tokens at every
// position, without promoting any production output to a golden.
fn teacher_cases(model: &Model, quick: bool) -> Result<Vec<TextCase>> {
    let cases = [
        (
            "short",
            32,
            "The first spring rain fell while the bakery lights were still on. Come inside and warm your hands.\n",
        ),
        (
            "long",
            384,
            "The station clock was three minutes fast. Mira checked the timetable, folded a map into her coat pocket, and walked toward the last platform. Beyond the fence, the fields were already dark.\n",
        ),
        (
            "tools",
            128,
            "<|im_start|>assistant\n<tool_call>\n<function=search>\n<parameter=query>\ntidal charts\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
        ),
        (
            "natural",
            128,
            "A curious heron watched the boats from a weathered post. Local volunteers counted the birds at dawn, then shared coffee and wrote down their observations.\n",
        ),
        (
            "code",
            128,
            "fn sum_squares(xs: &[i64]) -> i64 {\n    xs.iter().map(|&x| x * x).sum()\n}\nassert_eq!(sum_squares(&[1, 3, 4]), 26);\n",
        ),
        (
            "copy",
            128,
            "ID 4132: ocean, glass, apricot; ID 4132: ocean, glass, apricot; repeat exactly: ocean, glass, apricot.\n",
        ),
        (
            "multilingual",
            128,
            "明日は晴れるかな。Buenos días, ¿cómo estás? صباح الخير. Αθήνα και θάλασσα. 🌦️ 🍵\n",
        ),
    ];
    cases
        .into_iter()
        .map(|(name, positions, text)| {
            let mode = if name == "tools" {
                EncodeMode::Rendered
            } else {
                EncodeMode::Ordinary
            };
            let block = model.tokenizer().encode(text, mode)?;
            require!(!block.is_empty(), "empty teacher case: {name}");
            let ids = block
                .into_iter()
                .cycle()
                .take(if quick { 5 } else { positions } + 1)
                .collect();
            Ok(TextCase { name, ids })
        })
        .collect()
}

fn teachers(model: &Model, cpu: &Model, cases: &[TextCase], quick: bool) -> Result {
    let (mut actual, mut expected) = (vec![0.; VOCAB_SIZE], vec![0.; VOCAB_SIZE]);
    let mut kl = Vec::new();
    for case in cases {
        let opts = options(case.ids.len(), Sampler::Greedy);
        let mut session = model.new_session(opts)?;
        let mut reference = lab::reference(cpu, opts, 24, false)?;
        for (i, id) in case.ids[..case.ids.len() - 1].iter().enumerate() {
            session.append(std::slice::from_ref(id))?;
            reference.append(std::slice::from_ref(id))?;
            session.logits(&mut actual)?;
            reference.logits(&mut expected)?;
            kl.push(f32_gate(
                &expected,
                &actual,
                &format!("{} prefix {}", case.name, i + 1),
            )?);
        }
        eprintln!("teacher-forced {}: {} rows", case.name, case.ids.len() - 1);
    }
    require!(
        if quick {
            kl.len() == 35
        } else {
            kl.len() >= 1024
        },
        "too few teacher-forced rows: {}",
        kl.len()
    );
    kl.sort_unstable_by(f64::total_cmp);
    let mean = kl.iter().sum::<f64>() / kl.len() as f64;
    let p99 = kl[(99 * kl.len()).div_ceil(100) - 1];
    require!(
        mean <= 2e-4 && p99 <= 2e-3,
        "scalar/backend KL gate: mean {mean:.6e}, p99 {p99:.6e}"
    );
    eprintln!(
        "scalar/backend {} rows: mean KL {mean:.6e}, p99 KL {p99:.6e}",
        kl.len()
    );
    Ok(())
}

#[derive(Default)]
struct Fidelity {
    kl: Vec<f64>,
    high: usize,
    matches: usize,
    nll_delta: f64,
}

impl Fidelity {
    fn row(&mut self, expected: &[f32], actual: &[f32], target: u32) -> Result {
        let ranks = compare_ranks(expected, actual)?;
        let target = target as usize;
        let &expected_score = expected
            .get(target)
            .ok_or("fidelity target outside logit row")?;
        if ranks.margin > 0.1 {
            self.high += 1;
            self.matches += usize::from(ranks.reference == ranks.candidate);
        }
        let stats = distribution(expected, actual, ranks);
        self.kl.push(stats.kl);
        self.nll_delta += stats.nll_delta(expected_score, actual[target]);
        Ok(())
    }

    fn finish(mut self, label: &str, quick: bool) -> Result {
        let rows = self.kl.len();
        require!(
            rows >= if quick { 35 } else { 1024 },
            "too few teacher-forced comparison rows: {rows}"
        );
        self.kl.sort_unstable_by(f64::total_cmp);
        let mean = self.kl.iter().sum::<f64>() / rows as f64;
        let p99 = self.kl[(99 * rows).div_ceil(100) - 1];
        let nll = self.nll_delta / rows as f64;
        eprintln!(
            "{label}/F32 {rows} rows: mean KL {mean:.6e}, p99 KL {p99:.6e}, high-margin agreement {}/{}, mean NLL delta {nll:.6e}",
            self.matches, self.high,
        );
        require!(
            mean <= 1.5e-3
                && p99 <= 0.01
                && self.high != 0
                && self.matches * 100 >= self.high * 98
                && nll <= 0.01,
            "{label} did not pass the numerical gate"
        );
        Ok(())
    }
}

fn integer_teachers(
    model: &Model,
    cases: &[TextCase],
    variant: lab::CpuInteger,
    quick: bool,
) -> Result {
    let (mut expected, mut actual) = (vec![0.0; VOCAB_SIZE], vec![0.0; VOCAB_SIZE]);
    let mut fidelity = Fidelity::default();
    for case in cases {
        let opts = options(case.ids.len(), Sampler::Greedy);
        let mut baseline = lab::f32_session(model, opts)?;
        let mut candidate = model.new_session(opts)?;
        lab::use_integer_decode(&mut candidate, variant)?;
        for pair in case.ids.windows(2) {
            baseline.append(&pair[..1])?;
            candidate.append(&pair[..1])?;
            baseline.logits(&mut expected)?;
            candidate.logits(&mut actual)?;
            fidelity.row(&expected, &actual, pair[1])?;
        }
        eprintln!(
            "int8 teacher-forced {}: {} rows",
            case.name,
            case.ids.len() - 1
        );
    }
    fidelity.finish(&format!("int8 {variant:?}"), quick)
}

fn variant_teachers(
    cases: &[TextCase],
    label: &str,
    chunk: usize,
    warm: usize,
    bitwise: bool,
    quick: bool,
    open: impl Fn(SessionOptions) -> std::result::Result<(Session, Session), botpsy::Error>,
) -> Result {
    let (mut expected, mut actual) = (vec![0.0; VOCAB_SIZE], vec![0.0; VOCAB_SIZE]);
    let mut fidelity = Fidelity::default();
    // Interleave real multi-token appends with scored singleton steps. Even
    // the first scored row begins after a warm, multi-chunk recurrent prefix.
    let mut exact_rows = 0;
    for case in cases {
        let rows = if quick { 5 } else { case.ids.len() - 1 };
        let cap = warm + rows + rows.div_ceil(16) * (2 * chunk);
        let opts = options(cap, Sampler::Greedy);
        let ids: Vec<_> = case.ids.iter().copied().cycle().take(cap + 1).collect();
        let (mut baseline, mut candidate) = open(opts)?;
        let mut at = 0;
        for row in 0..rows {
            let width = if row == 0 {
                warm
            } else if row % 16 == 0 {
                [chunk - 1, chunk, chunk + 1, 2 * chunk][(row / 16 - 1) % 4]
            } else {
                1
            };
            if width == 1 && row % 3 == 1 {
                // Exercise the ordinary pending-token forward, not just the
                // cropped append matvec, on teacher-forced continuations.
                lab::force_next(&mut baseline, ids[at])?;
                lab::force_next(&mut candidate, ids[at])?;
            } else {
                baseline.append(&ids[at..at + width])?;
                candidate.append(&ids[at..at + width])?;
            }
            at += width;
            baseline.logits(&mut expected)?;
            candidate.logits(&mut actual)?;
            if bitwise {
                require!(
                    same_finite_logit_bits(&expected, &actual),
                    "{label} has nonfinite or bitwise-different logits at {} position {at}",
                    case.name
                );
                exact_rows += 1;
            } else {
                fidelity.row(&expected, &actual, ids[at])?;
            }
        }
        eprintln!("{label} teacher-forced {}: {rows} rows", case.name);
    }
    if bitwise {
        require!(
            exact_rows >= if quick { 35 } else { 1024 },
            "too few exact rows"
        );
        eprintln!("{label}: {exact_rows} bitwise-identical rows against the control");
        Ok(())
    } else {
        fidelity.finish(label, quick)
    }
}

// Agreement alone cannot distinguish valid generation from the same bad result twice.
fn check_replay_output(
    output: &[u32],
    result: Generation,
    label: std::fmt::Arguments<'_>,
) -> Result {
    support::check_generation_output(output, output.len(), result)
        .map_err(|error| format!("{label}: {error}: {result:?}, {output:?}").into())
}

fn replay_packed_burst(
    warm: &mut botpsy::SessionCheckpoint<'_>,
    burst_logits: &mut [f32],
    stream_logits: &mut [f32],
) -> Result<usize> {
    let depth = warm.len();
    let mut burst = [u32::MAX; 16];
    let mut stream = [u32::MAX; 16];
    let result = warm.generate(&mut burst)?;
    check_replay_output(
        &burst,
        result,
        format_args!("wide packed burst at depth {depth}"),
    )?;
    require!(
        warm.len() == depth + result.written,
        "wide packed burst did not commit its output at depth {depth}"
    );
    warm.logits(burst_logits)?;
    warm.reset()?;
    let mut written = 0;
    let mut stop = Stop::OutputFull;
    for slot in &mut stream {
        let output = std::slice::from_mut(slot);
        let step = warm.generate(output)?;
        check_replay_output(
            output,
            step,
            format_args!("wide packed stream at depth {depth}"),
        )?;
        written += step.written;
        stop = step.stop;
        if stop != Stop::OutputFull {
            break;
        }
    }
    require!(
        written == result.written
            && stop == result.stop
            && stream == burst
            && warm.len() == depth + written,
        "wide packed streaming and burst differ at depth {depth}"
    );
    warm.logits(stream_logits)?;
    require!(
        same_finite_logit_bits(burst_logits, stream_logits),
        "wide packed post-burst logits are nonfinite or differ at depth {depth}"
    );
    warm.reset()?;
    Ok(written)
}

fn wide_packed(model: &Model, cases: &[TextCase], variant: lab::VulkanVariant) -> Result {
    const DEPTH: usize = 16_384;
    let opts = options(DEPTH + 129, Sampler::default());
    let mut base = lab::f32_session(model, opts)?;
    let mut packed = lab::vulkan_session(model, opts, variant)?;
    let ids: Vec<_> = cases[1]
        .ids
        .iter()
        .copied()
        .cycle()
        .take(opts.context_len)
        .collect();
    let (mut expected, mut actual) = (vec![0.0; VOCAB_SIZE], vec![0.0; VOCAB_SIZE]);
    let mut fidelity = Fidelity::default();
    let mut start = 0;
    if variant == lab::VulkanVariant::PackedTuned {
        // A call must cross the depth switch at the same query whether it
        // starts with or without a pending generated token.
        const BEFORE_SPLIT: usize = 8190;
        base.append(&ids[..BEFORE_SPLIT])?;
        packed.append(&ids[..BEFORE_SPLIT])?;
        {
            let mut warm = packed.checkpoint()?;
            require!(
                replay_packed_burst(&mut warm, &mut expected, &mut actual)? >= 4,
                "sample-only start did not reach the deep split cutoff"
            );
            warm.force_next(ids[0])?;
            {
                let mut pending = warm.checkpoint()?;
                require!(
                    replay_packed_burst(&mut pending, &mut expected, &mut actual)? >= 4,
                    "pending start did not reach the deep split cutoff"
                );
            }
            warm.reset()?;
        }
        eprintln!("Vulkan tuned split cutoff: token and logit replay bitwise identical");
        start = BEFORE_SPLIT;
    }
    for depth in [8192, DEPTH] {
        base.append(&ids[start..depth])?;
        packed.append(&ids[start..depth])?;
        replay_packed_burst(&mut packed.checkpoint()?, &mut expected, &mut actual)?;
        for at in depth..depth + 18 {
            base.logits(&mut expected)?;
            packed.logits(&mut actual)?;
            fidelity.row(&expected, &actual, ids[at])?;
            if (at - depth) % 3 == 0 {
                base.append(&ids[at..at + 1])?;
                packed.append(&ids[at..at + 1])?;
            } else {
                lab::force_next(&mut base, ids[at])?;
                lab::force_next(&mut packed, ids[at])?;
            }
        }
        start = depth + 18;
        eprintln!(
            "Vulkan {} depth {depth}: sampled replay and 18 teacher rows",
            variant.name()
        );
    }
    fidelity.finish(&format!("Vulkan {} capacity 16513", variant.name()), true)
}

fn mid_burst_eos(model: &Model, cases: &[TextCase]) -> Result {
    let opts = options(160, Sampler::default());
    let mut session = model.new_session(opts)?;
    let rendered = [
        "<|im_start|>user\nReply with only the word yes and no reasoning.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nWhat is 2 + 2? Give only the number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nSay goodnight briefly.<|im_end|>\n<|im_start|>assistant\nGood",
    ];
    let mut prefixes: Vec<_> = cases
        .iter()
        .map(|case| case.ids[..case.ids.len().min(16)].to_vec())
        .collect();
    for prompt in rendered {
        prefixes.push(model.tokenizer().encode(prompt, EncodeMode::Rendered)?);
    }
    for prefix in prefixes {
        session.clear()?;
        session.append(&prefix)?;
        let mut stream = [u32::MAX; 32];
        for i in 0..stream.len() {
            let token = session.generate(&mut stream[i..i + 1])?;
            require!(
                token.written == 1,
                "unexpected stop while looking for a mid-burst EOS"
            );
            if token.stop != Stop::EndOfSequence {
                continue;
            }
            if i == 0 {
                break;
            }
            session.clear()?;
            session.append(&prefix)?;
            // Replay until two tokens before EOS so it lands inside the next
            // multi-token call, independent of where the natural completion ended.
            for &expected in &stream[..i - 1] {
                let mut actual = [u32::MAX];
                let step = session.generate(&mut actual)?;
                require!(
                    step.written == 1 && step.stop == Stop::OutputFull && actual == [expected],
                    "EOS setup did not replay the sampled prefix"
                );
            }
            let mut output = [u32::MAX; 8];
            let burst = session.generate(&mut output)?;
            require!(
                burst.written == 2
                    && burst.stop == Stop::EndOfSequence
                    && output[..2] == stream[i - 1..=i]
                    && output[2..] == [u32::MAX; 6]
                    && session.len() == prefix.len() + i + 1,
                "mid-burst EOS was not respected"
            );
            return Ok(());
        }
    }
    Err("no natural EOS after the first token in mid-burst verification prompts".into())
}

fn seeded(
    cases: &[TextCase],
    open: impl Fn(SessionOptions) -> std::result::Result<Session, botpsy::Error>,
) -> Result {
    let opts = options(96, Sampler::default());
    let mut session = open(opts)?;
    let mut expected = [u32::MAX; 24];
    let mut actual = [u32::MAX; 24];
    let mut logits = vec![0.; VOCAB_SIZE];
    for case in cases {
        let prefix = &case.ids[..case.ids.len().min(16)];
        session.clear()?;
        session.append(prefix)?;
        expected.fill(u32::MAX);
        let bulk = session.generate(&mut expected)?;
        check_replay_output(
            &expected,
            bulk,
            format_args!("{} bulk generation", case.name),
        )?;
        require!(
            session.len() == prefix.len() + bulk.written,
            "{}: bulk generation did not commit its output",
            case.name
        );
        for chunks in [&[1][..], &[3, 5, 1, 8, 7][..]] {
            session.clear()?;
            session.append(prefix)?;
            session.logits(&mut logits)?;
            actual.fill(u32::MAX);
            let mut written = 0;
            let mut reason = Stop::OutputFull;
            for &size in chunks.iter().cycle() {
                let end = (written + size).min(actual.len());
                let output = &mut actual[written..end];
                let result = session.generate(output)?;
                check_replay_output(
                    output,
                    result,
                    format_args!("{} split generation at offset {written}", case.name),
                )?;
                written += result.written;
                reason = result.stop;
                if reason != Stop::OutputFull || written == actual.len() {
                    break;
                }
            }
            require!(
                written == bulk.written
                    && reason == bulk.stop
                    && actual == expected
                    && session.len() == prefix.len() + written,
                "{}: sample sequence changed with output partition or clear: {actual:?} != {expected:?}",
                case.name
            );
        }
    }
    Ok(())
}

fn benchmark_reset(model: &Model) -> Result {
    let texts = model.tokenizer().encode(
        "Keep this exact prefix intact after warm state is advanced.\n",
        EncodeMode::Ordinary,
    )?;
    let prompt: Vec<_> = texts.into_iter().cycle().take(137).collect();
    let mut reference = model.new_session(options(153, Sampler::default()))?;
    let mut runtime = model.new_session(options(153, Sampler::default()))?;
    reference.append(&prompt)?;
    runtime.append(&prompt)?;
    let mut warm = runtime.checkpoint()?;
    let mut expected = [u32::MAX; 8];
    let generated = reference.generate(&mut expected)?;
    check_replay_output(
        &expected,
        generated,
        format_args!("benchmark reset reference"),
    )?;
    require!(
        reference.len() == prompt.len() + generated.written,
        "benchmark reset reference did not commit its output"
    );
    // Advance state, history and Philox using a different continuation.
    warm.force_next(9419)?;
    warm.force_next(1814)?;
    warm.force_next(248046)?;
    for _ in 0..2 {
        warm.reset()?;
        let mut actual = [u32::MAX; 8];
        require!(
            warm.len() == prompt.len()
                && warm.generate(&mut actual)? == generated
                && actual == expected
                && warm.len() == prompt.len() + generated.written,
            "restored benchmark prefix changed seeded generation"
        );
    }
    eprintln!("benchmark prefix restore passed");
    Ok(())
}

fn boundaries(model: &Model, cpu: &Model, quick: bool) -> Result {
    let prompt = model.tokenizer().encode(
        "The sun will rise at the end of the narrow street.\n",
        EncodeMode::Ordinary,
    )?;
    require!(!prompt.is_empty(), "empty boundary prompt");
    let long = if quick { 257 } else { 8193 };
    let ids: Vec<_> = prompt.into_iter().cycle().take(long).collect();
    let opts = options(long + 1, Sampler::Greedy);
    let (mut a, mut b) = (model.new_session(opts)?, model.new_session(opts)?);
    let (mut actual, mut expected) = (vec![0.; VOCAB_SIZE], vec![0.; VOCAB_SIZE]);
    for &depth in if quick {
        &[129, 257][..]
    } else {
        &[129, 257, 8193][..]
    } {
        a.clear()?;
        a.append(&ids[..depth])?;
        a.logits(&mut actual)?;
        b.clear()?;
        let mut prev = 0;
        for end in [
            1, 4, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 8191, 8192, depth,
        ] {
            if end > depth || end <= prev {
                continue;
            }
            b.append(&ids[prev..end])?;
            prev = end;
        }
        b.logits(&mut expected)?;
        compare_partition(
            &actual,
            &expected,
            &format!("one-shot/split prompt depth {depth}"),
        )?;
        if depth <= 257 {
            let mut reference = lab::reference(cpu, options(depth, Sampler::Greedy), 24, false)?;
            reference.append(&ids[..depth])?;
            reference.logits(&mut expected)?;
            compare_partition(
                &expected,
                &actual,
                &format!("scalar/backend prefill depth {depth}"),
            )?;
        }
        eprintln!("prompt partition depth {depth}: passed");
    }
    Ok(())
}

fn compare_trace_values<const N: usize>(
    actual: &[f32; N],
    expected: &[f32; N],
    position: usize,
    layer: usize,
    kind: &str,
) -> Result {
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        require!(
            got.is_finite() && want.is_finite() && (got - want).abs() <= 2e-3 + 2e-3 * want.abs(),
            "position {position}, layer {layer} {kind}[{i}]: {got} != {want}"
        );
    }
    Ok(())
}

fn checkpoints(
    model: &Model,
    cpu: &Model,
    warm: &[u32],
    variant: Option<lab::VulkanVariant>,
) -> Result {
    let opts = options(warm.len() + 1, Sampler::Greedy);
    let mut session = match variant {
        Some(variant) => lab::vulkan_session(model, opts, variant)?,
        None => model.new_session(opts)?,
    };
    let mut reference = lab::reference(cpu, opts, 24, false)?;
    lab::enable_trace(&mut session)?;
    reference.enable_trace()?;
    let mut logits = vec![0.; VOCAB_SIZE];
    for (step, chunk) in [&warm[..4], &warm[4..], &[198]].into_iter().enumerate() {
        if step == 2 {
            lab::force_next(&mut session, chunk[0])?;
            session.logits(&mut logits)?;
        } else {
            session.append(chunk)?;
        }
        reference.append(chunk)?;
        let candidate = lab::trace(&session).ok_or("backend produced no checkpoint trace")?;
        let scalar = reference
            .trace()
            .ok_or("scalar produced no checkpoint trace")?;
        require!(
            candidate.position == scalar.position && scalar.position + 1 == session.len(),
            "wrong checkpoint position (backend {}, scalar {}, len {})",
            candidate.position,
            scalar.position,
            session.len()
        );
        require!(
            candidate.layers.len() == 24 && scalar.layers.len() == 24,
            "incomplete layer checkpoints"
        );
        for (layer, (a, b)) in candidate.layers.iter().zip(&scalar.layers).enumerate() {
            compare_trace_values(&a.hidden, &b.hidden, scalar.position, layer, "hidden")?;
            match (&a.recurrent, &b.recurrent) {
                (Some(a), Some(b)) if layer % 4 != 3 => {
                    compare_trace_values(a, b, scalar.position, layer, "recurrent")?;
                }
                (None, None) if layer % 4 == 3 => (),
                _ => {
                    return Err(
                        format!("unexpected recurrence checkpoint for layer {layer}").into(),
                    );
                }
            }
        }
    }
    Ok(())
}

fn long_vulkan(model: &Model, prompt: &[u32]) -> Result {
    let depth = 32_768;
    eprintln!("Vulkan 32k context: prefilling {depth} positions");
    let mut session = model.new_session(options(depth + 2, Sampler::Greedy))?;
    let ids: Vec<_> = prompt.iter().copied().cycle().take(depth).collect();
    session.append(&ids)?;
    let mut logits = vec![0.; VOCAB_SIZE];
    session.logits(&mut logits)?;
    let (rank, _) = top(&logits)?;
    require!(
        lab::force_next(&mut session, 198)? as usize == rank[0],
        "32k greedy decode does not match logits"
    );
    session.logits(&mut logits)?;
    top(&logits)?;
    let mut result = [u32::MAX; 8];
    let generated = session.generate(&mut result)?;
    require!(
        generated.written == 1
            && matches!(generated.stop, Stop::ContextFull | Stop::EndOfSequence)
            && session.len() == depth + 2
            && result[1..] == [u32::MAX; 7],
        "32k decode did not respect its final position"
    );
    session.logits(&mut logits)?;
    top(&logits)?;
    Ok(())
}

fn oracle_input(prefixes: &[&[u32]]) -> io::Result<File> {
    // A seekable input file lets the child stream logits without waiting on a
    // second pipe or leaving named cases on disk.
    // SAFETY: the name is a NUL-terminated static C string.
    let fd = unsafe { libc::memfd_create(c"botpsy-oracle-cases".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: memfd_create returned a new descriptor owned by this process.
    let mut file = BufWriter::new(unsafe { File::from_raw_fd(fd) });
    let mut decimal = itoa::Buffer::new();
    for prefix in prefixes {
        for (i, &id) in prefix.iter().enumerate() {
            if i > 0 {
                file.write_all(b" ")?;
            }
            file.write_all(decimal.format(id).as_bytes())?;
        }
        file.write_all(b"\n")?;
    }
    let mut input = file.into_inner().map_err(|error| error.into_error())?;
    input.rewind()?;
    Ok(input)
}

const ORACLE_CHUNK_LOGITS: usize = 4096;
// The child loads the model before its first row and prefills before each
// subsequent row. This is an inactivity allowance, not a whole-run deadline.
const ORACLE_READ_IDLE: Duration = Duration::from_secs(5 * 60);
const ORACLE_EXIT_GRACE: Duration = Duration::from_secs(5);

#[derive(Debug)]
struct OracleRow {
    ids: [usize; 2],
    margin: f64,
    top_score: f32,
    probe_score: Option<f32>,
}

fn read_oracle_row(
    stdout: &mut impl Read,
    buf: &mut [f32; ORACLE_CHUNK_LOGITS],
    len: usize,
    number: usize,
    probe: Option<usize>,
) -> Result<OracleRow> {
    let mut top = TopTwo::new();
    let mut probe_score = None;
    for base in (0..len).step_by(ORACLE_CHUNK_LOGITS) {
        let block = &mut buf[..(len - base).min(ORACLE_CHUNK_LOGITS)];
        // SAFETY: f32 has no padding and accepts all bit patterns. The
        // exclusive byte view covers exactly this initialized block. The
        // crate supports only little-endian targets, matching the wire format.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(block.as_mut_ptr().cast(), size_of_val(block))
        };
        stdout
            .read_exact(bytes)
            .map_err(|e| format!("oracle binary row {number} is missing or incomplete: {e}"))?;
        if let Some(&score) = probe
            .and_then(|id| id.checked_sub(base))
            .and_then(|offset| block.get(offset))
        {
            probe_score = Some(score);
        }
        top.extend(base, block)
            .map_err(|error| format!("oracle binary row {number}: {error}"))?;
    }
    let (ids, margin) = top
        .finish()
        .map_err(|error| format!("oracle binary row {number}: {error}"))?;
    Ok(OracleRow {
        ids,
        margin,
        top_score: top.scores[0],
        probe_score,
    })
}

fn check_oracle_anchor(row: &OracleRow, scalar_score: f32) -> Result<f32> {
    let probe = row
        .probe_score
        .ok_or("oracle row omitted the scalar anchor score")?;
    // The Q8_K oracle can flip the scalar near tie, but it must still score
    // the anchored token close to both its own maximum and the scalar score.
    require!(
        (probe - scalar_score).abs() <= 0.2 && row.top_score - probe <= 0.2,
        "llama Hello world: scalar anchor score {scalar_score}, llama score {probe} (peak {})",
        row.top_score
    );
    Ok(probe)
}

fn independent_oracle(oracle: &Path, model: &Path, cpu: &Model, cases: &[TextCase]) -> Result {
    let mut prefixes: Vec<&[u32]> = vec![&[9419, 1814]];
    for case in cases {
        for len in [4, case.ids.len() / 2, case.ids.len() - 1] {
            let row = &case.ids[..len];
            if !prefixes.contains(&row) {
                prefixes.push(row);
            }
        }
    }
    let oracle = oracle::Oracle::spawn(
        Command::new(oracle)
            .arg(model)
            .stdin(Stdio::from(oracle_input(&prefixes)?)),
        ORACLE_READ_IDLE,
        ORACLE_EXIT_GRACE,
    )?;
    let (eligible, agreement) = oracle.run(|stdout| {
        let mut expected = vec![0.; VOCAB_SIZE];
        let mut oracle_buf = [0.0; ORACLE_CHUNK_LOGITS];
        let opts = options(
            prefixes
                .iter()
                .map(|row| row.len())
                .max()
                .ok_or("no oracle cases")?,
            Sampler::Greedy,
        );
        let mut reference = lab::reference(cpu, opts, 24, false)?;
        let (mut eligible, mut agreement) = (0, 0);
        for (i, ids) in prefixes.iter().enumerate() {
            reference.clear()?;
            reference.append(ids)?;
            // Reusing a finite row would hide an incomplete scalar write.
            expected.fill(f32::NAN);
            reference.logits(&mut expected)?;
            let (scalar, margin) = top(&expected)?;
            let row = read_oracle_row(
                stdout,
                &mut oracle_buf,
                VOCAB_SIZE,
                i + 1,
                (i == 0).then_some(scalar[0]),
            )?;
            let llama = row.ids;
            if i == 0 {
                hello(&expected, "scalar oracle anchor")?;
                let probe = check_oracle_anchor(&row, expected[scalar[0]])?;
                if llama[0] != scalar[0] {
                    let (f32_id, quant_id) = (scalar[0], llama[0]);
                    // The pinned CPU backend uses Q8_K activation dots for K quants.
                    // The fixed F32-anchor gate is independent of its near-tie flips.
                    eprintln!(
                        "llama Hello world: scalar ID {f32_id} vs CPU Q8_K ID {quant_id}; \
                        scalar scores {}/{} (margin {margin}), llama scores {}/{} (margin {})",
                        expected[f32_id], expected[quant_id], probe, row.top_score, row.margin
                    );
                }
            }
            if margin > 0.2 {
                eligible += 1;
                if llama[0] == scalar[0] {
                    agreement += 1;
                } else {
                    eprintln!(
                        "oracle row {}: llama ID {} != scalar ID {}, margin {margin}",
                        i + 1,
                        llama[0],
                        scalar[0]
                    );
                }
            }
        }
        Ok((eligible, agreement))
    })?;
    require!(
        eligible > 0 && agreement * 100 >= eligible * 95,
        "llama/scalar high-margin agreement {agreement}/{eligible}, below 95% or no qualifying rows"
    );
    eprintln!(
        "llama/scalar top-one agreement {agreement}/{eligible} high-margin rows ({} total)",
        prefixes.len()
    );
    Ok(())
}

fn open_verification_models(args: &Args) -> Result<(Model, Option<Model>, Option<Model>)> {
    #[cfg(feature = "vulkan")]
    {
        let extra_layout = args
            .vulkan_variant
            .filter(|variant| !args.long_context && variant.uses_block_major_head());
        let needs_cpu = matches!(args.backend, Backend::Vulkan { .. })
            && !args.layout_only
            && args
                .vulkan_variant
                .is_none_or(|variant| variant.gdn_chunk().is_some());
        if needs_cpu || extra_layout.is_some() {
            let checkpoint = botpsy::Checkpoint::open(&args.model)?;
            let model = lab::attach(checkpoint.clone(), args.backend, args.validation, None)?;
            let cpu = needs_cpu
                .then(|| {
                    checkpoint
                        .clone()
                        .into_model(Backend::Cpu { threads: None })
                })
                .transpose()?;
            let alternate = extra_layout
                .map(|variant| {
                    lab::attach(checkpoint, args.backend, args.validation, Some(variant))
                })
                .transpose()?;
            return Ok((model, cpu, alternate));
        }
    }
    let model = lab::load(&args.model, args.backend, args.validation, None)?;
    Ok((model, None, None))
}

fn run(args: Args) -> Result {
    let packed_long = args.long_context && args.vulkan_variant.is_some();
    eprintln!(
        "{} verification: {:?}, validation={}, long-context check={}",
        if args.layout_only {
            "LAYOUT"
        } else if packed_long {
            "LONG (36 additional teacher rows; not the full corpus)"
        } else if args.quick {
            "QUICK (35 teacher rows; not qualification)"
        } else {
            "FULL"
        },
        args.backend,
        args.validation,
        match (args.long_context, packed_long) {
            (true, true) => "8,192 and 16,384 cached positions",
            (true, false) => "32,768 cached positions",
            (false, _) => "not requested (enable with --long-context)",
        },
    );
    let (model, cpu_model, alternate) = open_verification_models(&args)?;
    if args.layout_only
        || (!args.quick
            && args.vulkan_variant.is_none()
            && matches!(args.backend, Backend::Vulkan { .. }))
    {
        lab::verify_vulkan_cache_layout(&model)?;
        eprintln!(
            "Vulkan burst sizes and contiguous, split, and maximum-context KV layouts passed"
        );
        if args.layout_only {
            return Ok(());
        }
        benchmark_reset(&model)?;
    }
    if let Some(variant) = args.cpu_integer {
        let cases = teacher_cases(&model, args.quick)?;
        return integer_teachers(&model, &cases, variant, args.quick);
    }
    if let Some(variant) = args.cpu_variant {
        let cases = teacher_cases(&model, false)?;
        let open = |opts: SessionOptions| lab::cpu_variant_session(&model, opts, variant, false);
        seeded(&cases, open)?;
        let exact = variant == lab::CpuVariant::VnniDecode;
        return variant_teachers(&cases, variant.name(), 32, 67, exact, args.quick, |opts| {
            let opts = SessionOptions {
                sampler: Sampler::default(),
                ..opts
            };
            let base = if exact {
                lab::cpu_variant_session(&model, opts, variant, true)?
            } else {
                lab::f32_session(&model, opts)?
            };
            Ok((base, open(opts)?))
        });
    }
    let cpu = cpu_model.as_ref().unwrap_or(&model);
    if let Some(variant) = args.vulkan_variant {
        let cases = teacher_cases(&model, false)?;
        if args.long_context {
            return wide_packed(&model, &cases, variant);
        }
        let candidate = alternate.as_ref().unwrap_or(&model);
        if variant.gdn_chunk().is_some() {
            checkpoints(&model, cpu, &cases[1].ids[..133], Some(variant))?;
            eprintln!(
                "Vulkan {} warm layer/state checkpoints passed",
                variant.name()
            );
        }
        seeded(&cases, |opts| lab::vulkan_session(candidate, opts, variant))?;
        eprintln!(
            "Vulkan {} seeded streaming/burst replay passed",
            variant.name()
        );
        use lab::VulkanVariant::*;
        let exact = matches!(
            variant,
            PackedHeadShuffle
                | PackedHeadBlock
                | PackedHeadBlockShuffle
                | PackedResidualNorm
                | PackedGatedPack
        );
        let chunk = variant.gdn_chunk().unwrap_or(32);
        let warm = if matches!(
            variant,
            PackedSplitPrefill | PackedAdaptiveAttention | PackedLongAttention
        ) {
            259
        } else {
            2 * chunk + 3
        };
        return variant_teachers(
            &cases,
            variant.name(),
            chunk,
            warm,
            exact,
            args.quick,
            |opts| {
                let base = if exact {
                    lab::vulkan_session(&model, opts, PackedDot)?
                } else {
                    lab::f32_session(&model, opts)?
                };
                Ok((base, lab::vulkan_session(candidate, opts, variant)?))
            },
        );
    }
    check_tokenizer(model.tokenizer())?;
    browser(cpu)?;
    public_api(&model, cpu)?;
    if !matches!(args.backend, Backend::Vulkan { .. }) || args.quick {
        benchmark_reset(&model)?;
    }
    let cases = teacher_cases(&model, args.quick)?;
    seeded(&cases, |opts| model.new_session(opts))?;
    independent_oracle(
        args.oracle
            .as_deref()
            .ok_or("independent oracle was not configured")?,
        &args.model,
        cpu,
        &cases,
    )?;
    boundaries(&model, cpu, args.quick)?;
    if !args.quick {
        mid_burst_eos(&model, &cases)?;
        checkpoints(&model, cpu, &cases[1].ids[..65], None)?;
    }
    if args.long_context {
        long_vulkan(&model, &cases[1].ids)?;
    }
    teachers(&model, cpu, &cases, args.quick)?;
    eprintln!(
        "{} verification passed",
        if args.quick { "Quick" } else { "Full" }
    );
    Ok(())
}

fn main() -> std::process::ExitCode {
    use std::process::ExitCode;
    let result = match Cli::parse().command {
        Mode::Inference(args) => {
            let args = args
                .resolve()
                .unwrap_or_else(|error| cli::usage_error::<Cli>(error).exit());
            run(args)
        }
        Mode::Sampling(args) => {
            let backend = args
                .resolve()
                .unwrap_or_else(|error| cli::usage_error::<Cli>(error).exit());
            args.run(backend)
        }
        Mode::Tokenizer { model } => verify_tokenizer(&model),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("verify: {error}");
            ExitCode::FAILURE
        }
    }
}

fn verify_tokenizer(model: &Path) -> Result {
    check_tokenizer(&Tokenizer::open(model)?)?;
    eprintln!("Tokenizer and chat-template verification passed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn generation_replay_rejects_invalid_outputs_even_if_they_match() {
        use Stop::{ContextFull, EndOfSequence, OutputFull};

        let canary = u32::MAX;
        for (output, written, stop) in [
            ([canary, canary], 2, OutputFull), // Claimed writes left both slots untouched.
            ([1, VOCAB_SIZE as u32], 2, OutputFull),
            ([1, canary], 1, OutputFull),
            ([1, canary], 1, EndOfSequence),
            ([1, 2], 2, ContextFull),
            ([248_044, 2], 2, OutputFull),
            ([1, 248_046], 2, OutputFull),
            ([248_046, 2], 1, EndOfSequence),
            ([canary, canary], 0, EndOfSequence),
            ([1, 2], 3, OutputFull),
        ] {
            let result = Generation { written, stop };
            assert!(
                check_replay_output(&output, result, format_args!("test")).is_err(),
                "{result:?}, {output:?}"
            );
        }
        for (output, written, stop) in [
            ([1, 2], 2, OutputFull),
            ([248_044, canary], 1, EndOfSequence),
            ([1, 248_046], 2, EndOfSequence),
        ] {
            check_replay_output(&output, Generation { written, stop }, format_args!("test"))
                .unwrap();
        }
    }

    #[test]
    fn fidelity_preserves_partition_delta_at_large_logit_offsets() {
        let mut fidelity = Fidelity::default();
        fidelity.row(&[0., -4.], &[1e20, 1e20], 0).unwrap();
        let expected = std::f64::consts::LN_2 - (-4.0_f64).exp().ln_1p();
        assert!((fidelity.nll_delta - expected).abs() <= 1e-15);

        let mut fidelity = Fidelity::default();
        fidelity.row(&[1e20, 0., 1e20], &[1e20, 0., 0.], 1).unwrap();
        assert!((fidelity.nll_delta + std::f64::consts::LN_2).abs() <= 1e-15);
    }

    #[test]
    fn fidelity_keeps_small_teacher_deltas_when_large_logits_cancel() {
        let large = f32::MAX;
        for (reference, candidate) in [
            ([large, 2.0], [large, 1.0]),  // The large peaks are the same.
            ([large, 1.0], [0.0, -large]), // The large parts cross the terms.
        ] {
            let mut fidelity = Fidelity::default();
            fidelity.row(&reference, &candidate, 1).unwrap();
            assert_eq!(fidelity.nll_delta, 1.0);
            let mut reverse = Fidelity::default();
            reverse.row(&candidate, &reference, 1).unwrap();
            assert_eq!(reverse.nll_delta, -1.0);
        }
    }

    #[test]
    fn fidelity_preserves_tiny_probability_tails_and_rejects_bad_rows() {
        let mut fidelity = Fidelity::default();
        fidelity.row(&[0., -80.], &[0., -60.], 0).unwrap();
        let r_tail = (-80.0_f64).exp();
        let nll_delta = (-60.0_f64).exp().ln_1p() - r_tail.ln_1p();
        assert!((fidelity.nll_delta / nll_delta - 1.).abs() <= 1e-15);
        let kl = nll_delta - 20. * r_tail / (1. + r_tail);
        assert!((fidelity.kl[0] / kl - 1.).abs() <= 1e-15);

        assert!(top(&[0.]).is_err());
        let (_, margin) = top(&[f32::MAX, -f32::MAX]).unwrap();
        assert_eq!(margin, f64::from(f32::MAX) * 2.);
        assert!(f32_gate(&[0., -1.], &[0., -1., -2.], "test").is_err());
        assert!(fidelity.row(&[0., -1.], &[0., -1.], 2).is_err());
    }

    #[test]
    fn equal_logits_have_no_distribution_delta_and_still_require_finite_scores() {
        let mut reference = [4.0; 35];
        reference[1] = -0.0;
        reference[24] = -f32::MAX;
        let mut candidate = reference;
        candidate[1] = 0.0;
        assert_eq!(f32_gate(&reference, &candidate, "equal").unwrap(), 0.0);
        let mut fidelity = Fidelity::default();
        for target in 0..reference.len() as u32 {
            fidelity.row(&reference, &candidate, target).unwrap();
        }
        assert_eq!(fidelity.kl, [0.0; 35]);
        assert_eq!(fidelity.nll_delta, 0.0);
        candidate[34] -= 1.0;
        assert!(f32_gate(&reference, &candidate, "tail mismatch").unwrap() > 0.0);
        let nonfinite = [1.0, f32::INFINITY];
        assert!(f32_gate(&nonfinite, &nonfinite, "equal but invalid").is_err());
        assert!(fidelity.row(&nonfinite, &nonfinite, 0).is_err());
        let changed = [1.0, 0.0];
        let err = f32_gate(&changed, &nonfinite, "candidate invalid").unwrap_err();
        assert_eq!(err.to_string(), "nonfinite logit for token 1");
        let err = f32_gate(&changed, &[0.0, 1.0], "flipped").unwrap_err();
        assert_eq!(err.to_string(), "flipped: argmax flip 0 -> 1 at margin 1");
    }

    #[test]
    fn top_two_preserves_ties_across_groups_and_the_tail() {
        let mut scores = [-2.0; 26];
        scores[8] = -0.0;
        scores[16] = 0.0;
        scores[25] = 0.0;
        assert_eq!(top(&scores).unwrap(), ([8, 16], 0.0));
        scores[25] = 1.0;
        assert_eq!(top(&scores).unwrap(), ([25, 8], 1.0));
    }

    #[test]
    fn bitwise_logit_comparison_checks_finiteness_and_signed_zero_in_blocks_and_tail() {
        let a = [0.0; 35];
        assert!(same_finite_logit_bits(&a, &a));
        assert!(!same_finite_logit_bits(&a[..34], &a));
        for index in [0, 16, 34] {
            let mut b = a;
            b[index] = -0.0;
            assert!(!same_finite_logit_bits(&a, &b));
            for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                b[index] = value;
                assert!(!same_finite_logit_bits(&b, &b));
            }
        }
    }

    #[test]
    fn checkpoint_tolerance_cannot_admit_nonfinite_values() {
        assert!(compare_trace_values(&[1.003], &[1.0], 4, 3, "hidden").is_ok());
        assert!(compare_trace_values(&[1.005], &[1.0], 4, 3, "hidden").is_err());
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let error = compare_trace_values(&[1.0], &[bad], 4, 3, "hidden").unwrap_err();
            assert!(error.to_string().contains("position 4, layer 3 hidden[0]"));
            assert!(compare_trace_values(&[bad], &[1.0], 4, 3, "hidden").is_err());
        }
    }

    #[test]
    fn oracle_input_starts_at_first_case_and_preserves_row_boundaries() {
        let mut input = oracle_input(&[&[9419, 1814], &[0, VOCAB_SIZE as u32 - 1]]).unwrap();
        let mut cases = String::new();
        input.read_to_string(&mut cases).unwrap();
        assert_eq!(cases, "9419 1814\n0 248319\n");
    }

    #[test]
    fn oracle_binary_rows_rank_le_scores_and_identify_invalid_rows() {
        let mut scores = vec![(-1.5_f32).to_le_bytes(); ORACLE_CHUNK_LOGITS + 2];
        scores[ORACLE_CHUNK_LOGITS - 1] = 2.25_f32.to_le_bytes();
        scores[ORACLE_CHUNK_LOGITS + 1] = 2.25_f32.to_le_bytes();
        let len = scores.len();
        let mut joined = scores.clone();
        joined.extend_from_slice(&scores);
        joined[len] = 3.25_f32.to_le_bytes();
        joined[2 * len - 1] = 4.5_f32.to_le_bytes();
        let mut stdout = joined.as_flattened();
        let mut buf = [0.0; ORACLE_CHUNK_LOGITS];
        let first =
            read_oracle_row(&mut stdout, &mut buf, len, 1, Some(ORACLE_CHUNK_LOGITS)).unwrap();
        assert_eq!(
            first.ids,
            [ORACLE_CHUNK_LOGITS - 1, ORACLE_CHUNK_LOGITS + 1]
        );
        assert_eq!(first.margin, 0.0);
        assert_eq!(first.top_score, 2.25);
        assert_eq!(first.probe_score, Some(-1.5));
        let next = read_oracle_row(&mut stdout, &mut buf, len, 2, None).unwrap();
        assert_eq!(next.ids, [len - 1, 0]);
        assert_eq!(next.top_score, 4.5);
        assert!(stdout.is_empty());
        let mut truncated = &scores.as_flattened()[..len * size_of::<f32>() - 1];
        assert!(
            read_oracle_row(&mut truncated, &mut buf, len, 3, None)
                .unwrap_err()
                .to_string()
                .contains("oracle binary row 3 is missing or incomplete")
        );
        for (index, invalid) in [(16, f32::NEG_INFINITY), (ORACLE_CHUNK_LOGITS, f32::NAN)] {
            let original = std::mem::replace(&mut scores[index], invalid.to_le_bytes());
            assert_eq!(
                read_oracle_row(&mut scores.as_flattened(), &mut buf, len, 4, None)
                    .unwrap_err()
                    .to_string(),
                format!("oracle binary row 4: nonfinite logit for token {index}")
            );
            scores[index] = original;
        }
    }

    #[test]
    fn oracle_anchor_accepts_pinned_quantized_near_tie_but_rejects_unrelated_rows() {
        let scalar_score = 13.015247;
        let mut row = OracleRow {
            ids: [314, 198],
            margin: 0.013215065,
            top_score: 13.1179695,
            probe_score: Some(13.104754),
        };
        check_oracle_anchor(&row, scalar_score).unwrap();

        // This row was excluded from the high-margin agreement tally, so
        // previously even a plausible-looking row from the wrong case passed.
        row.top_score = 4.1;
        row.probe_score = Some(4.0);
        assert!(check_oracle_anchor(&row, scalar_score).is_err());
        row.probe_score = Some(scalar_score);
        row.top_score = 20.0;
        assert!(check_oracle_anchor(&row, scalar_score).is_err());
        row.probe_score = None;
        assert!(check_oracle_anchor(&row, scalar_score).is_err());
    }

    fn inference(options: impl IntoIterator<Item = OsString>) -> InferenceArgs {
        let cli = Cli::try_parse_from(
            ["verify", "inference"]
                .into_iter()
                .map(OsString::from)
                .chain(options),
        )
        .unwrap();
        let Mode::Inference(args) = cli.command else {
            panic!("expected inference mode");
        };
        args
    }

    fn sampling(options: &[&str]) -> SamplingArgs {
        let cli = Cli::try_parse_from(
            ["verify", "sampling"]
                .into_iter()
                .chain(options.iter().copied()),
        )
        .unwrap();
        let Mode::Sampling(args) = cli.command else {
            panic!("expected sampling mode");
        };
        args
    }

    #[test]
    fn sampling_resolves_backend_and_optional_model() {
        let uuid = "0123456789abcdef0123456789abcdef";
        let args = sampling(&["--backend", "vulkan", "--device-uuid", uuid, "--validation"]);
        assert!(args.model.is_none());
        assert!(args.validation);
        assert!(
            matches!(args.resolve().unwrap(), Backend::Vulkan { device_uuid: Some(id) } if id.to_string() == uuid)
        );
        let args = sampling(&[
            "--backend",
            "cpu",
            "--model",
            "checkpoint",
            "--threads",
            "2",
        ]);
        assert_eq!(args.model.as_deref(), Some(Path::new("checkpoint")));
        assert!(
            matches!(args.resolve().unwrap(), Backend::Cpu { threads: Some(n) } if n.get() == 2)
        );
    }

    #[test]
    fn sampling_rejects_missing_model_and_incompatible_backend_flags() {
        for (options, message) in [
            (&["--backend", "cpu"][..], "--model PATH is required"),
            (
                &["--backend", "cpu", "--model", "unused", "--validation"],
                "--validation requires --backend vulkan",
            ),
            (
                &[
                    "--backend",
                    "cpu",
                    "--device-uuid",
                    "0123456789abcdef0123456789abcdef",
                ],
                "--device-uuid requires --backend vulkan",
            ),
        ] {
            let error = sampling(options).resolve().unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
        assert!(Cli::try_parse_from(["verify", "sampling"]).is_err());
    }

    #[cfg(not(feature = "vulkan"))]
    #[test]
    fn sampling_reports_disabled_vulkan_before_opening_a_model() {
        let args = sampling(&["--backend", "vulkan", "--model", "unused"]);
        let backend = args.resolve().unwrap();
        let error = args.run(backend).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<botpsy::Error>(),
            Some(botpsy::Error::VulkanDisabled)
        ));
    }

    #[test]
    fn only_modes_that_run_the_oracle_require_an_executable() {
        let base = [
            OsString::from("--model"),
            OsString::from_vec(vec![b'x', 0xff]),
            OsString::from("--backend"),
            OsString::from("cpu"),
        ];
        let err = inference(base.clone()).resolve().err().unwrap();
        assert_eq!(err.to_string(), "--oracle PATH is required");

        let variant = base
            .clone()
            .into_iter()
            .chain(["--cpu-int8", "avx2", "--threads", "2"].map(OsString::from));
        let args = inference(variant.clone()).resolve().unwrap();
        assert_eq!(args.model.as_os_str(), &base[1]);
        assert!(matches!(args.backend, Backend::Cpu { threads: Some(n) } if n.get() == 2));
        assert!(args.oracle.is_none());
        let err = inference(variant.chain(["--oracle".into(), "unused".into()]))
            .resolve()
            .err()
            .unwrap();
        assert_eq!(
            err.to_string(),
            "--oracle is not used by layout or variant probes"
        );

        let oracle = OsString::from_vec(vec![b'o', 0xff]);
        let args = inference(base.into_iter().chain(["--oracle".into(), oracle.clone()]));
        assert_eq!(args.oracle.unwrap().as_os_str(), &oracle);
    }

    #[test]
    fn canonicalizes_the_oracle_before_running_inference() {
        let args = inference(
            [
                // A valid filename must never be interpreted as an oracle mode.
                "--model=--check-cases",
                "--backend",
                "cpu",
                "--quick",
                "--oracle",
                "/proc/self/exe",
            ]
            .map(OsString::from),
        )
        .resolve()
        .unwrap();
        assert_eq!(
            args.oracle.unwrap(),
            std::env::current_exe().unwrap().canonicalize().unwrap()
        );
        assert!(args.model.is_absolute());
        assert_eq!(args.model.file_name().unwrap(), "--check-cases");
    }

    #[test]
    fn rejects_incompatible_inference_modes() {
        for (backend, flags, message) in [
            ("cpu", &["--long-context"][..], "require Vulkan"),
            ("cpu", &["--layout-only"], "standalone Vulkan"),
            ("vulkan", &["--layout-only", "--quick"], "standalone Vulkan"),
            ("vulkan", &["--threads", "2"], "requires --backend cpu"),
            (
                "cpu",
                &["--cpu-int8", "vnni", "--cpu-variant", "int8-prefill"],
                "excludes --cpu-int8",
            ),
            (
                "vulkan",
                &["--vulkan-variant", "gdn32", "--long-context"],
                "requires a Vulkan numerical comparison",
            ),
            (
                "vulkan",
                &[
                    "--vulkan-variant",
                    "packed-tuned",
                    "--long-context",
                    "--quick",
                ],
                "--quick cannot reduce",
            ),
        ] {
            let error = inference(
                ["--model", "unused", "--backend", backend]
                    .into_iter()
                    .chain(flags.iter().copied())
                    .map(OsString::from),
            )
            .resolve()
            .err()
            .unwrap();
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn tokenizer_check_accepts_paths_without_inference_flags() {
        let path = OsString::from_vec(vec![b'x', 0xff]);
        let args = ["verify".into(), "tokenizer".into(), path.clone()];
        let Mode::Tokenizer { model } = Cli::try_parse_from(args.clone()).unwrap().command else {
            panic!("expected tokenizer command");
        };
        assert_eq!(model.as_os_str(), path);
        assert!(Cli::try_parse_from(["verify", "tokenizer"]).is_err());
        assert!(Cli::try_parse_from(args.into_iter().chain(["--quick".into()])).is_err());
        assert!(Cli::try_parse_from(["verify", "--tokenizer-only", "model"]).is_err());
        assert!(Cli::try_parse_from(["verify", "--model", "model", "--backend", "cpu"]).is_err());
    }

    #[test]
    fn generates_help_without_required_paths() {
        for (args, expected) in [
            (&["verify", "--help"][..], "tokenizer"),
            (&["verify", "inference", "--help"], "--oracle <PATH>"),
            (&["verify", "sampling", "--help"], "--model <PATH>"),
            (&["verify", "tokenizer", "--help"], "<PATH>"),
        ] {
            let help = Cli::try_parse_from(args.iter().copied()).err().unwrap();
            assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
            assert!(help.to_string().contains(expected));
        }
    }
}
