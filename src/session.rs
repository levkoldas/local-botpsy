use std::fmt;
use std::num::NonZeroUsize;

use crate::sampling::TOP;
use crate::{Error, MAX_CONTEXT, VOCAB_SIZE};

/// Request a CPU or Vulkan backend. Vulkan never falls back to CPU.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Backend {
    Cpu {
        /// Explicit workers cannot exceed CPU affinity. `None` selects up to
        /// eight physical cores, capped by the OS parallelism estimate.
        threads: Option<NonZeroUsize>,
    },
    Vulkan {
        device_uuid: Option<VulkanDeviceId>,
    },
}

/// Vulkan's 16-byte physical device UUID. Parses 32 hexadecimal digits in
/// either case and displays them in lowercase.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct VulkanDeviceId([u8; 16]);

impl VulkanDeviceId {
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

impl From<[u8; 16]> for VulkanDeviceId {
    fn from(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }
}

/// Why a string could not be parsed as a [`VulkanDeviceId`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ParseVulkanDeviceIdError {
    /// The input was not 32 bytes long.
    #[error("Vulkan device UUID must be 32 ASCII hexadecimal digits, got {actual} bytes")]
    Length { actual: usize },
    /// Zero-based byte offset of the first non-hexadecimal byte.
    #[error("Vulkan device UUID has a non-hexadecimal digit at byte offset {offset}")]
    Digit { offset: usize },
}

impl std::str::FromStr for VulkanDeviceId {
    type Err = ParseVulkanDeviceIdError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let Ok(hex) = <&[u8; 32]>::try_from(value.as_bytes()) else {
            return Err(ParseVulkanDeviceIdError::Length {
                actual: value.len(),
            });
        };
        let digit = |byte: u8, offset| match byte {
            b'0'..=b'9' => Ok(byte - b'0'),
            b'a'..=b'f' => Ok(byte - b'a' + 10),
            b'A'..=b'F' => Ok(byte - b'A' + 10),
            _ => Err(ParseVulkanDeviceIdError::Digit { offset }),
        };
        let mut id = [0; 16];
        for (i, (&[hi, lo], byte)) in hex.as_chunks::<2>().0.iter().zip(&mut id).enumerate() {
            *byte = (digit(hi, 2 * i)? << 4) | digit(lo, 2 * i + 1)?;
        }
        Ok(Self(id))
    }
}

impl fmt::Display for VulkanDeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut hex = [0; 32];
        for (pair, &byte) in hex.as_chunks_mut::<2>().0.iter_mut().zip(&self.0) {
            *pair = [
                DIGITS[usize::from(byte >> 4)],
                DIGITS[usize::from(byte & 15)],
            ];
        }
        // SAFETY: every byte comes from the ASCII digit table.
        f.pad(unsafe { str::from_utf8_unchecked(&hex) })
    }
}

/// Hardware classes in default Vulkan selection order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum VulkanDeviceClass {
    Discrete,
    Integrated,
    /// Other compatible hardware, including virtual GPUs.
    Other,
}

impl fmt::Display for VulkanDeviceClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::Discrete => "discrete",
            Self::Integrated => "integrated",
            Self::Other => "other",
        })
    }
}

/// A compatible physical device returned by Vulkan discovery.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VulkanDevice {
    pub uuid: VulkanDeviceId,
    pub name: String,
    pub class: VulkanDeviceClass,
    /// Total bytes in device-local heaps, not current free memory or a single-allocation limit.
    pub device_local_bytes: u64,
}

/// The backend selected for a loaded model, with no unresolved defaults.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BackendInfo<'model> {
    /// The actual number of CPU workers.
    Cpu { threads: NonZeroUsize },
    /// The selected physical Vulkan device, borrowed from the model.
    Vulkan { device: &'model VulkanDevice },
}

/// Whether input can contain trusted checkpoint control tokens.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EncodeMode {
    /// Encode all text literally, including spellings such as `<|im_start|>`.
    Ordinary,
    /// Recognize the checkpoint's added tokens before normalizing ordinary text.
    Rendered,
}

/// Whether decoding preserves or omits the publisher's hidden control tokens.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecodeMode {
    All,
    SkipSpecial,
}

/// Token selection policy, fixed for the session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampler {
    /// Select the highest raw logit, breaking ties by lowest ID.
    Greedy,
    /// Apply penalties and sample from the configured candidate set.
    Sample(SamplingOptions),
}

impl Default for Sampler {
    fn default() -> Self {
        Self::Sample(SamplingOptions::default())
    }
}

/// Subtractive penalties over the last 64 prompt and generated tokens combined.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepetitionPenalties {
    /// Subtract once for each seen ID. Must be finite and nonnegative.
    pub presence: f32,
    /// Subtract this much per occurrence. Must be finite and nonnegative.
    pub frequency: f32,
    /// Before additive penalties, divide positive and multiply negative scores
    /// by this factor. Must be finite and at least 1.
    pub repeat: f32,
}

impl Default for RepetitionPenalties {
    fn default() -> Self {
        Self {
            presence: 0.0,
            frequency: 0.0,
            repeat: 1.0,
        }
    }
}

/// Settings for sampling. The default reproduces the publisher's policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingOptions {
    /// Zero selects the penalized argmax; otherwise a positive normal F32.
    pub temperature: f32,
    /// Maximum number of ranked candidates, at most [`VOCAB_SIZE`].
    /// `None` uses the whole vocabulary.
    pub top_k: Option<NonZeroUsize>,
    /// Untempered nucleus mass in `(0, 1]`. One disables the nucleus cut.
    pub top_p: f32,
    /// Untempered threshold relative to the peak, in `[0, 1]`. Zero disables it.
    /// Positive thresholds must be normal F32 values.
    pub min_p: f32,
    pub penalties: RepetitionPenalties,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            temperature: 0.3,
            top_k: NonZeroUsize::new(TOP),
            top_p: 0.95,
            min_p: 0.05,
            penalties: RepetitionPenalties {
                presence: 1.5,
                ..RepetitionPenalties::default()
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SamplingRoute {
    Argmax,
    Bounded(usize),
    Wide(usize),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HistoryMode {
    None,
    Presence,
    Counts,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SamplingPlan {
    pub(crate) route: SamplingRoute,
    pub(crate) history: HistoryMode,
    pub(crate) settings: SamplingOptions,
}

impl SamplingPlan {
    pub(crate) fn new(sampler: Sampler) -> Result<Self, Error> {
        let settings = match sampler {
            Sampler::Greedy => SamplingOptions {
                temperature: 0.0,
                top_k: NonZeroUsize::new(1),
                top_p: 1.0,
                min_p: 0.0,
                penalties: RepetitionPenalties::default(),
            },
            Sampler::Sample(settings) => settings,
        };
        let SamplingOptions {
            temperature,
            top_k,
            top_p,
            min_p,
            penalties,
        } = settings;
        let k = top_k.map_or(VOCAB_SIZE, NonZeroUsize::get);
        let RepetitionPenalties {
            presence,
            frequency,
            repeat,
        } = penalties;
        let positive_normal = |x: f32| x.is_normal() && x > 0.0;
        if k > VOCAB_SIZE {
            return Err(Error::InvalidSampling("top_k must not exceed VOCAB_SIZE"));
        }
        if temperature != 0.0 && !positive_normal(temperature) {
            return Err(Error::InvalidSampling(
                "temperature must be zero or positive normal",
            ));
        }
        if !positive_normal(top_p) || top_p > 1.0 {
            return Err(Error::InvalidSampling("top_p must be normal and in (0, 1]"));
        }
        if min_p != 0.0 && (!positive_normal(min_p) || min_p > 1.0) {
            return Err(Error::InvalidSampling(
                "min_p must be zero or normal and in (0, 1]",
            ));
        }
        if !presence.is_finite() || presence < 0.0 {
            return Err(Error::InvalidSampling(
                "presence must be finite and nonnegative",
            ));
        }
        if !frequency.is_finite() || frequency < 0.0 {
            return Err(Error::InvalidSampling(
                "frequency must be finite and nonnegative",
            ));
        }
        if !repeat.is_finite() || repeat < 1.0 {
            return Err(Error::InvalidSampling(
                "repeat must be finite and at least 1",
            ));
        }
        let route = if temperature == 0.0 || k == 1 {
            SamplingRoute::Argmax
        } else if k <= TOP {
            SamplingRoute::Bounded(k)
        } else {
            SamplingRoute::Wide(k)
        };
        let history = if frequency != 0.0 {
            HistoryMode::Counts
        } else if presence != 0.0 || repeat != 1.0 {
            HistoryMode::Presence
        } else {
            HistoryMode::None
        };
        Ok(Self {
            route,
            history,
            settings,
        })
    }
}
/// Fixed capacity and sampling settings for a new session.
#[derive(Clone, Copy, Debug)]
pub struct SessionOptions {
    /// Total prompt and generation capacity, from 1 to [`MAX_CONTEXT`].
    /// Defaults to the pinned model's maximum; set a smaller capacity to reduce KV storage.
    pub context_len: usize,
    /// Sampling seed; `Session::clear` resets the draw index, not this seed.
    pub seed: u64,
    pub sampler: Sampler,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            context_len: MAX_CONTEXT,
            seed: 0x9e37_79b9_7f4a_7c15,
            sampler: Sampler::default(),
        }
    }
}

/// Why a generation call stopped, in precedence order: EOS, context, output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Stop {
    OutputFull,
    EndOfSequence,
    ContextFull,
}

/// Result of generation. Only the first `written` output slots are populated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Generation {
    pub written: usize,
    pub stop: Stop,
}

fn validate_ids(mut ids: &[u32]) -> Result<(), Error> {
    let invalid = |id| id >= VOCAB_SIZE as u32;
    // Let LLVM check each block without per-ID branches, then scan only the
    // first failing block to preserve the error's input order.
    while let Some((group, rest)) = ids.split_first_chunk::<16>() {
        if group.iter().fold(false, |any, &id| any | invalid(id)) {
            ids = group;
            break;
        }
        ids = rest;
    }
    match ids.iter().copied().find(|&id| invalid(id)) {
        Some(id) => Err(Error::InvalidToken(id)),
        None => Ok(()),
    }
}

pub(crate) fn is_eos(id: u32) -> bool {
    matches!(id, 248_044 | 248_046)
}

pub(crate) struct Logical {
    pub(crate) len: usize,
    pub(crate) eos: bool,
    pub(crate) capacity: usize,
    poisoned: bool,
}

impl Logical {
    pub(crate) fn new(capacity: usize) -> Result<Self, Error> {
        if !(1..=MAX_CONTEXT).contains(&capacity) {
            return Err(Error::InvalidContext(capacity));
        }
        Ok(Self {
            len: 0,
            eos: false,
            capacity,
            poisoned: false,
        })
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        if self.poisoned {
            Err(Error::PoisonedSession)
        } else {
            Ok(())
        }
    }

    pub(crate) fn complete<T>(&mut self, result: Result<T, Error>) -> Result<T, Error> {
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    pub(crate) fn clear(
        &mut self,
        reset_backend: impl FnOnce() -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.check()?;
        if self.len != 0 {
            self.complete(reset_backend())?;
            self.len = 0;
            self.eos = false;
        }
        Ok(())
    }

    pub(crate) fn check_append(&self, ids: &[u32]) -> Result<(), Error> {
        self.check()?;
        if ids.len() > self.capacity - self.len {
            return Err(Error::ContextFull {
                len: self.len,
                requested: ids.len(),
                capacity: self.capacity,
            });
        }
        validate_ids(ids)
    }

    pub(crate) fn appended(&mut self, count: usize) {
        if count != 0 {
            self.len += count;
            self.eos = false;
        }
    }

    pub(crate) fn check_logits(&self, slots: usize) -> Result<(), Error> {
        self.check_logit_destination(slots, VOCAB_SIZE..=VOCAB_SIZE)
    }

    #[cfg(feature = "lab")]
    pub(crate) fn check_logit_prefix(&self, slots: usize) -> Result<(), Error> {
        self.check_logit_destination(slots, 0..=VOCAB_SIZE)
    }

    fn check_logit_destination(
        &self,
        slots: usize,
        allowed: std::ops::RangeInclusive<usize>,
    ) -> Result<(), Error> {
        self.check()?;
        if !allowed.contains(&slots) {
            return Err(Error::InvalidOutput {
                expected: VOCAB_SIZE,
                actual: slots,
            });
        }
        if self.len == 0 {
            return Err(Error::EmptySession);
        }
        Ok(())
    }

    pub(crate) fn generation_limit(&self, slots: usize) -> Result<usize, Error> {
        self.check()?;
        if self.len == 0 {
            return Err(Error::EmptySession);
        }
        Ok(if self.eos {
            0
        } else {
            slots.min(self.capacity - self.len)
        })
    }

    pub(crate) fn emitted(&mut self, ids: &[u32]) -> Generation {
        self.len += ids.len();
        self.eos |= ids.last().is_some_and(|&id| is_eos(id));
        let stop = if self.eos {
            Stop::EndOfSequence
        } else if self.len == self.capacity {
            Stop::ContextFull
        } else {
            Stop::OutputFull
        };
        Generation {
            written: ids.len(),
            stop,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_defaults_preserve_the_publisher_policy() {
        assert_eq!(
            RepetitionPenalties::default(),
            RepetitionPenalties {
                presence: 0.0,
                frequency: 0.0,
                repeat: 1.0,
            }
        );
        let settings = SamplingOptions {
            temperature: 0.3,
            top_k: NonZeroUsize::new(20),
            top_p: 0.95,
            min_p: 0.05,
            penalties: RepetitionPenalties {
                presence: 1.5,
                frequency: 0.0,
                repeat: 1.0,
            },
        };
        assert_eq!(SamplingOptions::default(), settings);
        assert_eq!(Sampler::default(), Sampler::Sample(settings));
        let session = SessionOptions::default();
        assert_eq!(session.context_len, MAX_CONTEXT);
        assert_eq!(session.seed, 0x9e37_79b9_7f4a_7c15);
        assert_eq!(session.sampler, Sampler::Sample(settings));
        assert_eq!(
            SamplingPlan::new(session.sampler).unwrap(),
            SamplingPlan {
                route: SamplingRoute::Bounded(20),
                history: HistoryMode::Presence,
                settings,
            }
        );
    }

    #[test]
    fn sampling_plan_lowers_rank_width_independently_of_history() {
        let neutral = RepetitionPenalties::default();
        let histories = [
            (neutral, HistoryMode::None),
            (
                RepetitionPenalties {
                    presence: 1.5,
                    ..neutral
                },
                HistoryMode::Presence,
            ),
            (
                RepetitionPenalties {
                    repeat: 1.25,
                    ..neutral
                },
                HistoryMode::Presence,
            ),
            (
                RepetitionPenalties {
                    frequency: 0.5,
                    ..neutral
                },
                HistoryMode::Counts,
            ),
            (
                RepetitionPenalties {
                    presence: 1.5,
                    frequency: 0.5,
                    repeat: 1.25,
                },
                HistoryMode::Counts,
            ),
        ];
        for (k, route) in [
            (Some(1), SamplingRoute::Argmax),
            (Some(2), SamplingRoute::Bounded(2)),
            (Some(20), SamplingRoute::Bounded(20)),
            (Some(21), SamplingRoute::Wide(21)),
            (Some(VOCAB_SIZE), SamplingRoute::Wide(VOCAB_SIZE)),
            (None, SamplingRoute::Wide(VOCAB_SIZE)),
        ] {
            for (penalties, history) in histories {
                let settings = SamplingOptions {
                    top_k: k.map(|k| NonZeroUsize::new(k).unwrap()),
                    penalties,
                    ..SamplingOptions::default()
                };
                assert_eq!(
                    SamplingPlan::new(Sampler::Sample(settings)).unwrap(),
                    SamplingPlan {
                        route,
                        history,
                        settings,
                    }
                );
            }
        }
    }

    #[test]
    fn zero_temperature_keeps_penalties_but_greedy_bypasses_them() {
        let greedy = SamplingPlan::new(Sampler::Greedy).unwrap();
        assert_eq!(greedy.route, SamplingRoute::Argmax);
        assert_eq!(greedy.history, HistoryMode::None);
        assert_eq!(greedy.settings.penalties, RepetitionPenalties::default());

        for temperature in [0.0, -0.0] {
            let settings = SamplingOptions {
                temperature,
                top_k: None,
                ..SamplingOptions::default()
            };
            assert_eq!(
                SamplingPlan::new(Sampler::Sample(settings)).unwrap(),
                SamplingPlan {
                    route: SamplingRoute::Argmax,
                    history: HistoryMode::Presence,
                    settings,
                }
            );
        }
    }

    #[track_caller]
    fn assert_invalid_sampling_field(settings: SamplingOptions, field: &str) {
        let error = SamplingPlan::new(Sampler::Sample(settings)).unwrap_err();
        let Error::InvalidSampling(message) = error else {
            panic!("expected invalid {field} for {settings:?}, got {error:?}");
        };
        assert_eq!(message.split_whitespace().next(), Some(field), "{message}");
        assert!(error.to_string().contains(message));
    }

    #[test]
    fn sampling_plan_rejects_oversized_top_k_even_for_argmax() {
        for temperature in [0.3, 0.0, -0.0] {
            assert_invalid_sampling_field(
                SamplingOptions {
                    temperature,
                    top_k: NonZeroUsize::new(VOCAB_SIZE + 1),
                    ..SamplingOptions::default()
                },
                "top_k",
            );
        }
    }

    #[test]
    fn sampling_plan_validates_each_float_field() {
        const SMALLEST_SUBNORMAL: f32 = f32::from_bits(1);
        const LARGEST_SUBNORMAL: f32 = f32::from_bits(f32::MIN_POSITIVE.to_bits() - 1);
        const BELOW_ONE: f32 = 1.0 - f32::EPSILON / 2.0;
        const ABOVE_ONE: f32 = 1.0 + f32::EPSILON;
        const NONNEGATIVE_FINITE: &[f32] = &[
            0.0,
            -0.0,
            SMALLEST_SUBNORMAL,
            LARGEST_SUBNORMAL,
            f32::MIN_POSITIVE,
            f32::MAX,
        ];

        struct FloatField {
            name: &'static str,
            set: fn(&mut SamplingOptions, f32),
            valid: &'static [f32],
            invalid: &'static [f32],
        }

        for FloatField {
            name,
            set,
            valid,
            invalid,
        } in [
            FloatField {
                name: "temperature",
                set: |s, x| s.temperature = x,
                valid: &[0.0, -0.0, f32::MIN_POSITIVE, f32::MAX],
                invalid: &[SMALLEST_SUBNORMAL, LARGEST_SUBNORMAL],
            },
            FloatField {
                name: "top_p",
                set: |s, x| s.top_p = x,
                valid: &[f32::MIN_POSITIVE, BELOW_ONE, 1.0],
                invalid: &[
                    0.0,
                    -0.0,
                    SMALLEST_SUBNORMAL,
                    LARGEST_SUBNORMAL,
                    ABOVE_ONE,
                    f32::MAX,
                ],
            },
            FloatField {
                name: "min_p",
                set: |s, x| s.min_p = x,
                valid: &[0.0, -0.0, f32::MIN_POSITIVE, BELOW_ONE, 1.0],
                invalid: &[SMALLEST_SUBNORMAL, LARGEST_SUBNORMAL, ABOVE_ONE, f32::MAX],
            },
            FloatField {
                name: "presence",
                set: |s, x| s.penalties.presence = x,
                valid: NONNEGATIVE_FINITE,
                invalid: &[],
            },
            FloatField {
                name: "frequency",
                set: |s, x| s.penalties.frequency = x,
                valid: NONNEGATIVE_FINITE,
                invalid: &[],
            },
            FloatField {
                name: "repeat",
                set: |s, x| s.penalties.repeat = x,
                valid: &[1.0, ABOVE_ONE, f32::MAX],
                invalid: &[
                    0.0,
                    -0.0,
                    SMALLEST_SUBNORMAL,
                    LARGEST_SUBNORMAL,
                    f32::MIN_POSITIVE,
                    BELOW_ONE,
                ],
            },
        ] {
            for &value in valid {
                let mut settings = SamplingOptions::default();
                set(&mut settings, value);
                assert_eq!(
                    SamplingPlan::new(Sampler::Sample(settings))
                        .unwrap_or_else(|error| panic!("expected valid {name}={value:?}: {error}"))
                        .settings,
                    settings
                );
            }
            for value in invalid.iter().copied().chain([
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -SMALLEST_SUBNORMAL,
                -f32::MIN_POSITIVE,
                -1.0,
                -f32::MAX,
            ]) {
                let mut settings = SamplingOptions::default();
                set(&mut settings, value);
                assert_invalid_sampling_field(settings, name);
            }
        }
    }

    #[test]
    fn vulkan_uuid_preserves_byte_order_and_has_a_canonical_display() {
        let id: VulkanDeviceId = "00112233445566778899AABBCCDDEEFF".parse().unwrap();
        assert_eq!(
            id.as_bytes(),
            &[
                0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
                0xee, 0xff
            ],
        );
        assert_eq!(id.to_string(), "00112233445566778899aabbccddeeff");
        assert_eq!(format!("{id:·>34}"), "··00112233445566778899aabbccddeeff");
        assert_eq!(format!("{id:.8}"), "00112233");
    }

    #[test]
    fn vulkan_uuid_parse_distinguishes_length_and_invalid_digit() {
        for (input, expected) in [
            ("", ParseVulkanDeviceIdError::Length { actual: 0 }),
            (
                "00112233-4455-6677-8899-aabbccddeeff",
                ParseVulkanDeviceIdError::Length { actual: 36 },
            ),
            (
                "+0000000000000000000000000000000",
                ParseVulkanDeviceIdError::Digit { offset: 0 },
            ),
            (
                "-0000000000000000000000000000000",
                ParseVulkanDeviceIdError::Digit { offset: 0 },
            ),
            (
                "00112233445566778899aabbccddeefg",
                ParseVulkanDeviceIdError::Digit { offset: 31 },
            ),
            (
                "00112233445566778899aabbccddeeé",
                ParseVulkanDeviceIdError::Digit { offset: 30 },
            ),
        ] {
            assert_eq!(input.parse::<VulkanDeviceId>(), Err(expected));
        }
    }

    #[test]
    fn eos_precedes_capacity_and_empty_output() {
        let mut session = Logical::new(2).unwrap();
        assert!(matches!(
            session.generation_limit(0),
            Err(Error::EmptySession)
        ));
        session.appended(1);
        assert_eq!(session.generation_limit(0).unwrap(), 0);
        assert_eq!(session.emitted(&[]).stop, Stop::OutputFull);
        assert_eq!(session.generation_limit(8).unwrap(), 1);
        assert_eq!(
            session.emitted(&[248_046]),
            Generation {
                written: 1,
                stop: Stop::EndOfSequence
            }
        );
        assert_eq!(session.generation_limit(8).unwrap(), 0);
        session.appended(0);
        assert_eq!(session.emitted(&[]).stop, Stop::EndOfSequence);
        session.clear(|| Ok(())).unwrap();
        session.appended(2);
        assert_eq!(session.emitted(&[]).stop, Stop::ContextFull);
    }

    #[test]
    fn clear_skips_empty_sessions_but_preserves_a_failed_reset() {
        let mut session = Logical::new(3).unwrap();
        session
            .clear(|| panic!("fresh session should not reset"))
            .unwrap();
        session.appended(1);
        session.emitted(&[248_046]);
        let mut reset = false;
        session
            .clear(|| {
                reset = true;
                Ok(())
            })
            .unwrap();
        assert!(reset);
        assert_eq!(session.len, 0);
        assert!(!session.eos);
        session
            .clear(|| panic!("cleared session should not reset"))
            .unwrap();

        session.appended(1);
        session.emitted(&[248_046]);
        assert!(matches!(
            session.clear(|| Err(Error::BackendFailure("reset failed".into()))),
            Err(Error::BackendFailure(message)) if message == "reset failed"
        ));
        assert_eq!(session.len, 2);
        assert!(session.eos);
        assert!(matches!(
            session.clear(|| panic!("poisoned session should not retry a reset")),
            Err(Error::PoisonedSession)
        ));
    }

    #[test]
    fn valid_append_resumes_but_rejected_append_does_not() {
        let mut session = Logical::new(3).unwrap();
        session.appended(1);
        session.emitted(&[248_044]);
        assert!(matches!(
            session.check_append(&[VOCAB_SIZE as u32]),
            Err(Error::InvalidToken(id)) if id == VOCAB_SIZE as u32
        ));
        assert!(matches!(
            session.check_append(&[VOCAB_SIZE as u32, 1]),
            Err(Error::ContextFull {
                len: 2,
                requested: 2,
                capacity: 3
            })
        ));
        assert_eq!(session.len, 2);
        assert!(session.eos);
        session.check_logits(VOCAB_SIZE).unwrap();
        session.check_append(&[1]).unwrap();
        session.appended(1);
        assert_eq!(session.emitted(&[]).stop, Stop::ContextFull);
        let _ = session.complete::<()>(Err(Error::BackendFailure("injected failure".into())));
        assert!(matches!(
            session.check_append(&[]),
            Err(Error::PoisonedSession)
        ));
    }

    #[test]
    fn append_reports_the_first_invalid_id_across_vector_groups_and_tail() {
        let mut storage = [VOCAB_SIZE as u32 - 1; 40];
        let ids = &mut storage[1..];
        let session = Logical::new(ids.len() + 1).unwrap();
        session.check_append(ids).unwrap();
        let last = ids.len() - 1;
        ids[last] = u32::MAX;
        for i in 0..last {
            ids[i] = VOCAB_SIZE as u32;
            assert!(matches!(
                session.check_append(ids),
                Err(Error::InvalidToken(id)) if id == VOCAB_SIZE as u32
            ));
            ids[i] = VOCAB_SIZE as u32 - 1;
        }
        assert!(matches!(
            session.check_append(ids),
            Err(Error::InvalidToken(u32::MAX))
        ));
    }

    #[cfg(feature = "lab")]
    #[test]
    fn cropped_readouts_allow_smaller_buffers_without_bypassing_session_guards() {
        let mut session = Logical::new(2).unwrap();
        assert!(matches!(
            session.check_logit_prefix(0),
            Err(Error::EmptySession)
        ));
        session.appended(1);
        session.check_logit_prefix(0).unwrap();
        session.check_logit_prefix(64).unwrap();
        session.check_logit_prefix(VOCAB_SIZE).unwrap();
        assert!(matches!(
            session.check_logit_prefix(VOCAB_SIZE + 1),
            Err(Error::InvalidOutput { .. })
        ));
        assert!(matches!(
            session.check_logits(64),
            Err(Error::InvalidOutput { .. })
        ));
        let error = session.complete::<()>(Err(Error::NonFiniteLogits));
        assert!(matches!(error, Err(Error::NonFiniteLogits)));
        assert!(matches!(
            session.check_logit_prefix(0),
            Err(Error::PoisonedSession)
        ));
    }
}
