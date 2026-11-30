use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use rayon::{ThreadPool, ThreadPoolBuilder, join};

use super::exact::{ExactProducts, projection_result};
#[cfg(all(feature = "lab", target_arch = "x86_64"))]
use super::quant::int8::{BatchDot, PreparedBatch};
#[cfg(target_arch = "x86_64")]
use super::quant::int8::{IntegerDot, Quantized};
use super::quant::{Dot, exact_row};
use super::topology::CpuWorkers;
use crate::Error;
use crate::artifact::{Kind, Tensor, Weights};
use crate::model::{
    EPS, G_DIM, HEAD, LINEAR, ROTARY_PAIRS, Rope, has_sigmoid_tail, has_silu_product_edge, sigmoid,
    sigmoid_product, silu_product, silu_regular, softplus,
};
use crate::sampling::{Candidate, History, Ranked};

#[cfg(feature = "lab")]
#[path = "bench.rs"]
mod bench;

pub(super) const BATCH: usize = 32;
pub(super) const Q_PER_KV: usize = 4;
const BLOCK: usize = 256;
const ROW_TILE: usize = 4;
const ROW_GRAIN: usize = 128;

#[cfg(target_arch = "x86_64")]
pub(super) const QUALIFIED_INT8_CONTEXT: usize = 8192 + 128 + 1;

#[repr(align(64))]
#[derive(Clone, Copy)]
pub(super) struct StateRow(pub(super) [f32; G_DIM]);

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Default)]
pub(super) struct IntegerPlan {
    pub(super) append: Option<IntegerDot>,
    pub(super) decode: Option<IntegerDot>,
}

pub(crate) struct Cpu {
    pub(super) weights: Arc<Weights>,
    pub(super) rope: Arc<Rope>,
    pub(super) pool: ThreadPool,
    dot: Dot,
    math: Math,
    #[cfg(target_arch = "x86_64")]
    pub(super) sampled_integer: IntegerPlan,
}

impl Cpu {
    pub(crate) fn new(
        weights: Arc<Weights>,
        rope: Arc<Rope>,
        CpuWorkers {
            threads,
            logical_cpus: _logical_cpus,
        }: CpuWorkers,
    ) -> Result<Self, Error> {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads.get())
            .thread_name(|i| format!("botpsy-cpu-{i}"))
            .build()
            .map_err(Error::CpuWorkerPool)?;
        Ok(Self {
            weights,
            rope,
            pool,
            dot: Dot::detected(),
            math: Math::detected(),
            #[cfg(target_arch = "x86_64")]
            sampled_integer: qualified_sampled_integer(threads.get(), _logical_cpus.get())
                .unwrap_or_default(),
        })
    }

    pub(crate) fn threads(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.pool.current_num_threads())
            .expect("Rayon pools always have at least one worker")
    }

    pub(super) fn fast(&self) -> Execution<'_> {
        Execution {
            cpu: self,
            dot: &self.dot,
            math: self.math,
            #[cfg(target_arch = "x86_64")]
            integer: None,
        }
    }

    #[cfg(feature = "lab")]
    pub(super) fn reference<'a>(&'a self, dot: &'a Dot) -> Execution<'a> {
        Execution {
            cpu: self,
            dot,
            math: Math::Reference,
            #[cfg(target_arch = "x86_64")]
            integer: None,
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn qualified_sampled_integer(workers: usize, logical_cpus: usize) -> Option<IntegerPlan> {
    use std::arch::x86_64::__cpuid;

    // The 13-bucket paired gate passed on the i7-1370P with eight workers
    // and the full 20-thread affinity mask. Do not infer from ISA alone.
    if workers != 8 || logical_cpus != 20 || __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return None;
    }
    let mut brand = [0_u8; 48];
    for (i, bytes) in brand.chunks_exact_mut(16).enumerate() {
        let c = __cpuid(0x8000_0002 + i as u32);
        for (dst, word) in bytes.chunks_exact_mut(4).zip([c.eax, c.ebx, c.ecx, c.edx]) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }
    let brand = std::str::from_utf8(&brand).ok()?.trim_matches([' ', '\0']);
    if brand != "13th Gen Intel(R) Core(TM) i7-1370P" {
        return None;
    }
    let append = IntegerDot::avx2()?;
    // The measured decode-only variant leaves singleton append and cropped readouts on AVX2.
    Some(IntegerPlan {
        append: Some(append),
        decode: Some(IntegerDot::vnni().unwrap_or(append)),
    })
}

#[derive(Clone, Copy)]
pub(super) struct Execution<'a> {
    pub(super) cpu: &'a Cpu,
    dot: &'a Dot,
    pub(super) math: Math,
    #[cfg(target_arch = "x86_64")]
    integer: Option<IntegerDot>,
}

#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    values: &'a [f32],
    #[cfg(target_arch = "x86_64")]
    quantized: Option<&'a Quantized>,
    #[cfg(all(feature = "lab", target_arch = "x86_64"))]
    batch: Option<PreparedBatch<'a>>,
}

impl Input<'_> {
    pub(super) fn suffix(self, first: usize, k: usize) -> Self {
        Self {
            values: &self.values[first * k..],
            #[cfg(target_arch = "x86_64")]
            quantized: None,
            #[cfg(all(feature = "lab", target_arch = "x86_64"))]
            batch: self.batch.map(|batch| batch.suffix(first)),
        }
    }
}

#[derive(Default)]
pub(super) struct BatchPack {
    #[cfg(all(feature = "lab", target_arch = "x86_64"))]
    integer: Option<BatchDot>,
}

impl BatchPack {
    #[cfg(all(feature = "lab", target_arch = "x86_64"))]
    pub(super) fn enable(&mut self, capacity: usize) -> Result<(), Error> {
        if self.integer.is_none() {
            self.integer = Some(BatchDot::new(capacity)?);
        }
        Ok(())
    }

    pub(super) fn prepare<'a>(&'a mut self, x: &'a [f32], k: usize) -> Input<'a> {
        debug_assert_eq!(x.len() % k, 0);
        Input {
            values: x,
            #[cfg(target_arch = "x86_64")]
            quantized: None,
            #[cfg(all(feature = "lab", target_arch = "x86_64"))]
            batch: self
                .integer
                .as_mut()
                .filter(|_| x.len() > k)
                .map(|integer| integer.prepare(x, k)),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Math {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(any(test, feature = "lab"))]
    Reference,
}

impl Math {
    pub(super) fn detected() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return Self::Avx2;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self::Neon;
        }
        Self::Scalar
    }

    #[inline]
    pub(super) fn dot(self, x: &[f32], y: &[f32]) -> f32 {
        assert_eq!(x.len(), y.len());
        match self {
            Self::Scalar => scalar_dot(x, y),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe { avx2::dot::<false>(x, y) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { neon::dot(x, y) },
            #[cfg(any(test, feature = "lab"))]
            Self::Reference => super::reference::dot64(x, y) as f32,
        }
    }

    #[inline]
    fn sum_squares(self, x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if matches!(self, Self::Avx2) {
            // SAFETY: AVX2 math also requires FMA.
            return unsafe { avx2::dot::<true>(x, x) };
        }
        self.dot(x, x)
    }

    #[inline]
    fn accumulate(
        self,
        acc: &mut [f32; HEAD],
        values: &[f32; HEAD],
        old: f32,
        new: f32,
        value_scale: f32,
    ) {
        if (old.to_bits() | new.to_bits()) >> 31 != 0 {
            return accumulate_attention_tail(acc, values, old, new, value_scale);
        }
        let new = new * value_scale;
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe { avx2::accumulate(acc, values, old, new) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { neon::accumulate(acc, values, old, new) },
            _ => {
                if old == 1.0 {
                    for (a, &v) in acc.iter_mut().zip(values) {
                        *a += new * v;
                    }
                } else {
                    for (a, &v) in acc.iter_mut().zip(values) {
                        *a = *a * old + new * v;
                    }
                }
            }
        }
    }

    pub(super) fn gdn_rows<const COLD: bool>(
        self,
        rows: &mut [StateRow],
        [q, k]: [&[f32; G_DIM]; 2],
        values: &[f32],
        decay: f32,
        beta: f32,
        out: &mut [f32],
    ) {
        let decay = if decay < 0.0 {
            if !COLD {
                apply_recurrent_decay_tail(rows, decay);
            }
            1.0
        } else {
            decay
        };
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe { avx2::gdn_rows::<COLD>(rows, q, k, values, decay, beta, out) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => {
                for ((row, &v), dst) in rows.iter_mut().zip(values).zip(out) {
                    *dst = unsafe { neon::gdn_row::<COLD>(&mut row.0, q, k, v, decay, beta) };
                }
            }
            #[cfg(any(test, feature = "lab"))]
            Self::Reference => {
                for ((row, &v), dst) in rows.iter_mut().zip(values).zip(out) {
                    *dst = super::reference::gdn_row::<COLD>(&mut row.0, q, k, v, decay, beta);
                }
            }
            Self::Scalar => {
                for ((row, &v), dst) in rows.iter_mut().zip(values).zip(out) {
                    let row = &mut row.0;
                    let decayed = if COLD {
                        [0.0 * decay; G_DIM]
                    } else {
                        row.map(|x| x * decay)
                    };
                    let Some(delta) = gdn_innovation(v, scalar_dot(&decayed, k), beta) else {
                        *dst = gdn_row_wide::<COLD>(row, q, k, v, decay, beta);
                        continue;
                    };
                    if COLD {
                        // Separate loops benchmark faster from a zero state.
                        for ((s, d), &key) in row.iter_mut().zip(decayed).zip(k) {
                            *s = d + delta * key;
                        }
                        *dst = finish_gdn_readout(scalar_dot(row, q), row, q);
                        continue;
                    }
                    const { assert!(G_DIM.is_multiple_of(4)) };
                    let mut sums = [0.0; 4];
                    for start in (0..G_DIM).step_by(4) {
                        for (lane, sum) in sums.iter_mut().enumerate() {
                            let i = start + lane;
                            let state = decayed[i] + delta * k[i];
                            row[i] = state;
                            *sum += state * q[i];
                        }
                    }
                    *dst = finish_gdn_readout(sums.into_iter().sum(), row, q);
                }
            }
        }
    }

    fn rms_scale_and_cutoff(self, input: &[f32]) -> (f32, u32) {
        #[cfg(target_arch = "x86_64")]
        if matches!(self, Self::Avx2) {
            // SAFETY: AVX2 math also requires FMA.
            return unsafe { avx2::rms_scale_and_cutoff(input) };
        }
        let scale = match self {
            #[cfg(any(test, feature = "lab"))]
            Self::Reference => norm_scale64(input, input.len() as f64),
            _ => rms_scale_from_sum(input, self.sum_squares(input)),
        };
        let cutoff = tiny_norm_cutoff(scale);
        let wide = cutoff != 0 && has_tiny_norm_input(input, cutoff);
        (scale, if wide { cutoff } else { 0 })
    }

    pub(super) fn l2_scale(self, x: &[f32]) -> f32 {
        #[cfg(any(test, feature = "lab"))]
        if matches!(self, Self::Reference) {
            return norm_scale64(x, 1.0);
        }
        let sum = self.sum_squares(x);
        if sum == f32::INFINITY {
            return norm_scale64(x, 1.0);
        }
        (sum + EPS).sqrt().recip()
    }

    fn apply_rms(self, weight: &F32<'_>, input: &[f32], out: &mut [f32]) {
        let (scale, cutoff) = self.rms_scale_and_cutoff(input);
        if cutoff != 0 {
            apply_rms_gain::<true>(input, weight, scale, cutoff, out);
        } else {
            apply_rms_gain::<false>(input, weight, scale, 0, out);
        }
    }

    pub(super) fn norm_rotate(
        self,
        weight: &F32<'_>,
        head: &mut [f32; HEAD],
        phase: &[[f32; 2]; ROTARY_PAIRS],
    ) {
        #[cfg(target_arch = "x86_64")]
        if matches!(self, Self::Avx2) {
            // SAFETY: AVX2 math also requires FMA.
            return unsafe { avx2::norm_rotate(weight, head, phase) };
        }
        let (scale, cutoff) = self.rms_scale_and_cutoff(head);
        if cutoff != 0 {
            self.norm_rotate_scaled::<true>(weight, head, phase, scale, cutoff);
        } else {
            self.norm_rotate_scaled::<false>(weight, head, phase, scale, 0);
        }
    }

    #[inline]
    fn norm_rotate_scaled<const WIDE: bool>(
        self,
        weight: &F32<'_>,
        head: &mut [f32; HEAD],
        phase: &[[f32; 2]; ROTARY_PAIRS],
        scale: f32,
        cutoff: u32,
    ) {
        let (rotary, plain) = head.split_at_mut(2 * ROTARY_PAIRS);
        let (real, imag) = rotary.split_at_mut(ROTARY_PAIRS);
        const PAIR_BYTES: usize = ROTARY_PAIRS * size_of::<f32>();
        let (rotary, plain_gain) = weight.0.split_at(2 * PAIR_BYTES);
        let (real_gain, imag_gain) = rotary.split_at(PAIR_BYTES);
        // Normalize each activation before multiplying by the learned gain.
        // Combining gain and reciprocal first can overflow or underflow.
        for ((((r, i), wr), wi), &[cos, sin]) in real
            .iter_mut()
            .zip(imag)
            .zip(F32(real_gain).values())
            .zip(F32(imag_gain).values())
            .zip(phase)
        {
            let a = rms_gain::<WIDE>(*r, scale, wr, cutoff);
            let b = rms_gain::<WIDE>(*i, scale, wi, cutoff);
            if !(a.is_finite() & b.is_finite()) {
                [*r, *i] = rotate_gain_wide([*r, *i], [wr, wi], scale, [cos, sin]);
                continue;
            }
            #[cfg(any(test, feature = "lab"))]
            if matches!(self, Self::Reference) {
                *r = (f64::from(a) * f64::from(cos) - f64::from(b) * f64::from(sin)) as f32;
                *i = (f64::from(a) * f64::from(sin) + f64::from(b) * f64::from(cos)) as f32;
                continue;
            }
            *r = a * cos - b * sin;
            *i = a * sin + b * cos;
        }
        for (x, w) in plain.iter_mut().zip(F32(plain_gain).values()) {
            *x = rms_gain::<WIDE>(*x, scale, w, cutoff);
        }
    }

    // The recurrent scratch has one word per rate. Negative values encode
    // the biased square root instead of a prematurely rounded multiplier.
    pub(super) fn decay(self, a: f32, alpha: f32, bias: f32) -> f32 {
        #[cfg(any(test, feature = "lab"))]
        if matches!(self, Self::Reference) {
            let x = f64::from(alpha) + f64::from(bias);
            let log_decay = f64::from(a) * (x.max(0.0) + (-x.abs()).exp().ln_1p());
            return if log_decay < f64::from(GDN_RATE_TAIL) {
                encode_gdn_rate_tail(log_decay, -193.0)
            } else {
                log_decay.exp() as f32
            };
        }
        let x = alpha + bias;
        let log_decay = if x == f32::INFINITY && alpha.is_finite() && bias.is_finite() {
            // Softplus is linear here. Multiply before narrowing the overflowing sum.
            (f64::from(a) * (f64::from(alpha) + f64::from(bias))) as f32
        } else if x < -80.0 && a.abs() >= 1.0 {
            // Softplus is exp(x) to F32 precision here, but that exponential
            // can underflow before the coefficient brings it back into range.
            (f64::from(a) * f64::from(x).exp()) as f32
        } else {
            a * softplus(x)
        };
        if log_decay < GDN_RATE_TAIL {
            encode_gdn_rate_tail(f64::from(log_decay), -193.0)
        } else {
            log_decay.exp()
        }
    }
}

const GDN_RATE_TAIL: f32 = -87.0;
const GDN_RATE_ROOT_SCALE: f64 = 65_536.0; // 2^16, shared with gdn_rates.glsl.

#[inline]
pub(super) fn gdn_beta(logit: f32) -> f32 {
    if logit < GDN_RATE_TAIL {
        // The sigmoid denominator rounds to one. With |key| <= 1, a
        // 128-component prediction plus the value is bounded by 129 * MAX.
        // At -198 even that residual's innovation rounds to zero.
        encode_gdn_rate_tail(f64::from(logit), -198.0)
    } else {
        sigmoid(logit)
    }
}

#[cold]
fn encode_gdn_rate_tail(log_rate: f64, cutoff: f64) -> f32 {
    if log_rate > cutoff {
        -(((log_rate * 0.5).exp() * GDN_RATE_ROOT_SCALE) as f32)
    } else {
        0.0
    }
}

#[inline]
fn gdn_rate_tail_scale(root: f32) -> f64 {
    let root = f64::from(root);
    (root * root) / (GDN_RATE_ROOT_SCALE * GDN_RATE_ROOT_SCALE)
}

#[inline]
pub(super) fn gdn_beta_scale(beta: f32) -> f64 {
    if beta < 0.0 {
        gdn_rate_tail_scale(beta)
    } else {
        f64::from(beta)
    }
}

#[cold]
fn apply_recurrent_decay_tail(rows: &mut [StateRow], root: f32) {
    let scale = gdn_rate_tail_scale(root);
    // The slab fits in L1. Widen only this rare pass and then let the
    // existing recurrence consume the decayed state at unit scale.
    for row in rows {
        for value in &mut row.0 {
            *value = (f64::from(*value) * scale) as f32;
        }
    }
}

#[inline]
pub(super) fn ordinary_gdn_innovation(delta: f32) -> bool {
    // MIN_POSITIVE itself is also ambiguous: it can be the rounded
    // result of a subnormal product. One range check excludes both tails.
    const FIRST: u32 = f32::MIN_POSITIVE.to_bits() + 1;
    const LAST: u32 = f32::MAX.to_bits();
    delta.abs().to_bits().wrapping_sub(FIRST) <= LAST - FIRST
}

#[inline(always)]
fn gdn_innovation(value: f32, prediction: f32, beta: f32) -> Option<f32> {
    let residual = value - prediction;
    let delta = beta * residual;
    if beta >= 0.0
        && (ordinary_gdn_innovation(delta) || delta == 0.0 && (residual == 0.0 || beta == 0.0))
    {
        Some(delta)
    } else {
        gdn_innovation_wide(value, prediction, beta)
    }
}

#[cold]
fn gdn_innovation_wide(value: f32, prediction: f32, beta: f32) -> Option<f32> {
    if !prediction.is_finite() {
        return None;
    }
    // Apply the rate before rounding the residual, which may overflow F32.
    let wide = gdn_beta_scale(beta) * (f64::from(value) - f64::from(prediction));
    let delta = wide as f32;
    (ordinary_gdn_innovation(delta) || wide == 0.0).then_some(delta)
}

#[cold]
#[inline(never)]
fn gdn_row_wide<const COLD: bool>(
    row: &mut [f32; G_DIM],
    q: &[f32; G_DIM],
    k: &[f32; G_DIM],
    value: f32,
    decay: f32,
    beta: f32,
) -> f32 {
    const { assert!(G_DIM < 256) };
    // Include the value before rounding: cancellation can happen both
    // within the prediction and between the prediction and the value.
    let mut residual = ExactProducts::default();
    residual.add(value, 1.0);
    for (state, &key) in row.iter_mut().zip(k) {
        *state = (if COLD { 0.0 } else { *state }) * decay;
        residual.add(*state, -key);
    }
    let delta = gdn_beta_scale(beta) * residual.into_f64();
    let rounded = delta as f32;
    if ordinary_gdn_innovation(rounded) || delta == 0.0 {
        // Two F32 operands already give an exact F64 product.
        let delta = f64::from(rounded);
        finish_gdn_wide(row, q, k, |state, key| state + delta * key)
    } else {
        // Keep a tiny innovation until it meets the key and inherited state.
        // For large innovations, fuse to preserve cancellation.
        finish_gdn_wide(row, q, k, |state, key| delta.mul_add(key, state))
    }
}

fn finish_gdn_wide(
    row: &mut [f32; G_DIM],
    q: &[f32; G_DIM],
    k: &[f32; G_DIM],
    update: impl Fn(f64, f64) -> f64,
) -> f32 {
    let mut readout = ExactProducts::default();
    for ((state, &key), &query) in row.iter_mut().zip(k).zip(q) {
        *state = update(f64::from(*state), f64::from(key)) as f32;
        readout.add(*state, query);
    }
    readout.into_f32(0)
}

#[inline]
fn finish_gdn_readout(dot: f32, row: &[f32; G_DIM], q: &[f32; G_DIM]) -> f32 {
    if dot.is_finite() {
        dot
    } else {
        // The state update has already completed. Retry only the query dot.
        exact_gdn_readout(row, q)
    }
}

#[cold]
#[inline(never)]
fn exact_gdn_readout(row: &[f32; G_DIM], q: &[f32; G_DIM]) -> f32 {
    let mut readout = ExactProducts::default();
    for (&state, &query) in row.iter().zip(q) {
        readout.add(state, query);
    }
    readout.into_f32(0)
}

#[cold]
#[inline(never)]
fn rotate_gain_wide(
    [r, i]: [f32; 2],
    [wr, wi]: [f32; 2],
    scale: f32,
    [cos, sin]: [f32; 2],
) -> [f32; 2] {
    // F32 inputs and gains multiply exactly in F64. Apply their common
    // normalization scale after rotation so neither gain product overflows.
    let a = f64::from(r) * f64::from(wr);
    let b = f64::from(i) * f64::from(wi);
    let [cos, sin] = [f64::from(cos), f64::from(sin)];
    let scale = f64::from(scale);
    // Compensate the rounded cross product (Kahan's difference of products).
    // Even F64 products may otherwise tie when the exact terms nearly cancel.
    let difference = |x: f64, y: f64, u: f64, v: f64| {
        let cross = u * v;
        x.mul_add(y, -cross) + (-u).mul_add(v, cross)
    };
    [
        (difference(a, cos, b, sin) * scale) as f32,
        (difference(a, sin, -b, cos) * scale) as f32,
    ]
}

// The sum of squares can overflow F32 even when the reciprocal scale is
// representable. Preserve the regular F32 reduction unless it overflows.
fn norm_scale64(x: &[f32], divisor: f64) -> f32 {
    let sum = x
        .iter()
        .map(|&v| {
            let v = f64::from(v);
            v * v
        })
        .sum::<f64>();
    (sum / divisor + f64::from(EPS)).sqrt().recip() as f32
}

#[inline]
fn rms_scale_from_sum(input: &[f32], sum: f32) -> f32 {
    if sum == f32::INFINITY {
        norm_scale64(input, input.len() as f64)
    } else {
        (sum / input.len() as f32 + EPS).sqrt().recip()
    }
}

#[inline]
fn tiny_norm_cutoff(scale: f32) -> u32 {
    if scale > 0.0 && scale.is_finite() {
        // Include equality at the rounded cutoff, so a possibly subnormal
        // normalized value is never missed.
        (f32::MIN_POSITIVE / scale).to_bits()
    } else {
        0
    }
}

#[inline]
fn tiny_norm_input(x: f32, cutoff: u32) -> bool {
    // Zeros do not need repair. The subtraction moves them above the cutoff.
    (x.to_bits() & i32::MAX as u32).wrapping_sub(1) < cutoff
}

fn has_tiny_norm_input(input: &[f32], cutoff: u32) -> bool {
    let (groups, tail) = input.as_chunks::<16>();
    groups.iter().any(|group| {
        group
            .iter()
            .fold(false, |any, &x| any | tiny_norm_input(x, cutoff))
    }) || tail.iter().any(|&x| tiny_norm_input(x, cutoff))
}

#[inline]
fn rms_gain<const WIDE: bool>(x: f32, scale: f32, gain: f32, cutoff: u32) -> f32 {
    if WIDE && tiny_norm_input(x, cutoff) {
        let magnitude = gain.abs();
        // Zero and unit gains need no extra precision. Other gains can
        // move a rounded subnormal across a rounding boundary in either direction.
        if magnitude != 0.0 && magnitude != 1.0 {
            return (f64::from(x) * f64::from(scale) * f64::from(gain)) as f32;
        }
    }
    x * scale * gain
}

#[inline]
fn apply_rms_gain<const WIDE: bool>(
    input: &[f32],
    weight: &F32<'_>,
    scale: f32,
    cutoff: u32,
    out: &mut [f32],
) {
    for ((dst, &x), gain) in out.iter_mut().zip(input).zip(weight.values()) {
        *dst = rms_gain::<WIDE>(x, scale, gain, cutoff);
    }
}

pub(super) fn scalar_dot(x: &[f32], y: &[f32]) -> f32 {
    let mut sums = [0.0f32; 4];
    let mut xs = x.chunks_exact(4);
    let mut ys = y.chunks_exact(4);
    for (a, b) in xs.by_ref().zip(ys.by_ref()) {
        for i in 0..4 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.into_iter().sum::<f32>()
        + xs.remainder()
            .iter()
            .zip(ys.remainder())
            .map(|(&a, &b)| a * b)
            .sum::<f32>()
}

#[derive(Clone, Copy)]
struct Matrix<'a> {
    bytes: &'a [u8],
    k: usize,
    row_bytes: usize,
    kind: Kind,
}

impl<'a> Matrix<'a> {
    fn new(bytes: &'a [u8], tensor: Tensor) -> Self {
        let row_bytes = tensor.row_bytes();
        let start = tensor.offset();
        Self {
            bytes: &bytes[start..start + row_bytes * tensor.rows()],
            k: tensor.k(),
            row_bytes,
            kind: tensor.kind,
        }
    }

    #[inline]
    fn row(self, i: usize) -> &'a [u8] {
        &self.bytes[i * self.row_bytes..(i + 1) * self.row_bytes]
    }

    #[inline]
    fn rows(self, range: Range<usize>) -> impl ExactSizeIterator<Item = &'a [u8]> {
        self.bytes[range.start * self.row_bytes..range.end * self.row_bytes]
            .chunks_exact(self.row_bytes)
    }
}

pub(super) struct F32<'a>(&'a [u8]);

impl F32<'_> {
    pub(super) fn at(&self, i: usize) -> f32 {
        let b = &self.0[i * 4..][..4];
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    #[inline]
    pub(super) fn group<const N: usize>(&self, i: usize) -> [f32; N] {
        self.0.as_chunks::<4>().0.as_chunks::<N>().0[i].map(f32::from_le_bytes)
    }

    pub(super) fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.0
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

pub(super) fn gdn_gate(math: Math, workers: usize, weights: F32<'_>, y: &mut [f32], z: &[f32]) {
    let apply = |(y, z): (&mut [f32], &[f32])| {
        for (output, gate) in y
            .as_chunks_mut::<G_DIM>()
            .0
            .iter_mut()
            .zip(z.as_chunks::<G_DIM>().0)
        {
            let (scale, cutoff) = math.rms_scale_and_cutoff(output);
            match (has_silu_product_edge(gate), cutoff) {
                (false, 0) => gdn_gate_head::<false, false>(output, gate, &weights, scale, 0),
                (false, _) => gdn_gate_head::<false, true>(output, gate, &weights, scale, cutoff),
                (true, 0) => gdn_gate_head::<true, false>(output, gate, &weights, scale, 0),
                (true, _) => gdn_gate_head::<true, true>(output, gate, &weights, scale, cutoff),
            }
        }
    };
    if workers > 1 && y.len() > LINEAR {
        // Whole heads are independent. Group eight per task to amortize
        // scheduling without changing any head's reduction order.
        const GRAIN: usize = 8 * G_DIM;
        y.par_chunks_mut(GRAIN)
            .zip(z.par_chunks(GRAIN))
            .for_each(apply);
    } else {
        apply((y, z));
    }
}

#[inline]
fn gdn_gate_head<const CHECK_EDGES: bool, const WIDE: bool>(
    output: &mut [f32; G_DIM],
    gate: &[f32; G_DIM],
    weights: &F32<'_>,
    scale: f32,
    cutoff: u32,
) {
    for ((x, &z), w) in output.iter_mut().zip(gate).zip(weights.values()) {
        let factor = rms_gain::<WIDE>(*x, scale, w, cutoff);
        let magnitude = factor.to_bits() & 0x7fff_ffff;
        *x = if magnitude.wrapping_sub(f32::MIN_POSITIVE.to_bits())
            >= f32::INFINITY.to_bits() - f32::MIN_POSITIVE.to_bits()
        {
            gdn_gate_range_edge::<CHECK_EDGES>(*x, w, z, scale, factor)
        } else if CHECK_EDGES {
            silu_product(z, factor)
        } else {
            factor * silu_regular(z)
        };
    }
}

#[cold]
#[inline(never)]
fn gdn_gate_range_edge<const CHECK_EDGES: bool>(
    y: f32,
    weight: f32,
    gate: f32,
    scale: f32,
    factor: f32,
) -> f32 {
    if y != 0.0
        && weight != 0.0
        && y.is_finite()
        && weight.is_finite()
        && gate.is_finite()
        && scale.is_finite()
    {
        let z = f64::from(gate);
        // The gate can restore a finite result even when the learned
        // RMS product alone cannot be represented in F32.
        ((f64::from(y) * f64::from(scale) * f64::from(weight)) * (z / (1.0 + (-z).exp()))) as f32
    } else if CHECK_EDGES {
        silu_product(gate, factor)
    } else {
        factor * silu_regular(gate)
    }
}

#[inline]
fn gated_dot(gate: f32, up: f32, exact: impl FnMut(usize) -> ExactProducts) -> f32 {
    const FIRST_ORDINARY: u32 = f32::MIN_POSITIVE.to_bits() + 1;
    let ordinary = |dot: f32| {
        let magnitude = dot.to_bits() & 0x7fff_ffff;
        magnitude.wrapping_sub(FIRST_ORDINARY) < f32::INFINITY.to_bits() - FIRST_ORDINARY
    };
    if ordinary(gate) & ordinary(up) {
        silu_product(gate, up)
    } else {
        recover_gated_dot([gate, up], exact)
    }
}

#[cold]
#[inline(never)]
fn recover_gated_dot(dots: [f32; 2], mut exact: impl FnMut(usize) -> ExactProducts) -> f32 {
    let [(gate32, mut gate), (up32, mut up)] = std::array::from_fn(|i| {
        if dots[i].is_finite() {
            (dots[i], f64::from(dots[i]))
        } else {
            exact(i).projection_operand()
        }
    });
    if gate32.is_nan() || up32.is_nan() {
        return f32::NAN;
    }
    // A subnormal dot (including one rounded up to MIN_POSITIVE) can
    // lose precision even when the peer attenuates it. If both dots are
    // tiny, the product is too small to represent regardless.
    let tiny_gate = gate32.abs() <= f32::MIN_POSITIVE;
    let tiny_up = up32.abs() <= f32::MIN_POSITIVE;
    if tiny_gate == tiny_up && gate32.is_finite() && up32.is_finite() {
        return silu_product(gate32, up32);
    }
    if tiny_gate && dots[0].is_finite() {
        gate = exact(0).into_f64();
    }
    if tiny_up && dots[1].is_finite() {
        up = exact(1).into_f64();
    }
    let product = gate * up;
    if gate.abs() <= f64::from(f32::MIN_POSITIVE) {
        // The sigmoid rounds to one half throughout this range.
        return (0.5 * product) as f32;
    }
    // Two projection sums cannot overflow their product in F64. Keep
    // the exponential nonpositive and round only the gated result to F32.
    let exp = (-gate.abs()).exp();
    let numerator = if gate < 0.0 { exp } else { 1.0 };
    ((product * numerator) / (1.0 + exp)) as f32
}

#[derive(Clone, Copy)]
pub(super) enum Write {
    Value,
    Residual,
    Gated(Tensor),
}

pub(super) struct Projection<'a> {
    pub(super) weight: Tensor,
    pub(super) out: &'a mut [f32],
    pub(super) write: Write,
}

impl<'a> Projection<'a> {
    pub(super) fn new(weight: Tensor, out: &'a mut [f32]) -> Self {
        Self {
            weight,
            out,
            write: Write::Value,
        }
    }
}

// Token-major columns retain dense activations for the next projection. Split
// all columns on the same row boundary to lend nonoverlapping work to Rayon.
pub(super) struct Columns<'a> {
    values: [Option<&'a mut [f32]>; BATCH],
    batches: usize,
    rows: usize,
}

impl<'a> Columns<'a> {
    pub(super) fn new(out: &'a mut [f32], batches: usize) -> Self {
        debug_assert!(batches > 0 && batches <= BATCH);
        debug_assert_eq!(out.len() % batches, 0);
        let rows = out.len() / batches;
        let mut columns = out.chunks_exact_mut(rows);
        Self {
            values: std::array::from_fn(|_| columns.next()),
            batches,
            rows,
        }
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn split(mut self, at: usize) -> (Self, Self) {
        let mut right = [const { None }; BATCH];
        for (a, b) in self.values.iter_mut().zip(&mut right).take(self.batches) {
            let (low, high) = a.take().unwrap().split_at_mut(at);
            *a = Some(low);
            *b = Some(high);
        }
        let (batches, rows) = (self.batches, self.rows);
        self.rows = at;
        (
            self,
            Self {
                values: right,
                batches,
                rows: rows - at,
            },
        )
    }

    #[inline]
    pub(super) fn at(&mut self, column: usize) -> &mut [f32] {
        self.values[column].as_deref_mut().unwrap()
    }

    pub(super) fn columns_mut(&mut self) -> impl Iterator<Item = &mut [f32]> {
        self.values[..self.batches]
            .iter_mut()
            .map(|column| column.as_deref_mut().unwrap())
    }
}

impl<'a> Execution<'a> {
    pub(super) fn f32(self, tensor: Tensor) -> F32<'a> {
        debug_assert_eq!(tensor.kind, Kind::F32);
        F32(&self.cpu.weights.bytes[tensor.byte_range()])
    }

    pub(super) fn embed(self, id: u32, out: &mut [f32]) {
        self.dot.embedding(
            &self.cpu.weights.bytes,
            self.cpu.weights.plan.embedding,
            id as usize,
            out,
        );
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn with_integer(mut self, integer: Option<IntegerDot>) -> Self {
        self.integer = integer;
        self
    }

    pub(super) fn norm(self, weight: Tensor, input: &[f32], out: &mut [f32]) {
        self.math.apply_rms(&self.f32(weight), input, out);
    }

    pub(super) fn project<const N: usize>(self, x: &[f32], mut jobs: [Projection<'_>; N]) {
        #[cfg(target_arch = "x86_64")]
        let mut packed = Quantized::EMPTY;
        #[cfg(target_arch = "x86_64")]
        let quantized = self
            .integer
            .filter(|_| jobs.first().is_some_and(|job| job.weight.k() == x.len()))
            .map(|dot| dot.pack_into(x, &mut packed));
        self.projections(
            Input {
                values: x,
                #[cfg(target_arch = "x86_64")]
                quantized,
                #[cfg(all(feature = "lab", target_arch = "x86_64"))]
                batch: None,
            },
            &mut jobs,
        );
    }

    pub(super) fn project_batch<const N: usize>(self, x: Input<'_>, jobs: [Projection<'_>; N]) {
        #[cfg(all(feature = "lab", target_arch = "x86_64"))]
        if let Some(batch) = x.batch {
            let quantized = self.integer.and_then(|_| batch.single());
            let mut jobs = jobs;
            self.projections(Input { quantized, ..x }, &mut jobs);
            return;
        }
        self.project(x.values, jobs);
    }

    fn projections(self, x: Input<'_>, jobs: &mut [Projection<'_>]) {
        let workers = self.cpu.pool.current_num_threads();
        if workers == 1 || jobs.len() == 1 || jobs.iter().all(|job| job.weight.rows() < ROW_GRAIN) {
            for job in jobs {
                let a = Matrix::new(&self.cpu.weights.bytes, job.weight);
                let b = match job.write {
                    Write::Gated(t) => Some(Matrix::new(&self.cpu.weights.bytes, t)),
                    _ => None,
                };
                let batches = x.values.len() / a.k;
                let rows = job.out.len() / batches;
                let grain = if workers == 1 {
                    rows
                } else {
                    rows.div_ceil(workers * 4).max(ROW_GRAIN)
                };
                let add = matches!(job.write, Write::Residual);
                if batches == 1 {
                    self.project_vector(0, a, b, x, job.out, add, grain);
                } else {
                    self.project_rows(0, a, b, x, Columns::new(job.out, batches), add, grain);
                }
            }
        } else {
            let (left, right) = jobs.split_at_mut(jobs.len() / 2);
            join(|| self.projections(x, left), || self.projections(x, right));
        }
    }

    fn project_vector(
        self,
        start: usize,
        a: Matrix<'_>,
        b: Option<Matrix<'_>>,
        x: Input<'_>,
        out: &mut [f32],
        add: bool,
        grain: usize,
    ) {
        if out.len() > grain {
            let middle = out.len() / 2;
            let (left, right) = out.split_at_mut(middle);
            join(
                || self.project_vector(start, a, b, x, left, add, grain),
                || self.project_vector(start + middle, a, b, x, right, add, grain),
            );
            return;
        }
        let range = start..start + out.len();
        let weights = a.rows(range.clone());
        if let Some(b) = b {
            debug_assert!(!add);
            for ((y, gate), up) in out.iter_mut().zip(weights).zip(b.rows(range)) {
                *y = gated_dot(
                    self.row::<false>(a.kind, gate, x, None),
                    self.row::<false>(b.kind, up, x, None),
                    |i| {
                        let (kind, weights) = [(a.kind, gate), (b.kind, up)][i];
                        self.exact_vector_row(kind, weights, x)
                    },
                );
            }
        } else if add {
            for (y, row) in out.iter_mut().zip(weights) {
                *y = self.row::<true>(a.kind, row, x, Some(*y));
            }
        } else {
            for (y, row) in out.iter_mut().zip(weights) {
                *y = self.row::<true>(a.kind, row, x, None);
            }
        }
    }

    fn project_rows(
        self,
        start: usize,
        a: Matrix<'_>,
        b: Option<Matrix<'_>>,
        x: Input<'_>,
        mut out: Columns<'_>,
        add: bool,
        grain: usize,
    ) {
        let rows = out.rows();
        if rows > grain {
            let middle = rows / 2;
            let (left, right) = out.split(middle);
            join(
                || self.project_rows(start, a, b, x, left, add, grain),
                || self.project_rows(start + middle, a, b, x, right, add, grain),
            );
        } else {
            for base in (0..rows).step_by(ROW_TILE) {
                let n = (rows - base).min(ROW_TILE);
                let mut first = [[0.0; BATCH]; ROW_TILE];
                self.tile(
                    a,
                    start + base,
                    x,
                    out.batches,
                    &mut first[..n],
                    !add && b.is_none(),
                );
                if let Some(b) = b {
                    let mut second = [[0.0; BATCH]; ROW_TILE];
                    self.tile(b, start + base, x, out.batches, &mut second[..n], false);
                    for (r, (gate, up)) in first[..n].iter_mut().zip(&second[..n]).enumerate() {
                        for (col, (y, &u)) in gate[..out.batches].iter_mut().zip(up).enumerate() {
                            *y = gated_dot(*y, u, |i| {
                                Self::exact_tile_row([a, b][i], start + base + r, x, col)
                            });
                        }
                    }
                }
                if add {
                    for col in 0..out.batches {
                        for (r, (value, row)) in out.at(col)[base..base + n]
                            .iter_mut()
                            .zip(&first[..n])
                            .enumerate()
                        {
                            *value = projection_result(row[col], Some(*value), || {
                                Self::exact_tile_row(a, start + base + r, x, col)
                            });
                        }
                    }
                } else {
                    for col in 0..out.batches {
                        for (value, row) in out.at(col)[base..base + n].iter_mut().zip(&first[..n])
                        {
                            *value = row[col];
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn row<const RECOVER: bool>(
        self,
        kind: Kind,
        packed: &[u8],
        x: Input<'_>,
        residual: Option<f32>,
    ) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if let (Some(dot), Some(prepared)) = (self.integer, x.quantized) {
            return if RECOVER {
                dot.row(kind, packed, prepared, residual)
            } else {
                dot.raw_row(kind, packed, prepared)
            };
        }
        if RECOVER {
            self.dot.row(kind, packed, x.values, residual)
        } else {
            self.dot.raw_row(kind, packed, x.values)
        }
    }

    #[cold]
    fn exact_vector_row(self, kind: Kind, packed: &[u8], x: Input<'_>) -> ExactProducts {
        #[cfg(target_arch = "x86_64")]
        if let (Some(dot), Some(prepared)) = (self.integer, x.quantized) {
            return dot.exact_row(kind, packed, prepared);
        }
        exact_row(kind, packed, x.values)
    }

    #[cold]
    fn exact_tile_row(weights: Matrix<'_>, row: usize, x: Input<'_>, col: usize) -> ExactProducts {
        let packed = weights.row(row);
        #[cfg(all(feature = "lab", target_arch = "x86_64"))]
        if let Some(batch) = x.batch
            && weights.kind != Kind::F32
        {
            return batch.exact_row(weights.kind, packed, col);
        }
        let base = col * weights.k;
        exact_row(weights.kind, packed, &x.values[base..base + weights.k])
    }

    fn tile(
        self,
        weights: Matrix<'_>,
        row: usize,
        x: Input<'_>,
        batch: usize,
        accum: &mut [[f32; BATCH]],
        recover: bool,
    ) {
        let stride = weights.kind.block_bytes();
        let packed: [&[u8]; ROW_TILE] = std::array::from_fn(|r| {
            if r < accum.len() {
                weights.row(row + r)
            } else {
                &[]
            }
        });
        #[cfg(all(feature = "lab", target_arch = "x86_64"))]
        if let Some(batch) = x.batch
            && weights.kind != Kind::F32
        {
            batch.tile(weights.kind, packed, accum, recover);
            return;
        }
        let mut unpacked = [[0.0; BLOCK]; ROW_TILE];
        for k in 0..weights.k / BLOCK {
            for (values, block) in unpacked.iter_mut().zip(&packed).take(accum.len()) {
                self.dot
                    .unpack(weights.kind, &block[k * stride..][..stride], values);
            }
            let base = k * BLOCK;
            #[cfg(target_arch = "x86_64")]
            // Pairing didn't improve the shortest appends in paired model runs.
            if batch >= 8
                && matches!(self.math, Math::Avx2)
                && let Ok(full) = <&mut [[f32; BATCH]; ROW_TILE]>::try_from(&mut *accum)
            {
                // Keep the 32-column loop statically sized; short batches
                // reuse the same paired dots without visiting inactive columns.
                // SAFETY: Math::Avx2 is selected only with AVX2 and FMA.
                unsafe {
                    if batch == BATCH {
                        avx2::accumulate_tile::<true>(
                            full, &unpacked, x.values, weights.k, base, batch,
                        );
                    } else {
                        avx2::accumulate_tile::<false>(
                            full, &unpacked, x.values, weights.k, base, batch,
                        );
                    }
                }
                continue;
            }
            for col in 0..batch {
                let input = &x.values[col * weights.k + base..][..BLOCK];
                for (sum, w) in accum.iter_mut().zip(&unpacked) {
                    sum[col] += self.math.dot(input, w);
                }
            }
        }
        // Residual and gated writes recover during their fused arithmetic,
        // where an overflowing dot can still lead to a finite result.
        if !recover {
            return;
        }
        for (sums, row) in accum.iter_mut().zip(packed) {
            let sums = &mut sums[..batch];
            // Check once per output, after the normal tiled reduction.
            if sums
                .iter()
                .fold(false, |bad, value| bad | !value.is_finite())
            {
                for (sum, input) in sums.iter_mut().zip(x.values.chunks_exact(weights.k)) {
                    if !sum.is_finite() {
                        *sum = exact_row(weights.kind, row, input).into_f32(0);
                    }
                }
            }
        }
    }

    pub(super) fn rank<const N: usize>(
        self,
        x: &[f32],
        history: Option<&History>,
        limit: usize,
    ) -> Ranked<N> {
        self.rank_embedding::<N, false>(x, history, limit, &mut [])
    }

    pub(super) fn rank_to<const N: usize>(
        self,
        x: &[f32],
        history: Option<&History>,
        limit: usize,
        out: &mut [f32],
    ) -> Ranked<N> {
        assert_eq!(out.len(), self.cpu.weights.plan.embedding.rows());
        self.rank_embedding::<N, true>(x, history, limit, out)
    }

    fn rank_embedding<const N: usize, const WRITE_RAW: bool>(
        self,
        x: &[f32],
        history: Option<&History>,
        limit: usize,
        out: &mut [f32],
    ) -> Ranked<N> {
        let tensor = self.cpu.weights.plan.embedding;
        let matrix = Matrix::new(&self.cpu.weights.bytes, tensor);
        let workers = self.cpu.pool.current_num_threads();
        let grain = if workers == 1 {
            tensor.rows()
        } else {
            tensor.rows().div_ceil(workers * 4).max(4096)
        };
        #[cfg(target_arch = "x86_64")]
        let mut packed = Quantized::EMPTY;
        #[cfg(target_arch = "x86_64")]
        let quantized = self.integer.map(|dot| dot.pack_into(x, &mut packed));
        self.rank_range::<N, WRITE_RAW>(
            matrix,
            Input {
                values: x,
                #[cfg(target_arch = "x86_64")]
                quantized,
                #[cfg(all(feature = "lab", target_arch = "x86_64"))]
                batch: None,
            },
            history,
            limit,
            0..tensor.rows(),
            grain,
            out,
        )
    }

    fn rank_range<const N: usize, const WRITE_RAW: bool>(
        self,
        matrix: Matrix<'_>,
        x: Input<'_>,
        history: Option<&History>,
        limit: usize,
        rows: Range<usize>,
        grain: usize,
        out: &mut [f32],
    ) -> Ranked<N> {
        if rows.len() > grain {
            let mid = rows.start + rows.len() / 2;
            let (left, right) = out.split_at_mut(if WRITE_RAW { mid - rows.start } else { 0 });
            let (a, b) = join(
                || {
                    self.rank_range::<N, WRITE_RAW>(
                        matrix,
                        x,
                        history,
                        limit,
                        rows.start..mid,
                        grain,
                        left,
                    )
                },
                || {
                    self.rank_range::<N, WRITE_RAW>(
                        matrix,
                        x,
                        history,
                        limit,
                        mid..rows.end,
                        grain,
                        right,
                    )
                },
            );
            a.merge(b, limit)
        } else {
            let mut ranked = Ranked::new();
            let first = rows.start;
            for (i, row) in matrix.rows(rows).enumerate() {
                let score = self.row::<true>(matrix.kind, row, x, None);
                if WRITE_RAW {
                    out[i] = score;
                }
                ranked.insert(
                    Candidate {
                        id: (first + i) as u32,
                        score,
                    },
                    history,
                    limit,
                );
            }
            ranked
        }
    }
}

pub(super) trait CacheElement: Copy + Sync {
    const ATTENTION_SCALE: f32 = 1.0;

    fn read(source: &[Self], dest: &mut [f32; HEAD]);

    #[cfg(target_arch = "x86_64")]
    fn half_slice(_: &[Self]) -> Option<&[half::f16]> {
        None
    }
}

impl CacheElement for half::f16 {
    // Keep tiny terms through the reduction. A full context of
    // maximum finite F16 values still fits below 2^74 after scaling.
    const ATTENTION_SCALE: f32 = (1_u64 << 40) as f32;

    fn read(source: &[Self], dest: &mut [f32; HEAD]) {
        use half::slice::HalfFloatSliceExt;
        source.convert_to_f32_slice(dest);
    }

    #[cfg(target_arch = "x86_64")]
    fn half_slice(source: &[Self]) -> Option<&[half::f16]> {
        Some(source)
    }
}

#[cfg(any(test, feature = "lab"))]
impl CacheElement for f32 {
    fn read(source: &[Self], dest: &mut [f32; HEAD]) {
        dest.copy_from_slice(source);
    }
}

const ATTENTION_SCORE_SCALE: f32 = 1.0 / 16.0; // 1/sqrt(HEAD)
// Below this gap the exponential approaches F32's subnormal range.
const ATTENTION_WEIGHT_TAIL: f32 = -87.0;
// Even F32 MAX times exp(-193) rounds to zero.
const ATTENTION_WEIGHT_CUTOFF: f32 = -193.0;

#[cold]
#[inline(never)]
fn attention_score_wide(query: &[f32], keys: impl Iterator<Item = f32>) -> f32 {
    const { assert!(HEAD == 256 && ATTENTION_SCORE_SCALE == 1.0 / 16.0) };
    let mut score = ExactProducts::default();
    for (q, k) in query.iter().copied().zip(keys) {
        score.add(q, k);
    }
    score.into_f32(4)
}

#[cold]
#[inline(never)]
fn accumulate_attention_tail(
    acc: &mut [f32; HEAD],
    value: &[f32; HEAD],
    old: f32,
    new: f32,
    value_scale: f32,
) {
    let decode = |scale| {
        if scale < 0.0 {
            f64::from(scale).exp()
        } else {
            f64::from(scale)
        }
    };
    let (old, new) = (decode(old), decode(new) * f64::from(value_scale));
    for (a, &v) in acc.iter_mut().zip(value) {
        *a = (f64::from(*a) * old + f64::from(v) * new) as f32;
    }
}

#[derive(Clone, Copy)]
struct Softmax {
    max: f32,
    sum: f32,
    acc: [f32; HEAD],
}

impl Softmax {
    const EMPTY: Self = Self {
        max: f32::NEG_INFINITY,
        sum: 0.0,
        acc: [0.0; HEAD],
    };

    fn include<T: CacheElement>(
        &mut self,
        math: Math,
        dot: f32,
        query: &[f32],
        key: &[f32; HEAD],
        value: &[f32; HEAD],
    ) {
        let [old, new] =
            self.include_weights(dot, || attention_score_wide(query, key.iter().copied()));
        math.accumulate(&mut self.acc, value, old, new, T::ATTENTION_SCALE);
    }

    fn include_weights(&mut self, dot: f32, recover_score: impl FnOnce() -> f32) -> [f32; 2] {
        let score = if dot.is_finite() {
            dot * ATTENTION_SCORE_SCALE
        } else {
            // An overflowing term or partial sum can still yield a
            // representable scaled score. Retry before narrowing.
            let score = recover_score();
            if !score.is_finite() {
                // A truly invalid score must not masquerade as a mask.
                // NaN mass survives a split-KV merge.
                self.sum = f32::NAN;
                return [1.0, 0.0];
            }
            score
        };
        // Only the lower score needs rescaling. In particular, the first
        // finite key has zero old mass without an exp(-inf) call.
        let raised = score > self.max;
        let (low, peak) = if raised {
            (self.max, score)
        } else {
            (score, self.max)
        };
        let factor = if low == f32::NEG_INFINITY {
            0.0
        } else {
            Self::scale_at(low, peak)
        };
        // A negative code carries the log weight for value accumulation.
        // Its mass cannot affect an F32 sum with a unit-weight winning term.
        let mass = factor.max(0.0);
        self.max = peak;
        if raised {
            self.sum = self.sum * mass + 1.0;
            [factor, 1.0]
        } else {
            self.sum += mass;
            [1.0, factor]
        }
    }

    fn merge(&mut self, math: Math, other: &Self) {
        if self.sum == 0.0 {
            *self = *other;
            return;
        }
        if other.sum == 0.0 {
            return;
        }
        let m = self.max.max(other.max);
        let a = Self::scale_at(self.max, m);
        let b = Self::scale_at(other.max, m);
        self.sum = self.sum * a.max(0.0) + other.sum * b.max(0.0);
        // Both tile numerators already include the same value scale.
        math.accumulate(&mut self.acc, &other.acc, a, b, 1.0);
        self.max = m;
    }

    #[inline]
    fn scale_at(score: f32, peak: f32) -> f32 {
        if score == peak {
            return 1.0;
        }
        let difference = score - peak;
        if difference >= ATTENTION_WEIGHT_TAIL {
            difference.exp()
        } else if difference > ATTENTION_WEIGHT_CUTOFF {
            // Keep the log weight until it meets the value or accumulator.
            difference
        } else {
            0.0
        }
    }

    fn finish<T: CacheElement>(&self, gate: &[f32], out: &mut [f32]) {
        let inv = self.sum.recip();
        if has_sigmoid_tail(gate) {
            self.finish_gated::<T, true>(gate, out, inv);
        } else {
            self.finish_gated::<T, false>(gate, out, inv);
        }
    }

    #[inline]
    fn finish_gated<T: CacheElement, const CHECK_TAIL: bool>(
        &self,
        gate: &[f32],
        out: &mut [f32],
        inv: f32,
    ) {
        let unscale = T::ATTENTION_SCALE.recip();
        for ((dst, &v), &gate) in out.iter_mut().zip(&self.acc).zip(gate) {
            let normalized = v * inv;
            let gated = if CHECK_TAIL {
                sigmoid_product(normalized, gate)
            } else {
                normalized * sigmoid(gate)
            };
            // Unscale last so division and gating do not round a
            // subnormal numerator before the final output is formed.
            *dst = gated * unscale;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum SplitKv {
    Off,
    Serial,
    Parallel,
}

pub(super) fn attend<T: CacheElement>(
    math: Math,
    query: &[f32],
    keys: &[T],
    values: &[T],
    out: &mut [f32],
    split: SplitKv,
) {
    #[cfg(any(test, feature = "lab"))]
    if matches!(math, Math::Reference) {
        super::reference::attend(query, keys, values, out);
        return;
    }
    let mut totals = [Softmax::EMPTY; Q_PER_KV];
    attention_tiles(math, query, keys, values, split, &mut totals);
    for ((part, q), dst) in totals
        .iter()
        .zip(query.chunks_exact(2 * HEAD))
        .zip(out.chunks_exact_mut(HEAD))
    {
        part.finish::<T>(&q[HEAD..], dst);
    }
}

#[cfg(any(test, feature = "lab"))]
pub(super) const QUERY_TILE: usize = 4;

#[cfg(any(test, feature = "lab"))]
pub(super) fn attend_query_tile<T: CacheElement>(
    math: Math,
    q: &[f32],
    keys: &[T],
    values: &[T],
    position: usize,
    head: usize,
    out: [Option<&mut [f32]>; QUERY_TILE],
) {
    use crate::model::Q_HEADS;
    const Q_GROUP: usize = Q_PER_KV * 2 * HEAD;
    const Q_ROW: usize = Q_HEADS * 2 * HEAD;
    let count = q.len() / Q_ROW;
    debug_assert!((1..=QUERY_TILE).contains(&count));
    debug_assert_eq!(keys.len(), (position + count) * HEAD);
    debug_assert_eq!(values.len(), keys.len());
    let mut queries = [[&[][..]; Q_PER_KV]; QUERY_TILE];
    for (token, row) in q.chunks_exact(Q_ROW).enumerate() {
        let group = &row[head * Q_GROUP..][..Q_GROUP];
        for (q, src) in queries[token].iter_mut().zip(group.chunks_exact(2 * HEAD)) {
            *q = src;
        }
    }
    let mut totals = [[Softmax::EMPTY; Q_PER_KV]; QUERY_TILE];
    let mut k = [0.0; HEAD];
    let mut v = [0.0; HEAD];
    for (i, (keys, values)) in keys
        .chunks_exact(HEAD)
        .zip(values.chunks_exact(HEAD))
        .enumerate()
    {
        T::read(keys, &mut k);
        T::read(values, &mut v);
        // Token j can see cache slots through `position + j`, inclusive.
        // The old prefix feeds all rows; the in-batch tail is triangular.
        let first = i.saturating_sub(position);
        for (parts, query) in totals[first..count].iter_mut().zip(&queries[first..count]) {
            for (part, q) in parts.iter_mut().zip(query) {
                let q = &q[..HEAD];
                part.include::<T>(math, math.dot(q, &k), q, &k, &v);
            }
        }
    }
    for ((parts, query), group) in totals.iter().zip(&queries).take(count).zip(out) {
        let group = group.unwrap();
        for ((part, q), dst) in parts.iter().zip(query).zip(group.chunks_exact_mut(HEAD)) {
            part.finish::<T>(&q[HEAD..], dst);
        }
    }
}

fn attention_tiles<T: CacheElement>(
    math: Math,
    q: &[f32],
    keys: &[T],
    values: &[T],
    split: SplitKv,
    parts: &mut [Softmax; Q_PER_KV],
) {
    const TILE: usize = 128;
    if keys.len() > 2 * TILE * HEAD && !matches!(split, SplitKv::Off) {
        let mid = (keys.len() / HEAD / 2).div_ceil(TILE) * TILE * HEAD;
        // Accumulate the left child directly into the parent's state. Only
        // the right child needs separate scratch until the merge.
        let mut right = [Softmax::EMPTY; Q_PER_KV];
        let (left_keys, right_keys) = keys.split_at(mid);
        let (left_values, right_values) = values.split_at(mid);
        let mut left = || attention_tiles(math, q, left_keys, left_values, split, parts);
        let mut right_tile =
            || attention_tiles(math, q, right_keys, right_values, split, &mut right);
        // Keep the same reduction tree with one worker, but skip work that
        // cannot be stolen from the worker's deque.
        if matches!(split, SplitKv::Parallel) {
            join(left, right_tile);
        } else {
            left();
            right_tile();
        }
        for (left, right) in parts.iter_mut().zip(&right) {
            left.merge(math, right);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(math, Math::Avx2) {
        if let (Some(keys), Some(values)) = (T::half_slice(keys), T::half_slice(values))
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: The selected math mode implies AVX2/FMA; F16C was checked above.
            return unsafe { avx2::attention_leaf_half(q, keys, values, parts) };
        }
        // Without fused conversion, short leaves are faster with independent dots.
        if keys.len() >= 32 * HEAD {
            // SAFETY: Math::Avx2 is selected only when AVX2 and FMA are available.
            return unsafe { avx2::attention_leaf(q, keys, values, parts) };
        }
    }
    let mut k = [0.0; HEAD];
    let mut v = [0.0; HEAD];
    for (keys, values) in keys.chunks_exact(HEAD).zip(values.chunks_exact(HEAD)) {
        T::read(keys, &mut k);
        T::read(values, &mut v);
        for (part, q) in parts.iter_mut().zip(q.chunks_exact(2 * HEAD)) {
            let q = &q[..HEAD];
            part.include::<T>(math, math.dot(q, &k), q, &k, &v);
        }
    }
}

#[cfg(test)]
#[test]
fn projection_retries_nonfinite_dots_before_writing_outputs() {
    use crate::artifact::{Attention, Layer, Mixer, Plan};

    const K: usize = crate::model::HIDDEN;
    let tensor = Tensor::new(0, K as u16, ROW_TILE as u32, Kind::Q4);
    let mut block = [0; Kind::Q4.block_bytes()];
    block[..2].copy_from_slice(&0x3400_u16.to_le_bytes()); // d = 0.25
    block[4] = 4; // first two gate weights are still 2
    block[16..18].fill(2);
    const UP_COL: usize = 32;
    const TINY_GATE_COL: usize = 64;
    const TINY_UP_COL: usize = 96;
    block[6] = 1;
    block[48] = 1; // gate weight 0.25 at column 64
    let mut bytes = block.repeat(K / BLOCK * ROW_TILE);
    let up = Tensor::new(bytes.len() as u32, K as u16, ROW_TILE as u32, Kind::Q4);
    block[4] = 0;
    block[5] = 4;
    block[6] = 0;
    block[7] = 1;
    block[48] = 0x10; // up weight 0.25 at column 96
    block[16..18].fill(0x20);
    for _ in 0..K / BLOCK * ROW_TILE {
        bytes.extend_from_slice(&block);
    }
    let layer = Layer {
        input_norm: tensor,
        post_norm: tensor,
        gate: tensor,
        up,
        down: tensor,
        mixer: Mixer::Attention(Attention {
            q: tensor,
            k: tensor,
            v: tensor,
            out: tensor,
            q_norm: tensor,
            k_norm: tensor,
        }),
    };
    let cpu = Cpu::new(
        Arc::new(Weights {
            bytes,
            plan: Plan {
                embedding: tensor,
                final_norm: tensor,
                layers: [layer; crate::model::LAYERS],
            },
        }),
        Rope::shared().unwrap(),
        CpuWorkers {
            threads: NonZeroUsize::MIN,
            logical_cpus: NonZeroUsize::MIN,
        },
    )
    .unwrap();
    let mut inputs = [0.0; BATCH * K];
    let cases = [
        (f32::MAX, 0.5, -f32::MAX, 1.0),
        (2.0, 0.5, 0.0, 5.0),
        (-f32::MAX, -0.5, f32::MAX, -1.0),
        (f32::MAX, 0.0, 0.0, f32::INFINITY),
        (f32::NAN, 0.0, 0.0, f32::NAN),
    ];
    for (input, &(first, tail, second, _)) in inputs.chunks_exact_mut(K).zip(cases.iter().cycle()) {
        input[0] = first;
        input[1] = tail;
        input[BLOCK] = second;
    }
    let mut out = [0.0; BATCH * ROW_TILE];
    for batch in [2, 8, BATCH] {
        for math in [Math::Scalar, Math::detected()] {
            let exec = Execution { math, ..cpu.fast() };
            let out = &mut out[..batch * ROW_TILE];
            exec.project(&inputs[..batch * K], [Projection::new(tensor, out)]);
            for (column, &(_, _, _, expected)) in
                out.chunks_exact(ROW_TILE).zip(cases.iter().cycle())
            {
                assert!(
                    column
                        .iter()
                        .all(|&got| got == expected || (expected.is_nan() && got.is_nan())),
                    "batch {batch}: {column:?} != {expected}"
                );
            }
        }
    }

    // A lone value of 127 * 2^121 is reconstructed exactly by the int8 packer.
    let large = 127.0 * 2.0_f32.powi(121);
    // The exact dot 2 * (first + second) rounds up to `large`.
    // Adding the residual to that rounded dot lands at the infinity
    // midpoint, but the exact dot plus residual rounds to F32 MAX.
    let first = 127.0 * 2.0_f32.powi(120);
    let second = -127.0 * 2.0_f32.powi(95);
    let residual = 2.0_f32.powi(121) - 2.0_f32.powi(103);
    let cases = [
        ([large, 0.0, 0.0], -f32::MAX, large.mul_add(2.0, -f32::MAX)),
        (
            [-large, 0.0, 0.0],
            f32::MAX,
            (-large).mul_add(2.0, f32::MAX),
        ),
        ([large, 0.0, 0.0], -1.0, f32::INFINITY),
        ([large, 0.0, 0.0], f32::NEG_INFINITY, f32::NAN),
        ([0.5 * f32::MAX, 0.0, 0.0], f32::MAX, f32::INFINITY),
        ([f32::NAN, 0.0, 0.0], -f32::MAX, f32::NAN),
        ([2.0, 0.0, 0.0], -3.0, 1.0),
        ([first, second, 0.0], residual, f32::MAX),
        ([-first, -second, 0.0], -residual, -f32::MAX),
        // The first product also overflows here. Recovering the dot
        // alone still leaves the residual at the overflow midpoint.
        ([large, -first, second], residual, f32::MAX),
        ([-large, first, -second], -residual, -f32::MAX),
    ];
    inputs.fill(0.0);
    for (input, &(terms, _, _)) in inputs.chunks_exact_mut(K).zip(cases.iter().cycle()) {
        for (block, term) in input.chunks_exact_mut(BLOCK).zip(terms) {
            block[0] = term;
        }
    }
    let gate_input = -63.5_f32;
    let tiny = f32::from_bits(127 << 9); // 127 * 2^-140, exact after int8 packing
    let wide_up = 2.0 * f64::from(large);
    let negative_gate = 2.0 * f64::from(gate_input);
    let subnormal = f32::from_bits(1);
    let finite_peer = 127.0 * 2.0_f32.powi(120);
    let gate_edge = f64::from(subnormal) * 0.125 * f64::from(large);
    let up_edge = f64::from(subnormal) * 0.25 * f64::from(large);
    let gated_cases: &[(&[(usize, f32)], f32)] = &[
        (
            &[(0, gate_input), (UP_COL, large)],
            (negative_gate * wide_up * negative_gate.exp()) as f32,
        ),
        (
            &[(0, large), (UP_COL, tiny)],
            (wide_up * (2.0 * f64::from(tiny))) as f32,
        ),
        (&[(0, -large), (UP_COL, large)], -0.0),
        (&[(0, 63.5), (UP_COL, large)], f32::INFINITY),
        (&[(0, f32::NAN), (UP_COL, large)], f32::NAN),
        (&[(0, 63.5), (UP_COL, 63.5)], 127.0 * 127.0),
        // The 0.25 weights push these products below the first subnormal;
        // multiplying by the other dot produces normal results.
        (
            &[(UP_COL, finite_peer), (TINY_GATE_COL, subnormal)],
            gate_edge as f32,
        ),
        (
            &[(0, finite_peer), (TINY_UP_COL, -subnormal)],
            (-up_edge) as f32,
        ),
        // A dot that rounds to a nonzero subnormal also loses precision.
        (
            &[(UP_COL, finite_peer), (TINY_GATE_COL, f32::from_bits(3))],
            (3.0 * gate_edge) as f32,
        ),
        // Attenuation is also sensitive to the first rounding: half of
        // +/-1.25 subnormal units must not become half of +/-1 unit.
        (
            &[(UP_COL, 0.5), (TINY_GATE_COL, f32::from_bits(5))],
            subnormal,
        ),
        (
            &[(UP_COL, 0.5), (TINY_GATE_COL, -f32::from_bits(5))],
            -subnormal,
        ),
        // SiLU(0.875) is about 0.618. Multiplying by +/-0.75 units
        // rounds to zero, while first rounding the up dot gives +/-1.
        (&[(0, 0.4375), (TINY_UP_COL, f32::from_bits(3))], 0.0),
        (&[(0, 0.4375), (TINY_UP_COL, -f32::from_bits(3))], -0.0),
        // Codes 127 and 1 share a scale and reconstruct exactly even in
        // int8. The exact gate dot is MIN_POSITIVE minus a quarter unit.
        (
            &[
                (0, f32::from_bits(127 << 15)),
                (1, f32::from_bits(1 << 15)),
                (UP_COL, f32::from_bits(0.5_f32.to_bits() + 3)),
                (TINY_GATE_COL, -subnormal),
            ],
            f32::from_bits(0x0040_0001),
        ),
        // The first dot can become zero because each half-unit product
        // rounds separately. Together they leave one unit after the gate.
        (
            &[
                (UP_COL, 0.5),
                (TINY_GATE_COL, f32::from_bits(2)),
                (TINY_GATE_COL + BLOCK, f32::from_bits(2)),
                (TINY_GATE_COL + 2 * BLOCK, f32::from_bits(2)),
                (TINY_GATE_COL + 3 * BLOCK, f32::from_bits(2)),
            ],
            subnormal,
        ),
        // Both overflow and underflow can occur in the same gated update.
        (
            &[(UP_COL, large), (TINY_GATE_COL, subnormal)],
            (2.0 * gate_edge) as f32,
        ),
        (
            &[(0, large), (TINY_UP_COL, subnormal)],
            (2.0 * up_edge) as f32,
        ),
    ];
    let mut gated_inputs = [0.0; BATCH * K];
    for (input, &(terms, _)) in gated_inputs
        .chunks_exact_mut(K)
        .zip(gated_cases.iter().cycle())
    {
        for &(col, term) in terms {
            input[col] = term;
        }
    }
    let mut check = |exec: Execution<'_>, pack: &mut BatchPack, path| {
        for (batch, starts) in [(1, cases.len()), (2, cases.len()), (8, 1), (BATCH, 1)] {
            for start in 0..starts {
                let cases = cases.iter().cycle().skip(start);
                let out = &mut out[..batch * ROW_TILE];
                for (column, &(_, residual, _)) in out.chunks_exact_mut(ROW_TILE).zip(cases.clone())
                {
                    column.fill(residual);
                }
                exec.project_batch(
                    pack.prepare(&inputs[start * K..(start + batch) * K], K),
                    [Projection {
                        weight: tensor,
                        out,
                        write: Write::Residual,
                    }],
                );
                for (column, &(terms, residual, expected)) in out.chunks_exact(ROW_TILE).zip(cases)
                {
                    assert!(
                        column
                            .iter()
                            .all(|&got| got == expected || (expected.is_nan() && got.is_nan())),
                        "{path}, batch {batch}, terms {terms:?} with residual {residual}: \
                         {column:?} != {expected}",
                    );
                }
            }
        }
        for (batch, starts) in [
            (1, gated_cases.len()),
            (2, gated_cases.len()),
            (8, 1),
            (BATCH, 1),
        ] {
            for start in 0..starts {
                let out = &mut out[..batch * ROW_TILE];
                exec.project_batch(
                    pack.prepare(&gated_inputs[start * K..(start + batch) * K], K),
                    [Projection {
                        weight: tensor,
                        out,
                        write: Write::Gated(up),
                    }],
                );
                let cases = gated_cases.iter().cycle().skip(start);
                for (column, &(terms, expected)) in out.chunks_exact(ROW_TILE).zip(cases) {
                    assert!(
                        column.iter().all(|&got| got.to_bits() == expected.to_bits()
                            || (expected.is_nan() && got.is_nan())),
                        "{path}, batch {batch}, gated inputs {terms:?}: \
                         {column:?} != {expected}",
                    );
                }
            }
        }
    };
    for math in [Math::Scalar, Math::detected()] {
        check(
            Execution { math, ..cpu.fast() },
            &mut BatchPack::default(),
            "F32",
        );
    }
    #[cfg(target_arch = "x86_64")]
    for integer in [IntegerDot::avx2(), IntegerDot::vnni()]
        .into_iter()
        .flatten()
    {
        let mut pack = BatchPack::default();
        #[cfg(feature = "lab")]
        pack.enable(BATCH).unwrap();
        check(cpu.fast().with_integer(Some(integer)), &mut pack, "int8");
    }
}

#[cfg(test)]
#[test]
fn finite_normalization_survives_overflow_in_the_sum_of_squares() {
    let mut large = [0.0; G_DIM];
    large[..2].copy_from_slice(&[f32::MAX, -f32::MAX]);
    // In the second case each individual square fits in F32, but the sum doesn't.
    let uniform = [1e19; G_DIM];
    for math in [Math::Scalar, Math::detected()] {
        for (x, expected_l2, expected_rms) in [
            (large, 1.0 / 2.0_f32.sqrt(), 8.0),
            (uniform, 1.0 / (G_DIM as f32).sqrt(), 1.0),
        ] {
            assert!((x[0] * math.l2_scale(&x) - expected_l2).abs() < 1e-6);
            assert!((x[0] * math.rms_scale_and_cutoff(&x).0 - expected_rms).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
#[test]
fn in_place_attention_norm_preserves_representable_weighted_outputs() {
    let gain = |i| match i % 3 {
        0 => 1e-8_f32,
        1 => -1e-20_f32,
        _ => 1e36_f32,
    };
    let weights: [[u8; 4]; HEAD] = std::array::from_fn(|i| gain(i).to_le_bytes());
    let weight = F32(weights.as_flattened());
    let mut ordinary = [0.0; HEAD];
    ordinary[0] = 2.0;
    ordinary[ROTARY_PAIRS] = -3.0;
    ordinary[2 * ROTARY_PAIRS] = 7.0;
    let mut small = [0.0; HEAD];
    small[2] = 1e-20;
    small[ROTARY_PAIRS + 2] = -2e-23;
    let mut phase = [[0.6_f32, 0.8_f32]; ROTARY_PAIRS];
    phase[0] = [0.0, 1.0];
    for input in [[f32::MAX; HEAD], small, ordinary] {
        let scaled = input.map(f64::from);
        let sum = scaled.iter().map(|x| x * x).sum::<f64>();
        let inverse = (sum / HEAD as f64 + f64::from(EPS)).sqrt().recip();
        let mut expected: [f64; HEAD] =
            std::array::from_fn(|i| scaled[i] * inverse * f64::from(gain(i)));
        for (i, [cos, sin]) in phase.map(|p| p.map(f64::from)).into_iter().enumerate() {
            let (r, j) = (expected[i], expected[i + ROTARY_PAIRS]);
            expected[i] = r * cos - j * sin;
            expected[i + ROTARY_PAIRS] = r * sin + j * cos;
        }
        for math in [Math::Scalar, Math::Reference, Math::detected()] {
            let mut actual = input;
            math.norm_rotate(&weight, &mut actual, &phase);
            for (i, (x, expected)) in actual.into_iter().zip(expected).enumerate() {
                assert!(
                    x.is_finite() && (f64::from(x) - expected).abs() <= 2e-6 * expected.abs(),
                    "component {i}: {x} != {expected}"
                );
            }
        }
    }
}

#[cfg(test)]
#[test]
fn attention_rotary_recovers_finite_results_from_overflowing_gains() {
    const PAIR: usize = ROTARY_PAIRS - 3;
    const IMAG: usize = ROTARY_PAIRS + PAIR;
    let mut input = [0.0; HEAD];
    input[PAIR] = 4096.0;
    input[IMAG] = 4096.0;
    input[PAIR - 1] = 3.25;
    input[IMAG - 1] = -4.5;
    let square_sum = input.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    let inverse = (square_sum / HEAD as f64 + f64::from(EPS)).sqrt().recip();
    let diagonal = std::f32::consts::FRAC_1_SQRT_2;
    let phase = [[diagonal; 2]; ROTARY_PAIRS];
    let gain = f32::MAX / 10.0;
    assert!((f64::from(input[PAIR]) * inverse * f64::from(gain)) as f32 == f32::INFINITY);
    for [wr, wi] in [
        [gain, 0.0],
        [0.0, -gain],
        [gain, gain],
        [f32::MAX, 0.0],
        [f32::NAN, 0.0],
    ] {
        let mut gains = [1.0_f32.to_le_bytes(); HEAD];
        gains[PAIR] = wr.to_le_bytes();
        gains[IMAG] = wi.to_le_bytes();
        let weights = F32(gains.as_flattened());
        let factor = f64::from(input[PAIR]) * inverse * f64::from(diagonal);
        let expected = [
            (factor * (f64::from(wr) - f64::from(wi))) as f32,
            (factor * (f64::from(wr) + f64::from(wi))) as f32,
        ];
        for math in [Math::Scalar, Math::Reference, Math::detected()] {
            let mut actual = input;
            math.norm_rotate(&weights, &mut actual, &phase);
            let mut baseline = input;
            let ordinary = [1.0_f32.to_le_bytes(); HEAD];
            math.norm_rotate(&F32(ordinary.as_flattened()), &mut baseline, &phase);
            assert_eq!(actual[PAIR - 1].to_bits(), baseline[PAIR - 1].to_bits());
            assert_eq!(actual[IMAG - 1].to_bits(), baseline[IMAG - 1].to_bits());
            for (x, want) in [actual[PAIR], actual[IMAG]].into_iter().zip(expected) {
                assert!(
                    x == want
                        || (x.is_nan() && want.is_nan())
                        || (x.is_finite()
                            && want.is_finite()
                            && (x - want).abs() <= 2e-6 * want.abs()),
                    "gains {wr:e}, {wi:e}: {x:e} != {want:e}"
                );
            }
        }
    }

    // n(n+3)^2 - (n+4)(n+1)^2 = -4, far below one F64 ulp of
    // either product. The other rotary output genuinely overflows.
    let n = 5_931_642.0_f32;
    let mut input = [0.0; HEAD];
    input[PAIR] = n;
    input[IMAG] = n + 4.0;
    let gains = std::array::from_fn::<_, HEAD, _>(|j| {
        let gain = match j {
            PAIR => (n + 3.0) * 2.0_f32.powi(103),
            IMAG => (n + 1.0) * 2.0_f32.powi(103),
            _ => 1.0,
        };
        gain.to_le_bytes()
    });
    let mut phase = phase;
    phase[PAIR] = [(n + 3.0) * 2.0_f32.powi(-23), (n + 1.0) * 2.0_f32.powi(-23)];
    let inverse = ((f64::from(n).powi(2) + f64::from(n + 4.0).powi(2)) / HEAD as f64
        + f64::from(EPS))
    .sqrt()
    .recip();
    let expected = (-2.0_f64.powi(82) * inverse) as f32;
    for math in [Math::Scalar, Math::Reference, Math::detected()] {
        let mut actual = input;
        math.norm_rotate(&F32(gains.as_flattened()), &mut actual, &phase);
        assert!((actual[PAIR] - expected).abs() <= 2e-6 * expected.abs());
        assert_eq!(actual[IMAG], f32::INFINITY);
    }
}

#[cfg(test)]
#[test]
fn rms_gain_recovers_components_lost_before_weighting() {
    const PLAIN: usize = 2 * ROTARY_PAIRS + 1;
    let mut ordinary = [0.0; HEAD];
    ordinary[0] = 2.0_f32.powi(36);
    ordinary[2] = f32::MIN_POSITIVE;
    ordinary[PLAIN] = -f32::MIN_POSITIVE;
    let mut large = [f32::MAX; HEAD];
    large[2] = 8.0 * f32::MIN_POSITIVE;
    large[PLAIN] = -8.0 * f32::MIN_POSITIVE;
    let gains: [f32; HEAD] = std::array::from_fn(|i| {
        if i == 2 || i == PLAIN {
            2.0_f32.powi(126)
        } else {
            1.0
        }
    });
    let weights = gains.map(f32::to_le_bytes);
    let weights = F32(weights.as_flattened());
    let phase = [[0.0, 1.0]; ROTARY_PAIRS];
    for row in [ordinary, large] {
        let sum = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        let inverse = (sum / HEAD as f64 + f64::from(EPS)).sqrt().recip();
        for math in [Math::Scalar, Math::Reference, Math::detected()] {
            let mut out = [0.0; HEAD];
            math.apply_rms(&weights, &row, &mut out);
            let mut rotated = row;
            math.norm_rotate(&weights, &mut rotated, &phase);
            for (source, target) in [(2, 2 + ROTARY_PAIRS), (PLAIN, PLAIN)] {
                let expected = f64::from(row[source]) * inverse * f64::from(gains[source]);
                assert!((f64::from(out[source]) - expected).abs() <= 2e-6 * expected.abs());
                assert!((f64::from(rotated[target]) - expected).abs() <= 2e-6 * expected.abs());
            }
        }
    }
}

#[cfg(test)]
#[test]
fn rms_gain_recovers_a_tiny_tail() {
    let math = Math::detected();
    const N: usize = HEAD + 1;
    let mut input = [0.0; N];
    input[6] = 2.0_f32.powi(36);
    input[N - 1] = -f32::MIN_POSITIVE;
    let mut weights = [1.0_f32.to_le_bytes(); N];
    weights[N - 1] = 2.0_f32.powi(126).to_le_bytes();
    let mut out = [0.0; N];
    math.apply_rms(&F32(weights.as_flattened()), &input, &mut out);
    let scale = (math.dot(&input, &input) / N as f32 + EPS).sqrt().recip();
    // The last input and its gain cancel in F64, before rounding.
    assert_eq!(out[N - 1].to_bits(), (-scale).to_bits());
}

#[cfg(test)]
#[test]
fn rms_attenuation_rounds_only_after_the_gain_in_the_subnormal_range() {
    const PLAIN: usize = 2 * ROTARY_PAIRS;
    let mut gains = [1.0_f32; HEAD];
    let mut row = [0.0_f32; HEAD];
    row[0] = 2.0_f32.powi(26);
    // The inverse is 2^-22. The two normalized values have magnitudes
    // of 0.625 and 1.375 subnormal units, but both would first round to 1.
    row[2] = (5.0 / 16.0) * f32::MIN_POSITIVE;
    row[3] = (11.0 / 16.0) * f32::MIN_POSITIVE;
    gains[2] = 0.75;
    gains[3] = 0.375;
    let negative = [-row[2], -row[3]];
    row[PLAIN..][..2].copy_from_slice(&negative);
    gains[PLAIN..][..2].copy_from_slice(&[0.75, 0.375]);

    let mut boundary = [0.0_f32; HEAD];
    boundary[0] = 32.0;
    // This input rounds to MIN_POSITIVE after normalization even though
    // the unrounded normalized value is just below that boundary.
    boundary[PLAIN + 2] = (2.0 * f32::MIN_POSITIVE).next_up();
    gains[PLAIN + 2] = 0.7;
    let weights = gains.map(f32::to_le_bytes);
    let weights = F32(weights.as_flattened());
    let phase = [[0.0, 1.0]; ROTARY_PAIRS];

    for input in [row, boundary] {
        let sum = input.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        let inv = (sum / HEAD as f64 + f64::from(EPS)).sqrt().recip();
        for math in [Math::Scalar, Math::Reference, Math::detected()] {
            let mut actual = [0.0; HEAD];
            let mut rotated = input;
            math.apply_rms(&weights, &input, &mut actual);
            math.norm_rotate(&weights, &mut rotated, &phase);
            for (src, dst) in [
                (2, ROTARY_PAIRS + 2),
                (3, ROTARY_PAIRS + 3),
                (PLAIN, PLAIN),
                (PLAIN + 1, PLAIN + 1),
                (PLAIN + 2, PLAIN + 2),
            ] {
                let expected = (f64::from(input[src]) * inv * f64::from(gains[src])) as f32;
                assert_eq!(actual[src].to_bits(), expected.to_bits(), "lane {src}");
                assert_eq!(rotated[dst], expected, "rotary lane {dst}");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn recurrent_decay_preserves_finite_results_at_intermediate_float_limits() {
    for (a, alpha, bias) in [
        (-f32::MIN_POSITIVE, f32::MAX, f32::MAX),
        (0.0, f32::MAX, f32::MAX),
        (-f32::MAX, -104.0, 0.0),
        (-f32::MAX, -90.0, 0.0),
    ] {
        let expected = Math::Reference.decay(a, alpha, bias);
        let actual = Math::detected().decay(a, alpha, bias);
        assert!(
            actual.is_finite() && (actual.to_bits().abs_diff(expected.to_bits()) <= 1),
            "decay({a}, {alpha}, {bias}): {actual} != {expected}"
        );
    }
}

#[cfg(test)]
#[test]
fn inherited_state_survives_a_decay_smaller_than_normal_f32() {
    let mut q = [0.0; G_DIM];
    q[0] = 1.0;
    let k = [0.0; G_DIM];
    for (alpha, state) in [
        (88.0_f32, 2.0_f32.powi(20)),
        (112.0, 2.0_f32.powi(48)),
        (175.0, f32::MAX),
        (192.0, f32::MAX),
        (193.0, f32::MAX),
    ] {
        let expected = (f64::from(state) * f64::from(-alpha).exp()) as f32;
        for math in [Math::Scalar, Math::Reference, Math::detected()] {
            let mut rows = [StateRow([0.0; G_DIM]); 2];
            rows[0].0[0] = state;
            rows[1].0[0] = -state;
            let mut out = [f32::NAN; 2];
            let decay = math.decay(-1.0, alpha, 0.0);
            math.gdn_rows::<false>(&mut rows, [&q, &k], &[0.0; 2], decay, 0.5, &mut out);
            for ((row, output), expected) in rows.iter().zip(out).zip([expected, -expected]) {
                let state = row.0[0];
                let matches = |value: f32| {
                    value == expected
                        || expected.is_normal() && (value - expected).abs() <= 2e-6 * expected.abs()
                };
                assert!(
                    matches(state) && matches(output),
                    "alpha={alpha}: inherited {state}, output {output}, expected {expected}"
                );
            }
        }
    }
}

#[cfg(test)]
#[test]
fn gated_delta_innovation_survives_an_underflowed_beta() {
    let mut q = [0.0; G_DIM];
    let mut k = [0.0; G_DIM];
    q[1] = 1.0;
    k[..2].fill(0.5);
    for (logit, inherited, value) in [
        (-88.0, 0.0, -2.0_f32.powi(20)),
        (-112.0, 0.0, 2.0_f32.powi(48)),
        (-160.0, -f32::MAX, f32::MAX),
        (-175.0, -f32::MAX, f32::MAX),
        (-192.0, -f32::MAX, f32::MAX),
        (-194.0, -f32::MAX, f32::MAX),
    ] {
        let residual = f64::from(value) - 0.5 * f64::from(inherited);
        let expected = (0.5 * residual * f64::from(logit).exp()) as f32;
        for math in [Math::Scalar, Math::Reference, Math::detected()] {
            let mut row = StateRow([0.0; G_DIM]);
            row.0[0] = inherited;
            let mut out = [f32::NAN];
            math.gdn_rows::<false>(
                std::slice::from_mut(&mut row),
                [&q, &k],
                &[value],
                1.0,
                gdn_beta(logit),
                &mut out,
            );
            let close = |actual: f32| {
                actual == expected
                    || expected.is_normal()
                        && (f64::from(actual) - f64::from(expected)).abs()
                            <= 2e-6 * f64::from(expected).abs()
            };
            assert!(
                close(row.0[1]) && close(out[0]),
                "beta logit {logit}: update {}, readout {}, expected {expected}",
                row.0[1],
                out[0],
            );
        }
    }
}

#[cfg(test)]
#[test]
fn gated_delta_rounds_tiny_innovation_after_the_state_update() {
    let unit = f32::from_bits(1);
    for (before, value, key, expected) in [
        (unit, 2.0 * unit, 1.0, 2.0 * unit),
        (0.0, 3.0 * unit, 1.0_f32.next_down(), unit),
        (
            0.0,
            (2.0 * f32::MIN_POSITIVE).next_down(),
            1.0_f32.next_down(),
            f32::MIN_POSITIVE.next_down(),
        ),
    ] {
        let mut q = [0.0; G_DIM];
        let mut k = [0.0; G_DIM];
        k[0] = key;
        // Read a rounded state component without scaling it a second time.
        q[0] = 1.0;
        for sign in [1.0, -1.0] {
            for math in [Math::Scalar, Math::detected(), Math::Reference] {
                let mut row = StateRow([0.0; G_DIM]);
                row.0[0] = sign * before;
                let mut out = [f32::NAN];
                math.gdn_rows::<false>(
                    std::slice::from_mut(&mut row),
                    [&q, &k],
                    &[sign * value],
                    1.0,
                    0.5,
                    &mut out,
                );
                assert_eq!(row.0[0], sign * expected, "state for {value:e} × {key}");
                assert_eq!(out[0], sign * expected, "readout for {value:e} × {key}");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn oversized_innovation_preserves_cancellation_with_inherited_state() {
    let t = 0.5_f32.next_down();
    let mut k = [0.0; G_DIM];
    k[..5].copy_from_slice(&[t, t, t, 0.25, 0.25]);
    let mut q = [0.0; G_DIM];
    q[0] = 1.0 / 16.0;
    let mut inherited = [0.0; G_DIM];
    inherited[..5].copy_from_slice(&[
        2.0_f32.powi(127),
        -2.0_f32.powi(126),
        -2.0_f32.powi(126),
        2.0_f32.powi(107),
        2.0_f32.powi(82),
    ]);
    // The first three key products cancel exactly. For e = 2^-24 the
    // remaining prediction and value give delta = -2^128 * (1 + e + e^2).
    // Multiplying by t = (1-e)/2 and adding state leaves 2^127 * e^3.
    let expected = 2.0_f32.powi(55);
    for (path, math) in [
        ("scalar", Math::Scalar),
        ("detected", Math::detected()),
        ("reference", Math::Reference),
    ] {
        let mut rows = [StateRow(inherited), StateRow(inherited.map(|x| -x))];
        let mut out = [f32::NAN; 2];
        math.gdn_rows::<false>(
            &mut rows,
            [&q, &k],
            &[-f32::MAX, f32::MAX],
            1.0,
            1.0,
            &mut out,
        );
        assert_eq!(
            [rows[0].0[0], rows[1].0[0]],
            [expected, -expected],
            "{path} updated state"
        );
        assert_eq!(out, [expected * q[0], -expected * q[0]], "{path} readout");
    }
}

#[cfg(test)]
#[test]
fn gated_recurrent_readout_matches_per_head_normalization_across_workers() {
    fn signal(i: usize) -> f32 {
        ((i * 137 % 241) as f32 - 120.0) / 67.0
    }
    let mut weights = std::array::from_fn::<_, G_DIM, _>(|i| signal(i) + 0.5);
    weights[1] = 1e36;
    let bytes = weights.map(f32::to_le_bytes);
    let math = Math::detected();
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    for tokens in [1, 3] {
        let src: Vec<_> = (0..tokens * LINEAR).map(signal).collect();
        let mut gates: Vec<_> = (0..src.len()).map(|i| signal(i + 47) * 2.0).collect();
        // Mix near-zero and far-negative gates, including heads whose
        // only exceptional lanes are near zero.
        gates[1] = f32::from_bits(1);
        gates[2] = -f32::from_bits(3);
        gates[G_DIM - 1] = -87.0;
        gates[2 * G_DIM - 1] = f32::from_bits((-87.0_f32).to_bits() + 1);
        gates[8 * G_DIM] = -90.0;
        gates[8 * G_DIM + 1] = -120.0;
        gates[8 * G_DIM + 2] = -104.0;
        gates[9 * G_DIM + 1] = f32::from_bits(0x0080_0001);
        *gates.last_mut().unwrap() = -f32::MAX;
        let expected: Vec<_> = src
            .chunks_exact(G_DIM)
            .zip(gates.chunks_exact(G_DIM))
            .flat_map(|(head, gate)| {
                let scale = (math.dot(head, head) / G_DIM as f32 + EPS).sqrt().recip();
                let weights = &weights;
                (0..G_DIM).map(move |i| {
                    let z = gate[i];
                    let factor = head[i] * scale * weights[i];
                    let result = if z < -87.0 || z.abs() < f32::from_bits(0x0100_0000) {
                        let z = f64::from(z);
                        (z / (1.0 + (-z).exp()) * f64::from(factor)) as f32
                    } else {
                        factor * silu_regular(z)
                    };
                    result.to_bits()
                })
            })
            .collect();
        for workers in [1, 2] {
            let mut actual = src.clone();
            let norm = F32(bytes.as_flattened());
            pool.install(|| gdn_gate(math, workers, norm, &mut actual, &gates));
            assert!(
                actual
                    .into_iter()
                    .map(f32::to_bits)
                    .eq(expected.iter().copied())
            );
        }
    }
}

#[cfg(test)]
#[test]
fn gated_recurrent_readout_survives_underflow_and_overflow_before_silu() {
    let mut gain = [1.0; G_DIM];
    gain[1] = 0.0001;
    gain[2] = f32::from_bits(0x0040_0000);
    gain[4..11].fill(f32::MAX);
    gain[9] = 0.5;
    let weights = gain.map(f32::to_le_bytes);
    let mut source = [[0.0; G_DIM]; 3];
    let mut gate = [[0.0; G_DIM]; 3];
    source[0][1..3].copy_from_slice(&[f32::from_bits(1), 1e-5]);
    gate[0][1..3].fill(f32::MAX);
    source[1][4..8].copy_from_slice(&[1.0, -1.0, 1.0, 1.0]);
    gate[1][4..8].copy_from_slice(&[-10.0, -182.0, f32::from_bits(1), 0.0]);
    source[1][8] = 1.0;
    gate[1][8] = -190.0;
    source[1][10] = 1.0;
    gate[1][10] = f32::MAX;
    source[2][0] = f32::MAX;
    source[2][9] = 4.0 * f32::MIN_POSITIVE;
    gate[2][9] = f32::MAX;
    for math in [Math::Scalar, Math::Reference, Math::detected()] {
        let mut actual = source;
        gdn_gate(
            math,
            1,
            F32(weights.as_flattened()),
            actual.as_flattened_mut(),
            gate.as_flattened(),
        );
        for (head, ((got, input), gates)) in actual.into_iter().zip(source).zip(gate).enumerate() {
            let sum = input.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
            let inverse = (sum / G_DIM as f64 + f64::from(EPS)).sqrt().recip();
            for lane in 0..G_DIM {
                let z = f64::from(gates[lane]);
                let expected = f64::from(input[lane]) * inverse * f64::from(gain[lane]) * z
                    / (1.0 + (-z).exp());
                let rounded = expected as f32;
                let same = if rounded.is_infinite() {
                    got[lane] == rounded
                } else if rounded.is_subnormal() {
                    got[lane].to_bits().abs_diff(rounded.to_bits()) <= 1
                } else {
                    (f64::from(got[lane]) - expected).abs() <= 2e-6 * expected.abs()
                };
                assert!(
                    same,
                    "head {head}, lane {lane}: {} != {expected}",
                    got[lane]
                );
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn avx2_norms_match_two_input_dots_at_vector_and_tail_boundaries() {
    let math = Math::detected();
    if !matches!(math, Math::Avx2) {
        return;
    }
    let samples: [f32; 1026] = std::array::from_fn(|i| {
        let bits = (i as u32).wrapping_mul(0x9e37_79b9);
        ((bits >> 24) as f32 - 128.0) / (i % 31 + 1) as f32
    });
    for len in [1, 31, 32, 33, G_DIM, HEAD, 1024, 1025] {
        let x = &samples[1..][..len];
        let sum = math.dot(x, x);
        let rms = (sum / len as f32 + EPS).sqrt().recip();
        let l2 = (sum + EPS).sqrt().recip();
        assert_eq!(
            math.rms_scale_and_cutoff(x).0.to_bits(),
            rms.to_bits(),
            "len={len}"
        );
        assert_eq!(math.l2_scale(x).to_bits(), l2.to_bits(), "len={len}");
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn avx2_attention_rotation_matches_scalar_rounding_and_lane_order() {
    let math = Math::detected();
    if !matches!(math, Math::Avx2) {
        return;
    }
    let gains: [[u8; 4]; HEAD] =
        std::array::from_fn(|i| (((i * 53 % 197) as f32 - 69.0) / 64.0).to_le_bytes());
    let weights = F32(gains.as_flattened());
    let phase = std::array::from_fn(|i| {
        let (sin, cos) = (i as f32 * 0.37).sin_cos();
        [cos, sin]
    });
    let mut actual = std::array::from_fn(|i| ((i * 41 % 233) as f32 - 109.0) / 128.0);
    actual[5] = -0.0;
    let mut expected = actual;
    let (scale, _) = math.rms_scale_and_cutoff(&expected);
    math.norm_rotate_scaled::<false>(&weights, &mut expected, &phase, scale, 0);
    math.norm_rotate(&weights, &mut actual, &phase);
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
}

#[cfg(test)]
#[test]
fn split_attention_matches_explicit_merge_tree_bit_for_bit() {
    use half::f16;

    const POSITIONS: usize = 642;
    let signal = |i: usize, salt: u32| {
        let bits = (i as u32 ^ salt).wrapping_mul(0x9e37_79b9);
        ((bits >> 20) as f32 - 2048.0) / 2048.0
    };
    let cache = |salt| {
        (0..POSITIONS * HEAD)
            .map(|i| f16::from_f32(signal(i, salt)))
            .collect::<Vec<_>>()
    };
    let query: [f32; Q_PER_KV * 2 * HEAD] = std::array::from_fn(|i| signal(i, 137));
    let key = cache(21);
    let value = cache(311);
    let bits = |part: Softmax| {
        (
            part.max.to_bits(),
            part.sum.to_bits(),
            part.acc.map(f32::to_bits),
        )
    };
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    for math in [Math::Scalar, Math::detected()] {
        let run = |start: usize, end: usize, split| {
            let slots = start * HEAD..end * HEAD;
            let mut parts = [Softmax::EMPTY; Q_PER_KV];
            attention_tiles(
                math,
                &query,
                &key[slots.clone()],
                &value[slots],
                split,
                &mut parts,
            );
            parts
        };
        let combine = |left: [Softmax; Q_PER_KV], right: [Softmax; Q_PER_KV]| {
            std::array::from_fn(|i| {
                let a = left[i];
                let b = right[i];
                let max = a.max.max(b.max);
                let first = (a.max - max).exp();
                let last = (b.max - max).exp();
                let mut acc = a.acc;
                math.accumulate(&mut acc, &b.acc, first, last, 1.0);
                Softmax {
                    max,
                    sum: a.sum * first + b.sum * last,
                    acc,
                }
            })
        };
        // The fixed tree splits 642 into 384 + 258, leaving two positions
        // in the rightmost leaf.
        let expected = combine(
            combine(run(0, 256, SplitKv::Off), run(256, 384, SplitKv::Off)),
            combine(
                run(384, 640, SplitKv::Off),
                run(640, POSITIONS, SplitKv::Off),
            ),
        );
        let serial = run(0, POSITIONS, SplitKv::Serial);
        let parallel = pool.install(|| run(0, POSITIONS, SplitKv::Parallel));
        assert_eq!(serial.map(bits), expected.map(bits));
        assert_eq!(parallel.map(bits), expected.map(bits));
    }
}

#[cfg(test)]
#[test]
fn nonfinite_attention_scores_survive_single_and_split_reductions() {
    use half::f16;

    let mut query = [0.0; Q_PER_KV * 2 * HEAD];
    for (head, score) in [1.0, f32::MAX, -f32::MAX, f32::NAN].into_iter().enumerate() {
        query[head * 2 * HEAD] = score;
    }
    for (positions, split) in [(2, SplitKv::Off), (257, SplitKv::Serial)] {
        let mut keys = vec![f16::ZERO; positions * HEAD];
        let values = vec![f16::from_f32(2.0); positions * HEAD];
        // A poisoned empty leaf must also stay poisoned when a later
        // finite key takes the first-peak fast path.
        for bad in [0, positions - 1] {
            keys[bad * HEAD] = f16::from_f32(-32.0);
            for math in [Math::Scalar, Math::detected()] {
                let mut out = [0.0; Q_PER_KV * HEAD];
                attend(math, &query, &keys, &values, &mut out, split);
                assert!(out[..HEAD].iter().all(|&v| (v - 1.0).abs() <= 2e-6));
                assert!(
                    out[HEAD..].iter().all(|v| v.is_nan()),
                    "positions={positions}, bad key={bad}"
                );
            }
            keys[bad * HEAD] = f16::ZERO;
        }
        // The F64 reference has enough range for the oversized finite
        // score above, so use a nonfinite input to check invalid mass.
        keys[(positions - 1) * HEAD] = f16::from_f32(f32::NEG_INFINITY);
        let mut out = [0.0; Q_PER_KV * HEAD];
        attend(Math::Reference, &query, &keys, &values, &mut out, split);
        assert!(out.iter().all(|v| v.is_nan()));
    }
}

#[cfg(test)]
#[test]
fn scaled_attention_scores_survive_an_overflowing_unscaled_dot() {
    use half::f16;

    let mut query = [0.0; Q_PER_KV * 2 * HEAD];
    query[0] = f32::MAX;
    query[2 * HEAD] = -f32::MAX;
    query[4 * HEAD..][..2].fill(f32::MAX);
    // The last key gives the first three heads scores proportional to
    // MAX * 2, -MAX * 2, and MAX * (2 - 3), all scaled by 1/16.
    for (positions, split) in [
        (2, SplitKv::Off),
        (32, SplitKv::Off),
        (257, SplitKv::Serial),
    ] {
        let mut keys = vec![f16::ZERO; positions * HEAD];
        let mut values = vec![f16::from_f32(2.0); positions * HEAD];
        let last = (positions - 1) * HEAD;
        keys[last] = f16::from_f32(2.0);
        keys[last + 1] = f16::from_f32(-3.0);
        values[last..].fill(f16::from_f32(6.0));
        for math in [Math::Scalar, Math::detected()] {
            let mut out = [0.0; Q_PER_KV * HEAD];
            attend(math, &query, &keys, &values, &mut out, split);
            let expected = [3.0, 1.0, 1.0, 1.0 + 2.0 / positions as f32];
            for (head, (row, expected)) in out.chunks_exact(HEAD).zip(expected).enumerate() {
                assert!(
                    row.iter().all(|&v| (v - expected).abs() <= 2e-6),
                    "positions={positions}, head={head}: {} != {expected}",
                    row[0],
                );
            }
        }
    }
}

#[cfg(test)]
#[test]
fn overflowing_attention_dot_keeps_small_terms_after_nested_cancellation() {
    use half::f16;

    let mut query = [0.0; Q_PER_KV * 2 * HEAD];
    let medium = (1_u64 << 60) as f32;
    query[..5].copy_from_slice(&[f32::MAX, medium, 16.0, -medium, -f32::MAX]);
    query[2 * HEAD..][..5].copy_from_slice(&[f32::MAX, medium, -16.0, -medium, -f32::MAX]);
    for (positions, split) in [
        (2, SplitKv::Off),
        (32, SplitKv::Off),
        (257, SplitKv::Serial),
    ] {
        let mut keys = vec![f16::ZERO; positions * HEAD];
        let mut values = vec![f16::from_f32(2.0); positions * HEAD];
        let last = (positions - 1) * HEAD;
        keys[last..][..5].copy_from_slice(&[2.0, 1.0, 1.0, 1.0, 2.0].map(f16::from_f32));
        values[last..].fill(f16::from_f32(6.0));
        for math in [Math::Scalar, Math::detected()] {
            let mut out = [0.0; Q_PER_KV * HEAD];
            attend(math, &query, &keys, &values, &mut out, split);
            for (row, score) in out.chunks_exact(HEAD).zip([1.0_f64, -1.0]) {
                let expected = 1.0 + 2.0 / (1.0 + (positions - 1) as f64 * (-score).exp());
                assert!(
                    row.iter().all(|&v| (f64::from(v) - expected).abs() <= 2e-6),
                    "positions={positions}, score={score}: {} != {expected}",
                    row[0],
                );
            }
        }
    }
}

#[cfg(test)]
#[test]
fn attention_score_retry_rounds_once_across_the_f32_range() {
    let tiny = f32::from_bits(1);
    let half_ulp_at_one = 2.0_f32.powi(-20);
    let half_ulp_at_max = 2.0_f32.powi(107);
    let cases = [
        ([f32::from_bits(8), 0.0, 0.0], [1.0, tiny, 0.0], 0.0),
        ([f32::from_bits(8), tiny, 0.0], [1.0, tiny, 0.0], tiny),
        ([16.0, half_ulp_at_one, 0.0], [1.0, 1.0, tiny], 1.0),
        (
            [16.0, half_ulp_at_one, tiny],
            [1.0, 1.0, tiny],
            1.0_f32.next_up(),
        ),
        (
            [f32::MAX, half_ulp_at_max, -tiny],
            [16.0, 1.0, tiny],
            f32::MAX,
        ),
        (
            [f32::MAX, half_ulp_at_max, 0.0],
            [16.0, 1.0, tiny],
            f32::INFINITY,
        ),
    ];
    for (query, keys, expected) in cases {
        for sign in [1.0, -1.0] {
            assert_eq!(
                attention_score_wide(&query.map(|x| x * sign), keys.into_iter()).to_bits(),
                (expected * sign).to_bits(),
                "{query:?}, {keys:?}, sign {sign}",
            );
        }
    }
    assert_eq!(
        attention_score_wide(&[f32::MAX; HEAD], [f32::MAX; HEAD].into_iter()),
        f32::INFINITY
    );
}

#[cfg(test)]
#[test]
fn attention_gate_preserves_products_when_sigmoid_underflows() {
    use half::f16;

    let gates = [0.0, -1.0, -87.0, -87.5, -90.0, -98.0, -104.0, -110.0];
    let mut query = [0.0; Q_PER_KV * 2 * HEAD];
    for head in query.chunks_exact_mut(2 * HEAD) {
        for (col, g) in head[HEAD..].iter_mut().enumerate() {
            *g = gates[col % gates.len()];
        }
    }
    let value = |col| if col % 2 == 0 { f16::MAX } else { f16::MIN };
    for (positions, split) in [(1, SplitKv::Off), (512, SplitKv::Serial)] {
        let keys = vec![f16::ZERO; positions * HEAD];
        let values: Vec<_> = (0..keys.len()).map(value).collect();
        for math in [Math::Scalar, Math::detected()] {
            let mut out = [0.0; Q_PER_KV * HEAD];
            attend(math, &query, &keys, &values, &mut out, split);
            for (col, got) in out.into_iter().enumerate() {
                let gate = f64::from(gates[col % gates.len()]);
                let expected = (value(col).to_f64() / (1.0 + (-gate).exp())) as f32;
                assert!(
                    got.to_bits().abs_diff(expected.to_bits()) <= 2,
                    "positions={positions}, gate={gate}, component={col}: {got} != {expected}"
                );
            }
        }
    }
}

#[cfg(test)]
#[test]
fn attention_preserves_values_when_the_softmax_weight_underflows() {
    use half::f16;

    const GAP: f32 = -107.0;
    let mut query = [0.0; Q_PER_KV * 2 * HEAD];
    for head in query.chunks_exact_mut(2 * HEAD) {
        head[0] = 16.0;
    }
    // Cover a low key arriving after the maximum, raising the online
    // maximum after a low key, and merging a tile with a lower maximum.
    for (positions, low, split) in [
        (2, 0..1, SplitKv::Off),
        (2, 1..2, SplitKv::Off),
        (32, 31..32, SplitKv::Off),
        (257, 0..128, SplitKv::Serial),
        (257, 256..257, SplitKv::Serial),
    ] {
        let mut keys = vec![f16::ZERO; positions * HEAD];
        let mut values = vec![f16::ZERO; positions * HEAD];
        let active = low.len();
        for slot in low {
            keys[slot * HEAD] = f16::from_f32(GAP);
            values[slot * HEAD] = f16::MAX;
            values[slot * HEAD + 1] = f16::MIN;
        }
        let weight = f64::from(GAP).exp();
        let expected = (0.5 * f16::MAX.to_f64() * weight * active as f64
            / ((positions - active) as f64 + active as f64 * weight)) as f32;
        assert!(expected > 0.0);
        for math in [Math::Scalar, Math::detected()] {
            let mut out = [f32::NAN; Q_PER_KV * HEAD];
            attend(math, &query, &keys, &values, &mut out, split);
            for row in out.chunks_exact(HEAD) {
                assert!(row[0] > 0.0 && row[0].to_bits().abs_diff(expected.to_bits()) <= 1);
                assert!(row[1] < 0.0 && row[1].to_bits().abs_diff((-expected).to_bits()) <= 1);
                assert!(row[2..].iter().all(|&v| v == 0.0));
            }
        }
    }
}

#[cfg(test)]
#[test]
fn attention_sums_half_cache_values_whose_weighted_products_round_to_zero() {
    use half::f16;

    const GAP: f32 = -116.0;
    let mut query = [0.0; Q_PER_KV * 2 * HEAD];
    for head in query.chunks_exact_mut(2 * HEAD) {
        head[0] = 16.0;
    }
    let weight = f64::from(GAP).exp();
    assert_eq!((weight * f16::MAX.to_f64()) as f32, 0.0);
    for (positions, split) in [(129, SplitKv::Off), (257, SplitKv::Serial)] {
        let mut keys = vec![f16::ZERO; positions * HEAD];
        let mut values = vec![f16::ZERO; positions * HEAD];
        for t in 1..positions {
            keys[t * HEAD] = f16::from_f32(GAP);
            values[t * HEAD] = f16::MAX;
            values[t * HEAD + 1] = f16::MIN;
        }
        let mass = (positions - 1) as f64 * weight;
        let expected = (0.5 * f16::MAX.to_f64() * mass / (1.0 + mass)) as f32;
        assert!(expected > 0.0);
        for math in [Math::Scalar, Math::detected()] {
            let mut out = [0.0; Q_PER_KV * HEAD];
            attend(math, &query, &keys, &values, &mut out, split);
            for row in out.chunks_exact(HEAD) {
                assert_eq!(row[..2], [expected, -expected], "positions={positions}");
                assert!(row[2..].iter().all(|&v| v == 0.0));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{
        BATCH, BLOCK, CacheElement, F32, Math, Q_PER_KV, ROW_TILE, Softmax, StateRow,
        finish_gdn_readout, gdn_innovation, gdn_row_wide,
    };
    use crate::model::{G_DIM, HEAD, ROTARY_PAIRS};
    use half::f16;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn norm_rotate(
        weight: &F32<'_>,
        head: &mut [f32; HEAD],
        phase: &[[f32; 2]; ROTARY_PAIRS],
    ) {
        let (scale, cutoff) = rms_scale_and_cutoff(head);
        if cutoff != 0 {
            Math::Avx2.norm_rotate_scaled::<true>(weight, head, phase, scale, cutoff);
            return;
        }
        const { assert!(HEAD.is_multiple_of(8) && ROTARY_PAIRS.is_multiple_of(8)) };
        let scale_vec = _mm256_set1_ps(scale);
        let magnitude = _mm256_set1_epi32(i32::MAX);
        let max_finite = _mm256_set1_epi32(f32::MAX.to_bits() as i32);
        let gain = weight.0[..HEAD * size_of::<f32>()].as_ptr().cast::<f32>();
        let x = head.as_mut_ptr();
        let pairs = phase.as_ptr().cast::<f32>();

        // SAFETY: Each vector stays in the bounded head, gain or phase array.
        // The gain bytes are little-endian F32 and the loads are unaligned.
        unsafe {
            let weighted = |i| {
                let normalized = _mm256_mul_ps(_mm256_loadu_ps(x.add(i)), scale_vec);
                _mm256_mul_ps(normalized, _mm256_loadu_ps(gain.add(i)))
            };
            for i in (0..ROTARY_PAIRS).step_by(8) {
                let real = weighted(i);
                let imag = weighted(i + ROTARY_PAIRS);
                let lo = _mm256_loadu_ps(pairs.add(2 * i));
                let hi = _mm256_loadu_ps(pairs.add(2 * i + 8));
                // Within-half shuffles give pair indices 0,1,4,5,2,3,6,7.
                // Swap the middle two groups of two floats to make them contiguous.
                let order =
                    |v| _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(v)));
                let cos = order(_mm256_shuffle_ps::<0x88>(lo, hi));
                let sin = order(_mm256_shuffle_ps::<0xdd>(lo, hi));
                // Keep the two products and the final add/subtract separately rounded.
                let re = _mm256_sub_ps(_mm256_mul_ps(real, cos), _mm256_mul_ps(imag, sin));
                let im = _mm256_add_ps(_mm256_mul_ps(real, sin), _mm256_mul_ps(imag, cos));
                let pair_magnitude = _mm256_max_epi32(
                    _mm256_and_si256(_mm256_castps_si256(real), magnitude),
                    _mm256_and_si256(_mm256_castps_si256(imag), magnitude),
                );
                let retry = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(
                    pair_magnitude,
                    max_finite,
                ))) as u32;
                let [re, im] = if retry == 0 {
                    [re, im]
                } else {
                    // __m256 has the same lane layout as [f32; 8].
                    let mut result = std::mem::transmute::<_, [[f32; 8]; 2]>([re, im]);
                    repair_rotary_lanes(
                        [&*x.add(i).cast(), &*x.add(i + ROTARY_PAIRS).cast()],
                        weight,
                        phase,
                        i,
                        scale,
                        retry,
                        &mut result,
                    );
                    std::mem::transmute(result)
                };
                _mm256_storeu_ps(x.add(i), re);
                _mm256_storeu_ps(x.add(i + ROTARY_PAIRS), im);
            }
            for i in (2 * ROTARY_PAIRS..HEAD).step_by(8) {
                _mm256_storeu_ps(x.add(i), weighted(i));
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn repair_rotary_lanes(
        [real, imag]: [&[f32; 8]; 2],
        weight: &F32<'_>,
        phase: &[[f32; 2]; ROTARY_PAIRS],
        start: usize,
        scale: f32,
        mut retry: u32,
        [out_real, out_imag]: &mut [[f32; 8]; 2],
    ) {
        while retry != 0 {
            let lane = retry.trailing_zeros() as usize;
            retry &= retry - 1;
            let pair = start + lane;
            [out_real[lane], out_imag[lane]] = super::rotate_gain_wide(
                [real[lane], imag[lane]],
                [weight.at(pair), weight.at(pair + ROTARY_PAIRS)],
                scale,
                phase[pair],
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn rms_scale_and_cutoff(input: &[f32]) -> (f32, u32) {
        let (blocks, tail) = input.as_chunks::<32>();
        let mut acc = [_mm256_setzero_ps(); 4];
        let minus_one = _mm256_set1_epi32(-1);
        let magnitude = _mm256_set1_epi32(i32::MAX);
        let mut minima = [minus_one; 4];
        for block in blocks {
            for ((acc, min), lanes) in acc
                .iter_mut()
                .zip(&mut minima)
                .zip(block.as_chunks::<8>().0)
            {
                // SAFETY: Each fixed-size chunk supplies eight F32 values.
                let value = unsafe { _mm256_loadu_ps(lanes.as_ptr()) };
                *acc = _mm256_fmadd_ps(value, value, *acc);
                // Order nonzero magnitudes by their bits. Subtracting one
                // moves either signed zero to the unsigned maximum.
                let bits = _mm256_and_si256(_mm256_castps_si256(value), magnitude);
                let key = _mm256_add_epi32(bits, minus_one);
                *min = _mm256_min_epu32(*min, key);
            }
        }
        let sum = reduce4(acc) + super::scalar_dot(tail, tail);
        let scale = super::rms_scale_from_sum(input, sum);
        let cutoff = super::tiny_norm_cutoff(scale);
        if cutoff == 0 {
            return (scale, 0);
        }
        let min = _mm256_min_epu32(
            _mm256_min_epu32(minima[0], minima[1]),
            _mm256_min_epu32(minima[2], minima[3]),
        );
        let limit = _mm256_set1_epi32(cutoff as i32);
        let at_least_limit = _mm256_cmpeq_epi32(_mm256_min_epu32(min, limit), limit);
        let wide = _mm256_movemask_epi8(at_least_limit) != -1
            || tail.iter().any(|&x| super::tiny_norm_input(x, cutoff));
        (scale, if wide { cutoff } else { 0 })
    }

    // These register-only helpers are inlined only into AVX2/FMA entry points.
    #[target_feature(enable = "avx2,fma")]
    fn sum(v: __m256) -> f32 {
        let half = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
        _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<0x55>(pair, pair)))
    }

    #[target_feature(enable = "avx2,fma")]
    fn reduce4(acc: [__m256; 4]) -> f32 {
        sum(_mm256_add_ps(
            _mm256_add_ps(acc[0], acc[1]),
            _mm256_add_ps(acc[2], acc[3]),
        ))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn dot<const SQUARE: bool>(x: &[f32], y: &[f32]) -> f32 {
        let mut acc = [_mm256_setzero_ps(); 4];
        let tail = x.len() / 32 * 32;
        for i in (0..tail).step_by(32) {
            for (j, acc) in acc.iter_mut().enumerate() {
                let at = i + 8 * j;
                // SAFETY: The vector's last lane is before tail, which bounds both inputs.
                let a = unsafe { _mm256_loadu_ps(x.as_ptr().add(at)) };
                let b = if SQUARE {
                    a
                } else {
                    unsafe { _mm256_loadu_ps(y.as_ptr().add(at)) }
                };
                *acc = _mm256_fmadd_ps(a, b, *acc);
            }
        }
        reduce4(acc) + super::scalar_dot(&x[tail..], &y[tail..])
    }

    #[target_feature(enable = "avx2,fma")]
    fn dot_pair(x: &[f32; BLOCK], a: &[f32; BLOCK], b: &[f32; BLOCK]) -> [f32; 2] {
        // Two rows reuse each input load without spilling the independent
        // accumulators, and keep the same FMA order as separate dot calls.
        let mut lhs = [_mm256_setzero_ps(); 4];
        let mut rhs = lhs;
        for i in (0..BLOCK).step_by(32) {
            for (j, (lhs, rhs)) in lhs.iter_mut().zip(&mut rhs).enumerate() {
                let at = i + 8 * j;
                // SAFETY: all three arrays contain BLOCK elements, a multiple of 32.
                unsafe {
                    let x = _mm256_loadu_ps(x.as_ptr().add(at));
                    *lhs = _mm256_fmadd_ps(x, _mm256_loadu_ps(a.as_ptr().add(at)), *lhs);
                    *rhs = _mm256_fmadd_ps(x, _mm256_loadu_ps(b.as_ptr().add(at)), *rhs);
                }
            }
        }
        // As in dot, add the empty scalar tail (+0.0).
        [reduce4(lhs) + 0.0, reduce4(rhs) + 0.0]
    }

    fn query_heads(q: &[f32]) -> [&[f32; HEAD]; Q_PER_KV] {
        // Each head's gate follows its query in the same activation row.
        let [[a, _], [b, _], [c, _], [d, _]] = q.as_chunks::<HEAD>().0.as_chunks::<2>().0 else {
            unreachable!("attention query group has four heads");
        };
        [a, b, c, d]
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn attention_leaf<T: CacheElement>(
        q: &[f32],
        keys: &[T],
        values: &[T],
        parts: &mut [Softmax; Q_PER_KV],
    ) {
        let queries @ [q0, q1, q2, q3] = query_heads(q);
        let mut k = [0.0; HEAD];
        let mut v = [0.0; HEAD];
        for (keys, values) in keys.chunks_exact(HEAD).zip(values.chunks_exact(HEAD)) {
            T::read(keys, &mut k);
            T::read(values, &mut v);
            let [a, b] = dot_pair(&k, q0, q1);
            let [c, d] = dot_pair(&k, q2, q3);
            for ((part, dot), q) in parts.iter_mut().zip([a, b, c, d]).zip(queries) {
                part.include::<T>(super::Math::Avx2, dot, q, &k, &v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn load_half(ptr: *const f16) -> __m256 {
        // SAFETY: The caller supplies at least eight readable f16 values.
        unsafe { _mm256_cvtph_ps(_mm_loadu_si128(ptr.cast())) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn dot_half_stream_pair<const START: usize>(
        key: &[f16; HEAD],
        heads: [&[f32; HEAD]; Q_PER_KV],
    ) -> [__m256; Q_PER_KV] {
        const { assert!(HEAD.is_multiple_of(32) && matches!(START, 0 | 16)) };
        let mut a = [_mm256_setzero_ps(); Q_PER_KV];
        let mut b = a;
        for at in (START..HEAD).step_by(32) {
            // SAFETY: Both eight-lane vectors fit in the same 32-value
            // block of the key and of each query head.
            unsafe {
                let x = load_half(key.as_ptr().add(at));
                let y = load_half(key.as_ptr().add(at + 8));
                for i in 0..Q_PER_KV {
                    let q = heads[i].as_ptr().add(at);
                    a[i] = _mm256_fmadd_ps(x, _mm256_loadu_ps(q), a[i]);
                    b[i] = _mm256_fmadd_ps(y, _mm256_loadu_ps(q.add(8)), b[i]);
                }
            }
        }
        std::array::from_fn(|i| _mm256_add_ps(a[i], b[i]))
    }

    // Keep the dot's vector register pressure separate from the value update.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn dot_half_heads(
        key: &[f16; HEAD],
        q0: &[f32; HEAD],
        q1: &[f32; HEAD],
        q2: &[f32; HEAD],
        q3: &[f32; HEAD],
    ) -> [f32; Q_PER_KV] {
        let heads = [q0, q1, q2, q3];
        // Reuse each converted key vector across all heads. Two passes
        // keep only two accumulation streams per head live at a time.
        let lo = dot_half_stream_pair::<0>(key, heads);
        let hi = dot_half_stream_pair::<16>(key, heads);
        // Match the independent AVX2 reduction, including its empty tail.
        std::array::from_fn(|i| sum(_mm256_add_ps(lo[i], hi[i])) + 0.0)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn attention_leaf_half(
        q: &[f32],
        keys: &[f16],
        values: &[f16],
        parts: &mut [Softmax; Q_PER_KV],
    ) {
        const { assert!(Q_PER_KV == 4) };
        let one = 1.0_f32.to_bits() as i32;
        let unit = _mm256_setr_epi32(one, 0, one, 0, one, 0, one, 0);
        let sign = i32::MIN;
        let check = _mm256_setr_epi32(-1, sign, -1, sign, -1, sign, -1, sign);
        let queries @ [q0, q1, q2, q3] = query_heads(q);
        for (k, v) in keys
            .as_chunks::<HEAD>()
            .0
            .iter()
            .zip(values.as_chunks::<HEAD>().0)
        {
            let dots = dot_half_heads(k, q0, q1, q2, q3);
            let weights = std::array::from_fn(|i| {
                parts[i].include_weights(dots[i], || {
                    super::attention_score_wide(queries[i], k.iter().map(|x| x.to_f32()))
                })
            });
            // The normal no-rescale case has unit old weights and no
            // negative log-weight codes. Test both with one vector.
            // SAFETY: `weights` contains four contiguous pairs of F32s.
            let codes = unsafe { _mm256_loadu_ps(weights.as_flattened().as_ptr()) };
            let different =
                _mm256_and_si256(_mm256_xor_si256(_mm256_castps_si256(codes), unit), check);
            if _mm256_testz_si256(different, different) != 0 {
                accumulate_half::<false>(parts, v, weights);
            } else if _mm256_movemask_ps(codes) != 0 {
                accumulate_half_tails(parts, v, weights);
            } else {
                accumulate_half::<true>(parts, v, weights);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn accumulate_half_tails(
        parts: &mut [Softmax; Q_PER_KV],
        value: &[f16; HEAD],
        weights: [[f32; 2]; Q_PER_KV],
    ) {
        let mut widened = [0.0; HEAD];
        f16::read(value, &mut widened);
        for (part, [old, new]) in parts.iter_mut().zip(weights) {
            Math::Avx2.accumulate(&mut part.acc, &widened, old, new, f16::ATTENTION_SCALE);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn accumulate_half<const RESCALE: bool>(
        parts: &mut [Softmax; Q_PER_KV],
        value: &[f16; HEAD],
        weights: [[f32; 2]; Q_PER_KV],
    ) {
        let [a, b, c, d] = parts;
        let old = weights.map(|w| _mm256_set1_ps(w[0]));
        let new = weights.map(|w| _mm256_set1_ps(w[1] * f16::ATTENTION_SCALE));
        for i in (0..HEAD).step_by(8) {
            // SAFETY: HEAD is a multiple of eight, and the accumulator rows are disjoint.
            unsafe {
                // Convert the value once and update all four query heads.
                let v = load_half(value.as_ptr().add(i));
                for (j, acc) in [&mut a.acc, &mut b.acc, &mut c.acc, &mut d.acc]
                    .into_iter()
                    .enumerate()
                {
                    let dst = acc.as_mut_ptr().add(i);
                    let prior = _mm256_loadu_ps(dst);
                    let prior = if RESCALE {
                        _mm256_mul_ps(prior, old[j])
                    } else {
                        prior
                    };
                    _mm256_storeu_ps(dst, _mm256_fmadd_ps(new[j], v, prior));
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn accumulate_tile<const FULL_BATCH: bool>(
        sums: &mut [[f32; BATCH]; ROW_TILE],
        weights: &[[f32; BLOCK]; ROW_TILE],
        inputs: &[f32],
        stride: usize,
        base: usize,
        batch: usize,
    ) {
        let [s0, s1, s2, s3] = sums;
        let [w0, w1, w2, w3] = weights;
        let live = if FULL_BATCH { BATCH } else { batch };
        for col in 0..live {
            let input = inputs[col * stride + base..]
                .first_chunk::<BLOCK>()
                .unwrap();
            let [a, b] = dot_pair(input, w0, w1);
            let [c, d] = dot_pair(input, w2, w3);
            s0[col] += a;
            s1[col] += b;
            s2[col] += c;
            s3[col] += d;
        }
    }

    #[cfg(test)]
    #[test]
    fn paired_tiles_match_independent_avx2_dots_bit_for_bit() {
        if !matches!(super::Math::detected(), super::Math::Avx2) {
            return;
        }
        const STRIDE: usize = 2 * BLOCK;
        let signal = |i: usize| {
            let bits = (i as u32).wrapping_mul(0x9e37_79b9);
            ((bits >> 12) as f32 - 524_288.0) / 513_433.0
        };
        let inputs: [f32; BATCH * STRIDE] = std::array::from_fn(signal);
        let weights =
            std::array::from_fn(|row| std::array::from_fn(|i| signal(3259 * row + 83 * i)));
        for batch in 2..=BATCH {
            let inputs = &inputs[..batch * STRIDE];
            let mut actual = [[-0.125; BATCH]; ROW_TILE];
            let mut expected = actual;
            for base in [0, BLOCK] {
                // SAFETY: detection above checked AVX2 and FMA.
                unsafe {
                    if batch == BATCH {
                        accumulate_tile::<true>(&mut actual, &weights, inputs, STRIDE, base, batch);
                    } else {
                        accumulate_tile::<false>(
                            &mut actual,
                            &weights,
                            inputs,
                            STRIDE,
                            base,
                            batch,
                        );
                    }
                }
                for (row, weights) in expected.iter_mut().zip(&weights) {
                    for (sum, input) in row.iter_mut().zip(inputs.chunks_exact(STRIDE)) {
                        *sum += super::Math::Avx2.dot(&input[base..][..BLOCK], weights);
                    }
                }
            }
            assert_eq!(
                actual.map(|row| row.map(f32::to_bits)),
                expected.map(|row| row.map(f32::to_bits)),
                "batch {batch}"
            );
        }
    }

    #[cfg(test)]
    #[test]
    fn shared_key_attention_matches_independent_dots_bit_for_bit() {
        use super::{CacheElement, Math, Q_PER_KV, Softmax, SplitKv, attend};
        use half::f16;

        if !matches!(Math::detected(), Math::Avx2) {
            return;
        }
        let signal = |i: usize, salt: u32| {
            let bits = (i as u32 ^ salt).wrapping_mul(0x9e37_79b9);
            ((bits >> 20) as f32 - 2048.0) / 2048.0
        };
        let q: [f32; Q_PER_KV * 2 * HEAD] = std::array::from_fn(|i| signal(i, 137));
        for positions in [1, 7, 31, 32, 129] {
            let keys: Vec<_> = (0..positions * HEAD)
                .map(|i| match i % 37 {
                    0 => f16::from_bits(1),
                    1 => f16::from_bits(0x8001),
                    _ => f16::from_f32(signal(i, 21)),
                })
                .collect();
            let values: Vec<_> = (0..positions * HEAD)
                .map(|i| match i % 41 {
                    0 => f16::from_bits(0x8000),
                    1 => f16::from_bits(1),
                    _ => f16::from_f32(signal(i, 311)),
                })
                .collect();
            let mut actual = [0.0; Q_PER_KV * HEAD];
            attend(Math::Avx2, &q, &keys, &values, &mut actual, SplitKv::Off);

            let mut expected = [0.0; Q_PER_KV * HEAD];
            for (head, out) in q
                .chunks_exact(2 * HEAD)
                .zip(expected.chunks_exact_mut(HEAD))
            {
                let mut part = Softmax::EMPTY;
                let mut k = [0.0; HEAD];
                let mut v = [0.0; HEAD];
                for (key, value) in keys.chunks_exact(HEAD).zip(values.chunks_exact(HEAD)) {
                    f16::read(key, &mut k);
                    f16::read(value, &mut v);
                    let q = &head[..HEAD];
                    part.include::<f16>(Math::Avx2, Math::Avx2.dot(q, &k), q, &k, &v);
                }
                part.finish::<f16>(&head[HEAD..], out);
            }
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn accumulate(acc: &mut [f32; HEAD], values: &[f32; HEAD], old: f32, new: f32) {
        let a = _mm256_set1_ps(old);
        let b = _mm256_set1_ps(new);
        for i in (0..HEAD).step_by(8) {
            // HEAD is a multiple of 8; destinations are exclusively borrowed.
            unsafe {
                let dst = acc.as_mut_ptr().add(i);
                let prev = _mm256_loadu_ps(dst);
                let v = _mm256_loadu_ps(values.as_ptr().add(i));
                let prev = if old == 1.0 {
                    prev
                } else {
                    _mm256_mul_ps(prev, a)
                };
                _mm256_storeu_ps(dst, _mm256_fmadd_ps(b, v, prev));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn gdn_rows<const COLD: bool>(
        rows: &mut [StateRow],
        q: &[f32; G_DIM],
        k: &[f32; G_DIM],
        values: &[f32],
        decay: f32,
        beta: f32,
        out: &mut [f32],
    ) {
        let decay = _mm256_set1_ps(decay);
        for ((row, &v), dst) in rows.iter_mut().zip(values).zip(out) {
            *dst = gdn_row::<COLD>(&mut row.0, q, k, v, decay, beta);
        }
    }

    // Inline only into the AVX2/FMA slab loop, which broadcasts decay once.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn gdn_row<const COLD: bool>(
        row: &mut [f32; G_DIM],
        q: &[f32; G_DIM],
        k: &[f32; G_DIM],
        v: f32,
        decay: __m256,
        beta: f32,
    ) -> f32 {
        let mut dot = [_mm256_setzero_ps(); 4];
        let mut delayed = [_mm256_setzero_ps(); G_DIM / 8];
        for (i, dest) in delayed.iter_mut().enumerate() {
            // row, q and k are all G_DIM wide; each access is within its row.
            let (s, k) = unsafe {
                let s = if COLD {
                    _mm256_setzero_ps()
                } else {
                    _mm256_loadu_ps(row.as_ptr().add(i * 8))
                };
                (s, _mm256_loadu_ps(k.as_ptr().add(i * 8)))
            };
            let d = _mm256_mul_ps(s, decay);
            dot[i % 4] = _mm256_fmadd_ps(d, k, dot[i % 4]);
            *dest = d;
        }
        let Some(delta) = gdn_innovation(v, reduce4(dot), beta) else {
            return gdn_row_wide::<COLD>(
                row,
                q,
                k,
                v,
                _mm_cvtss_f32(_mm256_castps256_ps128(decay)),
                beta,
            );
        };
        let delta = _mm256_set1_ps(delta);
        dot = [_mm256_setzero_ps(); 4];
        for (i, d) in delayed.into_iter().enumerate() {
            unsafe {
                let (k, q) = (
                    _mm256_loadu_ps(k.as_ptr().add(i * 8)),
                    _mm256_loadu_ps(q.as_ptr().add(i * 8)),
                );
                let s = _mm256_fmadd_ps(delta, k, d);
                _mm256_storeu_ps(row.as_mut_ptr().add(i * 8), s);
                dot[i % 4] = _mm256_fmadd_ps(s, q, dot[i % 4]);
            }
        }
        finish_gdn_readout(reduce4(dot), row, q)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{finish_gdn_readout, gdn_innovation, gdn_row_wide};
    use crate::model::{G_DIM, HEAD};
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) fn dot(x: &[f32], y: &[f32]) -> f32 {
        let mut acc = [vdupq_n_f32(0.0); 4];
        let tail = x.len() / 16 * 16;
        for i in (0..tail).step_by(16) {
            for (j, a) in acc.iter_mut().enumerate() {
                let (x, y) = unsafe {
                    (
                        vld1q_f32(x.as_ptr().add(i + 4 * j)),
                        vld1q_f32(y.as_ptr().add(i + 4 * j)),
                    )
                };
                *a = vfmaq_f32(*a, x, y);
            }
        }
        vaddvq_f32(vaddq_f32(
            vaddq_f32(acc[0], acc[1]),
            vaddq_f32(acc[2], acc[3]),
        )) + super::scalar_dot(&x[tail..], &y[tail..])
    }

    #[target_feature(enable = "neon")]
    pub(super) fn accumulate(acc: &mut [f32; HEAD], values: &[f32; HEAD], old: f32, new: f32) {
        for i in (0..HEAD).step_by(4) {
            unsafe {
                let dst = acc.as_mut_ptr().add(i);
                let previous = vld1q_f32(dst);
                let v = vld1q_f32(values.as_ptr().add(i));
                let previous = if old == 1.0 {
                    previous
                } else {
                    vmulq_n_f32(previous, old)
                };
                vst1q_f32(dst, vfmaq_n_f32(previous, v, new));
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) fn gdn_row<const COLD: bool>(
        row: &mut [f32; G_DIM],
        q: &[f32; G_DIM],
        k: &[f32; G_DIM],
        v: f32,
        decay: f32,
        beta: f32,
    ) -> f32 {
        let mut dot = [vdupq_n_f32(0.0); 4];
        let mut delayed = [vdupq_n_f32(0.0); G_DIM / 4];
        for (i, dest) in delayed.iter_mut().enumerate() {
            // Each access is contained in its G_DIM-wide row.
            let (s, k) = unsafe {
                let s = if COLD {
                    vdupq_n_f32(0.0)
                } else {
                    vld1q_f32(row.as_ptr().add(i * 4))
                };
                (s, vld1q_f32(k.as_ptr().add(i * 4)))
            };
            let d = vmulq_n_f32(s, decay);
            dot[i % 4] = vfmaq_f32(dot[i % 4], d, k);
            *dest = d;
        }
        let prediction = vaddvq_f32(vaddq_f32(
            vaddq_f32(dot[0], dot[1]),
            vaddq_f32(dot[2], dot[3]),
        ));
        let Some(delta) = gdn_innovation(v, prediction, beta) else {
            return gdn_row_wide::<COLD>(row, q, k, v, decay, beta);
        };
        dot = [vdupq_n_f32(0.0); 4];
        for (i, d) in delayed.into_iter().enumerate() {
            unsafe {
                let (k, q) = (
                    vld1q_f32(k.as_ptr().add(i * 4)),
                    vld1q_f32(q.as_ptr().add(i * 4)),
                );
                let s = vfmaq_n_f32(d, k, delta);
                vst1q_f32(row.as_mut_ptr().add(i * 4), s);
                dot[i % 4] = vfmaq_f32(dot[i % 4], s, q);
            }
        }
        let readout = vaddvq_f32(vaddq_f32(
            vaddq_f32(dot[0], dot[1]),
            vaddq_f32(dot[2], dot[3]),
        ));
        finish_gdn_readout(readout, row, q)
    }
}
