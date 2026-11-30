use std::sync::{Arc, Mutex, Weak};

use crate::Error;

pub(crate) const LAYERS: usize = 24;
pub(crate) const HIDDEN: usize = 1024;
pub(crate) const FFN: usize = 3584;
pub(crate) const G_HEADS: usize = 16;
pub(crate) const G_DIM: usize = 128;
pub(crate) const LINEAR: usize = G_HEADS * G_DIM;
pub(crate) const CONV: usize = 3 * LINEAR;
pub(crate) const Q_HEADS: usize = 8;
pub(crate) const KV_HEADS: usize = 2;
pub(crate) const HEAD: usize = 256;
pub(crate) const ROTARY_PAIRS: usize = 32;
pub(crate) const ROPE_BLOCK: usize = 64;
pub(crate) const ROPE_ANCHORS: usize = crate::MAX_CONTEXT / ROPE_BLOCK;
pub(crate) const EPS: f32 = 1e-6;

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    // Keep the exponential argument nonpositive on both sides. Select only
    // the numerator so the exponential and the division share one path.
    let e = (-x.abs()).exp();
    let numerator = if x >= 0.0 { 1.0 } else { e };
    numerator / (1.0 + e)
}

pub(crate) const SIGMOID_TAIL_THRESHOLD: f32 = -87.0;
const SILU_TINY_GATE_LIMIT: u32 = 0x0100_0000; // 2^-125

#[inline]
pub(crate) fn has_sigmoid_tail(gates: &[f32]) -> bool {
    // Use a reduction instead of short-circuiting so independent lanes can vectorize.
    gates
        .iter()
        .fold(false, |tail, &gate| tail | (gate < SIGMOID_TAIL_THRESHOLD))
}

#[inline]
fn silu_gate_is_tiny(gate: f32) -> bool {
    let magnitude = gate.to_bits() & 0x7fff_ffff;
    // Zero needs no recovery. A nonzero magnitude below 2^-125
    // can round to a subnormal before the gate is multiplied.
    magnitude.wrapping_sub(1) < SILU_TINY_GATE_LIMIT - 1
}

#[inline]
pub(crate) fn has_silu_product_edge(gates: &[f32]) -> bool {
    gates.iter().fold(false, |edge, &gate| {
        edge | (gate < SIGMOID_TAIL_THRESHOLD) | silu_gate_is_tiny(gate)
    })
}

#[inline]
pub(crate) fn sigmoid_product(value: f32, gate: f32) -> f32 {
    if gate < SIGMOID_TAIL_THRESHOLD {
        sigmoid_product_tail(value, gate)
    } else {
        value * sigmoid(gate)
    }
}

#[cold]
#[inline(never)]
fn sigmoid_product_tail(value: f32, gate: f32) -> f32 {
    // The denominator rounds to one. Multiply before narrowing, since
    // the exponential may be subnormal even when the product is normal.
    (f64::from(value) * f64::from(gate).exp()) as f32
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    if x < SIGMOID_TAIL_THRESHOLD {
        return silu_negative_tail(x);
    }
    silu_regular(x)
}

/// SiLU for inputs outside the widened negative tail.
#[inline]
pub(crate) fn silu_regular(x: f32) -> f32 {
    x * sigmoid(x)
}

#[cold]
#[inline(never)]
fn silu_negative_tail(x: f32) -> f32 {
    // SiLU's factor equals the gate, which lets us cap the tail early.
    // At -109 the product is already below half the smallest subnormal,
    // and only shrinks farther to the left. Leave -infinity nonfinite.
    if x <= -109.0 && x.is_finite() {
        return -0.0;
    }
    sigmoid_product_tail(x, x)
}

#[inline]
pub(crate) fn silu_product(x: f32, factor: f32) -> f32 {
    if x < SIGMOID_TAIL_THRESHOLD {
        silu_product_tail(x, factor)
    } else if silu_gate_is_tiny(x) {
        // The sigmoid rounds to 0.5. Do not round the half-gate before
        // applying the multiplier, which can restore a normal result.
        (f64::from(x) * (0.5 * f64::from(factor))) as f32
    } else {
        silu_regular(x) * factor
    }
}

#[cold]
#[inline(never)]
fn silu_product_tail(x: f32, factor: f32) -> f32 {
    // The denominator rounds to one, and two finite F32 inputs multiply
    // exactly in F64. Narrow only the final, scaled result.
    ((f64::from(x) * f64::from(factor)) * f64::from(x).exp()) as f32
}

#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

pub(crate) fn reserved<T>(buffer: &'static str, elements: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|source| Error::HostBufferAllocation {
            buffer,
            elements,
            source,
        })?;
    Ok(values)
}

pub(crate) fn filled<T: Clone>(
    buffer: &'static str,
    elements: usize,
    value: T,
) -> Result<Vec<T>, Error> {
    let mut values = reserved(buffer, elements)?;
    values.resize(elements, value);
    Ok(values)
}

pub(crate) struct Rope {
    // Each row has 32 consecutive (cos, sin) pairs. The anchor rows are followed
    // by the 64 local rows. This order is shared verbatim with Vulkan.
    rows: Vec<[[f32; 2]; ROTARY_PAIRS]>,
}

impl Rope {
    const ROW_COUNT: usize = ROPE_ANCHORS + ROPE_BLOCK;
    #[cfg(feature = "vulkan")]
    pub(crate) const BYTE_LEN: usize = Self::ROW_COUNT * size_of::<[[f32; 2]; ROTARY_PAIRS]>();

    /// Share the immutable table while a CPU model or a Vulkan upload needs it.
    /// The weak cache does not retain the table after its last user drops it.
    pub(crate) fn shared() -> Result<Arc<Self>, Error> {
        static CACHE: Mutex<Weak<Rope>> = Mutex::new(Weak::new());
        let mut cache = CACHE
            .lock()
            .map_err(|_| Error::BackendFailure("RoPE table cache lock was poisoned".into()))?;
        if let Some(table) = cache.upgrade() {
            return Ok(table);
        }
        let table = Arc::new(Self::new()?);
        *cache = Arc::downgrade(&table);
        Ok(table)
    }

    fn new() -> Result<Self, Error> {
        let mut rows = reserved("RoPE phase rows", Self::ROW_COUNT)?;
        let inv = std::array::from_fn::<_, ROTARY_PAIRS, _>(|i| {
            1e7f64.powf(-(i as f64) / ROTARY_PAIRS as f64)
        });
        for pos in (0..ROPE_ANCHORS)
            .map(|row| row * ROPE_BLOCK)
            .chain(0..ROPE_BLOCK)
        {
            rows.push(std::array::from_fn(|i| {
                let (sin, cos) = (pos as f64 * inv[i]).sin_cos();
                [cos as f32, sin as f32]
            }));
        }
        Ok(Self { rows })
    }

    pub(crate) fn at(&self, pos: usize) -> [[f32; 2]; ROTARY_PAIRS] {
        let anchor = &self.rows[pos / ROPE_BLOCK];
        let local = &self.rows[ROPE_ANCHORS + pos % ROPE_BLOCK];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX and FMA, including OS support for YMM state, were detected.
            return unsafe { compose_rope_fma(anchor, local) };
        }
        std::array::from_fn(|i| {
            let [a, b] = anchor[i];
            let [c, d] = local[i];
            [a.mul_add(c, -b * d), a.mul_add(d, b * c)]
        })
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn as_le_bytes(&self) -> &[u8] {
        let rows = self.rows.as_slice();
        // SAFETY: Nested arrays of initialized f32 have no padding, and the
        // crate only builds on little-endian hosts. The borrow covers the slice.
        unsafe { std::slice::from_raw_parts(rows.as_ptr().cast(), size_of_val(rows)) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
fn compose_rope_fma(
    anchor: &[[f32; 2]; ROTARY_PAIRS],
    local: &[[f32; 2]; ROTARY_PAIRS],
) -> [[f32; 2]; ROTARY_PAIRS] {
    use std::arch::x86_64::*;

    const { assert!(ROTARY_PAIRS.is_multiple_of(4)) };
    let mut out = [[0.0; 2]; ROTARY_PAIRS];
    for ((dst, a), b) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(anchor.as_chunks::<4>().0)
        .zip(local.as_chunks::<4>().0)
    {
        // SAFETY: Each chunk is eight contiguous f32s and the loads and store are unaligned.
        unsafe {
            let a = _mm256_loadu_ps(a.as_ptr().cast());
            let b = _mm256_loadu_ps(b.as_ptr().cast());
            let cross = _mm256_mul_ps(_mm256_movehdup_ps(a), _mm256_permute_ps::<0xb1>(b));
            // Alternate subtract and add for cos and sin; round the cross product
            // separately, as in the scalar mul_add expressions.
            let phase = _mm256_fmaddsub_ps(_mm256_moveldup_ps(a), b, cross);
            _mm256_storeu_ps(dst.as_mut_ptr().cast(), phase);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_preserves_the_negative_tail_and_silu_signed_zero() {
        // exp(+90) overflows in F32, but the sigmoid at -90 is still nonzero.
        let tail = sigmoid(-90.0);
        assert!(tail > 0.0 && tail.is_subnormal());
        assert_eq!(sigmoid(f32::NEG_INFINITY), 0.0);
        assert_eq!(sigmoid(f32::INFINITY), 1.0);
        assert!(sigmoid(f32::NAN).is_nan());
        assert_eq!(silu(-0.0).to_bits(), (-0.0_f32).to_bits());
    }

    #[test]
    fn silu_keeps_representable_outputs_below_the_sigmoid_range() {
        for x in [
            -87.5_f32,
            -90.0,
            -91.0,
            -93.0,
            -100.0,
            -104.0,
            -108.0,
            -109.0,
            -f32::MAX,
        ] {
            let wide = f64::from(x);
            let expected = (wide / (1.0 + (-wide).exp())) as f32;
            assert_eq!(silu(x).to_bits(), expected.to_bits(), "SiLU({x})");
        }
        assert!(silu(f32::NEG_INFINITY).is_nan());
    }

    #[test]
    fn scaled_silu_keeps_the_negative_tail_until_after_the_product() {
        for x in [-87.5_f32, -90.0, -104.0, -120.0, -176.0, -195.0, -200.0] {
            for factor in [1.0, 1e-10, 1e20, f32::MAX, -f32::MAX, -0.0] {
                let gate = f64::from(x);
                let expected = ((gate / (1.0 + (-gate).exp())) * f64::from(factor)) as f32;
                assert_eq!(silu_product(x, factor).to_bits(), expected.to_bits());
            }
        }
        assert!(silu_product(f32::NEG_INFINITY, 1.0).is_nan());
        assert!(!silu_product(-120.0, f32::INFINITY).is_finite());
        assert!(silu_product(-120.0, f32::NAN).is_nan());
    }

    #[test]
    fn scaled_silu_does_not_round_a_tiny_gate_before_multiplication() {
        for magnitude in [1, 3, 0x007f_ffff, 0x0080_0001, 0x00ff_ffff, 0x0100_0000] {
            for sign in [0, 0x8000_0000] {
                let gate = f32::from_bits(magnitude | sign);
                for factor in [f32::MAX, -f32::MAX, 0.75, 0.0, -0.0] {
                    let x = f64::from(gate);
                    let expected = (x / (1.0 + (-x).exp()) * f64::from(factor)) as f32;
                    assert_eq!(
                        silu_product(gate, factor).to_bits(),
                        expected.to_bits(),
                        "{gate:e} with factor {factor:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn host_buffer_overflow_retains_context_and_original_error() {
        use std::error::Error as _;

        let error = filled("test state", usize::MAX, 0_u32).unwrap_err();
        assert!(matches!(
            error,
            Error::HostBufferAllocation {
                buffer: "test state",
                elements: usize::MAX,
                ..
            }
        ));
        assert!(
            error
                .source()
                .is_some_and(|source| source.is::<std::collections::TryReserveError>())
        );
    }

    #[test]
    fn blocked_rope_preserves_long_position_phase() {
        let rope = Rope::shared().unwrap();
        for pos in [0, 63, 64, 8191, 32768, 262143] {
            for (i, [c, s]) in rope.at(pos).into_iter().enumerate() {
                let (sin, cos) = (pos as f64 * 1e7f64.powf(-(i as f64) / 32.0)).sin_cos();
                assert!((c as f64 - cos).abs() < 2e-7, "cos {pos} {i}");
                assert!((s as f64 - sin).abs() < 2e-7, "sin {pos} {i}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_rope_matches_scalar_phase_at_every_position() {
        if !std::arch::is_x86_feature_detected!("avx")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return;
        }
        let rope = Rope::shared().unwrap();
        for pos in 0..crate::MAX_CONTEXT {
            let anchor = &rope.rows[pos / ROPE_BLOCK];
            let local = &rope.rows[ROPE_ANCHORS + pos % ROPE_BLOCK];
            for (i, (pair, (&[a, b], &[c, d]))) in rope
                .at(pos)
                .into_iter()
                .zip(anchor.iter().zip(local))
                .enumerate()
            {
                let expected = [a.mul_add(c, -(b * d)), a.mul_add(d, b * c)];
                assert_eq!(
                    pair.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "{pos}:{i}"
                );
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_phase_bytes_follow_shader_indices_at_block_boundaries() {
        let rope = Rope::shared().unwrap();
        let (pairs, remainder) = rope.as_le_bytes().as_chunks::<8>();
        assert!(remainder.is_empty());
        for (pos, dim) in [(0, 0), (63, 31), (64, 0), (262_143, 31)] {
            let anchor = (pos >> 6) * 32 + dim;
            let local = (4096 + (pos & 63)) * 32 + dim;
            let inv = 1e7f64.powf(-(dim as f64) / 32.0);
            for (pair, position) in [(anchor, pos & !63), (local, pos & 63)] {
                let (sin, cos) = (position as f64 * inv).sin_cos();
                let expected = [(cos as f32).to_le_bytes(), (sin as f32).to_le_bytes()];
                assert_eq!(pairs[pair].as_slice(), expected.as_flattened());
            }
        }
    }

    #[test]
    fn overlapping_loads_share_phase_storage() {
        let first = Rope::shared().unwrap();
        let second = std::thread::spawn(Rope::shared).join().unwrap().unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }
}
