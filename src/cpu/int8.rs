use super::super::exact::{ExactProducts, projection_result};
use super::{BLOCK, Kind, Q4_BYTES, Q6_BYTES, f16, q4_group, q6_group, x86};
use crate::model::{FFN, HIDDEN};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

const GROUP: usize = 32;

// The nearest F32 value of MAX / 127 rounds up enough that decoding code
// 127 overflows. Bound the scale so a unit-weight projection stays finite.
const MAX_ACTIVATION_SCALE: f32 = (f32::MAX / 127.0).next_down();
// Below this maximum, both the inputs and the rounded scale fit in i32
// counts of 2^-149; the scale's count is also its F32 bit pattern.
const TINY_PACK_LIMIT: u32 = (254.0 * f32::MIN_POSITIVE).to_bits();

#[derive(Clone, Copy)]
struct Group {
    scale: f32,
    q6_offsets: [i32; 2],
    sum: i32,
}

impl Group {
    const ZERO: Self = Self {
        scale: 0.0,
        q6_offsets: [0; 2],
        sum: 0,
    };
}

pub(in crate::cpu) struct Quantized {
    codes: [MaybeUninit<[i8; GROUP]>; FFN / GROUP],
    groups: [MaybeUninit<Group>; FFN / GROUP],
    len: usize,
}

impl Quantized {
    pub(in crate::cpu) const EMPTY: Self = Self {
        codes: [MaybeUninit::uninit(); FFN / GROUP],
        groups: [MaybeUninit::uninit(); FFN / GROUP],
        len: 0,
    };

    #[inline]
    fn parts(&self) -> (&[[i8; GROUP]], &[Group]) {
        let count = self.len / GROUP;
        // SAFETY: Both prefixes are initialized before publishing len.
        unsafe {
            (
                self.codes[..count].assume_init_ref(),
                self.groups[..count].assume_init_ref(),
            )
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn set_avx2(&mut self, x: &[f32]) {
        assert!(matches!(x.len(), BLOCK | HIDDEN | 2048 | FFN));
        for ((src, dst), group) in x
            .as_chunks::<GROUP>()
            .0
            .iter()
            .zip(&mut self.codes)
            .zip(&mut self.groups)
        {
            // SAFETY: The chunk types guarantee room for all loads and stores.
            group.write(unsafe { pack_group(src, dst) });
        }
        self.len = x.len();
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack_group(src: &[f32; GROUP], dst: &mut MaybeUninit<[i8; GROUP]>) -> Group {
    let values = [0, 8, 16, 24].map(|offset| unsafe { _mm256_loadu_ps(src.as_ptr().add(offset)) });
    let raw = values.map(|value| _mm256_castps_si256(value));
    // Magnitude bits keep NaNs above every finite value in the reduction.
    let abs = raw.map(|value| _mm256_and_si256(value, _mm256_set1_epi32(i32::MAX)));
    let [a, b, c, d] = abs;
    let max = _mm256_max_epu32(_mm256_max_epu32(a, b), _mm256_max_epu32(c, d));
    let max = _mm_max_epu32(
        _mm256_castsi256_si128(max),
        _mm256_extracti128_si256::<1>(max),
    );
    let max = _mm_max_epu32(max, _mm_shuffle_epi32::<0x4e>(max));
    let max = _mm_max_epu32(max, _mm_shuffle_epi32::<0xb1>(max));
    let max = _mm_cvtsi128_si32(max) as u32;
    if max == 0 || max > f32::MAX.to_bits() {
        dst.write([0; GROUP]);
        // Propagate nonfinite input through the dot to the logits boundary.
        return Group {
            scale: if max == 0 { 0.0 } else { f32::NAN },
            ..Group::ZERO
        };
    }
    let (scale, [a, b, c, d]) = if max < TINY_PACK_LIMIT {
        pack_tiny_group(max, abs, raw)
    } else {
        let scale = (f32::from_bits(max) / 127.0).min(MAX_ACTIVATION_SCALE);
        let dx = _mm256_set1_ps(scale);
        // Rust requires MXCSR's default round-to-nearest-even mode.
        let codes = values.map(|value| _mm256_cvtps_epi32(_mm256_div_ps(value, dx)));
        (scale, codes)
    };
    let lo = _mm256_packs_epi32(a, b);
    let hi = _mm256_packs_epi32(c, d);
    // The lane-local packs interleave four-byte runs. Restore row order,
    // saturating to symmetric codes even when a tiny scale rounded down.
    let codes = _mm256_permutevar8x32_epi32(
        _mm256_packs_epi16(lo, hi),
        _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7),
    );
    let codes = _mm256_max_epi8(codes, _mm256_set1_epi8(-127));
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), codes) };

    // Bias signed bytes for the unsigned eight-byte sums, then unbias
    // each half. Q6 subtracts its zero point once per half of the group.
    let biased = _mm256_xor_si256(codes, _mm256_set1_epi8(-128));
    let sums = _mm256_sad_epu8(biased, _mm256_setzero_si256());
    let sums = _mm256_add_epi32(sums, _mm256_srli_si256::<8>(sums));
    let lo = _mm_cvtsi128_si32(_mm256_castsi256_si128(sums)) - 16 * 128;
    let hi = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(sums)) - 16 * 128;
    Group {
        scale,
        q6_offsets: [32 * lo, 32 * hi],
        sum: lo + hi,
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack_tiny_group(max: u32, abs: [__m256i; 4], raw: [__m256i; 4]) -> (f32, [__m256i; 4]) {
    // Through 190 units, rounding max / 127 and clamping to at least
    // one unit gives scale 1. The caller already saturates the codes.
    if max <= 190 {
        return (
            f32::from_bits(1),
            std::array::from_fn(|i| _mm256_sign_epi32(abs[i], raw[i])),
        );
    }
    let max_units = match max >> 23 {
        0 => max,
        e => ((max & 0x007f_ffff) | 0x0080_0000) << (e - 1),
    };
    let scale = (max_units + 63) / 127;
    let scale_units = _mm256_set1_epi32(scale as i32);
    let recip = _mm256_rcp_ps(_mm256_set1_ps(scale as f32));
    let one = _mm256_set1_epi32(1);
    let zero = _mm256_setzero_si256();
    let codes = std::array::from_fn(|i| {
        let magnitude = abs[i];
        let exponent = _mm256_srli_epi32::<23>(magnitude);
        let hidden = _mm256_and_si256(
            _mm256_cmpgt_epi32(exponent, zero),
            _mm256_set1_epi32(0x0080_0000),
        );
        let mantissa = _mm256_or_si256(
            _mm256_and_si256(magnitude, _mm256_set1_epi32(0x007f_ffff)),
            hidden,
        );
        let units = _mm256_sllv_epi32(
            mantissa,
            _mm256_sub_epi32(_mm256_max_epi32(exponent, one), one),
        );
        // Both integer operands fit exactly in F32. The ratio is at most
        // 158.5, and RCPPS's relative error is at most 1.5 * 2^-12.
        // Truncating the estimate therefore lands within one code of
        // the nearest integer. Resolve that last step with exact integers.
        let q = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(units), recip));
        let r = _mm256_sub_epi32(units, _mm256_mullo_epi32(q, scale_units));
        let limit = _mm256_sub_epi32(scale_units, _mm256_and_si256(q, one));
        let adjust = _mm256_cmpgt_epi32(_mm256_abs_epi32(_mm256_add_epi32(r, r)), limit);
        let signed_step = _mm256_sign_epi32(one, r);
        let nearest = _mm256_add_epi32(q, _mm256_and_si256(adjust, signed_step));
        _mm256_sign_epi32(nearest, raw[i])
    });
    (f32::from_bits(scale), codes)
}

#[cfg(any(test, feature = "lab"))]
pub(in crate::cpu) struct BatchDot {
    dot: IntegerDot,
    tokens: Vec<Quantized>,
}

#[cfg(any(test, feature = "lab"))]
impl BatchDot {
    pub(in crate::cpu) fn new(capacity: usize) -> Result<Self, crate::Error> {
        let dot = IntegerDot::avx2().ok_or_else(|| {
            crate::Error::BackendUnavailable("tiled integer prefill requires AVX2".into())
        })?;
        let mut tokens = crate::model::reserved("CPU packed activation", capacity)?;
        tokens.resize_with(capacity, || Quantized::EMPTY);
        Ok(Self { dot, tokens })
    }

    pub(in crate::cpu) fn prepare(&mut self, x: &[f32], k: usize) -> PreparedBatch<'_> {
        debug_assert_eq!(x.len() % k, 0);
        let tokens = &mut self.tokens[..x.len() / k];
        for (token, values) in tokens.iter_mut().zip(x.chunks_exact(k)) {
            self.dot.pack_into(values, token);
        }
        PreparedBatch(tokens)
    }
}

#[cfg(any(test, feature = "lab"))]
#[derive(Clone, Copy)]
pub(in crate::cpu) struct PreparedBatch<'a>(&'a [Quantized]);

#[cfg(any(test, feature = "lab"))]
impl<'a> PreparedBatch<'a> {
    #[cfg(feature = "lab")]
    pub(in crate::cpu) fn suffix(self, first: usize) -> Self {
        Self(&self.0[first..])
    }

    #[cfg(feature = "lab")]
    pub(in crate::cpu) fn single(self) -> Option<&'a Quantized> {
        match self.0 {
            [x] => Some(x),
            _ => None,
        }
    }

    pub(in crate::cpu) fn exact_row(self, kind: Kind, row: &[u8], col: usize) -> ExactProducts {
        // SAFETY: BatchDot requires AVX2. The row decoder reads complete
        // blocks and groups only.
        unsafe { exact_packed_row(kind, row, &self.0[col]) }
    }

    pub(in crate::cpu) fn tile<const M: usize, const N: usize>(
        self,
        kind: Kind,
        rows: [&[u8]; M],
        accum: &mut [[f32; N]],
        recover: bool,
    ) {
        let k = self.0[0].len;
        assert!(self.0.len() <= N && accum.len() <= M);
        debug_assert!(self.0.iter().all(|x| x.len == k));
        // These cells are complete dot products, not additions to prior tiles.
        debug_assert!(
            accum
                .iter()
                .all(|row| row[..self.0.len()].iter().all(|&x| x == 0.0))
        );
        assert!(
            rows[..accum.len()]
                .iter()
                .all(|row| row.len() == k / BLOCK * kind.block_bytes())
        );
        // BatchDot checked AVX2. Select scale decoding once for the tile,
        // not for each weight block.
        let f16c = std::is_x86_feature_detected!("f16c");
        unsafe {
            match (kind, f16c) {
                (Kind::Q4, true) if std::is_x86_feature_detected!("fma") => {
                    avx2_f16c_fma_q4_tile(rows, self.0, accum)
                }
                (Kind::Q4, true) => avx2_f16c_tile::<false, M, N>(rows, self.0, accum),
                (Kind::Q6, true) => avx2_f16c_tile::<true, M, N>(rows, self.0, accum),
                (Kind::Q4, false) => avx2_tile::<false, M, N>(rows, self.0, accum),
                (Kind::Q6, false) => avx2_tile::<true, M, N>(rows, self.0, accum),
                (Kind::F32, _) => unreachable!(),
            }
        }
        if recover {
            for (row, sums) in rows.into_iter().zip(accum) {
                let sums = &mut sums[..self.0.len()];
                if sums
                    .iter()
                    .fold(false, |bad, value| bad | !value.is_finite())
                {
                    for (col, sum) in sums.iter_mut().enumerate() {
                        if !sum.is_finite() {
                            *sum = self.exact_row(kind, row, col).into_f32(0);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::cpu) struct IntegerDot {
    vnni: bool,
    f16c: bool,
    fma: bool,
}

impl IntegerDot {
    pub(in crate::cpu) fn avx2() -> Option<Self> {
        if !std::is_x86_feature_detected!("avx2") {
            return None;
        }
        Some(Self {
            vnni: false,
            f16c: std::is_x86_feature_detected!("f16c"),
            fma: std::is_x86_feature_detected!("fma"),
        })
    }

    pub(in crate::cpu) fn vnni() -> Option<Self> {
        let avx2 = Self::avx2()?;
        std::is_x86_feature_detected!("avxvnni").then_some(Self { vnni: true, ..avx2 })
    }

    #[cfg(feature = "lab")]
    pub(in crate::cpu) fn variant(&self) -> &'static str {
        if self.vnni {
            "avx-vnni-int8"
        } else {
            "avx2-int8"
        }
    }

    #[inline]
    pub(in crate::cpu) fn pack_into<'a>(self, x: &[f32], dst: &'a mut Quantized) -> &'a Quantized {
        // SAFETY: Both IntegerDot constructors check AVX2.
        unsafe { dst.set_avx2(x) };
        dst
    }

    #[inline]
    pub(in crate::cpu) fn row(
        &self,
        kind: Kind,
        packed_row: &[u8],
        x: &Quantized,
        residual: Option<f32>,
    ) -> f32 {
        projection_result(self.raw_row(kind, packed_row, x), residual, || {
            self.exact_row(kind, packed_row, x)
        })
    }

    #[inline]
    pub(in crate::cpu) fn raw_row(&self, kind: Kind, packed_row: &[u8], x: &Quantized) -> f32 {
        assert!(matches!(kind, Kind::Q4 | Kind::Q6));
        assert_eq!(packed_row.len(), x.len / BLOCK * kind.block_bytes());
        match kind {
            Kind::Q4 => self.raw_row_kind::<false>(packed_row, x),
            Kind::Q6 => self.raw_row_kind::<true>(packed_row, x),
            Kind::F32 => unreachable!(),
        }
    }

    #[cold]
    pub(in crate::cpu) fn exact_row(
        &self,
        kind: Kind,
        packed: &[u8],
        x: &Quantized,
    ) -> ExactProducts {
        // SAFETY: Both constructors require AVX2. The row decoder reads
        // complete blocks and groups only.
        unsafe { exact_packed_row(kind, packed, x) }
    }

    #[inline]
    fn raw_row_kind<const Q6: bool>(&self, packed: &[u8], x: &Quantized) -> f32 {
        // Constructors check every ISA feature used by the selected entry point.
        unsafe {
            if !Q6 && self.f16c && self.fma {
                return if self.vnni {
                    vnni_f16c_fma_q4_row(packed, x)
                } else {
                    avx2_f16c_fma_q4_row(packed, x)
                };
            }
            match (self.vnni, self.f16c) {
                (true, true) => vnni_f16c_row::<Q6>(packed, x),
                (true, false) => vnni_row::<Q6>(packed, x),
                (false, true) => avx2_f16c_row::<Q6>(packed, x),
                (false, false) => avx2_row::<Q6>(packed, x),
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_row<const Q6: bool>(packed: &[u8], x: &Quantized) -> f32 {
    unsafe { row::<Q6, false, false, false>(packed, x) }
}

#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_row<const Q6: bool>(packed: &[u8], x: &Quantized) -> f32 {
    unsafe { row::<Q6, true, false, false>(packed, x) }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn avx2_f16c_row<const Q6: bool>(packed: &[u8], x: &Quantized) -> f32 {
    unsafe { row::<Q6, false, true, false>(packed, x) }
}

#[target_feature(enable = "avx2,avxvnni,f16c")]
unsafe fn vnni_f16c_row<const Q6: bool>(packed: &[u8], x: &Quantized) -> f32 {
    unsafe { row::<Q6, true, true, false>(packed, x) }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn avx2_f16c_fma_q4_row(packed: &[u8], x: &Quantized) -> f32 {
    unsafe { row::<false, false, true, true>(packed, x) }
}

#[target_feature(enable = "avx2,avxvnni,f16c,fma")]
unsafe fn vnni_f16c_fma_q4_row(packed: &[u8], x: &Quantized) -> f32 {
    unsafe { row::<false, true, true, true>(packed, x) }
}

#[inline(always)]
unsafe fn dot4<const VNNI: bool>(q: __m256i, x: __m256i, ones: __m256i) -> __m256i {
    unsafe {
        if VNNI {
            _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q, x)
        } else {
            // maddubs has saturation, but even two maximal signed products
            // have magnitude <= 2 * 63 * 127 = 16002, well within i16.
            _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), ones)
        }
    }
}

#[inline(always)]
unsafe fn sum4(v: __m128i) -> i32 {
    unsafe {
        let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0x4e>(v));
        _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32::<0xb1>(v)))
    }
}

#[derive(Clone, Copy)]
struct WeightGroup {
    codes: __m256i,
    scales: [f32; 2],
}

#[inline(always)]
unsafe fn block_scales<const Q6: bool, const F16C: bool>(block: &[u8]) -> [f32; 2] {
    if F16C {
        unsafe { x86::block_scales::<Q6>(block) }
    } else {
        // The caller has already selected the software route; don't invoke
        // the half crate's runtime feature check on each scale.
        let bits = x86::block_scale_bits::<Q6>(block);
        [
            f16::from_bits(bits as u16).to_f32_const(),
            f16::from_bits((bits >> 16) as u16).to_f32_const(),
        ]
    }
}

#[inline(always)]
unsafe fn weight_group<const Q6: bool>(block: &[u8], g: usize, [d, dm]: [f32; 2]) -> WeightGroup {
    // g < 8 selects one in-bounds 32-byte group from each packed code plane.
    unsafe {
        if Q6 {
            let g16 = g * 2;
            let (lo, hi, ls, hs, s0) = q6_group(block, g16);
            let low = _mm256_loadu_si256(block.as_ptr().add(lo).cast());
            let high = _mm256_loadu_si256(block.as_ptr().add(hi).cast());
            let low = _mm256_and_si256(
                _mm256_srl_epi16(low, _mm_cvtsi32_si128(ls as i32)),
                _mm256_set1_epi8(15),
            );
            let high = _mm256_and_si256(
                _mm256_srl_epi16(high, _mm_cvtsi32_si128(hs as i32)),
                _mm256_set1_epi8(3),
            );
            WeightGroup {
                codes: _mm256_or_si256(low, _mm256_slli_epi16::<4>(high)),
                scales: [s0, f32::from(block[192 + g16 + 1] as i8)],
            }
        } else {
            let (lo, shift, s, m) = q4_group(block, g);
            let low = _mm256_loadu_si256(block.as_ptr().add(lo).cast());
            WeightGroup {
                codes: _mm256_and_si256(
                    _mm256_srl_epi16(low, _mm_cvtsi32_si128(shift as i32)),
                    _mm256_set1_epi8(15),
                ),
                scales: [d * s, dm * m],
            }
        }
    }
}

#[inline(always)]
unsafe fn q6_coefficient(dot: __m256i, scales: __m128, d: f32, meta: &Group) -> f32 {
    unsafe {
        // Each 128-bit lane reduces one 16-code half; only then put
        // the two results side by side for the corrections and scales.
        let pairs = _mm256_add_epi32(dot, _mm256_shuffle_epi32::<0x4e>(dot));
        let halves = _mm256_add_epi32(pairs, _mm256_shuffle_epi32::<0xb1>(pairs));
        let sums = _mm_unpacklo_epi32(
            _mm256_castsi256_si128(halves),
            _mm256_extracti128_si256::<1>(halves),
        );
        // q6_offsets contains exactly the eight bytes this load reads.
        let offsets = _mm_loadl_epi64(meta.q6_offsets.as_ptr().cast());
        let corrected = _mm_cvtepi32_ps(_mm_sub_epi32(sums, offsets));
        // Combine the integer products exactly in F32: their full sum
        // is bounded by 32 * 127 * 32 * 128 < 2^24. Apply the activation
        // scale last so multiplying two scales cannot overflow or round
        // a small, nonzero contribution to zero before the dot is used.
        let products = _mm_mul_ps(scales, corrected);
        let dot = _mm_cvtss_f32(_mm_add_ss(
            products,
            _mm_shuffle_ps::<0x55>(products, products),
        ));
        d * dot
    }
}

#[inline(always)]
fn q4_difference(scale: f32, min: f32, dot: f32, sum: f32) -> f32 {
    // Kahan's difference of products: recover the minimum's rounding
    // error so it cannot hide a small residual after cancellation.
    let minimum = min * sum;
    let difference = scale.mul_add(dot, -minimum);
    difference + (-min).mul_add(sum, minimum)
}

#[inline(always)]
unsafe fn group_coefficient<const Q6: bool>(
    w: WeightGroup,
    d: f32,
    x: __m256i,
    meta: &Group,
    ones: __m256i,
) -> f32 {
    unsafe {
        let dot = dot4::<false>(w.codes, x, ones);
        if Q6 {
            let scales = _mm_setr_ps(w.scales[0], w.scales[1], 0.0, 0.0);
            q6_coefficient(dot, scales, d, meta)
        } else {
            let low = _mm256_castsi256_si128(dot);
            let high = _mm256_extracti128_si256::<1>(dot);
            let dot = sum4(_mm_add_epi32(low, high));
            // sum((d*s*q - dm*m) * dx*xq) = dx * (d*s*dot(q,xq) - dm*m*sum(xq)).
            q4_difference(w.scales[0], w.scales[1], dot as f32, meta.sum as f32)
        }
    }
}

#[cold]
unsafe fn exact_packed_row(kind: Kind, packed: &[u8], x: &Quantized) -> ExactProducts {
    // SAFETY: The caller checked AVX2. The decoder uses full chunks only.
    unsafe {
        match kind {
            Kind::Q4 => exact_integer_row::<false>(packed, x),
            Kind::Q6 => exact_integer_row::<true>(packed, x),
            Kind::F32 => unreachable!(),
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn exact_integer_row<const Q6: bool>(packed: &[u8], x: &Quantized) -> ExactProducts {
    const GROUPS: usize = BLOCK / GROUP;
    let mut sum = ExactProducts::default();
    let ones = _mm256_set1_epi16(1);
    let (codes, groups) = x.parts();
    let stride = if Q6 { Q6_BYTES } else { Q4_BYTES };
    for ((block, codes), groups) in packed
        .chunks_exact(stride)
        .zip(codes.as_chunks::<GROUPS>().0)
        .zip(groups.as_chunks::<GROUPS>().0)
    {
        // SAFETY: Every full block and activation group has its validated length.
        unsafe {
            let scales = block_scales::<Q6, false>(block);
            for (g, (codes, meta)) in codes.iter().zip(groups).enumerate() {
                let w = weight_group::<Q6>(block, g, scales);
                let x = _mm256_loadu_si256(codes.as_ptr().cast());
                let coefficient = group_coefficient::<Q6>(w, scales[0], x, meta, ones);
                // Keep the two F32 factors intact until the full row can cancel.
                sum.add(coefficient, meta.scale);
            }
        }
    }
    sum
}

#[inline(always)]
unsafe fn q6_plane<const LOW: i32, const HIGH: i32, const VNNI: bool>(
    total: &mut f32,
    [lo, hi]: [__m256i; 2],
    scales: __m128,
    d: f32,
    (codes, meta): (&[i8; GROUP], &Group),
    ones: __m256i,
) {
    unsafe {
        let weights = x86::q6_unsigned_codes::<LOW, HIGH>(lo, hi);
        let x = _mm256_loadu_si256(codes.as_ptr().cast());
        *total += meta.scale * q6_coefficient(dot4::<VNNI>(weights, x, ones), scales, d, meta);
    }
}

#[inline(always)]
unsafe fn q6_row<const VNNI: bool, const F16C: bool>(packed: &[u8], x: &Quantized) -> f32 {
    unsafe {
        let mut total = 0.0_f32;
        let ones = _mm256_set1_epi16(1);
        let (codes, groups) = x.parts();
        for ((block, codes), groups) in packed
            .as_chunks::<Q6_BYTES>()
            .0
            .iter()
            .zip(codes.as_chunks::<{ BLOCK / GROUP }>().0)
            .zip(groups.as_chunks::<{ BLOCK / GROUP }>().0)
        {
            let [d, _] = block_scales::<true, F16C>(block);
            let scales = block[192..208].as_chunks::<8>().0;
            for (half, ((codes, meta), scales)) in codes
                .as_chunks::<4>()
                .0
                .iter()
                .zip(groups.as_chunks::<4>().0)
                .zip(scales)
                .enumerate()
            {
                let [lo0, lo1, hi] = x86::q6_half(block, half);
                let scales = x86::q6_scales(scales);
                let s0 = _mm256_castps256_ps128(scales);
                let s2 = _mm256_extractf128_ps::<1>(scales);
                q6_plane::<0, 0, VNNI>(&mut total, [lo0, hi], s0, d, (&codes[0], &meta[0]), ones);
                q6_plane::<0, 2, VNNI>(
                    &mut total,
                    [lo1, hi],
                    _mm_shuffle_ps::<0xee>(s0, s0),
                    d,
                    (&codes[1], &meta[1]),
                    ones,
                );
                q6_plane::<4, 4, VNNI>(&mut total, [lo0, hi], s2, d, (&codes[2], &meta[2]), ones);
                q6_plane::<4, 6, VNNI>(
                    &mut total,
                    [lo1, hi],
                    _mm_shuffle_ps::<0xee>(s2, s2),
                    d,
                    (&codes[3], &meta[3]),
                    ones,
                );
            }
        }
        total
    }
}

#[inline(always)]
unsafe fn q4_dots<const VNNI: bool>(
    packed: &[[u8; GROUP]; 2],
    input: &[[i8; GROUP]; 4],
    mask: __m256i,
    ones: __m256i,
) -> __m128i {
    unsafe {
        let [q0, q1] = x86::q4_nibbles(&packed[0], mask);
        let [q2, q3] = x86::q4_nibbles(&packed[1], mask);
        let partial = |codes, x: &[i8; GROUP]| {
            dot4::<VNNI>(codes, _mm256_loadu_si256(x.as_ptr().cast()), ones)
        };
        let a = _mm256_hadd_epi32(partial(q0, &input[0]), partial(q1, &input[1]));
        let b = _mm256_hadd_epi32(partial(q2, &input[2]), partial(q3, &input[3]));
        // Reduce the two halves in parallel; only then join them, with
        // one lane per group.
        let dots = _mm256_hadd_epi32(a, b);
        _mm_add_epi32(
            _mm256_castsi256_si128(dots),
            _mm256_extracti128_si256::<1>(dots),
        )
    }
}

#[inline(always)]
unsafe fn q4_contributions<const FMA: bool>(
    [scales, mins]: [__m256; 2],
    dots: __m256,
    groups: &[Group; BLOCK / GROUP],
) -> [f32; BLOCK / GROUP] {
    unsafe {
        let [a, b, c, d, e, f, g, h] = groups;
        let sums = _mm256_cvtepi32_ps(_mm256_setr_epi32(
            a.sum, b.sum, c.sum, d.sum, e.sum, f.sum, g.sum, h.sum,
        ));
        let activation = _mm256_setr_ps(
            a.scale, b.scale, c.scale, d.scale, e.scale, f.scale, g.scale, h.scale,
        );
        let coefficients = if FMA {
            let minima = _mm256_mul_ps(mins, sums);
            let difference = _mm256_fmsub_ps(scales, dots, minima);
            _mm256_add_ps(difference, _mm256_fnmadd_ps(mins, sums, minima))
        } else {
            // Match the same rounding on AVX2 targets without an enabled FMA.
            let [scales, mins, dots, sums] =
                [scales, mins, dots, sums].map(|x| std::mem::transmute::<__m256, [f32; 8]>(x));
            let values =
                std::array::from_fn(|i| q4_difference(scales[i], mins[i], dots[i], sums[i]));
            std::mem::transmute::<[f32; 8], __m256>(values)
        };
        std::mem::transmute::<__m256, [f32; 8]>(_mm256_mul_ps(coefficients, activation))
    }
}

#[inline(always)]
unsafe fn row<const Q6: bool, const VNNI: bool, const F16C: bool, const FMA: bool>(
    packed: &[u8],
    x: &Quantized,
) -> f32 {
    unsafe {
        if Q6 {
            return q6_row::<VNNI, F16C>(packed, x);
        }
        let mut total = 0.0;
        let ones = _mm256_set1_epi16(1);
        let mask = _mm256_set1_epi8(15);
        let (input, groups) = x.parts();
        for ((block, input), groups) in packed
            .as_chunks::<Q4_BYTES>()
            .0
            .iter()
            .zip(input.as_chunks::<{ BLOCK / GROUP }>().0)
            .zip(groups.as_chunks::<{ BLOCK / GROUP }>().0)
        {
            let scales = x86::q4_scales(block, block_scales::<false, F16C>(block));
            let packed = block[16..].as_chunks::<GROUP>().0.as_chunks::<2>().0;
            let input = input.as_chunks::<4>().0;
            let lo = q4_dots::<VNNI>(&packed[0], &input[0], mask, ones);
            let hi = q4_dots::<VNNI>(&packed[1], &input[1], mask, ones);
            let dots =
                _mm256_cvtepi32_ps(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi));
            // Float additions still run in group order.
            for value in q4_contributions::<FMA>(scales, dots, groups) {
                total += value;
            }
        }
        total
    }
}

#[cfg(any(test, feature = "lab"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2_tile<const Q6: bool, const M: usize, const N: usize>(
    rows: [&[u8]; M],
    x: &[Quantized],
    accum: &mut [[f32; N]],
) {
    unsafe { tile::<Q6, false, M, N>(rows, x, accum) }
}

#[cfg(any(test, feature = "lab"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn avx2_f16c_tile<const Q6: bool, const M: usize, const N: usize>(
    rows: [&[u8]; M],
    x: &[Quantized],
    accum: &mut [[f32; N]],
) {
    unsafe { tile::<Q6, true, M, N>(rows, x, accum) }
}

#[cfg(any(test, feature = "lab"))]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn avx2_f16c_fma_q4_tile<const M: usize, const N: usize>(
    rows: [&[u8]; M],
    x: &[Quantized],
    accum: &mut [[f32; N]],
) {
    unsafe { tile::<false, true, M, N>(rows, x, accum) }
}

#[cfg(any(test, feature = "lab"))]
#[inline(always)]
unsafe fn tile<const Q6: bool, const F16C: bool, const M: usize, const N: usize>(
    rows: [&[u8]; M],
    x: &[Quantized],
    accum: &mut [[f32; N]],
) {
    unsafe {
        const COL_TILE: usize = 4;
        let stride = if Q6 { Q6_BYTES } else { Q4_BYTES };
        let live = accum.len();
        let ones = _mm256_set1_epi16(1);
        for b in 0..x[0].len / BLOCK {
            let mut blocks = [&[][..]; M];
            let mut scales = [[0.0; 2]; M];
            for r in 0..live {
                blocks[r] = &rows[r][b * stride..(b + 1) * stride];
                scales[r] = block_scales::<Q6, F16C>(blocks[r]);
            }
            for g in 0..BLOCK / GROUP {
                let mut weights = [WeightGroup {
                    codes: _mm256_setzero_si256(),
                    scales: [0.0; 2],
                }; M];
                let group = b * (BLOCK / GROUP) + g;
                // Unpack the M source groups once across all tokens. For each
                // column in the tile, its activation vector is shared across M.
                for r in 0..live {
                    weights[r] = weight_group::<Q6>(blocks[r], g, scales[r]);
                }
                for (col, tokens) in x.chunks(COL_TILE).enumerate() {
                    for (c, token) in tokens.iter().enumerate() {
                        let (codes, meta) = token.parts();
                        let a = _mm256_loadu_si256(codes[group].as_ptr().cast());
                        for r in 0..live {
                            let meta = &meta[group];
                            let coefficient =
                                group_coefficient::<Q6>(weights[r], scales[r][0], a, meta, ones);
                            accum[r][col * COL_TILE + c] += meta.scale * coefficient;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::unpack;
    use super::*;

    impl Quantized {
        fn new(x: &[f32]) -> Self {
            let mut result = Self::EMPTY;
            result.set(x);
            result
        }

        fn set(&mut self, x: &[f32]) {
            if let Some(dot) = IntegerDot::avx2() {
                dot.pack_into(x, self);
            } else {
                self.set_scalar(x);
            }
        }

        fn set_scalar(&mut self, x: &[f32]) {
            assert!(matches!(x.len(), BLOCK | HIDDEN | 2048 | FFN));
            for ((src, dst), group) in x
                .as_chunks::<GROUP>()
                .0
                .iter()
                .zip(&mut self.codes)
                .zip(&mut self.groups)
            {
                let bits = src.iter().map(|v| v.abs().to_bits()).max().unwrap();
                let scale = match bits {
                    0 => 0.0,
                    1..=127 => f32::from_bits(1),
                    bits if bits > f32::MAX.to_bits() => f32::NAN,
                    _ => (f32::from_bits(bits) / 127.0).min(MAX_ACTIVATION_SCALE),
                };
                let codes = if scale == 0.0 || scale.is_nan() {
                    [0; GROUP]
                } else if bits < TINY_PACK_LIMIT {
                    src.map(|v| {
                        (f64::from(v) / f64::from(scale))
                            .round_ties_even()
                            .clamp(-127.0, 127.0) as i8
                    })
                } else {
                    src.map(|v| (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8)
                };
                let codes = dst.write(codes);
                let sum = |half: &[i8]| half.iter().map(|&q| i32::from(q)).sum::<i32>();
                let (lo, hi) = codes.split_at(GROUP / 2);
                group.write(Group {
                    scale,
                    q6_offsets: [32 * sum(lo), 32 * sum(hi)],
                    sum: sum(codes),
                });
            }
            self.len = x.len();
        }
    }

    #[test]
    fn avx2_packing_matches_scalar_codes_scales_and_sums() {
        let Some(dot) = IntegerDot::avx2() else {
            return;
        };
        let mut state = 0x247e_b433_u32;
        let mut input = [0.0; FFN];
        let (mut reference, mut packed) = (Quantized::EMPTY, Quantized::EMPTY);
        let limit = f32::from_bits(TINY_PACK_LIMIT);
        let bounds = [
            127.0_f32,
            f32::MAX,
            f32::from_bits(191),
            f32::from_bits(190),
            f32::from_bits(127),
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE * 64.0,
            limit.next_down(),
            limit,
            -0.0,
            f32::INFINITY,
        ];
        // Start partially initialized, then grow and shrink the live prefix.
        for width in [HIDDEN, FFN, BLOCK, 2048] {
            for groups in input[..width]
                .as_chunks_mut::<GROUP>()
                .0
                .chunks_mut(bounds.len())
            {
                for (group, bound) in groups.iter_mut().zip(bounds) {
                    for lane in &mut *group {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        *lane = (state as i32 as f32 * (1.0 / 2_147_483_648.0)) * bound;
                    }
                    group[0] = -bound;
                }
            }
            reference.set_scalar(&input[..width]);
            dot.pack_into(&input[..width], &mut packed);
            let (codes, groups) = packed.parts();
            let (expected_codes, expected_groups) = reference.parts();
            assert_eq!(codes, expected_codes);
            assert_eq!(groups.len(), width / GROUP);
            for (actual, expected) in groups.iter().zip(expected_groups) {
                assert_eq!(actual.scale.to_bits(), expected.scale.to_bits());
                assert_eq!(actual.q6_offsets, expected.q6_offsets);
                assert_eq!(actual.sum, expected.sum);
            }
        }
    }

    #[test]
    fn hardware_block_scales_match_portable_decoding_for_every_half() {
        if !std::is_x86_feature_detected!("f16c") {
            return;
        }
        let mut q4 = [0; Q4_BYTES];
        let mut q6 = [0; Q6_BYTES];
        for bits in 0..=u16::MAX {
            q4[..2].copy_from_slice(&bits.to_le_bytes());
            q4[2..4].copy_from_slice(&(!bits).to_le_bytes());
            q6[208..].copy_from_slice(&bits.to_le_bytes());
            for (hardware, portable) in unsafe {
                [
                    (
                        block_scales::<false, true>(&q4),
                        block_scales::<false, false>(&q4),
                    ),
                    (
                        block_scales::<true, true>(&q6),
                        block_scales::<true, false>(&q6),
                    ),
                ]
            } {
                for (a, b) in hardware.into_iter().zip(portable) {
                    assert!(
                        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                        "half {bits:#06x}: {a:?} != {b:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn quantization_uses_ties_even_and_independent_group_scales() {
        let mut input = [0.0; BLOCK];
        input[..10].copy_from_slice(&[127.0, -127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5]);
        input[15] = 4.0;
        input[16] = -7.0;
        input[GROUP] = 254.0;
        input[GROUP + 1] = 3.0;
        let x = Quantized::new(&input);
        let (codes, groups) = x.parts();
        assert_eq!(codes[0][..10], [127, -127, 0, 0, 2, -2, 2, -2, 4, -4]);
        assert_eq!(groups[0].scale, 1.0);
        assert_eq!(groups[0].q6_offsets, [32 * 4, 32 * -7]);
        assert_eq!(groups[0].sum, -3);
        assert_eq!(codes[1][..2], [127, 2]);
        assert_eq!(groups[1].scale, 2.0);
        assert_eq!(groups[2].scale, 0.0);
        assert_eq!(groups[2].q6_offsets, [0, 0]);
        assert_eq!(codes[2..].as_flattened(), [0; BLOCK - 2 * GROUP]);
    }

    #[test]
    fn narrow_scales_round_ties_and_clear_reused_groups() {
        let mut packed = Quantized::new(&[127.0; BLOCK]);
        let mut input = [0.0; BLOCK];
        input[..5].copy_from_slice(&[
            f32::from_bits(254),
            f32::from_bits(1),
            f32::from_bits(3),
            -f32::from_bits(5),
            -f32::from_bits(7),
        ]);
        input[GROUP..GROUP + 3].copy_from_slice(&[
            f32::from_bits(63),
            -f32::from_bits(2),
            f32::from_bits(1),
        ]);
        packed.set(&input);
        let (codes, groups) = packed.parts();
        assert_eq!(groups[0].scale, f32::from_bits(2));
        assert_eq!(codes[0][..5], [127, 0, 2, -2, -4]);
        assert_eq!(groups[0].q6_offsets, [32 * 123, 0]);
        assert!(codes[0][5..].iter().all(|&code| code == 0));
        assert_eq!(codes[1][..3], [63, -2, 1]);
        assert_eq!(groups[1].scale, f32::from_bits(1));
        assert_eq!(groups[1].q6_offsets, [32 * 62, 0]);
        assert_eq!(groups[1].sum, 62);
        assert!(
            codes.as_flattened()[GROUP + 3..]
                .iter()
                .all(|&code| code == 0)
        );
        assert_eq!(groups[2].scale, 0.0);
        assert_eq!(groups[2].q6_offsets, [0, 0]);
    }

    #[test]
    fn tiny_packing_distinguishes_values_on_either_side_of_a_half_code() {
        let mut input = [0.0; BLOCK];
        let below = f32::from_bits(8_476_267);
        let above = below.next_up();
        input[..5].copy_from_slice(&[f32::from_bits(16_689_687), below, above, -below, -above]);
        let packed = Quantized::new(&input);
        let (codes, groups) = packed.parts();
        assert_eq!(groups[0].scale.to_bits(), 131_415);
        // The exact ratios straddle 64.5. Rounded F32 division turns
        // the upper ratio into an apparent tie and incorrectly returns 64.
        assert_eq!(codes[0][..5], [127, 64, 65, -64, -65]);
    }

    #[test]
    fn nonfinite_activation_remains_invalid_at_the_projection_boundary() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut input = [0.0; BLOCK];
            input[GROUP] = invalid;
            let x = Quantized::new(&input);
            assert!(x.parts().1[1].scale.is_nan());
            if let Some(dot) = IntegerDot::avx2() {
                assert!(dot.row(Kind::Q4, &[0; Q4_BYTES], &x, None).is_nan());
                assert!(dot.row(Kind::Q6, &[0; Q6_BYTES], &x, None).is_nan());
            }
        }
    }

    fn worked_groups() -> ([u8; Q4_BYTES], [u8; Q6_BYTES], [f32; BLOCK], [f32; BLOCK]) {
        let mut q4 = [0; Q4_BYTES];
        q4[..4].copy_from_slice(&[0, 0x38, 0, 0x34]); // d=0.5, dm=0.25
        q4[4] = 3;
        q4[8] = 4;
        q4[16..19].copy_from_slice(&[1, 5, 7]);
        let mut q6 = [0; Q6_BYTES];
        q6[208..].copy_from_slice(&[0, 0x38]); // d=0.5
        q6[192..194].copy_from_slice(&[(-2_i8) as u8, 3]);
        q6[1..3].copy_from_slice(&[15, 15]);
        q6[129..131].copy_from_slice(&[3, 1]);
        let mut x4 = [0.0; BLOCK];
        x4[..3].copy_from_slice(&[127.0, 2.0, -3.0]);
        let mut x6 = x4;
        x6[1..3].copy_from_slice(&[-3.0, 2.0]);
        x6[16..18].copy_from_slice(&[4.0, -5.0]);
        (q4, q6, x4, x6)
    }

    #[test]
    fn worked_group_corrections_and_zero_input() {
        let (q4, q6, x4, x6) = worked_groups();
        let x4 = Quantized::new(&x4);
        let x6 = Quantized::new(&x6);
        let zero = Quantized::new(&[0.0; BLOCK]);
        for kernel in [IntegerDot::avx2(), IntegerDot::vnni()]
            .into_iter()
            .flatten()
        {
            // Q4: 1.5 * (127 + 10 - 21) - 1 * (127 + 2 - 3).
            assert_eq!(kernel.row(Kind::Q4, &q4, &x4, None), 48.0);
            // Q6: -1 * (-32*127 - 31*3 - 2) + 1.5 * (-32*(4-5)).
            assert_eq!(kernel.row(Kind::Q6, &q6, &x6, None), 4207.0);
            assert_eq!(kernel.row(Kind::Q4, &q4, &zero, None), 0.0);
            assert_eq!(kernel.row(Kind::Q6, &q6, &zero, None), 0.0);
        }
    }

    #[test]
    fn q4_minimum_correction_distinguishes_exact_and_rounded_cancellation() {
        let Ok(mut batch) = BatchDot::new(2) else {
            return;
        };
        let mut q4 = [0; Q4_BYTES];
        q4[..2].copy_from_slice(&0x3f37_u16.to_le_bytes()); // 1847 / 1024
        q4[2..4].copy_from_slice(&0x3c69_u16.to_le_bytes()); // 1129 / 1024
        q4[4] = 11;
        q4[8] = 9;
        q4[16..32].fill(1);
        let mut exact_zero = [0; Q4_BYTES];
        exact_zero[..4].copy_from_slice(&[0x37, 0x3f, 0x37, 0x3f]);
        exact_zero[4] = 63;
        exact_zero[8] = 63;
        exact_zero[16..16 + GROUP].fill(1);
        let mut input = [0.0; 2 * BLOCK];
        for (row, sign) in input.as_chunks_mut::<BLOCK>().0.iter_mut().zip([1.0, -1.0]) {
            row[..GROUP].fill(127.0 * sign);
            row[GROUP - 1] = 126.0 * sign;
        }
        // The activation scale is one. 1847 * 11 * 2032 - 1129 * 9 * 4063
        // is 1, although the products round to the same F32 value.
        // In the other row both products are exactly 1847 * 63 * 4063 /
        // 1024. Rounding only the minimum would manufacture a residual.
        let expected = [[1.0 / 1024.0, -1.0 / 1024.0], [0.0; 2]];
        let rows = [q4.as_slice(), exact_zero.as_slice()];
        let tokens = batch.prepare(&input, BLOCK);
        for native in [IntegerDot::avx2(), IntegerDot::vnni()]
            .into_iter()
            .flatten()
        {
            for kernel in [
                native,
                IntegerDot {
                    fma: false,
                    ..native
                },
            ] {
                for (row, (packed, expected)) in rows.into_iter().zip(expected).enumerate() {
                    for (col, (x, expected)) in tokens.0.iter().zip(expected).enumerate() {
                        assert_eq!(
                            kernel.row(Kind::Q4, packed, x, None),
                            expected,
                            "row {row}, column {col}"
                        );
                        assert_eq!(
                            kernel.exact_row(Kind::Q4, packed, x).into_f32(0),
                            expected,
                            "retry {row}, column {col}"
                        );
                    }
                }
            }
        }
        let mut tile = [[0.0; 2]; 2];
        tokens.tile(Kind::Q4, rows, &mut tile, true);
        assert_eq!(tile, expected);
    }

    #[test]
    fn tiny_activation_groups_contribute_to_packed_rows() {
        let mut q4 = [0; Q4_BYTES];
        q4[4] = 1; // first group scale
        q4[16] = 8; // first weight code
        let mut q6 = [0; Q6_BYTES];
        q6[0] = 8;
        q6[128] = 2; // first weight code is 40, centered at 32
        q6[192] = 1; // first half-group scale
        let activations = [f32::from_bits(32), -f32::from_bits(32)].map(|value| {
            let mut row = [0.0; BLOCK];
            row[0] = value;
            Quantized::new(&row)
        });
        let kernels = [IntegerDot::avx2(), IntegerDot::vnni()];
        // Both first weights are 8 * d. The large d gives a normal output;
        // with d=0.5, multiplying d by the activation scale first loses it.
        for (d, expected) in [
            (0x7800_u16, f32::MIN_POSITIVE),
            (0x3800, f32::from_bits(128)),
        ] {
            q4[..2].copy_from_slice(&d.to_le_bytes());
            q6[208..].copy_from_slice(&d.to_le_bytes());
            for (kind, block) in [(Kind::Q4, q4.as_slice()), (Kind::Q6, q6.as_slice())] {
                for kernel in kernels.into_iter().flatten() {
                    assert_eq!(
                        kernel.row(kind, block, &activations[0], None).to_bits(),
                        expected.to_bits()
                    );
                    assert_eq!(
                        kernel.row(kind, block, &activations[1], None).to_bits(),
                        (-expected).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn q6_combines_the_dot_before_applying_extreme_activation_scales() {
        let mut centered_zero = [0; Q6_BYTES];
        centered_zero[128..192].fill(0xaa);
        centered_zero[192..208].fill(1);
        centered_zero[208..].copy_from_slice(&0x5c00_u16.to_le_bytes()); // 256
        let mut small_weight = [0; Q6_BYTES];
        small_weight[0] = 15;
        small_weight[128] = 3;
        small_weight[192] = 1;
        small_weight[208..].copy_from_slice(&0x3800_u16.to_le_bytes()); // 0.5
        for (block, activation, expected) in [
            (&centered_zero, f32::MAX, 0.0),
            (&small_weight, f32::from_bits(127), f32::from_bits(1968)),
        ] {
            let mut input = [0.0; BLOCK];
            input[0] = activation;
            let x = Quantized::new(&input);
            for kernel in [IntegerDot::avx2(), IntegerDot::vnni()]
                .into_iter()
                .flatten()
            {
                assert_eq!(kernel.row(Kind::Q6, block, &x, None), expected);
            }
            if let Ok(mut batch) = BatchDot::new(1) {
                let mut accum = [[0.0]];
                batch
                    .prepare(&input, BLOCK)
                    .tile(Kind::Q6, [block], &mut accum, true);
                assert_eq!(accum[0][0], expected);
            }
        }
    }

    #[test]
    fn unit_weight_does_not_overflow_on_maximum_finite_activations() {
        let Ok(mut batch) = BatchDot::new(2) else {
            assert!(IntegerDot::avx2().is_none());
            return;
        };
        let mut q4 = [0; Q4_BYTES];
        q4[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q4[4] = 1;
        q4[16] = 1;
        let mut q6 = [0; Q6_BYTES];
        q6[208..].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q6[192] = 1;
        q6[128..192].fill(0xaa);
        q6[0] = 1;
        let mut input = [0.0; 2 * BLOCK];
        input[0] = f32::MAX;
        input[BLOCK] = -f32::MAX;
        let tokens = batch.prepare(&input, BLOCK);
        let expected = f32::MAX.next_down();
        for (kind, block) in [(Kind::Q4, q4.as_slice()), (Kind::Q6, q6.as_slice())] {
            for kernel in [IntegerDot::avx2(), IntegerDot::vnni()]
                .into_iter()
                .flatten()
            {
                assert_eq!(kernel.row(kind, block, &tokens.0[0], None), expected);
                assert_eq!(kernel.row(kind, block, &tokens.0[1], None), -expected);
            }
            let mut sums = [[0.0; 2]];
            tokens.tile(kind, [block], &mut sums, true);
            assert_eq!(sums, [[expected, -expected]]);
        }
    }

    #[test]
    fn integer_projections_recover_finite_sums_of_overflowing_groups() {
        let Ok(mut batch) = BatchDot::new(6) else {
            return;
        };
        let mut q4 = [0; Q4_BYTES];
        q4[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        q4[2..4].copy_from_slice(&f16::ONE.to_le_bytes());
        q4[4..6].fill(1);
        q4[8..10].fill(1);
        q4[16] = 0x44;
        let mut q6 = [0; Q6_BYTES];
        q6[208..].copy_from_slice(&f16::ONE.to_le_bytes());
        q6[192..196].fill(255); // signed scale -1
        q6[128..192].fill(0xaa);
        q6[128] = 0xa5;
        for i in [0, 32] {
            q6[i] = 13;
            q6[i + 16] = 1;
        }

        // In both formats each active group has weights [3, -1] on
        // the two activated columns. Keep the small residual in its own
        // group so activation packing does not quantize it away.
        let cases = [
            (f32::MAX, 63.5, -f32::MAX, 127.0),
            (-f32::MAX, -63.5, f32::MAX, -127.0),
            (f32::MAX, 0.0, -f32::MAX, 0.0),
            (f32::MAX, 63.5, 0.0, f32::INFINITY),
            (f32::MAX, f32::NAN, -f32::MAX, f32::NAN),
            (0.0, 63.5, 0.0, 127.0),
        ];
        let mut activations = [0.0; 6 * HIDDEN];
        for (input, (high, small, low, _)) in activations.chunks_exact_mut(HIDDEN).zip(cases) {
            for (start, value) in [(0, high), (GROUP, small), (BLOCK, low)] {
                input[start] = value;
                input[start + GROUP / 2] = value;
            }
        }
        let tokens = batch.prepare(&activations, HIDDEN);
        for (kind, row) in [
            (Kind::Q4, q4.repeat(HIDDEN / BLOCK)),
            (Kind::Q6, q6.repeat(HIDDEN / BLOCK)),
        ] {
            let mut tile = [[0.0; 6]];
            tokens.tile(kind, [&row], &mut tile, true);
            for kernel in [IntegerDot::avx2(), IntegerDot::vnni()]
                .into_iter()
                .flatten()
            {
                for (i, (_, _, _, expected)) in cases.into_iter().enumerate() {
                    let single = kernel.row(kind, &row, &tokens.0[i], None);
                    let batched = tile[0][i];
                    let same = |got: f32| got == expected || (expected.is_nan() && got.is_nan());
                    assert!(
                        same(single) && same(batched),
                        "{kind:?} column {i}: singleton {single}, tiled {batched}, expected {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn packed_tiles_handle_partial_rows_and_columns() {
        let Ok(mut batch) = BatchDot::new(8) else {
            assert!(IntegerDot::avx2().is_none());
            return;
        };
        let (q4, q6, x4, x6) = worked_groups();
        let factors = [1.0, 2.0, 0.0, -1.0, 1.0 / 1_048_576.0];
        for (kind, block, src, dot) in [
            (Kind::Q4, q4.as_slice(), x4, 48.0),
            (Kind::Q6, q6.as_slice(), x6, 4207.0),
        ] {
            let mut input = [0.0; 5 * HIDDEN];
            for (token, scale) in input.chunks_exact_mut(HIDDEN).zip(factors) {
                for (i, value) in src.into_iter().enumerate() {
                    token[i] = scale * value;
                    token[HIDDEN - BLOCK + i] = 2.0 * scale * value;
                }
            }
            let packed = batch.prepare(&input, HIDDEN);

            // Start unaligned, use both ends of K, and vary the two live rows.
            let mut r0 = [0_u8; 1 + HIDDEN / BLOCK * Q6_BYTES];
            let mut r1 = r0;
            let r2 = r0;
            let stride = block.len();
            let start = 1 + (HIDDEN / BLOCK - 1) * stride;
            let end = start + stride;
            r0[1..1 + stride].copy_from_slice(block);
            r0[start..end].copy_from_slice(block);
            r1[start..end].copy_from_slice(block);
            let rows = [&r0[1..end], &r1[1..end], &r2[1..end], &[]];
            let mut sums = [[0.0; 8]; 4];
            for row in &mut sums[..3] {
                row[5..].fill(123.0);
            }
            sums[3].fill(123.0);
            packed.tile(kind, rows, &mut sums[..3], true);
            assert_eq!(sums[0][..5], factors.map(|scale| 3.0 * scale * dot));
            assert_eq!(sums[1][..5], factors.map(|scale| 2.0 * scale * dot));
            assert_eq!(sums[2][..5], [0.0; 5]);
            assert!(sums[..3].iter().all(|row| row[5..] == [123.0; 3]));
            assert_eq!(sums[3], [123.0; 8]);
        }
    }

    #[test]
    fn packed_rows_match_dequantized_weights_on_reconstructed_activation() {
        let mut seed = 42_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for k in [BLOCK, HIDDEN, 2048, FFN] {
            let mut input = [0.0; FFN];
            for (i, group) in input[..k].chunks_exact_mut(GROUP).enumerate() {
                let scale = [1.0, 0.25, 0.73][i % 3];
                for v in group.iter_mut() {
                    *v = f32::from(next() as i8) * 0.125 * scale;
                }
                group[..4].copy_from_slice(&[
                    127.0 * scale,
                    127.0 * scale,
                    -127.0 * scale,
                    -127.0 * scale,
                ]);
            }
            let x = Quantized::new(&input[..k]);
            let (codes, groups) = x.parts();
            for kind in [Kind::Q4, Kind::Q6] {
                let len = k / BLOCK * kind.block_bytes();
                let mut bytes = [0_u8; 1 + FFN / BLOCK * Q6_BYTES];
                let packed = &mut bytes[1..=len];
                let mut expected = 0.0_f64;
                let mut magnitude = 0.0_f64;
                for (b, block) in packed.chunks_exact_mut(kind.block_bytes()).enumerate() {
                    block.fill_with(&mut next);
                    if kind == Kind::Q4 {
                        block[..4].copy_from_slice(&[next(), 0x28, next(), 0x29]);
                    } else {
                        block[..4].fill(0xff); // full-range unsigned codes against ±127
                        block[128..132].fill(0xff);
                        block[208..].copy_from_slice(&[next(), 0x23]);
                    }
                    let mut weights = [0.0; BLOCK];
                    unpack(kind, block, &mut weights);
                    for (i, weight) in weights.into_iter().enumerate() {
                        let i = b * BLOCK + i;
                        let term = f64::from(weight)
                            * f64::from(groups[i / GROUP].scale)
                            * f64::from(codes[i / GROUP][i % GROUP]);
                        expected += term;
                        magnitude += term.abs();
                    }
                }
                // The tiled path reduces groups one at a time. Compare its
                // F32 result bitwise, including portable half-scale decoding.
                if let Some(kernel) = IntegerDot::avx2() {
                    let mut expected = [[0.0]];
                    PreparedBatch(std::slice::from_ref(&x)).tile(
                        kind,
                        [packed],
                        &mut expected,
                        true,
                    );
                    for kernel in [Some(kernel), IntegerDot::vnni()].into_iter().flatten() {
                        for kernel in [
                            kernel,
                            IntegerDot {
                                f16c: false,
                                ..kernel
                            },
                        ] {
                            assert_eq!(
                                kernel.row(kind, packed, &x, None).to_bits(),
                                expected[0][0].to_bits(),
                                "{kind:?}, K={k}"
                            );
                        }
                    }
                }
                let a =
                    IntegerDot::avx2().map(|kernel| f64::from(kernel.row(kind, packed, &x, None)));
                let v =
                    IntegerDot::vnni().map(|kernel| f64::from(kernel.row(kind, packed, &x, None)));
                for actual in [a, v].into_iter().flatten() {
                    assert!(
                        (actual - expected).abs() <= 1e-5 * magnitude,
                        "{kind:?}, K={k}: {actual} vs {expected}"
                    );
                }
                if let (Some(a), Some(v)) = (a, v) {
                    assert_eq!(a, v, "{kind:?}, K={k}");
                }
            }
        }
    }
}
