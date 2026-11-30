use crate::artifact::{Kind, Tensor};
use half::f16;

use super::exact::{ExactProducts, projection_result};

const BLOCK: usize = 256;
const Q4_BYTES: usize = Kind::Q4.block_bytes();
const Q6_BYTES: usize = Kind::Q6.block_bytes();

#[inline]
fn half_bits(block: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([block[offset], block[offset + 1]])
}

#[inline]
fn half(block: &[u8], offset: usize) -> f32 {
    f16::from_bits(half_bits(block, offset)).to_f32()
}

#[inline]
fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
}

// Q4 columns are eight groups of 32. Pairs of groups share nibble bytes.
#[inline]
fn q4_group(block: &[u8], group: usize) -> (usize, u32, f32, f32) {
    let s = &block[4..16];
    let (scale, min) = if group < 4 {
        (s[group] & 63, s[group + 4] & 63)
    } else {
        (
            (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4),
            (s[group + 4] >> 4) | ((s[group] >> 6) << 4),
        )
    };
    (
        16 + (group / 2) * 32,
        ((group % 2) * 4) as u32,
        scale.into(),
        min.into(),
    )
}

// Within each 128-column half of Q6, every 32 columns select a low
// nibble plane and a two-bit high plane, but scales change every 16.
#[inline]
fn q6_group(block: &[u8], group: usize) -> (usize, usize, u32, u32, f32) {
    let half = group / 8;
    let plane = (group / 2) % 4;
    let lane = (group % 2) * 16;
    (
        half * 64 + (plane % 2) * 32 + lane,
        128 + half * 32 + lane,
        ((plane / 2) * 4) as u32,
        (plane * 2) as u32,
        (block[192 + group] as i8).into(),
    )
}

#[inline]
fn q4_weights(block: &[u8]) -> impl Iterator<Item = impl Iterator<Item = f32>> {
    let d = half(block, 0);
    let dm = half(block, 2);
    (0..BLOCK / 32).map(move |group| {
        let (offset, shift, s, m) = q4_group(block, group);
        let scale = d * s;
        let min = dm * m;
        block[offset..offset + 32]
            .iter()
            .map(move |&q| scale * f32::from((q >> shift) & 15) - min)
    })
}

#[inline]
fn q6_weights(block: &[u8]) -> impl Iterator<Item = impl Iterator<Item = f32>> {
    let d = half(block, 208);
    (0..BLOCK / 16).map(move |group| {
        let (lo, hi, ls, hs, s) = q6_group(block, group);
        let scale = d * s;
        block[lo..lo + 16]
            .iter()
            .zip(&block[hi..hi + 16])
            .map(move |(&low, &high)| {
                let q = ((low >> ls) & 15) | (((high >> hs) & 3) << 4);
                scale * f32::from(q as i8 - 32)
            })
    })
}

#[inline]
fn visit_weights<T>(
    weights: impl Iterator<Item = impl Iterator<Item = f32>>,
    lanes: impl Iterator<Item = impl IntoIterator<Item = T>>,
    mut visit: impl FnMut(T, f32),
) {
    for (group, lanes) in weights.zip(lanes) {
        for (w, lane) in group.zip(lanes) {
            visit(lane, w);
        }
    }
}

#[inline]
pub(super) fn unpack(kind: Kind, block: &[u8], out: &mut [f32; BLOCK]) {
    let store = |dst: &mut f32, w| *dst = w;
    match kind {
        Kind::Q4 => visit_weights(q4_weights(block), out.chunks_exact_mut(32), store),
        Kind::Q6 => visit_weights(q6_weights(block), out.chunks_exact_mut(16), store),
        Kind::F32 => {
            assert_eq!(block.len(), BLOCK * 4);
            for (w, f) in out.iter_mut().zip(floats(block)) {
                *w = f;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[path = "int8.rs"]
pub(super) mod int8;

#[derive(Clone, Copy)]
pub(super) struct Dot {
    kernel: Kernel,
}

#[derive(Clone, Copy)]
enum Kernel {
    Reference,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Dot {
    pub(super) fn reference() -> Self {
        Self {
            kernel: Kernel::Reference,
        }
    }

    pub(super) fn detected() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            return Self {
                kernel: Kernel::Avx2,
            };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self {
                kernel: Kernel::Neon,
            };
        }
        Self::reference()
    }

    #[cfg(feature = "lab")]
    pub(super) fn variant(&self) -> &'static str {
        match self.kernel {
            Kernel::Reference => "scalar-f64",
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => "avx2-fma-f16c",
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => "neon",
        }
    }

    #[inline]
    pub(super) fn unpack(&self, kind: Kind, block: &[u8], out: &mut [f32; BLOCK]) {
        #[cfg(target_arch = "x86_64")]
        if matches!(self.kernel, Kernel::Avx2) {
            // SAFETY: Dot checked AVX2, FMA and F16C before selecting this kernel.
            unsafe { x86::unpack_block(kind, block, out) };
            return;
        }
        unpack(kind, block, out);
    }

    pub(super) fn embedding(&self, bytes: &[u8], tensor: Tensor, row: usize, out: &mut [f32]) {
        assert!(row < tensor.rows());
        assert_eq!(out.len(), tensor.k());
        let stride = tensor.row_bytes();
        let start = tensor.offset() + row * stride;
        let bytes = &bytes[start..start + stride];
        if let Kind::F32 = tensor.kind {
            for (w, f) in out.iter_mut().zip(floats(bytes)) {
                *w = f;
            }
            return;
        }
        let (blocks, tail) = out.as_chunks_mut::<BLOCK>();
        assert!(tail.is_empty());
        for (block, dest) in bytes.chunks_exact(tensor.kind.block_bytes()).zip(blocks) {
            self.unpack(tensor.kind, block, dest);
        }
    }

    #[inline]
    pub(super) fn row(
        &self,
        kind: Kind,
        packed_row: &[u8],
        x: &[f32],
        residual: Option<f32>,
    ) -> f32 {
        projection_result(self.raw_row(kind, packed_row, x), residual, || {
            exact_row(kind, packed_row, x)
        })
    }

    #[inline]
    pub(super) fn raw_row(&self, kind: Kind, packed_row: &[u8], x: &[f32]) -> f32 {
        if let Kind::F32 = kind {
            assert_eq!(packed_row.len(), x.len() * 4);
            floats(packed_row)
                .zip(x)
                .map(|(w, &v)| f64::from(w) * f64::from(v))
                .sum::<f64>() as f32
        } else {
            assert_eq!(x.len() % BLOCK, 0);
            assert_eq!(packed_row.len(), x.len() / BLOCK * kind.block_bytes());
            match self.kernel {
                Kernel::Reference => reference(kind, packed_row, x),
                // The constructor checks the target features; lengths above
                // prove the bounds of all unaligned loads in the packed kernels.
                #[cfg(target_arch = "x86_64")]
                Kernel::Avx2 => unsafe {
                    match kind {
                        Kind::Q4 => x86::row::<false>(packed_row, x),
                        Kind::Q6 => x86::row::<true>(packed_row, x),
                        Kind::F32 => unreachable!(),
                    }
                },
                #[cfg(target_arch = "aarch64")]
                Kernel::Neon => unsafe {
                    match kind {
                        Kind::Q4 => arm::row::<false>(packed_row, x),
                        Kind::Q6 => arm::row::<true>(packed_row, x),
                        Kind::F32 => unreachable!(),
                    }
                },
            }
        }
    }
}

// Decode the same F32 weights and round only the full-row sum. Retrying
// individual blocks would still lose cancellation across their boundaries.
#[cold]
#[inline(never)]
pub(super) fn exact_row(kind: Kind, packed: &[u8], x: &[f32]) -> ExactProducts {
    let mut sum = ExactProducts::default();
    if let Kind::F32 = kind {
        for (weight, &value) in floats(packed).zip(x) {
            sum.add(weight, value);
        }
    } else {
        for (block, input) in packed
            .chunks_exact(kind.block_bytes())
            .zip(x.chunks_exact(BLOCK))
        {
            let mut add = |&v: &f32, w| sum.add(w, v);
            // The group decoders already preserve the F32 weight boundaries.
            match kind {
                Kind::Q4 => visit_weights(q4_weights(block), input.chunks_exact(32), &mut add),
                Kind::Q6 => visit_weights(q6_weights(block), input.chunks_exact(16), &mut add),
                Kind::F32 => unreachable!(),
            }
        }
    }
    sum
}

fn reference(kind: Kind, packed: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    // Round decoded weights to F32, then accumulate in column order in F64.
    match kind {
        Kind::Q4 => {
            // Reuse one group's scratch so the nibble decode can vectorize
            // independently of the ordered accumulation.
            let mut weights = [0.0; 32];
            for (block, x) in packed.chunks_exact(Q4_BYTES).zip(x.chunks_exact(BLOCK)) {
                for (decoded, activations) in q4_weights(block).zip(x.chunks_exact(32)) {
                    for (w, value) in weights.iter_mut().zip(decoded) {
                        *w = value;
                    }
                    for (&w, &v) in weights.iter().zip(activations) {
                        sum += f64::from(w) * f64::from(v);
                    }
                }
            }
        }
        Kind::Q6 => {
            for (block, x) in packed.chunks_exact(Q6_BYTES).zip(x.chunks_exact(BLOCK)) {
                visit_weights(q6_weights(block), x.chunks_exact(16), |&v, w| {
                    sum += f64::from(w) * f64::from(v);
                });
            }
        }
        Kind::F32 => unreachable!(),
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    pub(super) fn block_scale_bits<const Q6: bool>(block: &[u8]) -> u32 {
        if Q6 {
            u32::from(half_bits(block, 208))
        } else {
            u32::from_le_bytes(block[..4].try_into().unwrap())
        }
    }

    #[inline]
    #[target_feature(enable = "f16c")]
    pub(super) unsafe fn block_scales<const Q6: bool>(block: &[u8]) -> [f32; 2] {
        let bits = block_scale_bits::<Q6>(block);
        let scales = _mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32));
        let d = _mm_cvtss_f32(scales);
        let dm = if Q6 {
            0.0
        } else {
            _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(scales, scales))
        };
        [d, dm]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn q4_scales(block: &[u8; Q4_BYTES], [d, dm]: [f32; 2]) -> [__m256; 2] {
        // Only the 12 metadata bytes are used. The load stays in the block.
        let encoded = unsafe { _mm_loadu_si128(block.as_ptr().add(4).cast()) };
        let low = _mm_and_si128(encoded, _mm_set1_epi8(63));
        let high = _mm_and_si128(_mm_srli_epi16::<2>(encoded), _mm_set1_epi8(48));
        let tail = _mm_srli_si128::<8>(encoded);
        let nibble = _mm_set1_epi8(15);
        let upper_scales = _mm_or_si128(_mm_and_si128(tail, nibble), high);
        let upper_mins = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16::<4>(tail), nibble),
            _mm_srli_si128::<4>(high),
        );
        let scales = _mm_unpacklo_epi32(low, upper_scales);
        let mins = _mm_unpacklo_epi32(_mm_srli_si128::<4>(low), upper_mins);
        [
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(scales)),
                _mm256_set1_ps(d),
            ),
            _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(mins)),
                _mm256_set1_ps(dm),
            ),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn q6_scales(bytes: &[u8; 8]) -> __m256 {
        let packed = _mm_cvtsi64_si128(i64::from_le_bytes(*bytes));
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn scale_halves(v: __m256) -> [__m128; 2] {
        [_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v)]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn q6_scale_halves(bytes: &[u8; 8], d: f32) -> [__m128; 2] {
        scale_halves(_mm256_mul_ps(_mm256_set1_ps(d), q6_scales(bytes)))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn low_pair(v: __m128) -> [f32; 2] {
        [
            _mm_cvtss_f32(v),
            _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(v, v)),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn q4_pairs([scales, mins]: [__m256; 2]) -> [[__m128; 2]; 4] {
        let [s0, s1] = scale_halves(scales);
        let [m0, m1] = scale_halves(mins);
        [
            [s0, m0],
            [_mm_movehl_ps(s0, s0), _mm_movehl_ps(m0, m0)],
            [s1, m1],
            [_mm_movehl_ps(s1, s1), _mm_movehl_ps(m1, m1)],
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn weights8<const SIGNED: bool>(codes: __m128i, scale: __m256, min: __m256) -> __m256 {
        let integers = if SIGNED {
            _mm256_cvtepi8_epi32(codes)
        } else {
            _mm256_cvtepu8_epi32(codes)
        };
        let codes = _mm256_cvtepi32_ps(integers);
        if SIGNED {
            _mm256_mul_ps(scale, codes)
        } else {
            // Q4_K's F16 significand, six-bit scale and four-bit code
            // need at most 21 bits. The product is exact in F32, so
            // fusing the subtraction preserves the decoded weight.
            _mm256_fmsub_ps(scale, codes, min)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn accumulate16<const SIGNED: bool>(
        sums: &mut [__m256; 2],
        codes: __m128i,
        x: &[f32; 16],
        scale: f32,
        min: f32,
    ) {
        let scale = _mm256_set1_ps(scale);
        let min = _mm256_set1_ps(min);
        for (j, (acc, codes)) in sums
            .iter_mut()
            .zip([codes, _mm_srli_si128::<8>(codes)])
            .enumerate()
        {
            let w = weights8::<SIGNED>(codes, scale, min);
            // Each load reads one half of the fixed-size input.
            let input = unsafe { _mm256_loadu_ps(x.as_ptr().add(j * 8)) };
            *acc = _mm256_fmadd_ps(w, input, *acc);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn accumulate32<const SIGNED: bool>(
        sums: &mut [__m256; 2],
        codes: __m256i,
        x: &[f32; 32],
        [a, b]: [f32; 2],
        min: f32,
    ) {
        let [x0, x1] = x.as_chunks::<16>().0 else {
            unreachable!();
        };
        accumulate16::<SIGNED>(sums, _mm256_castsi256_si128(codes), x0, a, min);
        accumulate16::<SIGNED>(sums, _mm256_extracti128_si256::<1>(codes), x1, b, min);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn q4_nibbles(packed: &[u8; 32], mask: __m256i) -> [__m256i; 2] {
        // SAFETY: The vector load reads exactly one packed nibble pair.
        let codes = unsafe { _mm256_loadu_si256(packed.as_ptr().cast()) };
        [
            _mm256_and_si256(codes, mask),
            _mm256_and_si256(_mm256_srli_epi16::<4>(codes), mask),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn q6_unsigned_codes<const LOW_SHIFT: i32, const HIGH_SHIFT: i32>(
        low: __m256i,
        high: __m256i,
    ) -> __m256i {
        let low = _mm256_and_si256(_mm256_srli_epi16::<LOW_SHIFT>(low), _mm256_set1_epi8(15));
        let high = _mm256_and_si256(_mm256_srli_epi16::<HIGH_SHIFT>(high), _mm256_set1_epi8(3));
        _mm256_or_si256(low, _mm256_slli_epi16::<4>(high))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn q6_codes<const LOW_SHIFT: i32, const HIGH_SHIFT: i32>(
        low: __m256i,
        high: __m256i,
    ) -> __m256i {
        _mm256_sub_epi8(
            q6_unsigned_codes::<LOW_SHIFT, HIGH_SHIFT>(low, high),
            _mm256_set1_epi8(32),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q6_half(block: &[u8; Q6_BYTES], half: usize) -> [__m256i; 3] {
        // Each of the two halves shares these vectors across four planes.
        // The caller bounds half to 0 or 1, so the final load ends at 192.
        unsafe {
            [
                _mm256_loadu_si256(block.as_ptr().add(half * 64).cast()),
                _mm256_loadu_si256(block.as_ptr().add(half * 64 + 32).cast()),
                _mm256_loadu_si256(block.as_ptr().add(128 + half * 32).cast()),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn q6_plane<const LOW_SHIFT: i32, const HIGH_SHIFT: i32>(
        sums: &mut [__m256; 2],
        low: __m256i,
        high: __m256i,
        x: &[f32; 32],
        scales: __m128,
    ) {
        accumulate32::<true>(
            sums,
            q6_codes::<LOW_SHIFT, HIGH_SHIFT>(low, high),
            x,
            low_pair(scales),
            0.0,
        );
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn q6_block(sums: &mut [__m256; 2], block: &[u8; Q6_BYTES], x: &[f32; BLOCK], d: f32) {
        let scales = block[192..208].as_chunks::<8>().0;
        for (half, (x, scales)) in x.as_chunks::<128>().0.iter().zip(scales).enumerate() {
            // SAFETY: The fixed-size input has exactly two halves.
            let [lo0, lo1, hi] = unsafe { q6_half(block, half) };
            let x = x.as_chunks::<32>().0;
            let [a, b] = q6_scale_halves(scales, d);
            q6_plane::<0, 0>(sums, lo0, hi, &x[0], a);
            q6_plane::<0, 2>(sums, lo1, hi, &x[1], _mm_movehl_ps(a, a));
            q6_plane::<4, 4>(sums, lo0, hi, &x[2], b);
            q6_plane::<4, 6>(sums, lo1, hi, &x[3], _mm_movehl_ps(b, b));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn expand32<const SIGNED: bool>(
        codes: __m256i,
        out: &mut [f32; 32],
        [lo, hi]: [f32; 2],
        min: f32,
    ) {
        let a = _mm256_castsi256_si128(codes);
        let b = _mm256_extracti128_si256::<1>(codes);
        let min = _mm256_set1_ps(min);
        for (i, (codes, scale)) in [a, _mm_srli_si128::<8>(a), b, _mm_srli_si128::<8>(b)]
            .into_iter()
            .zip([lo, lo, hi, hi])
            .enumerate()
        {
            let w = weights8::<SIGNED>(codes, _mm256_set1_ps(scale), min);
            // SAFETY: The four stores fill exactly the 32-value output.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), w) };
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn expand_q6_plane<const LO: i32, const HI: i32>(
        low: __m256i,
        high: __m256i,
        out: &mut [f32; 32],
        scales: __m128,
    ) {
        expand32::<true>(q6_codes::<LO, HI>(low, high), out, low_pair(scales), 0.0);
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn unpack_block(kind: Kind, block: &[u8], out: &mut [f32; BLOCK]) {
        match kind {
            Kind::Q4 => {
                let block: &[u8; Q4_BYTES] = block.try_into().unwrap();
                let factors = unsafe { block_scales::<false>(block) };
                let pairs = q4_pairs(q4_scales(block, factors));
                let mask = _mm256_set1_epi8(15);
                let packed = block[16..].as_chunks::<32>().0;
                for ((packed, dst), [scales, mins]) in
                    packed.iter().zip(out.as_chunks_mut::<64>().0).zip(pairs)
                {
                    let [low, high] = q4_nibbles(packed, mask);
                    let [s0, s1] = low_pair(scales);
                    let [m0, m1] = low_pair(mins);
                    let [lo, hi] = dst.as_chunks_mut::<32>().0 else {
                        unreachable!()
                    };
                    expand32::<false>(low, lo, [s0; 2], m0);
                    expand32::<false>(high, hi, [s1; 2], m1);
                }
            }
            Kind::Q6 => {
                let block: &[u8; Q6_BYTES] = block.try_into().unwrap();
                let [d, _] = unsafe { block_scales::<true>(block) };
                let scales = block[192..208].as_chunks::<8>().0;
                for (half, (dst, scales)) in out
                    .as_chunks_mut::<128>()
                    .0
                    .iter_mut()
                    .zip(scales)
                    .enumerate()
                {
                    // SAFETY: The fixed-size output has exactly two halves.
                    let [a, b, h] = unsafe { q6_half(block, half) };
                    let [s0, s1] = q6_scale_halves(scales, d);
                    let dst = dst.as_chunks_mut::<32>().0;
                    expand_q6_plane::<0, 0>(a, h, &mut dst[0], s0);
                    expand_q6_plane::<0, 2>(b, h, &mut dst[1], _mm_movehl_ps(s0, s0));
                    expand_q6_plane::<4, 4>(a, h, &mut dst[2], s1);
                    expand_q6_plane::<4, 6>(b, h, &mut dst[3], _mm_movehl_ps(s1, s1));
                }
            }
            Kind::F32 => unpack(kind, block, out),
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row<const Q6: bool>(packed: &[u8], x: &[f32]) -> f32 {
        unsafe {
            let mut sums = [_mm256_setzero_ps(); 2];
            if Q6 {
                for (block, x) in packed
                    .as_chunks::<Q6_BYTES>()
                    .0
                    .iter()
                    .zip(x.as_chunks::<BLOCK>().0)
                {
                    let [d, _] = block_scales::<true>(block);
                    q6_block(&mut sums, block, x, d);
                }
            } else {
                let mask = _mm256_set1_epi8(15);
                for (block, x) in packed
                    .as_chunks::<Q4_BYTES>()
                    .0
                    .iter()
                    .zip(x.as_chunks::<BLOCK>().0)
                {
                    let pairs = q4_pairs(q4_scales(block, block_scales::<false>(block)));
                    let packed = block[16..].as_chunks::<32>().0;
                    for ((packed, x), [scales, mins]) in
                        packed.iter().zip(x.as_chunks::<64>().0).zip(pairs)
                    {
                        // The low nibble group still precedes the high group.
                        let [lo, hi] = q4_nibbles(packed, mask);
                        let [s0, s1] = low_pair(scales);
                        let [m0, m1] = low_pair(mins);
                        let [x0, x1] = x.as_chunks::<32>().0 else {
                            unreachable!();
                        };
                        accumulate32::<false>(&mut sums, lo, x0, [s0; 2], m0);
                        accumulate32::<false>(&mut sums, hi, x1, [s1; 2], m1);
                    }
                }
            }
            let sum = _mm256_add_ps(sums[0], sums[1]);
            let sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
            let sum = _mm_hadd_ps(sum, sum);
            _mm_cvtss_f32(_mm_hadd_ps(sum, sum))
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn row<const Q6: bool>(packed: &[u8], x: &[f32]) -> f32 {
        // All groups have a multiple of eight columns; the source pointers
        // need no stronger alignment than their element types.
        unsafe {
            let mut sums = [vdupq_n_f32(0.0); 2];
            let mask4 = vdup_n_u8(15);
            let mask2 = vdup_n_u8(3);
            let center = vdup_n_u8(32);
            for (block, x) in packed
                .chunks_exact(if Q6 { Q6_BYTES } else { Q4_BYTES })
                .zip(x.chunks_exact(BLOCK))
            {
                let d = half(block, if Q6 { 208 } else { 0 });
                let dm = if Q6 { 0.0 } else { half(block, 2) };
                let width = if Q6 { 16 } else { 32 };
                for (g, xs) in x.chunks_exact(width).enumerate() {
                    let (lo, hi, ls, hs, scale, min) = if Q6 {
                        let (lo, hi, ls, hs, s) = q6_group(block, g);
                        (lo, hi, ls, hs, d * s, 0.0)
                    } else {
                        let (lo, ls, s, m) = q4_group(block, g);
                        (lo, 0, ls, 0, d * s, dm * m)
                    };
                    let ls = vdup_n_s8(-(ls as i8));
                    let hs = vdup_n_s8(-(hs as i8));
                    let min = vdupq_n_f32(min);
                    for i in (0..width).step_by(8) {
                        let low = vand_u8(vshl_u8(vld1_u8(block.as_ptr().add(lo + i)), ls), mask4);
                        let codes = if Q6 {
                            let high =
                                vand_u8(vshl_u8(vld1_u8(block.as_ptr().add(hi + i)), hs), mask2);
                            vsub_u8(vorr_u8(low, vshl_n_u8::<4>(high)), center)
                        } else {
                            low
                        };
                        let codes = vmovl_s8(vreinterpret_s8_u8(codes));
                        let w0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(codes))), scale);
                        let w1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(codes)), scale);
                        let w0 = if Q6 { w0 } else { vsubq_f32(w0, min) };
                        let w1 = if Q6 { w1 } else { vsubq_f32(w1, min) };
                        sums[0] = vfmaq_f32(sums[0], w0, vld1q_f32(xs.as_ptr().add(i)));
                        sums[1] = vfmaq_f32(sums[1], w1, vld1q_f32(xs.as_ptr().add(i + 4)));
                    }
                }
            }
            vaddvq_f32(vaddq_f32(sums[0], sums[1]))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_gguf_group_scales_mins_and_nibbles() {
        let mut b = [0_u8; Q4_BYTES];
        b[..4].copy_from_slice(&[0, 0x38, 0, 0x34]); // d=0.5, dmin=0.25
        b[4..16].copy_from_slice(&[
            0x41, 0x82, 0xc3, 0x04, 0x85, 0xc6, 0x07, 0x48, 0x9d, 0xaf, 0xb2, 0xc4,
        ]);
        for (pair, q) in b[16..].chunks_exact_mut(32).enumerate() {
            q.fill([0x21, 0x43, 0x65, 0x87][pair]);
            q[31] = q[0].rotate_left(4);
        }
        let mut w = [0.0; BLOCK];
        unpack(Kind::Q4, &b, &mut w);
        let scales = [1, 2, 3, 4, 29, 47, 50, 4];
        let mins = [5, 6, 7, 8, 41, 58, 11, 28];
        for g in 0..8 {
            for i in 0..32 {
                let q = if i == 31 { (g ^ 1) + 1 } else { g + 1 };
                assert_eq!(
                    w[g * 32 + i],
                    0.5 * scales[g] as f32 * q as f32 - 0.25 * mins[g] as f32
                );
            }
        }
    }

    #[test]
    fn q6_gguf_planes_halves_signed_scales_and_center() {
        let mut b = [0; Q6_BYTES];
        b[208..].copy_from_slice(&[0, 0x38]); // d=0.5
        for (quarter, bytes) in b[..128].chunks_exact_mut(32).enumerate() {
            bytes.fill([0x51, 0x62, 0x73, 0x84][quarter]);
        }
        b[128..160].fill(0xe4); // high planes: 0,1,2,3
        b[160..192].fill(0x1b); // high planes: 3,2,1,0
        for group in 0..16 {
            b[192 + group] = (group as i8 - 8) as u8;
        }
        let mut w = [0.0; BLOCK];
        unpack(Kind::Q6, &b, &mut w);
        let centered = [-31, -14, 5, 22, 19, 4, -9, -24];
        for (g, weights) in w.chunks_exact(16).enumerate() {
            assert_eq!(
                weights,
                &[0.5 * (g as f32 - 8.0) * centered[g / 2] as f32; 16]
            );
        }
    }

    #[test]
    fn embedding_reads_the_requested_row_at_the_tensor_offset() {
        let tensor = Tensor::new(3, (2 * BLOCK) as u16, 2, Kind::Q6);
        let mut bytes = vec![0; tensor.byte_range().end];
        for (i, block) in bytes[tensor.byte_range()]
            .chunks_exact_mut(Q6_BYTES)
            .enumerate()
        {
            block[192..208].fill((i + 1) as u8);
            block[208..210].copy_from_slice(&[0, 0x38]); // d=0.5, all codes=-32
        }
        for dot in [Dot::reference(), Dot::detected()] {
            let mut row = [f32::NAN; 2 * BLOCK];
            dot.embedding(&bytes, tensor, 1, &mut row);
            assert_eq!(&row[..BLOCK], &[-48.0; BLOCK]);
            assert_eq!(&row[BLOCK..], &[-64.0; BLOCK]);
        }
    }

    #[test]
    fn reference_dot_retains_small_terms_under_f32_cancellation() {
        let mut block = [0; Q4_BYTES];
        block[..2].copy_from_slice(&[0, 0x3c]); // d=1
        block[4] = 1;
        block[16..19].fill(1); // first three weights are 1
        let mut x = [0.0; BLOCK];
        x[..3].copy_from_slice(&[16_777_216.0, 1.0, -16_777_216.0]);
        assert_eq!(Dot::reference().row(Kind::Q4, &block, &x, None), 1.0);
    }

    #[test]
    fn detected_projection_survives_intermediate_overflow() {
        let mut q4 = [0; Q4_BYTES];
        q4[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        q4[4] = 1;
        q4[16..18].fill(2);
        let mut q6 = [0; Q6_BYTES];
        q6[208..].copy_from_slice(&f16::ONE.to_le_bytes());
        q6[192] = 1;
        q6[128..192].fill(0xaa);
        q6[..2].fill(2);
        let mut x = [0.0; 2 * BLOCK];
        x[0] = f32::MAX;
        x[1] = f32::from_bits(227 << 23); // 2^100
        x[BLOCK] = -f32::MAX;
        for (kind, packed) in [(Kind::Q4, q4.repeat(2)), (Kind::Q6, q6.repeat(2))] {
            assert_eq!(
                Dot::detected().row(kind, &packed, &x, None),
                2.0 * x[1],
                "{kind:?}"
            );
        }
    }

    #[test]
    fn detected_dot_matches_f64_reference_for_unaligned_rows() {
        let dot = Dot::detected();
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            assert!(matches!(dot.kernel, Kernel::Avx2));
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            assert!(matches!(dot.kernel, Kernel::Neon));
        }
        let mut seed = 42u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for kind in [Kind::Q4, Kind::Q6] {
            for k in [256, 1024, 2048, 3584] {
                let stride = kind.block_bytes();
                let mut raw: Vec<_> = (0..1 + k / BLOCK * stride).map(|_| next()).collect();
                let bytes = &mut raw[1..];
                let mut x = vec![0.0; k + 1];
                for v in &mut x[1..] {
                    *v = (next() as i8) as f32 / 71.0;
                }
                let mut abs_sum = 0.0f64;
                let mut sum = 0.0f64;
                for (i, block) in bytes.chunks_exact_mut(stride).enumerate() {
                    match kind {
                        Kind::Q4 => block[..4].copy_from_slice(&[next(), 0x27, next(), 0x29]),
                        Kind::Q6 => block[208..].copy_from_slice(&[next(), 0x23]),
                        Kind::F32 => unreachable!(),
                    }
                    let mut w = [0.0; BLOCK];
                    unpack(kind, block, &mut w);
                    for (w, &v) in w.into_iter().zip(&x[1 + i * BLOCK..]) {
                        let term = f64::from(w) * f64::from(v);
                        sum += term;
                        abs_sum += term.abs();
                    }
                }
                let want = sum as f32;
                assert_eq!(
                    Dot::reference().row(kind, bytes, &x[1..], None).to_bits(),
                    want.to_bits(),
                    "{kind:?}, k={k}"
                );
                let got = dot.row(kind, bytes, &x[1..], None);
                assert!(
                    f64::from((want - got).abs()) <= 2e-6 * abs_sum,
                    "k={k}: got {got}, want {want}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_packed_halves_preserve_fma_order_and_signed_codes() {
        let dot = Dot::detected();
        if !matches!(dot.kernel, Kernel::Avx2) {
            return;
        }
        let x: [f32; 2 * BLOCK] = std::array::from_fn(|i| (i as f32 - 251.0) / 37.0);
        for kind in [Kind::Q4, Kind::Q6] {
            let stride = kind.block_bytes();
            let mut bytes = [0_u8; 1 + 2 * Q6_BYTES];
            let row = &mut bytes[1..1 + 2 * stride];
            let mut lanes = [[0.0_f32; 8]; 2];
            for (b, (block, input)) in row
                .chunks_exact_mut(stride)
                .zip(x.chunks_exact(BLOCK))
                .enumerate()
            {
                for (i, byte) in block.iter_mut().enumerate() {
                    *byte = (93 * i + 161 * b + i / 3) as u8;
                }
                if matches!(kind, Kind::Q4) {
                    block[..4].copy_from_slice(&[0x57, 0x31, 0x92, 0x34]);
                } else {
                    block[208..].copy_from_slice(&[0x61, 0x27]);
                }
                let mut weights = [0.0; BLOCK];
                unpack(kind, block, &mut weights);
                for (i, (&w, &v)) in weights.iter().zip(input).enumerate() {
                    let lane = &mut lanes[i / 8 % 2][i % 8];
                    *lane = w.mul_add(v, *lane);
                }
            }
            let lanes = std::array::from_fn::<_, 8, _>(|i| lanes[0][i] + lanes[1][i]);
            let [a, b, c, d] = std::array::from_fn(|i| lanes[i] + lanes[4 + i]);
            let expected = (a + b) + (c + d);
            assert_eq!(dot.row(kind, row, &x, None).to_bits(), expected.to_bits());
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_expansion_preserves_column_order_and_weight_bits() {
        let dot = Dot::detected();
        if !matches!(dot.kernel, Kernel::Avx2) {
            return;
        }
        let mut words = [0; Q6_BYTES + 1];
        let scales = [0x0000_u16, 0x8000, 0x0001, 0x7bff, 0xbc00, 0x3333, 0x0400];
        for kind in [Kind::Q4, Kind::Q6] {
            let block = &mut words[1..][..kind.block_bytes()];
            for (seed, &scale) in scales.iter().enumerate() {
                for (i, byte) in block.iter_mut().enumerate() {
                    *byte = (97 * i + i / 3 + 41 * seed) as u8;
                }
                if kind == Kind::Q4 {
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                    block[2..4].copy_from_slice(&scales[scales.len() - 1 - seed].to_le_bytes());
                } else {
                    block[208..210].copy_from_slice(&scale.to_le_bytes());
                }
                let mut expected = [0.0; BLOCK];
                let mut actual = [f32::NAN; BLOCK];
                unpack(kind, block, &mut expected);
                dot.unpack(kind, block, &mut actual);
                assert_eq!(
                    actual.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "{kind:?}"
                );
            }
        }
    }
}
