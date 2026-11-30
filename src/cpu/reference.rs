//! Scalar arithmetic oracle for the fixed layer schedule. Dot products and
//! reductions are F64; recurrent state, cache writes, and graph activations
//! have the production boundaries. The quantized row oracle is in `quant`.

use super::execute::{CacheElement, Q_PER_KV, gdn_beta_scale, ordinary_gdn_innovation};
use crate::model::{G_DIM, HEAD};

pub(super) fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}

pub(super) fn sigmoid64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[cfg(feature = "lab")]
pub(super) fn phase(pos: usize) -> [[f32; 2]; crate::model::ROTARY_PAIRS] {
    std::array::from_fn(|i| {
        let inv = 1e7f64.powf(-(i as f64) / crate::model::ROTARY_PAIRS as f64);
        let (sin, cos) = (pos as f64 * inv).sin_cos();
        [cos as f32, sin as f32]
    })
}

pub(super) fn gdn_row<const COLD: bool>(
    row: &mut [f32; G_DIM],
    q: &[f32],
    k: &[f32],
    v: f32,
    decay: f32,
    beta: f32,
) -> f32 {
    for d in &mut *row {
        let prior = if COLD { 0.0 } else { f64::from(*d) };
        *d = (prior * f64::from(decay)) as f32;
    }
    let delta = gdn_beta_scale(beta) * (f64::from(v) - dot64(row, k));
    let narrow = delta as f32;
    if ordinary_gdn_innovation(narrow) || delta == 0.0 {
        let delta = f64::from(narrow);
        for (s, &key) in row.iter_mut().zip(k) {
            *s = (f64::from(*s) + delta * f64::from(key)) as f32;
        }
    } else {
        for (s, &key) in row.iter_mut().zip(k) {
            *s = delta.mul_add(f64::from(key), f64::from(*s)) as f32;
        }
    }
    dot64(row, q) as f32
}

pub(super) fn attend<T: CacheElement>(query: &[f32], keys: &[T], values: &[T], out: &mut [f32]) {
    let mut max = [f64::NEG_INFINITY; Q_PER_KV];
    let mut sum = [0.0f64; Q_PER_KV];
    let mut weighted = [[0.0f64; HEAD]; Q_PER_KV];
    let mut key = [0.0; HEAD];
    let mut value = [0.0; HEAD];
    for (k, v) in keys.chunks_exact(HEAD).zip(values.chunks_exact(HEAD)) {
        T::read(k, &mut key);
        T::read(v, &mut value);
        for (h, q) in query.chunks_exact(2 * HEAD).enumerate() {
            let score = dot64(&q[..HEAD], &key) / (HEAD as f64).sqrt();
            if !score.is_finite() {
                sum[h] = f64::NAN;
                continue;
            }
            // The winning score has unit weight. Keep the original F64
            // update order, including any NaN already in the accumulator.
            let peak = &mut max[h];
            let mass = &mut sum[h];
            let weighted = &mut weighted[h];
            if score > *peak {
                let previous = if *peak == f64::NEG_INFINITY {
                    0.0
                } else {
                    (*peak - score).exp()
                };
                *peak = score;
                *mass = previous * *mass + 1.0;
                for (acc, &v) in weighted.iter_mut().zip(&value) {
                    *acc = previous * *acc + f64::from(v);
                }
            } else {
                let current = if score == *peak {
                    1.0
                } else {
                    (score - *peak).exp()
                };
                *mass += current;
                for (acc, &v) in weighted.iter_mut().zip(&value) {
                    *acc += current * f64::from(v);
                }
            }
        }
    }
    for (h, (out, q)) in out
        .chunks_exact_mut(HEAD)
        .zip(query.chunks_exact(2 * HEAD))
        .enumerate()
    {
        for ((out, &gate), &acc) in out.iter_mut().zip(&q[HEAD..]).zip(&weighted[h]) {
            *out = (acc / sum[h] * sigmoid64(f64::from(gate))) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;
    use crate::cpu::execute::{CacheElement, Math, SplitKv, StateRow, attend};

    #[test]
    fn asymmetric_warm_state_delta_rule() {
        let cases = [
            (
                [0.2, 0.3, -0.4],
                [-0.3, 0.1, 0.5],
                0.65,
                0.75,
                0.4,
                [0.0837, -0.0529, 0.4105],
                -0.16333,
            ),
            (
                [0.3, -0.2, 0.1],
                [0.2, -0.5, 0.25],
                -0.33,
                0.6,
                0.25,
                [0.02934555, 0.020446125, 0.22020694],
                0.026735134,
            ),
        ];
        for math in [Math::Reference, Math::Scalar, Math::detected()] {
            let mut rows = [StateRow([0.0; G_DIM])];
            rows[0].0[..3].copy_from_slice(&[0.2, -0.1, 0.4]);
            for (q, k, v, decay, beta, expected, y) in cases {
                let mut qv = [0.0; G_DIM];
                let mut kv = [0.0; G_DIM];
                qv[..3].copy_from_slice(&q);
                kv[..3].copy_from_slice(&k);
                let mut out = [f32::NAN];
                math.gdn_rows::<false>(&mut rows, [&qv, &kv], &[v], decay, beta, &mut out);
                assert!((out[0] - y).abs() < 1e-6);
                let row = &rows[0].0;
                for (&actual, expected) in row.iter().zip(expected) {
                    assert!((actual - expected).abs() < 1e-6);
                }
                assert!(row[3..].iter().all(|&s| s == 0.0));
            }
        }
    }

    #[test]
    fn finite_innovation_survives_an_overflowing_residual() {
        let mut basis = [0.0; G_DIM];
        basis[0] = 1.0;
        let large = 3.0 * 2.0_f32.powi(126);
        for math in [Math::Reference, Math::Scalar, Math::detected()] {
            for scale in [0.0, 0.25] {
                let mut rows = [
                    StateRow(basis.map(|x| x * -large)),
                    StateRow(basis.map(|x| x * large)),
                ];
                let mut out = [f32::NAN; 2];
                math.gdn_rows::<false>(
                    &mut rows,
                    [&basis; 2],
                    &[large, -large],
                    1.0,
                    scale,
                    &mut out,
                );
                let expected = large * (1.0 - 2.0 * scale);
                assert_eq!(out, [-expected, expected]);
                assert_eq!(rows[0].0, basis.map(|x| x * -expected));
                assert_eq!(rows[1].0, basis.map(|x| x * expected));
            }
            let mut row = [StateRow(basis)];
            let mut out = [0.0];
            math.gdn_rows::<false>(&mut row, [&basis; 2], &[f32::INFINITY], 1.0, 0.25, &mut out);
            assert!(!out[0].is_finite());
        }
    }

    #[test]
    fn overflowing_prediction_and_innovation_preserve_finite_recurrent_state() {
        let large = 3.0 * 2.0_f32.powi(126);
        let mut q = [0.0; G_DIM];
        q[0] = 0.0625;
        let mut k = [0.0; G_DIM];
        k[..4].fill(0.5);
        for math in [Math::Scalar, Math::detected(), Math::Reference] {
            for (value, beta, factor) in [(0.0, 0.25, 0.75), (-large, 0.75, -0.125)] {
                let mut rows = [StateRow([0.0; G_DIM])];
                rows[0].0[..4].fill(large);
                let mut out = [0.0];
                math.gdn_rows::<false>(&mut rows, [&q, &k], &[value], 1.0, beta, &mut out);
                assert_eq!(rows[0].0[..4], [large * factor; 4]);
                assert_eq!(rows[0].0[4..], [0.0; G_DIM - 4]);
                assert_eq!(out, [large * factor * q[0]]);
            }
        }
    }

    #[test]
    fn overflowing_prediction_keeps_small_recurrent_updates_and_readout() {
        let mut state = [0.0; G_DIM];
        let mut key = [0.0; G_DIM];
        // The positive and negative products occupy distinct accumulator
        // lanes in the scalar, AVX2 and NEON reductions. Each sign
        // overflows separately, while the key's squared norm stays below one.
        for base in (0..G_DIM).step_by(32) {
            state[base] = f32::MAX;
            state[base + 29] = -f32::MAX;
            key[base] = 0.3125;
            key[base + 29] = 0.3125;
        }
        // The large pairs cancel. The two medium terms bracket a product
        // of four that is smaller than an F64 ulp of either medium term.
        state[5..8].copy_from_slice(&[2.0_f32.powi(70), 64.0, -2.0_f32.powi(70)]);
        key[5..8].fill(0.0625);
        key[4] = 0.125;
        for math in [Math::Scalar, Math::detected()] {
            let mut query = [0.0; G_DIM];
            query[4] = 0.0625;
            for cancel_in_readout in [false, true] {
                if cancel_in_readout {
                    query[0] = 0.03125;
                    query[29] = 0.03125;
                }
                let mut rows = [StateRow(state)];
                let mut out = [0.0];
                math.gdn_rows::<false>(&mut rows, [&query, &key], &[12.0], 1.0, 0.5, &mut out);
                // beta * (value - key·state) = 0.5 * (12 - 4) = 4.
                assert_eq!(rows[0].0[4], 0.5);
                assert_eq!(out, [0.03125], "readout cancellation: {cancel_in_readout}");
            }
        }
    }

    #[test]
    fn recurrent_query_dot_recovers_overflow_after_a_finite_innovation() {
        // Squared norm is below 1 / G_DIM, as for a production query.
        // On the scalar and AVX2 trees the F32 partials round upward
        // enough to overflow, even though the exact dot fits in F32.
        let pattern = [0x3bff_fff7, 0x3c00_000c, 0x3bff_fff7, 0x3bff_fff9];
        let q = std::array::from_fn(|i| f32::from_bits(pattern[i % pattern.len()]));
        let mut k = [0.0; G_DIM];
        k[0] = 1.0;
        for (profile, math) in [
            ("scalar", Math::Scalar),
            ("detected", Math::detected()),
            ("reference", Math::Reference),
        ] {
            for value in [f32::MAX, -f32::MAX] {
                let mut rows = [StateRow([value; G_DIM])];
                rows[0].0[0] = value * 0.5;
                let mut out = [0.0];
                math.gdn_rows::<false>(&mut rows, [&q, &k], &[value], 1.0, 1.0, &mut out);
                assert_eq!(rows[0].0, [value; G_DIM], "{profile}");
                assert_eq!(out, [value], "{profile}");
            }
        }
    }

    #[test]
    fn overflowing_prediction_preserves_beta_beyond_the_old_underflow_cutoff() {
        let mut k = [0.0625; G_DIM];
        k[G_DIM - 1] = 0.625;
        let logit = -194.25_f32;
        let hi = f32::MAX;
        let residual = -f64::from(hi) * (1.0 + (G_DIM - 1) as f64 / 16.0);
        let expected = ((residual * f64::from(logit).exp()) as f32) * k[G_DIM - 1];
        assert_eq!(expected, -f32::from_bits(1));
        for math in [Math::Scalar, Math::detected(), Math::Reference] {
            let mut rows = [StateRow([hi; G_DIM])];
            rows[0].0[G_DIM - 1] = 0.0;
            math.gdn_rows::<false>(
                &mut rows,
                [&[0.0; G_DIM], &k],
                &[-hi],
                1.0,
                crate::cpu::execute::gdn_beta(logit),
                &mut [0.0],
            );
            assert_eq!(rows[0].0[G_DIM - 1], expected);
        }
    }

    #[test]
    fn causal_attention_and_split_softmax_match_weighted_mean() {
        let slots = 257;
        let mut key = vec![f16::ZERO; slots * HEAD];
        let mut value = vec![f16::ZERO; slots * HEAD];
        let mut query = [0.0; Q_PER_KV * 2 * HEAD];
        for q in query.chunks_exact_mut(2 * HEAD) {
            q[0] = 16.0;
        }
        for t in 0..slots {
            key[t * HEAD] = f16::from_f32(if t < 128 { -4.0 } else { 0.5 });
            value[t * HEAD] = f16::from_f32(if t < 128 { 2.0 } else { -0.25 });
        }
        for n in [1, 128, 129, slots] {
            let first = n.min(128) as f64 * (-4.0f64).exp();
            let next = (n - n.min(128)) as f64 * 0.5f64.exp();
            let expected = (0.5 * (2.0 * first - 0.25 * next) / (first + next)) as f32;
            for math in [Math::Reference, Math::Scalar, Math::detected()] {
                for split in [SplitKv::Off, SplitKv::Serial] {
                    let mut out = [0.0; Q_PER_KV * HEAD];
                    attend(
                        math,
                        &query,
                        &key[..n * HEAD],
                        &value[..n * HEAD],
                        &mut out,
                        split,
                    );
                    for h in out.chunks_exact(HEAD) {
                        assert!(
                            (h[0] - expected).abs() < 2e-6,
                            "{n}: {} != {expected}",
                            h[0]
                        );
                        assert!(h[1..].iter().all(|&v| v == 0.0));
                    }
                }
            }
        }
    }

    #[test]
    fn half_cache_preserves_subnormal_signed_zero_and_even_tie() {
        use half::slice::HalfFloatSliceExt;
        let mut data = [0.0; HEAD];
        data[..4].copy_from_slice(&[-0.0, 2.0f32.powi(-24), 1.0 + 2.0f32.powi(-11), 65504.0]);
        let mut half = [f16::ZERO; HEAD];
        half.convert_from_f32_slice(&data);
        let mut got = [0.0; HEAD];
        <f16 as CacheElement>::read(&half, &mut got);
        assert_eq!(got[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(&got[1..4], &[2.0f32.powi(-24), 1.0, 65504.0]);
    }
}
