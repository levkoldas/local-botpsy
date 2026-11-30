// Up to 8192 finite F32 products (more than a full projection row) need
// 554 product bits, thirteen sum bits, and one sign bit. A product touches
// at most three limbs; i64 leaves room for deferred carries (Neal, arXiv:1505.05571).
#[derive(Default)]
pub(super) struct ExactProducts {
    limbs: [i64; 18],
    invalid: bool,
}

impl ExactProducts {
    // The smallest nonzero product is 2^-298.
    const UNIT: usize = 298;

    #[inline]
    pub(super) fn add(&mut self, a: f32, b: f32) {
        const FRACTION: u32 = 0x007f_ffff;
        let [a, b] = [a.to_bits(), b.to_bits()];
        let ea = (a >> 23) & 255;
        let eb = (b >> 23) & 255;
        if ea == 255 || eb == 255 {
            self.invalid = true;
            return;
        }
        let ma = (a & FRACTION) | (u32::from(ea != 0) << 23);
        let mb = (b & FRACTION) | (u32::from(eb != 0) << 23);
        if ma == 0 || mb == 0 {
            return;
        }
        let product = u64::from(ma) * u64::from(mb);
        let offset = ea.max(1) + eb.max(1) - 2;
        let slot = (offset / 32) as usize;
        let shift = offset % 32;
        let low = (product << shift) as u32;
        let high = product >> (32 - shift);
        let sign = 1 - i64::from((a ^ b) >> 31) * 2;
        self.limbs[slot] += sign * i64::from(low);
        self.limbs[slot + 1] += sign * i64::from(high as u32);
        self.limbs[slot + 2] += sign * (high >> 32) as i64;
    }

    pub(super) fn into_f32(mut self, scale_down: usize) -> f32 {
        self.round_f32(scale_down)
    }

    fn finish_projection(mut self, residual: Option<f32>) -> f32 {
        let dot = self.round_f32(0);
        let Some(residual) = residual else {
            return dot;
        };
        let sum = residual + dot;
        if sum.is_infinite()
            && residual.is_finite()
            && residual != 0.0
            && (dot.is_finite() || dot.is_sign_negative() != residual.is_sign_negative())
        {
            // Rounding leaves normalized magnitude limbs. Restore their sign
            // before adding the residual; the products need not be decoded again.
            if dot.is_sign_negative() {
                for limb in &mut self.limbs {
                    *limb = -*limb;
                }
            }
            self.add(residual, 1.0);
            return self.into_f32(0);
        }
        sum
    }

    fn round_f32(&mut self, scale_down: usize) -> f32 {
        if self.invalid {
            return f32::NAN;
        }
        let Some((negative, high)) = self.magnitude() else {
            return 0.0;
        };
        self.normalized_f32(scale_down, negative, high)
    }

    fn normalized_f32(&self, scale_down: usize, negative: bool, high: usize) -> f32 {
        let sign = u32::from(negative) << 31;
        let unit = Self::UNIT + scale_down;
        // A normal's retained leading bit supplies one exponent unit.
        let exponent = high.saturating_sub(unit - 126);
        if exponent >= 254 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        let drop = high.saturating_sub(23).max(unit - 149);
        let significand = self.rounded_significand(drop) as u32;
        f32::from_bits(sign | (((exponent as u32) << 23) + significand))
    }

    pub(super) fn into_f64(mut self) -> f64 {
        if self.invalid {
            return f64::NAN;
        }
        let Some((negative, high)) = self.magnitude() else {
            return 0.0;
        };
        self.normalized_f64(negative, high)
    }

    pub(super) fn projection_operand(mut self) -> (f32, f64) {
        if self.invalid {
            return (f32::NAN, f64::NAN);
        }
        let Some((negative, high)) = self.magnitude() else {
            return (0.0, 0.0);
        };
        // Preserve direct F32 rounding as well as the wider value where
        // F32 loses the most information: underflow and overflow.
        let rounded = self.normalized_f32(0, negative, high);
        let wide = if rounded.is_infinite() || rounded.abs() <= f32::MIN_POSITIVE {
            self.normalized_f64(negative, high)
        } else {
            f64::from(rounded)
        };
        (rounded, wide)
    }

    fn normalized_f64(&self, negative: bool, high: usize) -> f64 {
        let drop = high.saturating_sub(52);
        // Both the rounded integer (at most 2^53) and the power-of-two
        // scaling are exact in F64 over the entire accumulator range.
        let scale = f64::from_bits(((drop + 1023 - Self::UNIT) as u64) << 52);
        let value = self.rounded_significand(drop) as i64 as f64 * scale;
        if negative { -value } else { value }
    }

    fn magnitude(&mut self) -> Option<(bool, usize)> {
        let mut carry = 0;
        for limb in &mut self.limbs {
            let sum = *limb + carry;
            *limb = i64::from(sum as u32);
            carry = sum >> 32;
        }
        let negative = carry < 0;
        if negative {
            let mut borrow = 0;
            for limb in &mut self.limbs {
                let negated = borrow - *limb;
                *limb = i64::from(negated as u32);
                borrow = negated >> 32;
            }
        }
        let top = self.limbs.iter().rposition(|&word| word != 0)?;
        let high = 32 * top + (self.limbs[top] as u32).ilog2() as usize;
        Some((negative, high))
    }

    #[inline]
    fn rounded_significand(&self, drop: usize) -> u64 {
        let slot = drop / 32;
        let shift = drop % 32;
        let pair = (self.limbs[slot] as u64) | ((self.limbs[slot + 1] as u64) << 32);
        let mut significand = pair >> shift;
        if shift != 0 {
            // An F64 significand can span three limbs at an unaligned cut.
            let high = self.limbs.get(slot + 2).copied().unwrap_or(0);
            significand |= (high as u64) << (64 - shift);
        }
        if drop != 0 {
            let round_word = (drop - 1) / 32;
            let mask = 1 << ((drop - 1) % 32);
            let word = self.limbs[round_word] as u32;
            if word & mask != 0
                && (significand & 1 != 0
                    || word & (mask - 1) != 0
                    || self.limbs[..round_word].iter().any(|&bits| bits != 0))
            {
                significand += 1;
            }
        }
        significand
    }
}

#[inline]
pub(super) fn projection_result(
    dot: f32,
    residual: Option<f32>,
    exact: impl FnOnce() -> ExactProducts,
) -> f32 {
    let sum = residual.map_or(dot, |value| value + dot);
    if sum.is_finite() {
        sum
    } else {
        retry_projection(dot, residual, sum, exact)
    }
}

#[cold]
#[inline(never)]
fn retry_projection(
    dot: f32,
    residual: Option<f32>,
    sum: f32,
    exact: impl FnOnce() -> ExactProducts,
) -> f32 {
    if !dot.is_finite() {
        return exact().finish_projection(residual);
    }
    let Some(residual) = residual.filter(|value| value.is_finite()) else {
        return sum;
    };
    // The rounded dot was finite, but its residual addition overflowed.
    // Combine the exact dot and residual before the only rounding.
    let mut exact = exact();
    exact.add(residual, 1.0);
    exact.into_f32(0)
}

#[cfg(test)]
#[test]
fn rounds_a_full_projection_of_maximum_products_to_f64() {
    let mut dot = ExactProducts::default();
    for _ in 0..8192 {
        dot.add(f32::MAX, f32::MAX);
    }
    let max = f64::from(f32::MAX);
    assert_eq!(dot.into_f64(), (max * max) * 8192.0);
}
