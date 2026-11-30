#ifndef BOTPSY_F32_SCALE_GLSL
#define BOTPSY_F32_SCALE_GLSL

const float F32_UP_24 = 16777216.0;

// Scale by 2^24 without first consuming a subnormal in an FP instruction.
// The caller bounds the magnitude so the scaled result cannot overflow.
float scale_f32_up_24(uint bits) {
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude < 0x00800000u) {
        float scaled = float(magnitude) * uintBitsToFloat(0x01000000u); // 2^-125
        return (bits >> 31u) == 0u ? scaled : -scaled;
    }
    return uintBitsToFloat(bits) * F32_UP_24;
}

uint f32_significand(uint bits, uint exponent) {
    return (bits & 0x007fffffu) | (exponent == 0u ? 0u : 0x00800000u);
}

// Round an unsigned two-word value right by 1..63 bits. The caller
// ensures the retained result fits in 32 bits.
uint round_shift_even(uint hi, uint lo, uint shift) {
    uint retained = shift < 32u ? (lo >> shift) | (hi << (32u - shift))
                                : hi >> (shift - 32u);
    uint round_bit = 1u << ((shift - 1u) & 31u);
    uint discarded = shift > 32u ? hi : lo;
    uint sticky = (shift > 32u ? lo : 0u) | (discarded & (round_bit - 1u));
    uint round_up = uint((discarded & round_bit) != 0u && (sticky | (retained & 1u)) != 0u);
    return retained + round_up;
}

float f32_subnormal_product(uint a, uint b, uint scale_down) {
    uint ea = (a >> 23u) & 255u;
    uint eb = (b >> 23u) & 255u;
    // In units of 2^-149 the scaled product is ma * mb / 2^shift.
    // The caller bounds it below the normal range, so shift is positive.
    uint shift = 151u + scale_down - max(ea, 1u) - max(eb, 1u);
    uint sign_bit = (a ^ b) & 0x80000000u;
    if (shift > 48u) return uintBitsToFloat(sign_bit);

    uint hi, lo;
    umulExtended(f32_significand(a, ea), f32_significand(b, eb), hi, lo);
    return uintBitsToFloat(sign_bit | round_shift_even(hi, lo, shift));
}

// Multiply a tiny operand from its bits. An extra downshift of one folds
// in SiLU's half gate without rounding the half before the multiplication.
float f32_mul_tiny(uint bits, float factor, uint extra_downshift) {
    precise float scaled = scale_f32_up_24(bits) * factor;
    uint exponent_offset = extra_downshift << 23u;
    uint magnitude = floatBitsToUint(scaled) & 0x7fffffffu;
    if (magnitude < 0x0c800000u + exponent_offset) { // 2^-102, before the extra shift
        return f32_subnormal_product(bits, floatBitsToUint(factor), extra_downshift);
    }
    return scaled * uintBitsToFloat(0x33800000u - exponent_offset); // 2^-24, before the extra shift
}

float add_residual(float a, float b) {
    // Above this bound, distinct normal inputs cannot cancel to a
    // subnormal. Keep the ordinary add on the hot path.
    const uint cutoff = 0x0c800000u; // 2^-102
    uint magnitude = max(floatBitsToUint(a) & 0x7fffffffu, floatBitsToUint(b) & 0x7fffffffu);
    if (magnitude - 1u < cutoff) {
        precise float scaled = scale_f32_up_24(floatBitsToUint(a)) +
                               scale_f32_up_24(floatBitsToUint(b));
        if (abs(scaled) < uintBitsToFloat(cutoff)) {
            // Exact units of 2^-149 after undoing the 2^24 boost. Write
            // subnormal bits directly, since the final multiply could flush.
            uint units = uint(abs(scaled) * uintBitsToFloat(0x7e000000u)); // 2^125
            return uintBitsToFloat((floatBitsToUint(scaled) & 0x80000000u) | units);
        }
        return scaled * (1.0 / F32_UP_24);
    }
    precise float sum = a + b;
    return sum;
}

#endif
