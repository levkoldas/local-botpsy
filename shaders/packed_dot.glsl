#ifndef BOTPSY_PACKED_DOT_GLSL
#define BOTPSY_PACKED_DOT_GLSL
#include "activation.glsl"

// Decode four unsigned Q4_K or Q6_K codes into consecutive bytes. Center
// Q6_K in the integer accumulator instead of subtracting 32 from each byte.
uint packed_weight_codes(uint block_word, uint block_words, uint group, uint word) {
    if (block_words == 36u) {
        uint nibbles = pc.weights.w[block_word + 4u + (group >> 1u) * 8u + word];
        return (nibbles >> ((group & 1u) * 4u)) & 0x0f0f0f0fu;
    }
    uint block_half = group >> 2u;
    uint plane = group & 3u;
    uint ql = pc.weights.w[block_word + 5u + block_half * 16u + (plane & 1u) * 8u + word];
    uint qh = pc.weights.w[block_word + 37u + block_half * 8u + word];
    uint low = (ql >> ((plane >> 1u) * 4u)) & 0x0f0f0f0fu;
    uint high = (qh >> (plane * 2u)) & 0x03030303u;
    return low | (high << 4u);
}

uvec2 packed_weight_factors(uint block_word, uint block_words, uint group) {
    vec2 d = unpackHalf2x16(pc.weights.w[block_word]);
    if (block_words == 36u) {
        return floatBitsToUint(d * vec2(quant_q4_scale_min(block_word, group)));
    }
    // Stage the two signed bytes and their common block scale in the
    // same two words as Q4_K's independent floating-point factors.
    uint scale_index = 2u * group;
    uint scale_word = uint(quant_q6_scale_word(block_word, scale_index));
    return uvec2(scale_word >> ((scale_index & 3u) * 8u), floatBitsToUint(d.x));
}

int packed_dot4(uint weights, uint activation) {
    return dotPacked4x8EXT(int(activation), weights);
}

// Each Q4 factor is a finite half multiplied by a 6-bit integer, so it
// is exact in units of 2^-24. Even after multiplying by a 32-code sum,
// the magnitude fits in 62 bits. Return the low word first.
uvec2 q4_fixed_term(uint bits, int sum) {
    uint exponent = (bits >> 23u) & 255u;
    int shift = int(exponent) - 126;
    uint hi, lo;
    umulExtended(f32_significand(bits, exponent), uint(abs(sum)), hi, lo);
    if (shift == 0) return uvec2(lo, hi);
    if (shift > 0) return uvec2(lo << shift, (hi << shift) | (lo >> (32 - shift)));
    shift = -shift;
    return uvec2((lo >> shift) | (hi << (32 - shift)), hi >> shift);
}

float q4_cancelled_coefficient(uvec2 factors, int dot, int sum, float minimum) {
    // Cancellation means both products have the same sign. Subtract
    // their exact magnitudes and then apply the original sign.
    uvec2 a = q4_fixed_term(factors.x, dot);
    uvec2 b = q4_fixed_term(factors.y, sum);
    uint lo = a.x - b.x;
    uint hi = a.y - b.y - uint(a.x < b.x);
    if ((lo | hi) == 0u) return 0.0;
    bool negative = (hi & 0x80000000u) != 0u;
    if (negative) {
        hi = ~hi + uint(lo == 0u);
        lo = 0u - lo;
    }
    int top = hi == 0u ? findMSB(lo) : 32 + findMSB(hi);
    uint shift = uint(max(top - 23, 0));
    uint significand = shift == 0u ? lo : round_shift_even(hi, lo, shift);
    float result = ldexp(float(significand), int(shift) - 24);
    return negative != (minimum < 0.0) ? -result : result;
}

float packed_group_apply(uint block_words, uvec2 factors, ivec2 dots, ivec2 sums, uint scale_bits) {
    float combined;
    if (block_words == 36u) {
        // One pair of Q4_K factors covers the entire 32-value group.
        vec2 d = uintBitsToFloat(factors);
        int dot = dots.x + dots.y;
        int sum = sums.x + sums.y;
        precise float minimum = d.y * float(sum);
        combined = fma(d.x, float(dot), -minimum);
        if (abs(combined) < abs(minimum) * (1.0 / 256.0)) {
            // Recover when cancellation consumes eight or more leading bits.
            combined = q4_cancelled_coefficient(factors, dot, sum, minimum);
        }
    } else {
        int packed_scales = int(factors.x);
        ivec2 scales = ivec2(bitfieldExtract(packed_scales, 0, 8), bitfieldExtract(packed_scales, 8, 8));
        ivec2 terms = scales * (dots - 32 * sums);
        // 32 * 128 * 32 * 127 < 2^24. Combine before any rounding;
        // converting the sum to F32 is exact even with heavy cancellation.
        combined = uintBitsToFloat(factors.y) * float(terms.x + terms.y);
    }
    if (scale_bits < 0x00800000u) {
        // Apply a subnormal scale without consuming it as a float. The
        // final product can be normal even when the scale itself is not.
        precise float scaled = (float(scale_bits) * uintBitsToFloat(0x01000000u)) * combined;
        return scaled * (1.0 / 16777216.0);
    }
    return uintBitsToFloat(scale_bits) * combined;
}

// A group can stay in registers across head rows, or be loaded once for a
// matvec lane. The batch variant reuses the same layout in shared memory.
struct PackedActivation {
    uvec4 lo;
    uvec4 hi;
    ivec2 sums;
    uint scale_bits;
};

PackedActivation packed_activation_load(uint base) {
    return PackedActivation(
        uvec4(pc.arena.w[base], pc.arena.w[base + 1u], pc.arena.w[base + 2u], pc.arena.w[base + 3u]),
        uvec4(pc.arena.w[base + 4u], pc.arena.w[base + 5u], pc.arena.w[base + 6u], pc.arena.w[base + 7u]),
        ivec2(pc.arena.w[base + ACTIVATION_SUM_WORD], pc.arena.w[base + ACTIVATION_SUM_WORD + 1u]),
        pc.arena.w[base + ACTIVATION_SCALE_WORD]);
}

float packed_group_dot(uint block_word, uint block_words, uint group, PackedActivation x) {
    ivec2 dots = ivec2(0);
    for (uint word = 0u; word < ACTIVATION_CODE_WORDS / 2u; ++word) {
        uint hi = word + ACTIVATION_CODE_WORDS / 2u;
        dots.x += packed_dot4(packed_weight_codes(block_word, block_words, group, word), x.lo[word]);
        dots.y += packed_dot4(packed_weight_codes(block_word, block_words, group, hi), x.hi[word]);
    }
    return packed_group_apply(block_words, packed_weight_factors(block_word, block_words, group), dots, x.sums, x.scale_bits);
}

#endif
