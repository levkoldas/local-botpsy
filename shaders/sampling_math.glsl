#ifndef BOTPSY_SAMPLING_MATH_GLSL
#define BOTPSY_SAMPLING_MATH_GLSL

float sampling_divide(float value, float denominator) {
    // Vulkan only specifies F32 OpFDiv accuracy for positive denominators
    // in [2^-126, 2^126]. Scale both inputs by an exact power of two for
    // larger valid settings, so a reciprocal does not flush to zero.
    if (denominator > uintBitsToFloat(0x7e800000u)) {
        precise float x = value * 0.25;
        precise float y = denominator * 0.25;
        return x / y;
    }
    return value / denominator;
}

#include "f32_scale.glsl"

// Divide a positive score by a normal repeat >= 1 with an exact quotient
// at or below MIN_NORMAL. Round once in integer units of 2^-149.
float divide_subnormal_score(uint score, uint repeat) {
    uint es = score >> 23u;
    uint er = repeat >> 23u;
    int shift = int(max(es, 1u)) - int(er) + 149;
    uint numerator = f32_significand(score, es);
    uint divisor = f32_significand(repeat, er);
    if (shift < 0) {
        // The significand ratio is strictly less than two.
        return uintBitsToFloat(uint(shift == -1 && numerator > divisor));
    }
    uint units = uint(numerator >= divisor);
    uint remainder = numerator - units * divisor;
    // The shift is at most 23. Process up to eight bits at a time so
    // the shifted 24-bit remainder still fits in a single uint.
    while (shift != 0 && remainder != 0u) {
        int step = min(shift, 8);
        remainder <<= step;
        uint digit = remainder / divisor;
        remainder -= digit * divisor;
        units = (units << step) | digit;
        shift -= step;
    }
    units <<= shift;
    uint twice = remainder * 2u;
    units += uint(twice > divisor || (twice == divisor && (units & 1u) != 0u));
    return uintBitsToFloat(units);
}

// Finite F32 scores in unsigned total order. Normalize both zero signs, but
// compare subnormal bit patterns without relying on the driver's FP mode.
uint ranked_score_key(float score) {
    uint bits = floatBitsToUint(score);
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    return bits ^ ((0u - (bits >> 31u)) | 0x80000000u);
}

uint ranked_score_bits(uint key) {
    return (key & 0x80000000u) != 0u ? key ^ 0x80000000u : ~key;
}

bool rank_better(uint a, uint i, uint b, uint j) {
    return a > b || (a == b && i < j);
}

// Reduce a nonempty run of adjacent (score key, token ID) pairs.
uvec2 best_of_singletons(uint base, uint lists) {
    uvec2 best = uvec2(pc.arena.w[base], pc.arena.w[base + 1u]);
    for (uint i = 1u; i < lists; ++i) {
        uint at = base + 2u * i;
        uvec2 next = uvec2(pc.arena.w[at], pc.arena.w[at + 1u]);
        if (rank_better(next.x, next.y, best.x, best.y)) best = next;
    }
    return best;
}

#endif
