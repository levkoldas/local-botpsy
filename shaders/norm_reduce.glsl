#ifndef BOTPSY_NORM_REDUCE_GLSL
#define BOTPSY_NORM_REDUCE_GLSL

// Scale before squaring. Even 1024 squares of F32 MAX then sum below 2^122.
// On retry, apply the scaled inverse before NORM_DOWN to keep tiny, but
// representable, normalized components from flushing to zero.
const int NORM_SHIFT = 72;
const float NORM_DOWN = uintBitsToFloat(uint(127 - NORM_SHIFT) << 23u);
const float NORM_LIMIT = uintBitsToFloat(0x7f7fffffu);

#ifdef BOTPSY_NORM_QK
#define NORM_SUM vec2
#else
#define NORM_SUM float
#endif

shared NORM_SUM norm_squares[136];

void reduce_norm_squares(NORM_SUM partial, uint lane) {
    norm_squares[lane] = partial;
    barrier();
    if (lane < 8u) {
        NORM_SUM a = NORM_SUM(0.0);
        NORM_SUM b = NORM_SUM(0.0);
        for (uint i = lane; i < 128u; i += 16u) {
            a += norm_squares[i];
            b += norm_squares[i + 8u];
        }
        norm_squares[128u + lane] = a + b;
    }
    barrier();
}

// The eight summaries are disjoint from the next pass's lane stores.
// Its first barrier orders their reads before the summaries are overwritten.
NORM_SUM norm_total() {
    NORM_SUM a = (norm_squares[128] + norm_squares[129]) + (norm_squares[130] + norm_squares[131]);
    NORM_SUM b = (norm_squares[132] + norm_squares[133]) + (norm_squares[134] + norm_squares[135]);
    return a + b;
}

#undef NORM_SUM
float paired_squares(vec2 x) {
    return fma(x.x, x.x, x.y * x.y);
}

#ifndef BOTPSY_NORM_QK
#include "f32_scale.glsl"

float reduce_rms_inverse(float partial, uint lane, float reciprocal_width, float epsilon) {
    reduce_norm_squares(partial, lane);
    // Finish the same tree in each lane rather than waiting at another
    // barrier for the leader to publish the inverse.
    const float total = norm_total();
    // Also retry if overflow saturated under rounding toward zero.
    return total >= NORM_LIMIT ? 0.0 : inversesqrt(total * reciprocal_width + epsilon);
}

const float NORM_MIN_NORMAL = uintBitsToFloat(0x00800000u);

// The caller checks that the inputs and inverse are finite and nonzero.
// Keep the exponent separate so another multiplier can join the product.
float rms_gain_fraction(uint bits, uint gain_bits, float scale, bool split_scale, out int power) {
    bool tiny_input = (bits & 0x7fffffffu) < 0x00800000u;
    bool tiny_gain = (gain_bits & 0x7fffffffu) < 0x00800000u;
    float value = tiny_input ? scale_f32_up_24(bits) : uintBitsToFloat(bits);
    float weight = tiny_gain ? scale_f32_up_24(gain_bits) : uintBitsToFloat(gain_bits);
    int e_x, e_scale, e_gain;
    float m_x = frexp(value, e_x);
    float m_scale = frexp(scale, e_scale);
    float m_gain = frexp(weight, e_gain);
    precise float product = (m_x * m_scale) * m_gain;
    power = e_x + e_scale + e_gain
        - (split_scale ? NORM_SHIFT : 0) - (tiny_input ? 24 : 0) - (tiny_gain ? 24 : 0);
    return product;
}

float recover_rms_gain(float unit, float x, float scale, bool split_scale, float gain) {
    uint bits = floatBitsToUint(x);
    uint magnitude = bits & 0x7fffffffu;
    uint gain_bits = floatBitsToUint(gain);
    uint gain_magnitude = gain_bits & 0x7fffffffu;
    if (magnitude == 0u || magnitude > 0x7f7fffffu
        || gain_magnitude == 0u || gain_magnitude > 0x7f7fffffu || !(scale > 0.0)) {
        return unit * gain;
    }
    bool tiny_input = magnitude < 0x00800000u;
    bool tiny_gain = gain_magnitude < 0x00800000u;
    // Recover a small intermediate before a large gain, or an input/gain
    // that an ordinary multiply can flush before the other factor grows it.
    bool needs_recovery = tiny_gain ? abs(unit) > 1.0
        : abs(unit) < NORM_MIN_NORMAL && (abs(gain) > 1.0 || (tiny_input && !split_scale && scale > 1.0));
    if (!needs_recovery) return unit * gain;
    int power;
    float product = rms_gain_fraction(bits, gain_bits, scale, split_scale, power);
    return ldexp(product, power);
}

#define NORM_UNIT \
    precise TYPE unit = x * scale; \
    if (split_scale) unit *= NORM_DOWN;

#define NORM_REPAIR_MASK min(abs(unit), abs(gain))

#define TYPE float
float rms_gain(float x, float scale, bool split_scale, float gain) {
    NORM_UNIT
    if (NORM_REPAIR_MASK < NORM_MIN_NORMAL) {
        return recover_rms_gain(unit, x, scale, split_scale, gain);
    }
    return unit * gain;
}
#undef TYPE

#define NORM_RECOVER(i) \
    if (eligible[i]) result[i] = recover_rms_gain(unit[i], x[i], scale, split_scale, gain[i]);
#define TYPE vec2
vec2 rms_gain(vec2 x, float scale, bool split_scale, vec2 gain) {
    NORM_UNIT
    bvec2 eligible = lessThan(NORM_REPAIR_MASK, vec2(NORM_MIN_NORMAL));
    vec2 result = unit * gain;
    if (any(eligible)) {
        NORM_RECOVER(0) NORM_RECOVER(1)
    }
    return result;
}
#undef TYPE

#define TYPE vec4
vec4 rms_gain(vec4 x, float scale, bool split_scale, vec4 gain) {
    NORM_UNIT
    bvec4 eligible = lessThan(NORM_REPAIR_MASK, vec4(NORM_MIN_NORMAL));
    vec4 result = unit * gain;
    if (any(eligible)) {
        NORM_RECOVER(0) NORM_RECOVER(1) NORM_RECOVER(2) NORM_RECOVER(3)
    }
    return result;
}
#undef TYPE
#undef NORM_RECOVER
#undef NORM_UNIT
#undef NORM_REPAIR_MASK
#endif

#endif
