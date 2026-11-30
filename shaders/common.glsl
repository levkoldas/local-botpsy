#ifndef BOTPSY_COMMON_GLSL
#define BOTPSY_COMMON_GLSL
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

#include "f32_scale.glsl"

layout(buffer_reference, std430, buffer_reference_align=4) buffer Words { uint w[]; };
layout(push_constant, std430) uniform Command {
    layout(offset=0) Words weights;
    layout(offset=8) Words arena;
    layout(offset=16) Words control;
    layout(offset=24) uint a[26];
} pc;

const uint NONE = 0xffffffffu;
const uint VOCAB = 248320u;
const uint IO_INPUT = 16u;
const uint IO_OUTPUT = 80u;

uint position() { return pc.control.w[0]; }
float getf(uint i) { return uintBitsToFloat(pc.arena.w[i]); }
void putf(uint i, float v) { pc.arena.w[i] = floatBitsToUint(v); }
float weightf(uint i) { return uintBitsToFloat(pc.weights.w[i]); }


Words cache_buffer(uint pair) {
    uvec2 address = uvec2(pc.a[pair], pc.a[pair + 1u]);
    return (address.x | address.y) == 0u ? pc.arena : Words(address);
}
bool forward_active() {
    uint p = position();
    uint cap = pc.control.w[9];
    if (p > cap || pc.a[1] > cap - p) return false;
    if (pc.a[0] == 0u) return true;
    if (pc.control.w[1] == NONE) return false;
    return pc.a[0] == 2u || (pc.control.w[3] == 0u && pc.control.w[2] < pc.control.w[4] && pc.control.w[5] == 0u);
}

bool sample_requested() {
    return pc.control.w[2] < pc.control.w[4] && pc.control.w[3] == 0u
        && position() < pc.control.w[9];
}

// Only dispatches that cannot report a new error use this guard. The
// compute barrier after the ranked head makes its error write visible.
bool sample_active() {
    return sample_requested() && pc.control.w[5] == 0u;
}

float sigmoid_with_exp(float x, float e) {
    return (x < 0.0 ? e : 1.0) / (1.0 + e);
}

float sigmoid(float x) { return sigmoid_with_exp(x, exp(-abs(x))); }

float times_square(float factor, float root) {
    // Apply the factor before rounding the square, which may be subnormal.
    precise float product = (factor * root) * root;
    return product;
}

float sigmoid_product(float value, float x) {
    // In the far negative tail the denominator rounds to one. Use one
    // exponential and multiply before squaring. SiLU and F16 attention
    // values need only half the exponent to keep a normal intermediate.
    bool tail = x < -87.0;
    float e = exp(tail ? x * 0.5 : -abs(x));
    return tail ? times_square(value, e) : value * sigmoid_with_exp(x, e);
}

float silu(float x) { return sigmoid_product(x, x); }

float silu_product(float x, float factor) {
    uint gate_bits = floatBitsToUint(x);
    uint gate_magnitude = gate_bits & 0x7fffffffu;
    if (gate_magnitude - 1u < 0x00ffffffu) { // 0 < abs(x) < 2^-125
        // Sigmoid rounds to 0.5. Apply both the multiplier and that
        // half without first letting a tiny gate be flushed or rounded.
        return f32_mul_tiny(gate_bits, factor, 1u);
    }
    bool tail = x < -87.0;
    float e = exp(tail ? x * 0.25 : -abs(x));
    if (!tail) {
        float unit = x * sigmoid_with_exp(x, e);
        uint factor_bits = floatBitsToUint(factor);
        uint factor_magnitude = factor_bits & 0x7fffffffu;
        if (factor_magnitude - 1u < 0x007fffffu) {
            return f32_mul_tiny(factor_bits, unit, 0u);
        }
        return unit * factor;
    }
    // Split the exponential into four normal factors anywhere the output
    // can be nonzero. Do not form x * factor (which could overflow) or
    // round SiLU itself (which could flush to zero) before combining them.
    precise float partial_product = (x * e) * (factor * e);
    return times_square(partial_product, e);
}

#endif
