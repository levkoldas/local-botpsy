#ifndef BOTPSY_ATTENTION_ROTARY_GLSL
#define BOTPSY_ATTENTION_ROTARY_GLSL

#include "norm_reduce.glsl"

// Compose the F32 anchor and local phase pairs for 64-position blocks.
vec2 phase(uint pos, uint dim) {
    uint anchor = pc.a[7] + ((pos >> 6u) * 32u + dim) * 2u;
    uint local_pair = pc.a[7] + ((4096u + (pos & 63u)) * 32u + dim) * 2u;
    vec2 a = vec2(weightf(anchor), weightf(anchor + 1u));
    vec2 b = vec2(weightf(local_pair), weightf(local_pair + 1u));
    return vec2(fma(a.x, b.x, -a.y * b.y), fma(a.y, b.x, a.x * b.y));
}

const float ROTARY_DOWN = 1.0 / 256.0;

vec2 restore_rotary_range(vec2 small) {
    uvec2 sign = floatBitsToUint(small) & uvec2(0x80000000u);
    // Report true overflow even if the device would saturate the multiply.
    return mix(small * (1.0 / ROTARY_DOWN), uintBitsToFloat(sign | uvec2(0x7f800000u)),
               greaterThan(abs(small), vec2(NORM_LIMIT * ROTARY_DOWN)));
}

vec2 rotary_rms_gain(vec2 value, vec2 gain, float scale, bool split_scale, vec2 cs) {
    vec2 weighted = rms_gain(value, scale, split_scale, gain);
    const uvec2 limit = uvec2(floatBitsToUint(NORM_LIMIT));
    bvec2 at_limit = greaterThanEqual(floatBitsToUint(weighted) & uvec2(0x7fffffffu), limit);
    if (any(at_limit)) {
        uvec2 exponents = uvec2(0x7f800000u);
        if (all(notEqual(floatBitsToUint(value) & exponents, exponents)) &&
            all(notEqual(floatBitsToUint(gain) & exponents, exponents)) &&
            scale > 0.0 && !isinf(scale)) {
            // RMS across 256 components bounds |value * inverse RMS| by 16.
            // Shrink before applying gains; two rotated products then fit with room to spare.
            vec2 small = rms_gain(value, scale * ROTARY_DOWN, split_scale, gain);
            // At an axis the other term is absent, not an infinity times zero.
            // Keep the unscaled partner if it is too small to survive shrinking.
            if (cs.y == 0.0) {
                return mix(weighted * cs.x, restore_rotary_range(small * cs.x), at_limit);
            }
            vec2 cross = vec2(-small.y, small.x);
            if (cs.x == 0.0) {
                return mix(vec2(-weighted.y, weighted.x) * cs.y,
                           restore_rotary_range(cross * cs.y), at_limit.yx);
            }
            // Round both products the same way so equal and opposite terms
            // cancel without relying on the implementation's FMA precision.
            precise vec2 rotated = small * cs.x + cross * cs.y;
            return restore_rotary_range(rotated);
        }
    }
    return fma(weighted, vec2(cs.x), vec2(-weighted.y, weighted.x) * cs.y);
}

#endif
