#ifndef BOTPSY_ATTENTION_WEIGHTS_GLSL
#define BOTPSY_ATTENTION_WEIGHTS_GLSL

#include "f32_scale.glsl"

// At most 2^18 finite F16 values of magnitude <2^16 contribute per component.
// Even if every weight below 2^-126 is flushed, the lost numerator after
// unboosting is <2^-156, less than 1/128 of the smallest F32 subnormal.
// The largest boosted numerator is still below 2^98.
const uint ATTENTION_BOOST_BITS = 64u;
const float ATTENTION_MASS_BOOST = uintBitsToFloat((127u + ATTENTION_BOOST_BITS) << 23u);
const float ATTENTION_MASS_UNBOOST = 1.0 / ATTENTION_MASS_BOOST;

// As exp(gap) approaches the subnormal range, keep its square root
// instead. A negative code is a root, not a negative softmax weight.
const float ATTENTION_WEIGHT_TAIL = -87.0;

float attention_weight_code(float gap) {
    bool tail = gap < ATTENTION_WEIGHT_TAIL;
    float weight = exp(tail ? gap * 0.5 : gap);
    return tail ? -weight : weight;
}

vec4 attention_weight_code(vec4 gap) {
    bvec4 tail = lessThan(gap, vec4(ATTENTION_WEIGHT_TAIL));
    vec4 weight = exp(mix(gap, gap * 0.5, tail));
    return mix(weight, -weight, tail);
}

vec4 attention_mass(vec4 weight) {
    // The discarded mass cannot affect a sum with a unit-weight term.
    // Use selection, not max(weight, 0), so invalid scores stay invalid.
    return mix(weight, vec4(0.0), lessThan(weight, vec4(0.0)));
}

// Normalize with an unboosted denominator so the value keeps its extra
// exponent range through the gate. Round subnormal outputs directly from
// the final product's operands, not from an already rounded F32 product.
vec4 attention_gate_output(vec4 value, vec4 gate) {
    bvec4 tail = lessThan(gate, vec4(-87.0));
    vec4 e = exp(mix(-abs(gate), gate * 0.5, tail));
    vec4 numerator = mix(vec4(1.0), e, lessThan(gate, vec4(0.0)));
    precise vec4 left = value;
    vec4 right = numerator / (1.0 + e);
    if (any(tail)) {
        left = mix(left, value * e, tail);
        right = mix(right, e, tail);
    }
    precise vec4 boosted = left * right;
    precise vec4 result = boosted * ATTENTION_MASS_UNBOOST;
    uvec4 magnitude = floatBitsToUint(boosted) & uvec4(0x7fffffffu);
    // Only magnitudes from half a subnormal unit up to the first
    // normal value need software rounding, in boosted units.
    const uint half_unit = (127u + ATTENTION_BOOST_BITS - 150u) << 23u;
    const uint first_normal = (127u + ATTENTION_BOOST_BITS - 126u) << 23u;
    bvec4 tiny = lessThan(magnitude - uvec4(half_unit), uvec4(first_normal - half_unit));
    if (any(tiny)) {
        uvec4 a = floatBitsToUint(left);
        uvec4 b = floatBitsToUint(right);
        if (tiny.x) result.x = f32_subnormal_product(a.x, b.x, ATTENTION_BOOST_BITS);
        if (tiny.y) result.y = f32_subnormal_product(a.y, b.y, ATTENTION_BOOST_BITS);
        if (tiny.z) result.z = f32_subnormal_product(a.z, b.z, ATTENTION_BOOST_BITS);
        if (tiny.w) result.w = f32_subnormal_product(a.w, b.w, ATTENTION_BOOST_BITS);
    }
    return result;
}

#endif
