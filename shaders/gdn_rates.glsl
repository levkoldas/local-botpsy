#ifndef BOTPSY_GDN_RATES_GLSL
#define BOTPSY_GDN_RATES_GLSL

// Uses sigmoid and times_square from common.glsl.

const float GDN_RATE_TAIL = -87.0;
// Fold the 2^32 bias back only after both root factors meet the state.
const float GDN_RATE_TAIL_UNSCALE = 1.0 / (65536.0 * 65536.0);

// Ordinary rates are nonnegative; negative rates hold a biased square root.
// The 2^16 bias keeps the root normal above both cutoffs, including on FTZ hardware.
float encode_gdn_rate_tail(float g, float cutoff) {
    return g > cutoff ? -exp(g * 0.5 + 11.090354888959125) : 0.0;
}

float encode_gdn_decay(float g) {
    // At -193 even F32 MAX * exp(g) rounds to zero.
    return g < GDN_RATE_TAIL ? encode_gdn_rate_tail(g, -193.0) : exp(g);
}

float encode_gdn_beta(float g) {
    // L2-normalized keys bound a 128-component prediction plus the value
    // by (1 + sqrt(128)) * F32 MAX. At -196 even that update rounds to zero.
    return g < GDN_RATE_TAIL ? encode_gdn_rate_tail(g, -196.0) : sigmoid(g);
}

float gdn_beta_product(float value, float beta, float restore) {
    if (beta < 0.0) return times_square(value, -beta) * (restore * GDN_RATE_TAIL_UNSCALE);
    precise float product = (beta * value) * restore;
    return product;
}

float gdn_innovation(float residual, float value, float projection, float inherited, float beta) {
    const float limit = uintBitsToFloat(0x7f7fffffu);
    // Also handle overflow saturated to the finite endpoint by a driver.
    if (abs(residual) >= limit && abs(value) <= limit && abs(projection) <= limit
        && abs(inherited) <= 1.0) {
        // Halve before the subtraction, then apply beta before undoing that scale.
        precise float half_residual = fma(-inherited, projection * 0.5, value * 0.5);
        return gdn_beta_product(half_residual, beta, 2.0);
    }
    return gdn_beta_product(residual, beta, 1.0);
}

#endif
