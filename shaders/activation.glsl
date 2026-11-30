#ifndef BOTPSY_ACTIVATION_GLSL
#define BOTPSY_ACTIVATION_GLSL

// Token-major: eight packed i8 words (low byte first), one F32 scale,
// two signed i32 sums of the codes in the consecutive 16-value halves.
const uint ACTIVATION_CODE_WORDS = 8u;
const uint ACTIVATION_GROUP_WIDTH = 4u * ACTIVATION_CODE_WORDS;
const uint ACTIVATION_SCALE_WORD = ACTIVATION_CODE_WORDS;
const uint ACTIVATION_SUM_WORD = ACTIVATION_SCALE_WORD + 1u;
const uint ACTIVATION_GROUP_WORDS = ACTIVATION_SUM_WORD + 2u;

uint activation_group_word(uint base, uint width, uint token, uint group) {
    return base + (token * (width / ACTIVATION_GROUP_WIDTH) + group) * ACTIVATION_GROUP_WORDS;
}

#endif
