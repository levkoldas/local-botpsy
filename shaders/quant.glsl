#ifndef BOTPSY_QUANT_GLSL
#define BOTPSY_QUANT_GLSL

uint quant_byte(uint block_word, uint index) {
    return bitfieldExtract(pc.weights.w[block_word + (index >> 2u)], int((index & 3u) * 8u), 8);
}

// Q4_K (36 words): half d, half dmin, 12 scale/min bytes, 128 nibble bytes.
uvec2 quant_q4_scale_min(uint block_word, uint group) {
    uint shift = (group & 3u) * 8u;
    uint scale_byte = pc.weights.w[block_word + 1u] >> shift;
    uint min_byte = pc.weights.w[block_word + 2u] >> shift;
    uint scale = scale_byte & 63u;
    uint minimum = min_byte & 63u;
    if (group >= 4u) {
        uint low_nibbles = pc.weights.w[block_word + 3u] >> shift;
        scale = (low_nibbles & 15u) | ((scale_byte & 192u) >> 2u);
        minimum = ((low_nibbles >> 4u) & 15u) | ((min_byte & 192u) >> 2u);
    }
    return uvec2(scale, minimum);
}

float quant_q4(uint block_word, uint index, vec2 d) {
    uint group = index >> 5u;
    uvec2 scale_min = quant_q4_scale_min(block_word, group);
    uint codes = quant_byte(block_word, 16u + (group >> 1u) * 32u + (index & 31u));
    uint code = (codes >> ((group & 1u) * 4u)) & 15u;
    return fma(d.x * float(scale_min.x), float(code), -(d.y * float(scale_min.y)));
}

// GPU Q6_K (53 words): half d, two zero bytes, 16 signed scales, 128 ql bytes, 64 qh bytes.
int quant_q6_scale_word(uint block_word, uint scale_index) {
    return int(pc.weights.w[block_word + 1u + (scale_index >> 2u)]);
}

float quant_q6(uint block_word, uint index, float d) {
    uint block_half = index >> 7u;
    uint group = (index >> 5u) & 3u;
    uint lane = index & 31u;
    uint scale_index = block_half * 8u + group * 2u + (lane >> 4u);
    int scale_word = quant_q6_scale_word(block_word, scale_index);
    int scale = bitfieldExtract(scale_word, int((scale_index & 3u) * 8u), 8);
    uint ql = quant_byte(block_word, 20u + block_half * 64u + (group & 1u) * 32u + lane);
    uint qh = quant_byte(block_word, 148u + block_half * 32u + lane);
    uint low = (ql >> ((group >> 1u) * 4u)) & 15u;
    uint high = (qh >> (group * 2u)) & 3u;
    int code = int(low | (high << 4u)) - 32;
    return (d * float(scale)) * float(code);
}

// Index = 0..255 inside one packed block (block_word is not a row offset).
float quant_value(uint block_word, uint block_words, uint index) {
    vec2 d = unpackHalf2x16(pc.weights.w[block_word]);
    if (block_words == 36u) return quant_q4(block_word, index, d);
    return quant_q6(block_word, index, d.x);
}

// Decode the two positions owned by a matvec lane with one block-scale load.
vec2 quant_pair(uint block_word, uint block_words, uint index) {
    vec2 d = unpackHalf2x16(pc.weights.w[block_word]);
    if (block_words == 36u) {
        return vec2(quant_q4(block_word, index, d), quant_q4(block_word, index + 128u, d));
    }
    return vec2(quant_q6(block_word, index, d.x), quant_q6(block_word, index + 128u, d.x));
}

// Host-validated projection jobs partition the concatenated output row range.
// Return the packed row's starting word and the number of words per K block.
uvec2 projection_row(uint row, uint blocks) {
    uint slot = 7u;
    for (; slot < 16u; slot += 3u) {
        uint rows = pc.a[slot + 1u];
        if (row < rows) break;
        row -= rows;
    }
    uint block_words = pc.a[slot + 2u];
    return uvec2(pc.a[slot] + row * blocks * block_words, block_words);
}

// The first tensor can have its own output bank. Only the projected
// row index changes banks; both banks keep their original token stride.
uvec2 projection_output_row(uint row) {
    uint front = pc.a[5];
    if (row < front) return uvec2(pc.a[6] + row, front);
    return uvec2(pc.a[21] + row - front, pc.a[19] - front);
}

#endif
