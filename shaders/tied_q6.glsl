#ifndef BOTPSY_TIED_Q6_GLSL
#define BOTPSY_TIED_Q6_GLSL

const uint TIED_Q6_TILE_ROWS = 16u;
const uint TIED_Q6_BLOCKS = 4u;
const uint TIED_Q6_BLOCK_WORDS = 53u;

uint tied_q6_block_word(uint base, uint row, uint block, bool block_major) {
    // Keep each K plane of 16 adjacent Q6_K rows contiguous, with no padding.
    uint packed_block = block_major
        ? (row / TIED_Q6_TILE_ROWS * TIED_Q6_BLOCKS + block) * TIED_Q6_TILE_ROWS
            + row % TIED_Q6_TILE_ROWS
        : row * TIED_Q6_BLOCKS + block;
    return base + packed_block * TIED_Q6_BLOCK_WORDS;
}

#endif
