#ifndef BOTPSY_ATTENTION_IO_GLSL
#define BOTPSY_ATTENTION_IO_GLSL

// The arena only promises word alignment, including for pairs.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer AttentionPairs {
    vec2 v[];
};

AttentionPairs arena_pairs(uint word_offset) {
    // The host bounds arena byte offsets to 32 bits. The base address
    // can straddle a 4 GiB boundary, so carry into its high word.
    uvec2 base = uvec2(pc.arena);
    uint low = base.x + 4u * word_offset;
    return AttentionPairs(uvec2(low, base.y + uint(low < base.x)));
}

#endif
