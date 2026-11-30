#ifndef BOTPSY_ATTENTION_SPLIT_GLSL
#define BOTPSY_ATTENTION_SPLIT_GLSL

// a[10] is the dispatch/scratch cap. a[6] optionally sets the minimum
// nominal rows per split; a[7] optionally holds the fixed-eight cutoff.
uint attention_splits(uint prefix) {
    if (prefix <= 128u) return 1u;
    uint tiles = pc.a[10];
    if (pc.a[7] != 0u && prefix < pc.a[7]) return min(tiles, 8u);
    if (pc.a[6] != 0u) tiles = min(tiles, max(1u, prefix / pc.a[6]));
    return tiles;
}

#endif
