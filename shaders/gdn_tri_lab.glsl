#ifndef BOTPSY_GDN_TRI_LAB_GLSL
#define BOTPSY_GDN_TRI_LAB_GLSL

const uint HEADS = 16u;
const uint DIM = 128u;
const uint LINEAR = HEADS * DIM;
const uint QKV_STRIDE = 3u * LINEAR;
const uint AUX_STRIDE = LINEAR + 2u * HEADS;
const uint LANES = 16u;
const uint MAX_COUNT = 64u;

// Word layout per head: L[64][64], P[64][64], inherited[64], final_tail[64].
// The upper triangles and the L diagonal are not written or read.
const uint P_OFFSET = MAX_COUNT * MAX_COUNT;
const uint INHERITED_OFFSET = 2u * P_OFFSET;
const uint FINAL_TAIL_OFFSET = INHERITED_OFFSET + MAX_COUNT;
const uint HEAD_WORDS = FINAL_TAIL_OFFSET + MAX_COUNT;

uint tri_head_scratch(uint head) { return pc.a[12] + head * HEAD_WORDS; }
uint tri_rates(uint t, uint head) { return pc.a[4] + t * AUX_STRIDE + LINEAR + head; }

#endif
